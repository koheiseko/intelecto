import sys
from pathlib import Path

PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import argparse
import copy
import gc
import math
import os
from datetime import datetime
from pathlib import Path
from typing import Literal

import torch
import torch.nn.functional as F
import wandb
from intelecto.algos.dpo.dpo_dataset import get_dataloaders
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedTokenizerBase,
    get_cosine_schedule_with_warmup,
)


def get_model(model_name, device, use_gradient_checkpointing=True):
    """Load trainable policy model and frozen reference model."""
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map=device,
        trust_remote_code=True,
    )
    reference_model = copy.deepcopy(model)

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    if use_gradient_checkpointing:
        model.gradient_checkpointing_enable()
        print("Gradient checkpointing enabled")

    model.train()

    for param in reference_model.parameters():
        param.requires_grad = False
    reference_model.eval()
    return model, tokenizer, reference_model


def clear_cache(model):
    """Best-effort GPU/CPU cache cleanup between heavy steps."""
    torch.cuda.empty_cache()
    gc.collect()


def save_checkpoint(model, tokenizer, optimizer, scheduler, output_dir):
    """Save model/tokenizer plus optimizer/scheduler states."""
    os.makedirs(output_dir, exist_ok=True)

    model_dir = os.path.join(output_dir, "model")
    os.makedirs(model_dir, exist_ok=True)

    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    print(f"Model and tokenizer saved to {model_dir}")

    torch.save(
        {
            "scheduler": scheduler.state_dict(),
            "optimizer": optimizer.state_dict(),
        },
        os.path.join(output_dir, "train_states.pth"),
    )
    print(f"Model saved to {output_dir}")


def preference_loss(
    model_sequence_w_logps: torch.FloatTensor,
    model_sequence_l_logps: torch.FloatTensor,
    reference_model_sequence_w_logps: torch.FloatTensor,
    reference_model_sequence_l_logps: torch.FloatTensor,
    beta: float,
    type_loss: Literal["dpo", "ipo", "aot", "aot_unpaired"] = "dpo",
):
    model_logratios = model_sequence_w_logps - model_sequence_l_logps
    reference_model_logratios = (
        reference_model_sequence_w_logps - reference_model_sequence_l_logps
    )

    sequence_w_logratios = (
        model_sequence_w_logps - reference_model_sequence_w_logps
    )
    sequence_l_logratios = (
        model_sequence_l_logps - reference_model_sequence_l_logps
    )

    if type_loss == "dpo":
        logits = beta * (model_logratios - reference_model_logratios)

        losses = -F.logsigmoid(logits)

    elif type_loss == "ipo":
        logits = model_logratios - reference_model_logratios

        losses = (logits - 1 / (2 * beta)) ** 2

    elif type_loss == "aot":
        sorted_model_logratios = torch.sort(model_logratios, dim=0).values
        sorted_reference_model_logratios = torch.sort(
            reference_model_logratios, dim=0
        ).values

        logits = beta * (
            sorted_model_logratios - sorted_reference_model_logratios
        )

        losses = -F.logsigmoid(logits)

    elif type_loss == "aot_unpaired":
        sorted_sequence_w_logratios = torch.sort(
            sequence_w_logratios, dim=0
        ).values
        sorted_sequence_l_logratios = torch.sort(
            sequence_l_logratios, dim=0
        ).values

        logits = beta * (
            sorted_sequence_w_logratios - sorted_sequence_l_logratios
        )

        losses = -F.logsigmoid(logits)

    else:
        raise ValueError(
            f'Invalid value for "type_loss": {type_loss}. '
            f'Accepted options: ["dpo", "ipo", "aot", "aot_unpaired"].'
        )

    w_rewards = beta * (sequence_w_logratios).detach()
    l_rewards = beta * (sequence_l_logratios).detach()

    return losses.mean(), w_rewards.mean(), l_rewards.mean()


def get_sequence_logps(
    model, input_ids, attention_mask, is_response_token, average_logps
):
    logits = model(
        input_ids,
        attention_mask=attention_mask,
        use_cache=False,
    )["logits"]

    shift_logits = logits[:, :-1, :].float()
    shift_log_probs = F.log_softmax(shift_logits, dim=-1)
    shift_labels = input_ids[:, 1:]
    shift_mask = (is_response_token[:, 1:] == 1) & (attention_mask[:, 1:] == 1)

    per_token_logps = torch.gather(
        shift_log_probs, dim=-1, index=shift_labels.unsqueeze(-1)
    ).squeeze(-1)

    masked_logps = per_token_logps * shift_mask
    sequence_log_prob = masked_logps.sum(dim=-1)

    if average_logps:
        sequence_log_prob = sequence_log_prob / shift_mask.sum(dim=-1).clamp(
            min=1
        )

    return sequence_log_prob


def train(
    model: AutoModelForCausalLM,
    tokenizer: PreTrainedTokenizerBase,
    reference_model: AutoModelForCausalLM,
    train_dataloader: DataLoader[dict[str, torch.Tensor]],
    test_dataloader: DataLoader[dict[str, torch.Tensor]],
    optimizer: Optimizer,
    scheduler: LRScheduler | None,
    num_epochs: int,
    *,
    beta: float = 0.1,
    average_logps: bool = False,
    type_loss: Literal["dpo", "ipo", "aot", "aot_unpaired"] = "dpo",
    gradient_accumulation_steps: int = 1,
    gradient_clipping: float | None = 1.0,
    device: str | torch.device = "cuda",
    logging_steps: int = 10,
    eval_steps: int = 100,
    wandb_project: str = "dpo_default_project",
    wandb_name: str | None = None,
    save_model=1,
    output_dir: str | Path = "dpo_model",
):
    wandb.init(
        project=wandb_project,
        name=wandb_name
        if wandb_name is not None
        else f"dpo_run_{datetime.now().strftime('%d_%m_%Y_%H_%M_%S')}",
    )

    num_batches = len(train_dataloader)
    remainder = num_batches % gradient_accumulation_steps
    full_batches = num_batches - remainder

    global_step = 0
    has_accum_grads = False
    running_loss_sum = 0.0
    running_log_steps = 0
    running_reward_margin_sum = 0.0

    running_grad_norm_sum = 0.0
    running_grad_norm_steps = 0

    optimizer.zero_grad(set_to_none=True)
    model.train()

    try:
        for epoch in range(num_epochs):
            for batch_idx, train_batch in enumerate(train_dataloader):
                accum_steps = (
                    remainder
                    if batch_idx >= full_batches
                    else gradient_accumulation_steps
                )

                input_ids_w = train_batch["input_ids_w"].to(device)
                attention_mask_w = train_batch["attention_mask_w"].to(device)
                is_response_token_w = train_batch["is_response_token_w"].to(
                    device
                )

                input_ids_l = train_batch["input_ids_l"].to(device)
                attention_mask_l = train_batch["attention_mask_l"].to(device)
                is_response_token_l = train_batch["is_response_token_l"].to(
                    device
                )

                model_sequence_w_logps = get_sequence_logps(
                    model=model,
                    input_ids=input_ids_w,
                    attention_mask=attention_mask_w,
                    is_response_token=is_response_token_w,
                    average_logps=average_logps,
                )
                model_sequence_l_logps = get_sequence_logps(
                    model=model,
                    input_ids=input_ids_l,
                    attention_mask=attention_mask_l,
                    is_response_token=is_response_token_l,
                    average_logps=average_logps,
                )

                with torch.no_grad():
                    reference_model_sequence_w_logps = get_sequence_logps(
                        model=reference_model,
                        input_ids=input_ids_w,
                        attention_mask=attention_mask_w,
                        is_response_token=is_response_token_w,
                        average_logps=average_logps,
                    )
                    reference_model_sequence_l_logps = get_sequence_logps(
                        model=reference_model,
                        input_ids=input_ids_l,
                        attention_mask=attention_mask_l,
                        is_response_token=is_response_token_l,
                        average_logps=average_logps,
                    )

                loss, w_reward, l_reward = preference_loss(
                    model_sequence_w_logps=model_sequence_w_logps,
                    model_sequence_l_logps=model_sequence_l_logps,
                    reference_model_sequence_w_logps=reference_model_sequence_w_logps,
                    reference_model_sequence_l_logps=reference_model_sequence_l_logps,
                    beta=beta,
                    type_loss=type_loss,
                )

                loss /= accum_steps
                reward_margin = (w_reward - l_reward) / accum_steps

                loss.backward()

                has_accum_grads = True

                running_loss_sum += loss.item()
                running_reward_margin_sum += reward_margin.item()

                is_last_batch = batch_idx == num_batches - 1
                is_update_step = (
                    (batch_idx + 1) % gradient_accumulation_steps == 0
                ) or is_last_batch

                if is_update_step and has_accum_grads:
                    if gradient_clipping:
                        grad_norm = torch.nn.utils.clip_grad_norm_(
                            model.parameters(),
                            max_norm=gradient_clipping,
                        ).item()

                        if math.isfinite(grad_norm):
                            running_grad_norm_sum += grad_norm
                            running_grad_norm_steps += 1

                    optimizer.step()

                    current_lr = optimizer.param_groups[0]["lr"]

                    if scheduler is not None:
                        scheduler.step()

                    optimizer.zero_grad(set_to_none=True)

                    has_accum_grads = False

                    running_log_steps += 1
                    global_step += 1

                    is_logging_step = (
                        global_step % logging_steps == 0
                    ) or is_last_batch

                    if is_logging_step:
                        log_metrics = {
                            "train_loss": running_loss_sum / running_log_steps,
                            "reward_margin": running_reward_margin_sum
                            / running_log_steps,
                            "lr": current_lr,
                        }

                        if running_grad_norm_steps > 0:
                            log_metrics["grad_norm"] = (
                                running_grad_norm_sum / running_grad_norm_steps
                            )

                        wandb.log(log_metrics, step=global_step)

                        running_loss_sum = 0.0
                        running_reward_margin_sum = 0.0
                        running_log_steps = 0
                        running_grad_norm_sum = 0.0
                        running_grad_norm_steps = 0

                    is_eval_step = (
                        global_step % eval_steps == 0
                    ) or is_last_batch

                    if is_eval_step:
                        model.eval()
                        eval_loss_sum = 0.0
                        eval_reward_margin_sum = 0.0
                        eval_loss_steps = 0

                        with torch.inference_mode():
                            for test_batch in test_dataloader:
                                input_ids_w = test_batch["input_ids_w"].to(
                                    device
                                )
                                attention_mask_w = test_batch[
                                    "attention_mask_w"
                                ].to(device)
                                is_response_token_w = test_batch[
                                    "is_response_token_w"
                                ].to(device)

                                input_ids_l = test_batch["input_ids_l"].to(
                                    device
                                )
                                attention_mask_l = test_batch[
                                    "attention_mask_l"
                                ].to(device)
                                is_response_token_l = test_batch[
                                    "is_response_token_l"
                                ].to(device)

                                model_sequence_w_logps = get_sequence_logps(
                                    model=model,
                                    input_ids=input_ids_w,
                                    attention_mask=attention_mask_w,
                                    is_response_token=is_response_token_w,
                                    average_logps=average_logps,
                                )
                                model_sequence_l_logps = get_sequence_logps(
                                    model=model,
                                    input_ids=input_ids_l,
                                    attention_mask=attention_mask_l,
                                    is_response_token=is_response_token_l,
                                    average_logps=average_logps,
                                )

                                reference_model_sequence_w_logps = (
                                    get_sequence_logps(
                                        model=reference_model,
                                        input_ids=input_ids_w,
                                        attention_mask=attention_mask_w,
                                        is_response_token=is_response_token_w,
                                        average_logps=average_logps,
                                    )
                                )
                                reference_model_sequence_l_logps = (
                                    get_sequence_logps(
                                        model=reference_model,
                                        input_ids=input_ids_l,
                                        attention_mask=attention_mask_l,
                                        is_response_token=is_response_token_l,
                                        average_logps=average_logps,
                                    )
                                )

                                loss, w_reward, l_reward = preference_loss(
                                    model_sequence_w_logps=model_sequence_w_logps,
                                    model_sequence_l_logps=model_sequence_l_logps,
                                    reference_model_sequence_w_logps=reference_model_sequence_w_logps,
                                    reference_model_sequence_l_logps=reference_model_sequence_l_logps,
                                    beta=beta,
                                    type_loss=type_loss,
                                )

                                reward_margin = w_reward - l_reward

                                eval_loss_sum += loss.item()
                                eval_reward_margin_sum += reward_margin.item()
                                eval_loss_steps += 1

                            if eval_loss_steps > 0:
                                wandb.log(
                                    {
                                        "eval_loss": eval_loss_sum
                                        / eval_loss_steps,
                                        "eval_reward_margin": eval_reward_margin_sum
                                        / eval_loss_steps,
                                    },
                                    step=global_step,
                                )

                        model.train()

        if save_model:
            save_checkpoint(
                model=model,
                tokenizer=tokenizer,
                optimizer=optimizer,
                scheduler=scheduler,
                output_dir=output_dir,
            )

    finally:
        wandb.finish()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-0.5B")
    parser.add_argument(
        "--dataset_name", type=str, default="asingh15/countdown_tasks_3to4-dpo"
    )
    parser.add_argument("--output_dir", type=str, default="sft_model")
    parser.add_argument("--max_prompt_length", type=int, default=512)
    parser.add_argument("--max_response_length", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--num_epochs", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=5e-6)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--eval_steps", type=int, default=100)
    parser.add_argument(
        "--wandb_project", type=str, default="dpo_default_project"
    )
    parser.add_argument(
        "--wandb_name",
        type=str,
        default=f"run_{datetime.now().strftime('%d_%m_%Y_%H_%M_%S')}",
    )
    parser.add_argument("--save_model", type=int, default=1)
    parser.add_argument("--gradient_checkpointing", type=int, default=1)
    parser.add_argument("--gradient_clipping", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--average_logps", type=int, default=0)
    parser.add_argument(
        "--type_loss",
        type=str,
        choices=["dpo", "ipo", "aot", "aot_unpaired"],
        default="dpo",
    )
    args = parser.parse_args()

    model, tokenizer, reference_model = get_model(
        args.model_name,
        args.device,
        use_gradient_checkpointing=args.gradient_checkpointing,
    )

    dataloaders = get_dataloaders(
        dataset_name=args.dataset_name,
        tokenizer=tokenizer,
        max_prompt_length=args.max_prompt_length,
        max_response_length=args.max_response_length,
        batch_size=args.batch_size,
        splits=["train", "test"],
        pin_memory=True,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
    )
    train_dataloader, test_dataloader = (
        dataloaders["train"],
        dataloaders["test"],
    )

    num_steps = (
        len(train_dataloader)
        * args.num_epochs
        // args.gradient_accumulation_steps
    )
    warmup_steps = int(num_steps * args.warmup_ratio)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=num_steps
    )

    full_output_dir = os.path.join(
        args.output_dir, args.wandb_project, args.wandb_name
    )
    os.makedirs(full_output_dir, exist_ok=True)

    train(
        model=model,
        tokenizer=tokenizer,
        reference_model=reference_model,
        train_dataloader=train_dataloader,
        test_dataloader=test_dataloader,
        optimizer=optimizer,
        scheduler=scheduler,
        num_epochs=args.num_epochs,
        beta=args.beta,
        average_logps=args.average_logps,
        type_loss=args.type_loss,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        gradient_clipping=args.gradient_clipping,
        device=args.device,
        logging_steps=args.logging_steps,
        eval_steps=args.eval_steps,
        wandb_project=args.wandb_project,
        wandb_name=args.wandb_name,
        save_model=args.save_model,
        output_dir=full_output_dir,
    )


if __name__ == "__main__":
    main()
