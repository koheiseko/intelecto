import sys
from pathlib import Path

PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import argparse
import gc
import math
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import wandb
from intelecto.algos.sft.sft_dataset import get_dataloaders
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    get_cosine_schedule_with_warmup,
)


def get_model(model_name, device="cuda", use_gradient_checkpointing=True):
    """Load policy model + tokenizer for SFT training."""
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.bfloat16,
        device_map=device,
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Enable gradient checkpointing to reduce memory (trades compute for memory)
    if use_gradient_checkpointing:
        model.gradient_checkpointing_enable()
        print("Gradient checkpointing enabled")

    model.train()
    return model, tokenizer


def clear_cache(model):
    """Best-effort GPU/CPU cache cleanup between heavy steps."""
    torch.cuda.empty_cache()
    gc.collect()


def save_checkpoint(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    optimizer: Optimizer,
    scheduler: LRScheduler | None,
    output_dir: str | Path,
) -> None:
    """Save model/tokenizer plus optimizer/scheduler states."""
    output_path = Path(output_dir)
    model_dir = output_path / "model"
    model_dir.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    print(f"Model and tokenizer saved to {model_dir}")

    train_states: dict[str, Any] = {
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
    }
    states_path = output_path / "train_states.pth"
    torch.save(train_states, states_path)
    print(f"Training states saved to {states_path}")


class SFT:
    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        train_dataloader: DataLoader[dict[str, torch.Tensor]],
        test_dataloader: DataLoader[dict[str, torch.Tensor]],
        optimizer: Optimizer,
        scheduler: LRScheduler | None,
        num_epochs: int,
        *,
        gradient_accumulation_steps: int = 1,
        gradient_clipping: float | None = 1.0,
        device: str | torch.device = "cuda",
        fp16: bool = False,
        logging_steps: int = 10,
        eval_steps: int = 100,
        wandb_project: str = "sft_default_project",
        wandb_name: str
        | None = f"sft_run_{datetime.now().strftime('%d_%m_%Y_%H_%M_%S')}",
        save_model: bool = True,
        output_dir: str | Path = "sft_model",
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.train_dataloader = train_dataloader
        self.test_dataloader = test_dataloader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.num_epochs = num_epochs

        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.gradient_clipping = gradient_clipping

        self.device = device
        self.fp16 = fp16

        self.logging_steps = logging_steps
        self.eval_steps = eval_steps
        self.wandb_project = wandb_project
        self.wandb_name = wandb_name

        self.save_model = save_model
        self.output_dir = output_dir

    def train(self) -> None:
        wandb.init(
            project=self.wandb_project,
            name=self.wandb_name,
        )
        device_type = torch.device(self.device).type
        scaler = torch.amp.GradScaler(device_type, enabled=self.fp16)

        num_batches = len(self.train_dataloader)
        remainder = num_batches % self.gradient_accumulation_steps
        full_batches = num_batches - remainder

        global_step = 0
        has_accum_grads = False
        running_loss_sum = 0.0
        running_correct = 0
        running_tokens = 0

        running_grad_norm_sum = 0.0
        running_grad_norm_steps = 0

        self.optimizer.zero_grad(set_to_none=True)
        self.model.train()
        try:
            for epoch in range(self.num_epochs):
                for batch_idx, train_batch in enumerate(self.train_dataloader):
                    accum_steps = (
                        remainder
                        if batch_idx >= full_batches
                        else self.gradient_accumulation_steps
                    )

                    input_ids = train_batch["input_ids"].to(self.device)
                    attention_mask = train_batch["attention_mask"].to(
                        self.device
                    )
                    is_response_token = train_batch["is_response_token"].to(
                        self.device
                    )

                    with torch.amp.autocast(
                        device_type, dtype=torch.float16, enabled=self.fp16
                    ):
                        logits = self.model(
                            input_ids,
                            attention_mask=attention_mask,
                            use_cache=False,
                        )["logits"]

                    shift_logits = logits[:, :-1, :]
                    shift_labels = input_ids[:, 1:]
                    shift_mask = (is_response_token[:, 1:] == 1) & (
                        attention_mask[:, 1:] == 1
                    )
                    num_tokens = int(shift_mask.sum().item())

                    if num_tokens > 0:
                        valid_logits = shift_logits[shift_mask].float()
                        valid_targets = shift_labels[shift_mask]

                        loss = F.cross_entropy(valid_logits, valid_targets)

                        scaler.scale(loss / accum_steps).backward()
                        has_accum_grads = True

                        with torch.no_grad():
                            preds = valid_logits.argmax(dim=-1)
                            running_correct += int(
                                (preds == valid_targets).sum().item()
                            )

                        running_loss_sum += loss.item() * num_tokens
                        running_tokens += num_tokens

                    is_last_batch = batch_idx == num_batches - 1
                    is_update_step = (
                        (batch_idx + 1) % self.gradient_accumulation_steps == 0
                    ) or is_last_batch

                    if is_update_step and has_accum_grads:
                        if self.gradient_clipping:
                            scaler.unscale_(self.optimizer)
                            grad_norm = torch.nn.utils.clip_grad_norm_(
                                self.model.parameters(),
                                max_norm=self.gradient_clipping,
                            ).item()
                            if math.isfinite(grad_norm):
                                running_grad_norm_sum += grad_norm
                                running_grad_norm_steps += 1

                        current_lr = self.optimizer.param_groups[0]["lr"]

                        scale_before = scaler.get_scale()
                        scaler.step(self.optimizer)
                        scaler.update()
                        if (
                            self.scheduler is not None
                            and scaler.get_scale() >= scale_before
                        ):
                            self.scheduler.step()

                        self.optimizer.zero_grad(set_to_none=True)

                        has_accum_grads = False
                        global_step += 1

                        is_logging_step = (
                            global_step % self.logging_steps == 0
                        ) or is_last_batch

                        if is_logging_step and running_tokens > 0:
                            log_metrics = {
                                "train_loss": running_loss_sum / running_tokens,
                                "train_accuracy": running_correct
                                / running_tokens,
                                "lr": current_lr,
                            }
                            if running_grad_norm_steps > 0:
                                log_metrics["grad_norm"] = (
                                    running_grad_norm_sum
                                    / running_grad_norm_steps
                                )
                            wandb.log(log_metrics, step=global_step)

                            running_loss_sum = 0.0
                            running_correct = 0
                            running_tokens = 0
                            running_grad_norm_sum = 0.0
                            running_grad_norm_steps = 0

                        is_eval_step = (
                            global_step % self.eval_steps == 0
                        ) or is_last_batch
                        if is_eval_step:
                            self.model.eval()
                            eval_loss_sum = 0.0
                            eval_correct = 0
                            eval_total = 0

                            with torch.inference_mode():
                                for test_batch in self.test_dataloader:
                                    input_ids = test_batch["input_ids"].to(
                                        self.device
                                    )
                                    attention_mask = test_batch[
                                        "attention_mask"
                                    ].to(self.device)
                                    is_response_token = test_batch[
                                        "is_response_token"
                                    ].to(self.device)

                                    with torch.amp.autocast(
                                        device_type,
                                        dtype=torch.float16,
                                        enabled=self.fp16,
                                    ):
                                        logits = self.model(
                                            input_ids,
                                            attention_mask=attention_mask,
                                            use_cache=False,
                                        )["logits"]

                                    shift_logits = logits[:, :-1, :]
                                    shift_labels = input_ids[:, 1:]
                                    shift_mask = (
                                        is_response_token[:, 1:] == 1
                                    ) & (attention_mask[:, 1:] == 1)
                                    num_tokens = int(shift_mask.sum().item())

                                    if num_tokens == 0:
                                        continue

                                    valid_logits = shift_logits[
                                        shift_mask
                                    ].float()
                                    valid_targets = shift_labels[shift_mask]

                                    loss = F.cross_entropy(
                                        valid_logits,
                                        valid_targets,
                                        reduction="sum",
                                    )
                                    eval_loss_sum += loss.item()
                                    eval_correct += int(
                                        (
                                            valid_logits.argmax(dim=-1)
                                            == valid_targets
                                        )
                                        .sum()
                                        .item()
                                    )

                                    eval_total += num_tokens

                            if eval_total > 0:
                                wandb.log(
                                    {
                                        "eval_loss": eval_loss_sum / eval_total,
                                        "eval_accuracy": eval_correct
                                        / eval_total,
                                    },
                                    step=global_step,
                                )

                            self.model.train()

            if self.save_model:
                save_checkpoint(
                    model=self.model,
                    tokenizer=self.tokenizer,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    output_dir=self.output_dir,
                )

        finally:
            wandb.finish()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-0.5B")
    parser.add_argument(
        "--dataset_name", type=str, default="Asap7772/cog_behav_all_strategies"
    )
    parser.add_argument("--max_prompt_length", type=int, default=512)
    parser.add_argument("--max_response_length", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--gradient_checkpointing", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=5e-6)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--num_epochs", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--gradient_clipping", type=float, default=1.0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--fp16", type=bool, default=False)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--eval_steps", type=int, default=100)
    parser.add_argument(
        "--wandb_project", type=str, default="sft_default_project"
    )
    parser.add_argument(
        "--wandb_name",
        type=str,
        default=f"run_{datetime.now().strftime('%d_%m_%Y_%H_%M_%S')}",
    )
    parser.add_argument("--save_model", type=int, default=1)
    parser.add_argument("--output_dir", type=str, default="sft_model")
    args = parser.parse_args()

    model, tokenizer = get_model(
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

    sft = SFT(
        model=model,
        tokenizer=tokenizer,
        train_dataloader=train_dataloader,
        test_dataloader=test_dataloader,
        optimizer=optimizer,
        scheduler=scheduler,
        num_epochs=args.num_epochs,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        gradient_clipping=args.gradient_clipping,
        device=args.device,
        fp16=args.fp16,
        logging_steps=args.logging_steps,
        eval_steps=args.eval_steps,
        wandb_project=args.wandb_project,
        wandb_name=args.wandb_name,
        save_model=args.save_model,
        output_dir=full_output_dir,
    )

    sft.train()


if __name__ == "__main__":
    main()
