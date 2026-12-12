"""Fine-tune the released VISTA-PATH checkpoint on a small dataset.

train.py trains from the PLIP / Mask2Former / SAM initialisations. This script
starts from the released VISTA-PATH weights instead. Its defaults are the
settings we used to fine-tune the released checkpoint on each pre-training
dataset separately (about 160 to 840k CSV rows): one GPU, effective batch 64,
learning rate 1e-5, 10 epochs. Optional extras for small datasets: a held-out
validation split with Dice-based selection of the best epoch and early stopping,
and a frozen or slower-learning Swin image encoder.

    python finetune.py --train_csv my_train.csv --json_dir ./my_idx_to_names \
        --output_dir ./checkpoints/finetune

See Scripts/finetune.sh and the "Fine-tuning" section of the README for the
recommended settings.
"""
import csv
import logging
import os
import random
from argparse import ArgumentParser
from math import ceil

import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import (AutoImageProcessor, CLIPProcessor,
                          EarlyStoppingCallback, Trainer, TrainingArguments)

from dataset.datasets import PathSegDataset
from inference_utils import load_model
from train import (BASE_MODEL, MASK2FORMER_NAME, LoggingCallback,
                   MemoryCleanupCallback, collate_segmentation, is_main_process,
                   setup_logging)

ENCODER_PREFIX = "model.m2f_encoder."


class FinetuneWrapper(torch.nn.Module):
    """The Trainer-facing wrapper train.py uses, with a fixed prompt at evaluation.

    During training the box is dropped with probability `bbx_random`, as in
    pre-training. During evaluation the prompt is fixed, so the validation
    Dice is comparable from epoch to epoch: text only by default, or text plus
    box with `eval_with_box=True`.
    """

    def __init__(self, model, eval_with_box=False):
        super().__init__()
        self.model = model
        self.eval_with_box = eval_with_box
        self._keys_to_ignore_on_save = None

    def forward(self, pixel_values_m2f, input_ids, attention_mask, labels=None, box=None):
        if self.training:
            logits, _ = self.model(pixel_values_m2f, input_ids, attention_mask, box)
        else:
            train_drop = self.model.bbx_random
            self.model.bbx_random = 0.0
            try:
                logits, _ = self.model(pixel_values_m2f, input_ids, attention_mask,
                                       box if self.eval_with_box else None)
            finally:
                self.model.bbx_random = train_drop
        loss = None
        if labels is not None:
            loss = torch.nn.functional.cross_entropy(logits, labels)
        return {"logits": logits.detach(), "loss": loss}


class FixedCropDataset(Dataset):
    """Draws the same random crop and box jitter for a given index every time."""

    def __init__(self, dataset, seed=0):
        self.dataset = dataset
        self.seed = seed

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        state = random.getstate()
        random.seed(self.seed * 1_000_003 + idx)
        try:
            return self.dataset[idx]
        finally:
            random.setstate(state)


class FinetuneTrainer(Trainer):
    """Trainer with a lower learning rate for the image encoder and a Dice evaluation."""

    def __init__(self, *args, encoder_lr_scale=1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.encoder_lr_scale = encoder_lr_scale

    def create_optimizer(self):
        if self.optimizer is None:
            decay = set(self.get_decay_parameter_names(self.model))
            groups = []
            for in_encoder in (True, False):
                lr = self.args.learning_rate * (self.encoder_lr_scale if in_encoder else 1.0)
                for with_decay in (True, False):
                    params = [p for n, p in self.model.named_parameters()
                              if p.requires_grad
                              and n.startswith(ENCODER_PREFIX) == in_encoder
                              and (n in decay) == with_decay]
                    if params:
                        groups.append({"params": params, "lr": lr,
                                       "weight_decay": self.args.weight_decay if with_decay else 0.0})
            self.optimizer = torch.optim.AdamW(groups, lr=self.args.learning_rate,
                                               betas=(self.args.adam_beta1, self.args.adam_beta2),
                                               eps=self.args.adam_epsilon)
        return self.optimizer

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        """Mean loss and mean per-sample Dice of the target class.

        The default Trainer loop would gather every 512x512 logit map; this
        keeps only four numbers per sample.
        """
        dataloader = self.get_eval_dataloader(eval_dataset)
        model = self.model
        was_training = model.training
        model.eval()
        stats = []  # per sample: loss, intersection, |pred|, |target|
        with torch.no_grad():
            for batch in dataloader:
                batch = self._prepare_inputs(batch)
                with self.compute_loss_context_manager():
                    logits = model(**{k: v for k, v in batch.items() if k != "labels"})["logits"]
                labels = batch["labels"]
                loss = torch.nn.functional.cross_entropy(
                    logits.float(), labels, reduction="none").mean(dim=(1, 2))
                pred = logits.argmax(dim=1) == 1
                target = labels == 1
                stats.append(torch.stack([
                    loss,
                    (pred & target).sum(dim=(1, 2)).float(),
                    pred.sum(dim=(1, 2)).float(),
                    target.sum(dim=(1, 2)).float(),
                ], dim=1))
        stats = self.accelerator.gather_for_metrics(torch.cat(stats)).cpu()
        if was_training:
            model.train()

        loss, inter, pred_area, target_area = stats.unbind(dim=1)
        denom = pred_area + target_area
        # A sample with an empty target and an empty prediction counts as Dice 1.
        dice = torch.where(denom > 0, 2 * inter / denom.clamp(min=1), torch.ones_like(denom))
        has_target = target_area > 0
        metrics = {
            f"{metric_key_prefix}_loss": loss.mean().item(),
            f"{metric_key_prefix}_dice": dice.mean().item(),
            f"{metric_key_prefix}_dice_foreground":
                dice[has_target].mean().item() if has_target.any() else float("nan"),
        }
        if self.state.epoch is None:  # baseline evaluation before training starts
            logging.info(f"Validation of the initial weights: {metrics}")
        else:
            self.log(metrics)
        self.control = self.callback_handler.on_evaluate(self.args, self.state, self.control, metrics)
        return metrics


class EvalLoggingCallback(LoggingCallback):
    """LoggingCallback that also writes validation metrics to eval_log.csv."""

    def __init__(self, output_dir):
        super().__init__(os.path.join(output_dir, "train_log.csv"))
        self.eval_csv = os.path.join(output_dir, "eval_log.csv")
        if is_main_process():
            with open(self.eval_csv, mode="w", newline="") as f:
                csv.writer(f).writerow(["epoch", "step", "eval_loss", "eval_dice", "eval_dice_foreground"])

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None or "eval_dice" not in logs:
            return super().on_log(args, state, control, logs=logs, **kwargs)
        if not state.is_world_process_zero:
            return
        logging.info(f"[Epoch {state.epoch:.2f} | Step {state.global_step}] "
                     f"val loss {logs['eval_loss']:.4f}, val Dice {logs['eval_dice']:.4f}")
        with open(self.eval_csv, mode="a", newline="") as f:
            csv.writer(f).writerow([state.epoch, state.global_step,
                                    f"{logs['eval_loss']:.4f}", f"{logs['eval_dice']:.4f}",
                                    f"{logs['eval_dice_foreground']:.4f}"])


def split_by_image(csv_file, val_fraction, seed, output_dir):
    """Hold out `val_fraction` of the images (all of an image's rows go to the same side)."""
    df = pd.read_csv(csv_file)
    images = sorted(df["train_img"].unique())
    if len(images) < 2:
        raise ValueError(f"{csv_file} has {len(images)} image(s); need at least 2 to hold out a validation split.")
    random.Random(seed).shuffle(images)
    n_val = min(max(1, round(len(images) * val_fraction)), len(images) - 1)
    val_images = set(images[:n_val])
    is_val = df["train_img"].isin(val_images)
    train_csv = os.path.join(output_dir, "split_train.csv")
    val_csv = os.path.join(output_dir, "split_val.csv")
    if is_main_process():
        df[~is_val].to_csv(train_csv, index=False)
        df[is_val].to_csv(val_csv, index=False)
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()
    return train_csv, val_csv


def main(args):
    os.makedirs(args.output_dir, exist_ok=True)
    setup_logging(args.output_dir)

    if args.val_csv:
        train_csv, val_csv = args.train_csv, args.val_csv
    elif args.val_fraction > 0:
        train_csv, val_csv = split_by_image(args.train_csv, args.val_fraction, args.seed, args.output_dir)
    else:
        train_csv, val_csv = args.train_csv, None

    processor = CLIPProcessor.from_pretrained(BASE_MODEL)
    m2f_processor = AutoImageProcessor.from_pretrained(
        MASK2FORMER_NAME, do_resize=False, do_reduce_labels=False, ignore_index=255,
    )

    def make_dataset(csv_file, augmentations):
        return PathSegDataset(
            csv_file, args.json_dir, processor, "train",
            (args.crop_size, args.crop_size),
            augmentations=augmentations,
            image_size=args.m2f_image_size,
            m2f_processor=m2f_processor,
        )

    train_dataset = make_dataset(train_csv, not args.no_augmentations)
    val_dataset = FixedCropDataset(make_dataset(val_csv, False), seed=args.seed) if val_csv else None

    # Same architecture as the released checkpoint; the weights load strictly.
    args.checkpoint_file = args.init_checkpoint
    args.tune_mode, args.d_model, args.num_layers = "freeze", 512, 4
    core_model = load_model(args, "cpu", bbx_random=args.bbx_random).model
    if args.freeze_encoder:
        for p in core_model.m2f_encoder.parameters():
            p.requires_grad = False
    model = FinetuneWrapper(core_model, eval_with_box=args.eval_with_box)
    model.train()

    world_size = int(os.environ.get("WORLD_SIZE", 1))
    effective_batch = args.batch_size * world_size * args.grad_accum_steps
    steps_per_epoch = ceil(len(train_dataset) / effective_batch)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    has_val = val_dataset is not None
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum_steps,
        num_train_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type=args.lr_scheduler,
        eval_strategy="epoch" if has_val else "no",
        save_strategy="epoch",
        save_total_limit=args.save_total_limit,
        load_best_model_at_end=has_val,
        metric_for_best_model="dice" if has_val else None,
        greater_is_better=True if has_val else None,
        logging_dir=os.path.join(args.output_dir, "logs"),
        logging_steps=max(1, min(50, steps_per_epoch // 2)),
        logging_strategy="steps",
        report_to="none",
        fp16=torch.cuda.is_available(),
        save_safetensors=False,
        dataloader_num_workers=args.num_workers,
        dataloader_pin_memory=True,
        seed=args.seed,
    )

    if is_main_process():
        print(f"Initialised from {args.init_checkpoint}")
        print(f"Training samples: {len(train_dataset)} | validation samples: "
              f"{len(val_dataset) if has_val else 0}")
        print(f"Per-device batch: {args.batch_size} | processes: {world_size} | "
              f"grad accum: {args.grad_accum_steps} | effective batch: {effective_batch}")
        print(f"Steps per epoch: {steps_per_epoch} | max epochs: {args.num_epochs}")
        print(f"LR: {args.learning_rate} (encoder x{0 if args.freeze_encoder else args.encoder_lr_scale}) | "
              f"trainable parameters: {n_trainable / 1e6:.1f}M")

    callbacks = [EvalLoggingCallback(args.output_dir) if has_val
                 else LoggingCallback(os.path.join(args.output_dir, "train_log.csv")),
                 MemoryCleanupCallback()]
    if has_val and args.early_stopping_patience > 0:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience))

    trainer = FinetuneTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=collate_segmentation,
        callbacks=callbacks,
        encoder_lr_scale=args.encoder_lr_scale,
    )

    last_checkpoint = None
    if args.resume:
        checkpoints = [os.path.join(args.output_dir, d) for d in os.listdir(args.output_dir)
                       if d.startswith("checkpoint-")]
        if checkpoints:
            last_checkpoint = max(checkpoints, key=lambda x: int(x.split("-")[-1]))

    if has_val and last_checkpoint is None:
        baseline = trainer.evaluate()  # every process joins the gather
        if is_main_process():
            print(f"Validation before fine-tuning: Dice {baseline['eval_dice']:.4f}, "
                  f"loss {baseline['eval_loss']:.4f}")
    trainer.train(resume_from_checkpoint=last_checkpoint)

    # With a validation set this is the best epoch; without one, the last.
    final_dir = os.path.join(args.output_dir, "final")
    trainer.save_model(final_dir)
    if is_main_process():
        if has_val:
            print(f"Best validation Dice {trainer.state.best_metric:.4f} "
                  f"from {trainer.state.best_model_checkpoint}")
        print(f"Weights for inference: {os.path.join(final_dir, 'pytorch_model.bin')}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__.split("\n")[0])
    data = parser.add_argument_group("data")
    data.add_argument("--train_csv", type=str, required=True,
                      help="CSV with train_img, train_mask, train_idx columns (see build_train_csv.py).")
    data.add_argument("--val_csv", type=str, default=None,
                      help="Validation CSV in the same format. If omitted, --val_fraction of the "
                           "images in --train_csv are held out.")
    data.add_argument("--val_fraction", type=float, default=0.0,
                      help="Fraction of images to hold out for validation when --val_csv is not "
                           "given. 0 (default) trains on everything and keeps the last epoch.")
    data.add_argument("--json_dir", type=str, default="./idx_to_names",
                      help="Directory of <dataset>.json class-index-to-name maps.")
    data.add_argument("--crop_size", type=int, default=512,
                      help="Side of the random crop, in image pixels. Keep the field of view you "
                           "will use at inference.")
    data.add_argument("--m2f_image_size", type=int, default=512,
                      help="Model input resolution; 512 for the released checkpoint.")
    data.add_argument("--no_augmentations", action="store_true",
                      help="Turn off random flips and 90-degree rotations.")

    model_args = parser.add_argument_group("model")
    model_args.add_argument("--init_checkpoint", type=str, default="./checkpoints/pytorch_model.bin",
                            help="Released VISTA-PATH weights to start from.")
    model_args.add_argument("--num_queries", type=int, default=20)
    model_args.add_argument("--nhead", type=int, default=8)
    model_args.add_argument("--bbx_random", type=float, default=0.5,
                            help="Probability that a batch is trained without the box prompt. Use 1.0 "
                                 "if you will only prompt with text, 0.0 if always with a box.")
    model_args.add_argument("--freeze_encoder", action="store_true",
                            help="Freeze the Swin image encoder (for very small datasets).")
    model_args.add_argument("--encoder_lr_scale", type=float, default=1.0,
                            help="Learning-rate multiplier for the Swin image encoder (e.g. 0.1 to "
                                 "move it less than the decoder).")
    model_args.add_argument("--eval_with_box", action="store_true",
                            help="Validate with text and box prompts instead of text only.")

    optim = parser.add_argument_group("optimisation")
    optim.add_argument("--batch_size", type=int, default=32, help="Per-device batch size.")
    optim.add_argument("--grad_accum_steps", type=int, default=2,
                       help="Keep batch_size x GPUs x grad_accum_steps = 64 when changing batch_size.")
    optim.add_argument("--num_epochs", type=int, default=10, help="Maximum number of epochs.")
    optim.add_argument("--learning_rate", type=float, default=1e-5,
                       help="Pre-training used 1e-4 at effective batch 512; 1e-5 is that scaled "
                            "linearly to batch 64, rounded down.")
    optim.add_argument("--weight_decay", type=float, default=0.01)
    optim.add_argument("--warmup_ratio", type=float, default=0.1)
    optim.add_argument("--lr_scheduler", type=str, default="linear",
                       help="Any transformers scheduler name (linear, cosine, constant_with_warmup, ...).")
    optim.add_argument("--early_stopping_patience", type=int, default=3,
                       help="With validation: stop after this many epochs without a better "
                            "validation Dice; 0 disables.")

    run = parser.add_argument_group("run")
    run.add_argument("--output_dir", type=str, default="./checkpoints/finetune")
    run.add_argument("--num_workers", type=int, default=4)
    run.add_argument("--save_total_limit", type=int, default=2,
                     help="Checkpoints kept on disk (the best one is always kept).")
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--resume", action="store_true",
                     help="Resume from the latest checkpoint-* in output_dir.")
    main(parser.parse_args())
