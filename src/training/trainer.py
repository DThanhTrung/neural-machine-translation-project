"""Shared batch-first training with a token-weighted validation loss."""

from itertools import islice
from pathlib import Path
from time import perf_counter
from typing import NamedTuple

import torch
from torch import nn


class BatchProgress(NamedTuple):
    loss_sum: float
    tokens: int
    batches: int

    @property
    def mean_loss(self) -> float:
        if not self.tokens:
            raise ValueError("DataLoader has no target tokens.")
        return self.loss_sum / self.tokens


class Trainer:
    def __init__(self, model, optimizer, criterion, device, clip_grad_norm=1.0, *, amp=False, multi_gpu=False):
        if getattr(criterion, "reduction", "mean") != "mean":
            raise ValueError("Trainer expects a mean-reduced token loss.")
        if clip_grad_norm <= 0:
            raise ValueError("clip_grad_norm must be positive.")
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = torch.device(device)
        self.clip_grad_norm = clip_grad_norm
        self.amp_dtype = None
        if amp and self.device.type == "cuda":
            self.amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_dtype == torch.float16)
        self.forward_model = model
        if multi_gpu and self.device.type == "cuda" and torch.cuda.device_count() > 1:
            self.forward_model = nn.DataParallel(model)

    def progress_state(self, progress):
        return {
            "batch_progress": tuple(progress), "scaler": self.scaler.state_dict(),
            "torch_rng": torch.get_rng_state(),
            "cuda_states": torch.cuda.get_rng_state_all() if self.device.type == "cuda" else [],
        }

    def restore_progress(self, state):
        if state.get("scaler") and self.scaler.is_enabled():
            self.scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["torch_rng"])
        if self.device.type == "cuda":
            for i, rng in enumerate(state["cuda_states"][:torch.cuda.device_count()]):
                torch.cuda.set_rng_state(rng, i)
        return BatchProgress(*state["batch_progress"])

    def train_one_epoch(self, dataloader, max_batches: int | None = None, *, log_every: int = 0,
                        initial=BatchProgress(0., 0, 0), save_every=0, on_save=None) -> float:
        if max_batches is not None:
            if max_batches < 1:
                raise ValueError("max_batches must be positive when provided.")
        return self._run_epoch(dataloader, training=True, log_every=log_every, max_batches=max_batches,
                               initial=initial, save_every=save_every, on_save=on_save).mean_loss

    def train_segment(self, dataloader, *, log_every: int = 0, deadline: float | None = None) -> BatchProgress:
        """Train up to the deadline, returning only batches with completed optimizer steps."""
        return self._run_epoch(dataloader, training=True, log_every=log_every, deadline=deadline)

    def evaluate(self, dataloader) -> float:
        return self._run_epoch(dataloader, training=False).mean_loss

    def _run_epoch(
        self, dataloader, *, training: bool, log_every: int = 0, deadline: float | None = None,
        max_batches: int | None = None, initial=BatchProgress(0., 0, 0), save_every=0, on_save=None,
    ) -> BatchProgress:
        self.model.train(training)
        total_loss, total_tokens, completed_batches = initial
        ignore_index = getattr(self.criterion, "ignore_index", -100)
        total_batches = len(dataloader) if log_every else 0
        if max_batches is not None:
            total_batches = min(total_batches, max_batches)
            dataloader = islice(dataloader, max_batches)
        total_batches += initial.batches
        start = perf_counter()
        with torch.set_grad_enabled(training):
            for batch_number, batch in enumerate(dataloader, initial.batches + 1):
                if deadline is not None and perf_counter() >= deadline:
                    break
                if isinstance(batch, dict):
                    src, tgt = batch["src"], batch["tgt"]
                else:
                    src, tgt = batch
                src, tgt = src.to(self.device), tgt.to(self.device)
                decoder_input, labels = tgt[:, :-1], tgt[:, 1:]
                if training:
                    self.optimizer.zero_grad()
                # Both models receive ID tensors; model owns embeddings and masks.
                with torch.autocast(self.device.type, dtype=self.amp_dtype, enabled=self.amp_dtype is not None):
                    logits = self.forward_model(src, decoder_input)
                    labels = labels[:, :logits.size(1)]
                    token_count = labels.ne(ignore_index).sum().item()
                    if token_count == 0:
                        raise ValueError("Batch has no valid target labels.")
                    loss = self.criterion(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))
                if not torch.isfinite(loss):
                    raise ValueError("Training/evaluation loss is not finite.")
                if training:
                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_grad_norm)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                total_loss += loss.item() * token_count
                total_tokens += token_count
                completed_batches += 1
                if save_every and batch_number % save_every == 0:
                    on_save(BatchProgress(total_loss, total_tokens, completed_batches))
                    print(f"Checkpoint at batch {batch_number}", flush=True)
                if log_every and (batch_number % log_every == 0 or batch_number == total_batches):
                    percent = 100 * batch_number / total_batches
                    print(f"Train batch {batch_number}/{total_batches} ({percent:.1f}%); "
                          f"mean loss={total_loss / total_tokens:.4f}; "
                          f"lr={self.optimizer.param_groups[0]['lr']:.8g}; "
                          f"elapsed={perf_counter() - start:.1f}s", flush=True)
        return BatchProgress(total_loss, total_tokens, completed_batches)

    def save_checkpoint(self, checkpoint_filename, cur_epoch, train_loss, val_loss=None,
                        train_bleu=None, val_bleu=None, *, num_heads=None) -> None:
        """Generic checkpoint; LSTMCheckpoint additionally bundles config/tokenizers."""
        path = Path(checkpoint_filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            **({"num_heads": num_heads} if num_heads is not None else {}),
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "cur_epoch": cur_epoch, "train_loss": train_loss, "val_loss": val_loss,
            "train_bleu": train_bleu, "val_bleu": val_bleu,
        }, path)

    @classmethod
    def load_checkpoint(cls, checkpoint_filename, *, model, optimizer, criterion,
                        device="cpu", clip_grad_norm=1.0):
        payload = torch.load(checkpoint_filename, map_location=device, weights_only=True)
        model.to(device).load_state_dict(payload["model_state_dict"])
        optimizer.load_state_dict(payload["optimizer_state_dict"])
        trainer = cls(model, optimizer, criterion, device, clip_grad_norm)
        metadata = {key: value for key, value in payload.items()
                    if key not in ("model_state_dict", "optimizer_state_dict")}
        return trainer, metadata

    def save_model_safetensors(self, save_path) -> None:
        from safetensors.torch import save_file

        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file({key: value.detach().cpu().contiguous()
                   for key, value in self.model.state_dict().items()}, str(path))

    @classmethod
    def load_model_safetensors(cls, model, load_path, device):
        from safetensors.torch import load_file

        model.load_state_dict(load_file(str(load_path), device="cpu"))
        return model.to(device).eval()
