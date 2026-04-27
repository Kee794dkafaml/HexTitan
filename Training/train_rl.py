"""
HexTitan - RL Training Script

Reinforcement Learning training with soft-target policy loss.
Mixed Precision Training tuned for a single RTX 4090 (24GB VRAM).

Key differences from SL train.py:
    - Policy targets are soft probability distributions (float32, 121)
    - Policy loss: soft-target cross-entropy (-sum(pi * log_softmax(logits)))
    - Value loss: MSE
    - Exports to hextitan_v2_rl.onnx
"""

import math
import os
import sys
import time
from pathlib import Path
from typing import Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.amp import autocast

# GradScaler compatibility for PyTorch < 2.4
try:
    from torch.amp import GradScaler
except ImportError:
    from torch.cuda.amp import GradScaler

from model import HexResNet, count_parameters


# =============================================================================
# Environment Helpers
# =============================================================================
def env_int(name: str, default: int, min_value: int | None = None) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError:
        print(f"[Config] Invalid int for {name}={raw!r}, using {default}")
        return default
    return max(value, min_value) if min_value is not None else value


def env_float(name: str, default: float, min_value: float | None = None) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError:
        print(f"[Config] Invalid float for {name}={raw!r}, using {default}")
        return default
    return max(value, min_value) if min_value is not None else value


def env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


# =============================================================================
# Configuration
# =============================================================================
class Config:
    """RL Training configuration."""
    # Paths
    DATA_DIR: str = "./data/processed/rl_memmap"
    MODEL_DIR: str = "./models"
    ONNX_PATH: str = "./models/hextitan_v2_rl.onnx"

    # Model
    IN_CHANNELS: int = 3
    NUM_FILTERS: int = 128
    NUM_BLOCKS: int = 10
    BOARD_SIZE: int = 11
    NUM_ACTIONS: int = 121

    # Training
    EPOCHS: int = env_int("HEXTITAN_TRAIN_EPOCHS", 3, 1)
    BATCH_SIZE: int = env_int("HEXTITAN_TRAIN_BATCH", 2048, 64)
    LEARNING_RATE: float = env_float("HEXTITAN_TRAIN_LR", 1e-3, 1e-6)
    WEIGHT_DECAY: float = env_float("HEXTITAN_TRAIN_WEIGHT_DECAY", 1e-4, 0.0)
    NUM_WORKERS: int = env_int("HEXTITAN_TRAIN_WORKERS", 6, 0)
    PIN_MEMORY: bool = True
    PREFETCH_FACTOR: int = env_int("HEXTITAN_TRAIN_PREFETCH", 4, 2)

    # Mixed Precision
    USE_AMP: bool = env_bool("HEXTITAN_TRAIN_AMP", True)
    USE_TF32: bool = env_bool("HEXTITAN_TRAIN_TF32", True)

    # Logging
    LOG_INTERVAL: int = env_int("HEXTITAN_TRAIN_LOG_INTERVAL", 50, 1)

    # Loss weights
    POLICY_WEIGHT: float = 1.0
    VALUE_WEIGHT: float = 1.0


def resolve_initial_checkpoint_path(
    config: Config,
    *,
    exists_fn=os.path.exists,
) -> Optional[str]:
    """Resolve the training init checkpoint with an explicit override first."""
    explicit_init = os.getenv("HEXTITAN_TRAIN_INIT_PTH")
    if explicit_init:
        if exists_fn(explicit_init):
            return explicit_init
        print(
            "[RL-Init] Requested explicit init checkpoint not found: "
            f"{explicit_init}. Falling back to default lineage."
        )

    rl_model_path = os.path.join(config.MODEL_DIR, "best_model_rl.pth")
    if exists_fn(rl_model_path):
        return rl_model_path

    sl_model_path = os.path.join(config.MODEL_DIR, "best_model.pth")
    if exists_fn(sl_model_path):
        return sl_model_path

    return None


def load_model_state_dict(checkpoint):
    """Accept either a raw state_dict or a checkpoint dict with model_state_dict."""
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        return checkpoint['model_state_dict']
    return checkpoint


# =============================================================================
# Dataset
# =============================================================================
class RLHexDataset(Dataset):
    """
    Memory-mapped Dataset for RL self-play data.

    Key difference from SL dataset: policy targets are soft probability
    distributions (float32, shape 121) instead of hard labels (int64 scalar).

    Expects memmap files created by prepare_rl_data.py:
        - x.dat:    (N, 3, 11, 11) float32 - Board state tensors
        - pi.dat:   (N, 121)        float32 - MCTS policy distributions
        - v.dat:    (N,)            float32 - Value targets
        - meta.npz: Metadata with sample count
    """

    def __init__(self, data_dir: str) -> None:
        super().__init__()
        self.data_dir = Path(data_dir)

        if not self.data_dir.exists():
            raise FileNotFoundError(
                f"RL memmap directory not found: {self.data_dir}\n"
                "Please run 'python prepare_rl_data.py' first."
            )

        # Load metadata
        meta_path = self.data_dir / "meta.npz"
        if not meta_path.exists():
            raise FileNotFoundError(f"Metadata file not found: {meta_path}")

        meta = np.load(meta_path)
        self.n_samples: int = int(meta['n_samples'])

        print(f"Loading RL memmap dataset from {self.data_dir}...")
        print(f"  Total samples: {self.n_samples:,}")

        # Lazy loading: DO NOT open memmap files here
        # Each worker process will open its own file handles
        self.x: Optional[np.memmap] = None
        self.pi: Optional[np.memmap] = None
        self.v: Optional[np.memmap] = None

        # Estimate memory usage (virtual, not resident)
        x_size = self.n_samples * 3 * 11 * 11 * 4
        pi_size = self.n_samples * 121 * 4  # float32 * 121 actions
        v_size = self.n_samples * 4
        total_mb = (x_size + pi_size + v_size) / (1024 ** 2)
        print(f"  Memmap size: {total_mb:.1f} MB (memory-mapped, not loaded)")
        print("  Dataset ready for training.")

    def _init_memmap(self) -> None:
        """
        Open memmap files lazily.
        Called on first __getitem__ access in each worker process.
        """
        self.x = np.memmap(
            self.data_dir / "x.dat",
            dtype=np.float32,
            mode='r',
            shape=(self.n_samples, 3, 11, 11)
        )
        self.pi = np.memmap(
            self.data_dir / "pi.dat",
            dtype=np.float32,
            mode='r',
            shape=(self.n_samples, 121)
        )
        self.v = np.memmap(
            self.data_dir / "v.dat",
            dtype=np.float32,
            mode='r',
            shape=(self.n_samples,)
        )

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Lazy init: open memmap files on first access in each worker
        if self.x is None:
            self._init_memmap()

        # Deep copy memmap slice to avoid file handle locking issues
        x = torch.from_numpy(np.array(self.x[idx]))
        pi = torch.from_numpy(np.array(self.pi[idx]))  # (121,) float32
        v = torch.tensor(float(self.v[idx]), dtype=torch.float32)
        return x, pi, v


# =============================================================================
# Training Functions
# =============================================================================
def create_dataloader(
    dataset: Dataset,
    config: Config,
    num_workers: int,
) -> DataLoader:
    """Create a DataLoader with the requested worker count."""
    dataset_size = len(dataset)
    loader_kwargs = {
        "dataset": dataset,
        "batch_size": config.BATCH_SIZE,
        "shuffle": True,
        "num_workers": num_workers,
        "pin_memory": config.PIN_MEMORY,
        "drop_last": dataset_size >= config.BATCH_SIZE,
        "persistent_workers": num_workers > 0,
    }
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = config.PREFETCH_FACTOR
    return DataLoader(**loader_kwargs)


def validate_dataloader(
    dataset: Dataset,
    config: Config,
    requested_workers: int,
) -> tuple[DataLoader, int]:
    """
    Validate DataLoader worker startup and fall back to single-process loading
    when Windows multiprocessing is denied by the local environment.
    """
    dataloader = create_dataloader(dataset, config, requested_workers)
    if requested_workers == 0:
        return dataloader, 0

    try:
        iterator = iter(dataloader)
        del iterator
        return dataloader, requested_workers
    except PermissionError as exc:
        print(
            "[DataLoader] Worker startup failed with PermissionError. "
            "Retrying with num_workers=0.\n"
            f"[DataLoader] Details: {exc}"
        )
        return create_dataloader(dataset, config, 0), 0


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: optim.Optimizer,
    scheduler: optim.lr_scheduler.LRScheduler,
    scaler: GradScaler,
    device: torch.device,
    epoch: int,
    config: Config,
) -> Tuple[float, float, float]:
    """Train for one epoch with soft-target policy loss."""
    model.train()

    total_loss_sum = 0.0
    policy_loss_sum = 0.0
    value_loss_sum = 0.0
    num_batches = 0

    start_time = time.time()

    for batch_idx, (x, pi, v) in enumerate(dataloader):
        # Move to device
        x = x.to(device, non_blocking=True)
        pi = pi.to(device, non_blocking=True)   # (B, 121) soft targets
        v = v.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        # Forward pass with mixed precision
        with autocast(device_type='cuda', enabled=config.USE_AMP):
            policy_logits, value_pred = model(x)

            # Soft-target cross-entropy: -sum(pi * log_softmax(logits))
            log_probs = F.log_softmax(policy_logits, dim=1)
            policy_loss = -torch.sum(pi * log_probs, dim=1).mean()

            # Value loss: MSE
            value_loss = F.mse_loss(value_pred.squeeze(-1), v)

            total_loss = (
                config.POLICY_WEIGHT * policy_loss +
                config.VALUE_WEIGHT * value_loss
            )

        # Backward pass with gradient scaling
        scaler.scale(total_loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        # Accumulate losses
        total_loss_sum += total_loss.item()
        policy_loss_sum += policy_loss.item()
        value_loss_sum += value_loss.item()
        num_batches += 1

        # Logging
        if (batch_idx + 1) % config.LOG_INTERVAL == 0:
            avg_total = total_loss_sum / num_batches
            avg_policy = policy_loss_sum / num_batches
            avg_value = value_loss_sum / num_batches
            lr = scheduler.get_last_lr()[0]
            elapsed = time.time() - start_time
            samples_per_sec = (batch_idx + 1) * config.BATCH_SIZE / elapsed

            print(
                f"Epoch {epoch+1} | Step {batch_idx+1}/{len(dataloader)} | "
                f"Loss: {avg_total:.4f} (P: {avg_policy:.4f}, V: {avg_value:.4f}) | "
                f"LR: {lr:.2e} | {samples_per_sec:.0f} samples/s"
            )

    # Return average losses
    avg_total = total_loss_sum / num_batches
    avg_policy = policy_loss_sum / num_batches
    avg_value = value_loss_sum / num_batches

    return avg_total, avg_policy, avg_value


def save_checkpoint(
    model: nn.Module,
    optimizer: optim.Optimizer,
    scheduler: optim.lr_scheduler.LRScheduler,
    epoch: int,
    loss: float,
    save_dir: str,
) -> str:
    """Save model checkpoint."""
    os.makedirs(save_dir, exist_ok=True)
    checkpoint_path = os.path.join(save_dir, f"rl_checkpoint_epoch_{epoch+1}.pth")

    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'loss': loss,
    }, checkpoint_path)

    print(f"Checkpoint saved: {checkpoint_path}")
    return checkpoint_path


def export_to_onnx(
    model: nn.Module,
    onnx_path: str,
    device: torch.device,
) -> None:
    """Export model to ONNX format with dynamic batch axis."""
    model.eval()

    # Create dummy input
    dummy_input = torch.randn(1, 3, 11, 11, device=device)

    # Ensure output directory exists
    os.makedirs(os.path.dirname(onnx_path), exist_ok=True)

    # Export
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=13,
        do_constant_folding=True,
        input_names=['board_state'],
        output_names=['policy_logits', 'value'],
        dynamic_axes={
            'board_state': {0: 'batch_size'},
            'policy_logits': {0: 'batch_size'},
            'value': {0: 'batch_size'},
        },
    )

    print(f"ONNX model exported: {onnx_path}")

    # Verify ONNX model
    try:
        import onnx
        onnx_model = onnx.load(onnx_path)
        onnx.checker.check_model(onnx_model)
        print("ONNX model verification: PASSED")
    except ImportError:
        print("onnx package not installed, skipping verification")
    except Exception as e:
        print(f"ONNX verification warning: {e}")


# =============================================================================
# Main Training Loop
# =============================================================================
def main() -> None:
    """Main RL training function."""
    config = Config()

    # Device setup
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. This script requires a GPU.\n"
            f"Python: {sys.executable}\n"
            f"PyTorch: {torch.__version__}\n"
            f"Torch CUDA: {torch.version.cuda}"
        )

    # Optimize convolution kernels for fixed-size inputs
    torch.backends.cudnn.benchmark = True
    if config.USE_TF32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")

    device = torch.device("cuda")
    print(f"Using device: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print(f"TF32 enabled: {config.USE_TF32}")

    # Create model
    print("\n" + "=" * 60)
    print("Creating model...")
    model = HexResNet(
        in_channels=config.IN_CHANNELS,
        num_filters=config.NUM_FILTERS,
        num_blocks=config.NUM_BLOCKS,
        board_size=config.BOARD_SIZE,
    ).to(device)

    # ===== 修复：优先显式入口，再继承 RL 成果，退而继承 SL 成果 =====
    explicit_init = os.getenv("HEXTITAN_TRAIN_INIT_PTH")
    rl_model_path = os.path.join(config.MODEL_DIR, "best_model_rl.pth")
    sl_model_path = os.path.join(config.MODEL_DIR, "best_model.pth")
    pretrained_path = resolve_initial_checkpoint_path(config)

    if pretrained_path:
        if explicit_init and pretrained_path == explicit_init:
            print(
                "[RL-Init] Using explicit init checkpoint from "
                f"HEXTITAN_TRAIN_INIT_PTH: {pretrained_path}"
            )
        elif pretrained_path == rl_model_path:
            print(
                "[RL-Init] Found existing RL model! "
                f"Inheriting weights from {pretrained_path}"
            )
        elif pretrained_path == sl_model_path:
            print(
                "[RL-Init] No RL model found. "
                f"Starting from SL baseline: {pretrained_path}"
            )
        checkpoint = torch.load(pretrained_path, map_location=device)
        model.load_state_dict(load_model_state_dict(checkpoint))
        print(f"[RL-Init] Weights loaded successfully.")
    else:
        print(f"[WARNING] No pre-trained models found. Starting from scratch (random weights)!")
    # =================================================

    print(f"Model parameters: {count_parameters(model):,}")

    # Load dataset
    print("\n" + "=" * 60)
    print("Loading RL dataset...")
    dataset = RLHexDataset(config.DATA_DIR)
    dataset_size = len(dataset)
    if dataset_size <= 0:
        raise ValueError(
            "Replay dataset is empty. Need at least one training sample before RL training."
        )

    cpu_count = os.cpu_count() or config.NUM_WORKERS or 1
    effective_workers = min(config.NUM_WORKERS, max(cpu_count - 2, 0))
    dataloader, effective_workers = validate_dataloader(
        dataset,
        config,
        effective_workers,
    )
    if len(dataloader) <= 0:
        raise ValueError(
            "Replay dataset produced 0 training batches. "
            f"samples={dataset_size}, batch_size={config.BATCH_SIZE}"
        )

    print(f"Batches per epoch: {len(dataloader)}")
    print(f"DataLoader workers: {effective_workers}")
    if effective_workers > 0:
        print(f"Prefetch factor: {config.PREFETCH_FACTOR}")

    # Optimizer and Scheduler
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
    )

    total_steps = len(dataloader) * config.EPOCHS
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=config.LEARNING_RATE,
        total_steps=total_steps,
        pct_start=0.1,
        anneal_strategy='cos',
        div_factor=10,
        final_div_factor=100,
    )

    # Gradient scaler for mixed precision
    scaler = GradScaler(enabled=config.USE_AMP)

    # Training loop
    print("\n" + "=" * 60)
    print("Starting RL training...")
    print(f"Epochs: {config.EPOCHS}")
    print(f"Batch size: {config.BATCH_SIZE}")
    print(f"Mixed precision: {config.USE_AMP}")
    print(f"TF32: {config.USE_TF32}")
    print(f"Policy loss: Soft-target Cross-Entropy")
    print(f"Value loss: MSE")
    print("=" * 60 + "\n")

    best_loss = float('inf')
    best_path: Optional[str] = None

    for epoch in range(config.EPOCHS):
        epoch_start = time.time()

        avg_total, avg_policy, avg_value = train_one_epoch(
            model=model,
            dataloader=dataloader,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=device,
            epoch=epoch,
            config=config,
        )

        epoch_time = time.time() - epoch_start

        print(f"\n{'='*60}")
        print(
            f"Epoch {epoch+1}/{config.EPOCHS} complete in {epoch_time:.1f}s | "
            f"Loss: {avg_total:.4f} (Policy: {avg_policy:.4f}, Value: {avg_value:.4f})"
        )
        print(f"{'='*60}\n")

        # Save checkpoint
        save_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            loss=avg_total,
            save_dir=config.MODEL_DIR,
        )

        # Track best model
        if math.isfinite(avg_total) and avg_total < best_loss:
            best_loss = avg_total
            best_path = os.path.join(config.MODEL_DIR, "best_model_rl.pth")
            torch.save(model.state_dict(), best_path)
            print(f"New best model saved: {best_path}")

        print()

    # Export to ONNX
    print("\n" + "=" * 60)
    print("Exporting to ONNX...")
    if best_path is None:
        raise RuntimeError(
            "RL training did not produce a finite best checkpoint. Skipping ONNX export."
        )
    best_checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(load_model_state_dict(best_checkpoint))
    export_to_onnx(model, config.ONNX_PATH, device)

    print("\n" + "=" * 60)
    print("RL Training complete!")
    print(f"Best loss: {best_loss:.4f}")
    print(f"Checkpoints saved to: {config.MODEL_DIR}")
    print(f"ONNX model: {config.ONNX_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    main()
