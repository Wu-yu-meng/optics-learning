from typing import Any, List, Optional
from pathlib import Path

from zencfg import ConfigBase
from .distributed import DistributedConfig
from .models import ModelConfig, FNOConfig
from .opt import OptimizationConfig, PatchingConfig
from .wandb import WandbConfig


ROOT = Path(__file__).resolve().parents[2]


class SMFOptConfig(OptimizationConfig):
    n_epochs: int = 1000
    learning_rate: float = 1e-4
    training_loss: str = "l2"
    weight_decay: float = 1e-4
    scheduler: str = "CosineAnnealingLR"
    scheduler_T_max: int = 1000
    gamma: float = 0.5
    gradient_clip_norm: float = 1.0
    autoregressive_steps: int = 1
    save_dir: str = str(ROOT / "runs/official/single")
    resume_from_dir: Optional[str] = None
    init_from: Optional[str] = None


class SMFDatasetConfig(ConfigBase):
    folder: str = str(ROOT / "artifacts/dataset_1000")
    batch_size: int = 1
    n_train: int = 0
    n_validation: int = 0
    test_batch_sizes: List[int] = [1, 1]
    rollout_steps: int = 4
    power_scale_w: float = 25.0
    parameter_scales: List[float] = [0.013, 5.0, 21.7, 5.0]
    num_workers: int = 0


class SMFModelConfig(FNOConfig):
    arch: str = "tfno"
    model_arch: str = "tfno"
    data_channels: int = 8
    out_channels: int = 4
    n_modes: List[int] = [65536]
    hidden_channels: int = 16
    n_layers: int = 4
    lifting_channel_ratio: int = 1
    projection_channel_ratio: int = 1
    factorization: str = "Tucker"
    rank: List[int] = [8, 8, 16]
    #不增加时间位置通道，沿用周期网格。
    positional_embedding: Optional[str] = None
    norm: Optional[str] = None
    stabilizer: Optional[str] = None


class Default(ConfigBase):
    n_params_baseline: Optional[Any] = None
    verbose: bool = True
    arch: str = "tfno"
    cpu_threads: int = 4
    distributed: DistributedConfig = DistributedConfig(seed=42)
    model: ModelConfig = SMFModelConfig()
    opt: OptimizationConfig = SMFOptConfig()
    data: SMFDatasetConfig = SMFDatasetConfig()
    patching: PatchingConfig = PatchingConfig()
    wandb: WandbConfig = WandbConfig()
