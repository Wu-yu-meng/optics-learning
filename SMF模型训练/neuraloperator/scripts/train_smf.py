"""
SMF adapter of the official train_darcy.py training script.

Uses the original FNO/TFNO model, AdamW, losses, and Trainer.
Only the configuration and dataset are specialized for complex SMF fields.
"""

from pathlib import Path
import sys

import torch

from torch.utils.data import DataLoader, DistributedSampler
import wandb

from neuralop import LpLoss, Trainer, get_model
from neuralop.data.datasets.smf import load_smf
from neuralop.training import setup, AdamW
from neuralop.mpu.comm import get_local_rank
from neuralop.utils import get_wandb_api_key, count_model_params


# Read the configuration
from zencfg import make_config_from_cli
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.smf_config import Default


config = make_config_from_cli(Default)
config = config.to_dict()
torch.set_num_threads(config.cpu_threads)

# Distributed training setup, if enabled
device, is_logger = setup(config)

# Set up WandB logging
wandb_args = None
if config.wandb.log and is_logger:
    wandb.login(key=get_wandb_api_key())
    if config.wandb.name:
        wandb_name = config.wandb.name
    else:
        wandb_name = "_".join(
            f"{var}"
            for var in [
                config.model.model_arch,
                config.model.n_layers,
                config.model.n_modes,
                config.model.hidden_channels,
            ]
        )
    wandb_args = dict(
        config=config,
        name=wandb_name,
        group=config.wandb.group,
        project=config.wandb.project,
        entity=config.wandb.entity,
    )
    if config.wandb.sweep:
        for key in wandb.config.keys():
            config.params[key] = wandb.config[key]
    wandb.init(**wandb_args)

# Make sure we only print information when needed
config.verbose = config.verbose and is_logger

# Print configuration details
if config.verbose and is_logger:
    print(f"##### CONFIG #####\n")
    print(config)
    sys.stdout.flush()

# Load the existing SMF teacher trajectories, including adjacent-frame pairs.
data_root = Path(config.data.folder).expanduser()
train_loader, test_loaders, data_processor = load_smf(
    directory=data_root,
    n_train=config.data.n_train,
    batch_size=config.data.batch_size,
    n_validation=config.data.n_validation,
    train_steps=config.opt.autoregressive_steps,
    rollout_steps=config.data.rollout_steps,
    power_scale_w=config.data.power_scale_w,
    parameter_scales=config.data.parameter_scales,
    num_workers=config.data.num_workers,
)
# Model initialization
config.model.pop("_config_name", None)
config.model.pop("arch", None)
model = get_model(config).to(device)
if config.opt.init_from:
    model.load_checkpoint(config.opt.init_from, "best_model", map_location=device)

save_dir = Path(config.opt.save_dir).expanduser().resolve()
save_dir.mkdir(parents=True, exist_ok=True)
import json
configuration = dict(config)
fingerprint = train_loader.dataset.manifest["fingerprint"]
if config.opt.resume_from_dir:
    previous = json.loads((Path(config.opt.resume_from_dir) / "dataset.json").read_text())
    if previous["fingerprint"] != fingerprint:
        raise ValueError("恢复检查点对应的数据集不同")
(save_dir / "config.json").write_text(json.dumps(configuration, indent=4) + "\n")
(save_dir / "dataset.json").write_text(json.dumps({"fingerprint": fingerprint, "directory": str(data_root.resolve())}, indent=4) + "\n")
print(f"[SMF] framework source: {Path(sys.modules['neuralop'].__file__).resolve()}")

# MGPatchingDataProcessor is for 2D grids and cannot be applied to 1D optical time.
if config.patching.levels > 0:
    raise ValueError("SMF是一维时间网格，不启用二维multi-grid patching")

# Distributed data parallel setup
# Reconfigure DataLoaders to use a DistributedSampler if in distributed mode
if config.distributed.use_distributed:
    train_db = train_loader.dataset
    train_sampler = DistributedSampler(train_db, rank=get_local_rank())
    train_loader = DataLoader(
        dataset=train_db, batch_size=config.data.batch_size, sampler=train_sampler
    )
    for (res, loader), batch_size in zip(
        test_loaders.items(), config.data.test_batch_sizes
    ):
        test_db = loader.dataset
        test_sampler = DistributedSampler(test_db, rank=get_local_rank())
        test_loaders[res] = DataLoader(
            dataset=test_db, batch_size=batch_size, shuffle=False, sampler=test_sampler
        )
# Create the optimizer
optimizer = AdamW(
    model.parameters(),
    lr=config.opt.learning_rate,
    weight_decay=config.opt.weight_decay,
)

if config.opt.scheduler == "ReduceLROnPlateau":
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        factor=config.opt.gamma,
        patience=config.opt.scheduler_patience,
        mode="min",
    )
elif config.opt.scheduler == "CosineAnnealingLR":
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.opt.scheduler_T_max
    )
elif config.opt.scheduler == "StepLR":
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=config.opt.step_size, gamma=config.opt.gamma
    )
else:
    raise ValueError(f"Got scheduler={config.opt.scheduler}")


# Create the losses functions
l2loss = LpLoss(d=2, p=2)
#d=2 combines the four real channels and time in one relative norm.
#The model remains 1D; no derivative across polarization channels is used.
if config.opt.training_loss == "l2":
    train_loss = l2loss
else:
    raise ValueError(
        f"Got training_loss={config.opt.training_loss} "
        f'but expected "l2" for the joint complex field norm'
    )
eval_losses = {"l2": l2loss}

if config.verbose and is_logger:
    print("\n### MODEL ###\n", model)
    print("\n### OPTIMIZER ###\n", optimizer)
    print("\n### SCHEDULER ###\n", scheduler)
    print("\n### LOSSES ###")
    print(f"\n * Train: {train_loss}")
    print(f"\n * Test: {eval_losses}")
    print(f"\n### Beginning Training...\n")
    sys.stdout.flush()

trainer = Trainer(
    model=model,
    n_epochs=config.opt.n_epochs,
    device=device,
    data_processor=data_processor,
    mixed_precision=config.opt.mixed_precision,
    wandb_log=config.wandb.log,
    eval_interval=config.opt.eval_interval,
    log_output=config.wandb.log_output,
    use_distributed=config.distributed.use_distributed,
    verbose=config.verbose and is_logger,
    gradient_clip_norm=config.opt.gradient_clip_norm,
    check_finite=True,
    autoregressive_steps=config.opt.autoregressive_steps,
)

# Log model parameter count
if is_logger:
    n_params = count_model_params(model)

    if config.verbose:
        print(f"\nn_params: {n_params}")
        sys.stdout.flush()

    if config.wandb.log:
        to_log = {"n_params": n_params}
        if config.n_params_baseline is not None:
            to_log["n_params_baseline"] = (config.n_params_baseline,)
            to_log["compression_ratio"] = (config.n_params_baseline / n_params,)
            to_log["space_savings"] = 1 - (n_params / config.n_params_baseline)
        wandb.log(to_log, commit=False)
        wandb.watch(model)

# Start training process
metrics = trainer.train(
    train_loader=train_loader,
    test_loaders=test_loaders,
    optimizer=optimizer,
    scheduler=scheduler,
    regularizer=False,
    training_loss=train_loss,
    eval_losses=eval_losses,
    eval_modes={"validation": "autoregression", "rollout": "autoregression"},
    save_best="validation_l2",
    save_dir=save_dir,
    resume_from_dir=config.opt.resume_from_dir,
    max_autoregressive_steps=config.data.rollout_steps,
)
metrics = {key: float(value) if value is not None else None for key, value in metrics.items()}
(save_dir / "training_results.json").write_text(json.dumps(metrics, indent=4) + "\n")

# Finalize WandB logging
if config.wandb.log and is_logger:
    wandb.finish()
