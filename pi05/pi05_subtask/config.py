"""openpi wiring for pi05 + subtask prediction on ToyBlocks stack datasets.

Nothing in openpi is modified; ``install`` patches at runtime:

* ``openpi.training.data_loader.create_torch_dataset`` -> ``ToyBlocksSubtaskDataset``
  for our repo id (openpi's pinned LeRobot cannot read LeRobot v3.0).
* ``openpi.models_pytorch.pi0_pytorch.PI0Pytorch`` -> ``PI05SubtaskPytorch`` (also
  picked up by ``Pi0Config.load_pytorch`` for serving).

Norm stats are merged from each dataset's ``meta/stats.json``.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import pathlib

import numpy as np
from typing_extensions import override

import openpi.models.model as _model
import openpi.models.pi0_config as pi0_config
import openpi.models.tokenizer as _tokenizer
import openpi.models_pytorch.pi0_pytorch as _pi0_pytorch
import openpi.shared.normalize as _normalize
import openpi.training.config as _config
import openpi.training.data_loader as _data_loader
import openpi.training.optimizer as _optimizer
import openpi.transforms as _transforms

from pi05_subtask.data import cache as toyblocks_cache
from pi05_subtask import policy as subtask_policy
from pi05_subtask.data import dataset as _bsd
from pi05_subtask.data.dataset import ToyBlocksDatasetConfig
from pi05_subtask.data.dataset import ToyBlocksSubtaskDataset
from pi05_subtask.data.norm_stats import load_norm_stats_from_lerobot_meta

log = logging.getLogger(__name__)

CONFIG_NAME = "pi05_toyblocks_subtask"
REPO_ID = "toyblocks_stack3"
# No dataset is bundled: pass --dataset-roots (LeRobot v3.0 dataset dirs, see README).
DEFAULT_DATASET_ROOTS: tuple[str, ...] = ()
# Local defaults; override with flags or these environment variables.
DEFAULT_CACHE_BASE_DIR = os.environ.get("PI05_SUBTASK_CACHE_DIR", "./openpi_cache")
DEFAULT_PYTORCH_WEIGHT_PATH = os.environ.get("PI05_BASE_PYTORCH_DIR", "./checkpoints/pi05_base_pytorch")
DEFAULT_CHECKPOINT_BASE_DIR = os.environ.get("PI05_SUBTASK_CHECKPOINT_DIR", "./checkpoints")
DEFAULT_ASSETS_BASE_DIR = os.environ.get("PI05_SUBTASK_ASSETS_DIR", "./assets")

# repo_id -> (dataset roots, dataset config). Filled by ``build_train_config``.
_REGISTRY: dict[str, tuple[tuple[str, ...], ToyBlocksDatasetConfig]] = {}


def merge_norm_stats(roots, *, use_delta_joint_actions: bool = False) -> dict[str, _normalize.NormStats]:
    """Count-weighted mean/std; q01/q99 as the min/max over datasets (conservative)."""
    per = [load_norm_stats_from_lerobot_meta(r, use_delta_joint_actions=use_delta_joint_actions) for r in roots]
    if len(per) == 1:
        return per[0]
    import json

    counts = []
    for r in roots:
        stats = json.loads((pathlib.Path(r) / "meta" / "stats.json").read_text())
        c = stats["action.joint_target"].get("count", [1])
        counts.append(float(np.asarray(c).reshape(-1)[0]))
    w = np.asarray(counts) / np.sum(counts)
    merged = {}
    for key in per[0]:
        means = np.stack([np.asarray(p[key].mean) for p in per])
        stds = np.stack([np.asarray(p[key].std) for p in per])
        mean = np.einsum("d,dk->k", w, means)
        var = np.einsum("d,dk->k", w, stds**2 + (means - mean) ** 2)
        merged[key] = _normalize.NormStats(
            mean=mean.astype(np.float32),
            std=np.sqrt(var).astype(np.float32),
            q01=np.min(np.stack([np.asarray(p[key].q01) for p in per]), axis=0).astype(np.float32),
            q99=np.max(np.stack([np.asarray(p[key].q99) for p in per]), axis=0).astype(np.float32),
        )
    return merged


def chunk_delta_arm_stats(
    ds_cfg: ToyBlocksDatasetConfig, rows_per_dataset: int = 100_000, seed: int = 0
) -> _normalize.NormStats:
    """Norm stats of the 7 joint deltas as ``DeltaActions`` makes them: ``actions[t + k] - state[t]`` for
    every chunk step k < ``action_horizon``, past the episode end repeating its last action like the dataset.

    ``action.relative_joint_target`` in meta/stats.json is a one-step delta (k = 0); far into a long chunk
    the deltas are an order of magnitude wider, so its quantiles would put the targets far outside [-1, 1].
    Sampled from the training rows of every cache.
    """
    rng = np.random.default_rng(seed)
    horizon = int(ds_cfg.action_horizon)
    parts = []
    for cache_dir in ds_cfg.cache_dirs:
        view = _bsd._CacheView(cache_dir, ds_cfg)  # noqa: SLF001
        rows = np.sort(rng.choice(np.asarray(view.samples), size=min(rows_per_dataset, len(view.samples)), replace=False))
        ends = view.ep_to[np.asarray(view.arr("episode_pos")[rows])]
        steps = np.minimum(rows[:, None] + np.arange(horizon)[None, :], ends[:, None] - 1)
        targets = np.asarray(view.arr("actions")[steps.reshape(-1)][:, :7], dtype=np.float32).reshape(len(rows), horizon, 7)
        state = np.asarray(view.arr("state")[rows][:, :7], dtype=np.float32)
        parts.append((targets - state[:, None, :]).reshape(-1, 7))
    deltas = np.concatenate(parts)
    return _normalize.NormStats(
        mean=deltas.mean(0).astype(np.float32),
        std=deltas.std(0).astype(np.float32),
        q01=np.quantile(deltas, 0.01, axis=0).astype(np.float32),
        q99=np.quantile(deltas, 0.99, axis=0).astype(np.float32),
    )


def with_chunk_delta_arm_stats(stats: dict[str, _normalize.NormStats], arm: _normalize.NormStats) -> dict:
    """``stats`` with the 7 joint dims of ``actions`` replaced by ``arm`` (gripper + pd_mode stay absolute)."""
    act = stats["actions"]

    def splice(field: str) -> np.ndarray:
        out = np.asarray(getattr(act, field), dtype=np.float32).copy()
        out[:7] = getattr(arm, field)
        return out

    return {**stats, "actions": _normalize.NormStats(**{f: splice(f) for f in ("mean", "std", "q01", "q99")})}


@dataclasses.dataclass(frozen=True)
class ToyBlocksSubtaskDataConfig(_config.DataConfigFactory):
    use_delta_joint_actions: bool = False
    # Put a table-area crop of the front camera in pi05's otherwise unused 3rd image slot.
    use_table_crop: bool = True
    table_crop_box: tuple[float, float, float, float] = subtask_policy.DEFAULT_TABLE_CROP
    # Baseline: openpi's own pi05 prompt (TokenizePrompt, "...;\nAction: "), no subtask tokens.
    action_only: bool = False

    @override
    def _load_norm_stats(self, assets_dir, asset_id):
        entry = _REGISTRY.get(self.repo_id)
        if entry is None:
            # Serving: dataset not registered -> openpi falls back to the checkpoint's assets.
            return super()._load_norm_stats(assets_dir, asset_id)
        roots, ds_cfg = entry
        stats = merge_norm_stats(roots, use_delta_joint_actions=self.use_delta_joint_actions)
        log.info("Merged norm stats from %d datasets", len(roots))
        if self.use_delta_joint_actions:
            # The chunk-delta stats read the caches and their sample index, which a first run has not built yet.
            for root, cache_dir in zip(roots, ds_cfg.cache_dirs, strict=True):
                toyblocks_cache.ensure_cache(root, cache_dir)
                _bsd.build_sample_index(cache_dir, ds_cfg)
            arm = chunk_delta_arm_stats(ds_cfg)
            log.info("Joint delta stats over %d-step chunks: q01=%s q99=%s", ds_cfg.action_horizon, arm.q01, arm.q99)
            stats = with_chunk_delta_arm_stats(stats, arm)
        return stats

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> _config.DataConfig:
        repack = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/image": "image",
                        "observation/wrist_image": "wrist_image",
                        "observation/state": "state",
                        "actions": "actions",
                        "prompt": "prompt",
                        **({} if self.action_only else {"subtask": "subtask"}),
                    }
                )
            ]
        )
        data_transforms = _transforms.Group(
            inputs=[
                subtask_policy.ToyBlocksInputs(
                    model_type=model_config.model_type,
                    use_table_crop=self.use_table_crop,
                    table_crop_box=self.table_crop_box,
                )
            ],
            outputs=[subtask_policy.ToyBlocksOutputs()],
        )
        if self.use_delta_joint_actions:
            # 7 joints delta, gripper absolute; length 8 = the state's dims (pd_mode, dim 9, stays absolute too).
            mask = _transforms.make_bool_mask(7, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(mask)], outputs=[_transforms.AbsoluteActions(mask)]
            )
        if self.action_only:
            tokenize = _transforms.TokenizePrompt(
                _tokenizer.PaligemmaTokenizer(model_config.max_token_len),
                discrete_state_input=model_config.discrete_state_input,
            )
        else:
            tokenize = subtask_policy.TokenizePromptWithSubtask(subtask_policy.SubtaskTokenizer(model_config.max_token_len))
        model_transforms = _transforms.Group(
            # Images are already 224x224 (ToyBlocksInputs), so no ResizeImages.
            inputs=[tokenize, _transforms.PadStatesAndActions(model_config.action_dim)]
        )
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
        )


def build_train_config(
    *,
    exp_name: str,
    dataset_roots: tuple[str, ...] = DEFAULT_DATASET_ROOTS,
    cache_base_dir: str = DEFAULT_CACHE_BASE_DIR,
    action_horizon: int = 50,
    max_token_len: int = 96,
    include_done: bool = True,
    include_goal_position: bool = True,
    holdout_frac: float = 0.05,
    batch_size: int = 32,
    num_train_steps: int = 50_000,
    warmup_steps: int = 1_000,
    peak_lr: float = 5e-5,
    decay_lr: float = 5e-6,
    num_workers: int = 8,
    use_delta_joint_actions: bool = False,
    pytorch_weight_path: str | None = DEFAULT_PYTORCH_WEIGHT_PATH,
    pytorch_training_precision: str = "bfloat16",
    resume: bool = False,
    overwrite: bool = False,
    wandb_enabled: bool = True,
    wandb_project: str = "openpi",
    log_interval: int = 100,
    save_interval: int = 1000,
    checkpoint_base_dir: str = DEFAULT_CHECKPOINT_BASE_DIR,
    assets_base_dir: str = DEFAULT_ASSETS_BASE_DIR,
    seed: int = 42,
    register_dataset: bool = True,
    pytorch_compile_mode: str | None = "max-autotune",
    use_table_crop: bool = True,
    action_only: bool = False,
) -> _config.TrainConfig:
    roots = tuple(dataset_roots)
    if register_dataset:
        if not roots:
            raise ValueError("No dataset roots given: pass --dataset-roots <lerobot dataset dir> ...")
        cache_dirs = tuple(str(toyblocks_cache.default_cache_dir(cache_base_dir, r)) for r in roots)
        ds_cfg = ToyBlocksDatasetConfig(
            cache_dirs=cache_dirs,
            action_horizon=action_horizon,
            include_goal_position=include_goal_position,
            include_done=include_done,
            split="train",
            holdout_frac=holdout_frac,
        )
        _REGISTRY[REPO_ID] = (roots, ds_cfg)

    return _config.TrainConfig(
        name=CONFIG_NAME,
        exp_name=exp_name,
        project_name=wandb_project,
        model=pi0_config.Pi0Config(
            pi05=True,
            action_horizon=action_horizon,
            max_token_len=max_token_len,
            pytorch_compile_mode=pytorch_compile_mode,
        ),
        data=ToyBlocksSubtaskDataConfig(
            repo_id=REPO_ID,
            base_config=_config.DataConfig(prompt_from_task=False),
            use_delta_joint_actions=use_delta_joint_actions,
            use_table_crop=use_table_crop,
            action_only=action_only,
        ),
        pytorch_weight_path=pytorch_weight_path,
        pytorch_training_precision=pytorch_training_precision,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=warmup_steps, peak_lr=peak_lr, decay_steps=num_train_steps, decay_lr=decay_lr
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=None,
        num_train_steps=num_train_steps,
        log_interval=log_interval,
        save_interval=save_interval,
        batch_size=batch_size,
        num_workers=num_workers,
        resume=resume,
        overwrite=overwrite,
        wandb_enabled=wandb_enabled,
        seed=seed,
        checkpoint_base_dir=checkpoint_base_dir,
        assets_base_dir=assets_base_dir,
    )


def _patched_create_torch_dataset(data_config, action_horizon, model_config):
    entry = _REGISTRY.get(data_config.repo_id)
    if entry is not None:
        roots, ds_cfg = entry
        for root, cache_dir in zip(roots, ds_cfg.cache_dirs, strict=True):
            toyblocks_cache.ensure_cache(root, cache_dir)
        if ds_cfg.action_horizon != action_horizon:
            ds_cfg = dataclasses.replace(ds_cfg, action_horizon=action_horizon)
        return ToyBlocksSubtaskDataset(ds_cfg)
    return _patched_create_torch_dataset._original(data_config, action_horizon, model_config)  # noqa: SLF001


def install(
    config: _config.TrainConfig,
    *,
    subtask_loss_weight: float = 0.1,
    max_subtask_tokens: int = 24,
    action_only: bool = False,
) -> None:
    """Register ``config``, patch the dataset factory and (unless ``action_only``) the pi0 PyTorch model class."""
    if not hasattr(_patched_create_torch_dataset, "_original"):
        _patched_create_torch_dataset._original = _data_loader.create_torch_dataset  # noqa: SLF001
        _data_loader.create_torch_dataset = _patched_create_torch_dataset

    if not hasattr(_pi0_pytorch, "_OriginalPI0Pytorch"):
        _pi0_pytorch._OriginalPI0Pytorch = _pi0_pytorch.PI0Pytorch  # noqa: SLF001
    if action_only:  # baseline: openpi's own PI0Pytorch
        _pi0_pytorch.PI0Pytorch = _pi0_pytorch._OriginalPI0Pytorch  # noqa: SLF001
    else:
        from pi05_subtask.model import PI05SubtaskPytorch

        PI05SubtaskPytorch.subtask_loss_weight = subtask_loss_weight
        PI05SubtaskPytorch.max_subtask_tokens = max_subtask_tokens
        _pi0_pytorch.PI0Pytorch = PI05SubtaskPytorch

    existing = {c.name: c for c in _config._CONFIGS}  # noqa: SLF001
    if config.name in existing:
        _config._CONFIGS[_config._CONFIGS.index(existing[config.name])] = config  # noqa: SLF001
    else:
        _config._CONFIGS.append(config)  # noqa: SLF001
    _config._CONFIGS_DICT[config.name] = config  # noqa: SLF001
