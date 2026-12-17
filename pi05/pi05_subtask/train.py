"""Train openpi pi05 (PyTorch) + subtask prediction on ToyBlocks stack data.

Thin wrapper around openpi's ``scripts/train_pytorch.py``: build the config,
``install`` the dataset / model patches, add subtask metrics to W&B, and hand
off to openpi's ``train_loop`` (DDP-aware, unchanged).

Single GPU:
    python -m pi05_subtask.train --exp-name stack3_subtask --dataset-roots /data/ds1 --batch-size 32

Multi-GPU (single node):
    torchrun --standalone --nnodes=1 --nproc-per-node=8 \
        -m pi05_subtask.train --exp-name stack3_subtask --dataset-roots /data/ds1 /data/ds2 --batch-size 256
"""

from __future__ import annotations

import dataclasses
import logging
import threading
import time

import numpy as np
import tyro

from pi05_subtask import _openpi_scripts
from pi05_subtask import config as _cfg

log = logging.getLogger(__name__)


@dataclasses.dataclass
class Args:
    exp_name: str
    dataset_roots: tuple[str, ...] = _cfg.DEFAULT_DATASET_ROOTS
    # Memory-mapped caches live under <cache_base_dir>/<dataset name>/ (built on first use).
    cache_base_dir: str = _cfg.DEFAULT_CACHE_BASE_DIR
    pytorch_weight_path: str | None = _cfg.DEFAULT_PYTORCH_WEIGHT_PATH
    action_horizon: int = 50
    max_token_len: int = 96
    # Weight of the subtask CE relative to the flow-matching MSE (pi0.5 paper: alpha=10 on MSE).
    subtask_loss_weight: float = 0.1
    max_subtask_tokens: int = 24
    # Keep the trailing "done" frames so the model learns to predict "done".
    include_done: bool = True
    include_goal_position: bool = True
    # First fraction of each dataset's episodes held out for offline eval (offline_eval.py).
    holdout_frac: float = 0.05
    # Table-area crop of the front camera in pi05's 3rd image slot (otherwise masked).
    use_table_crop: bool = True
    batch_size: int = 32
    num_train_steps: int = 50_000
    warmup_steps: int = 1_000
    peak_lr: float = 5e-5
    decay_lr: float = 5e-6
    num_workers: int = 8
    use_delta_joint_actions: bool = False
    pytorch_training_precision: str = "bfloat16"
    resume: bool = False
    overwrite: bool = False
    wandb_enabled: bool = True
    wandb_project: str = "openpi"
    log_interval: int = 100
    save_interval: int = 1000
    checkpoint_base_dir: str = _cfg.DEFAULT_CHECKPOINT_BASE_DIR
    assets_base_dir: str = _cfg.DEFAULT_ASSETS_BASE_DIR
    seed: int = 42
    # Offline eval on the held-out episodes every eval_interval steps (rank 0, logged as eval/*
    # in W&B; 0 disables). A fixed set of windows and seeded noise, so steps are comparable.
    eval_interval: int = 1000
    eval_num_samples: int = 256
    eval_batch_size: int = 16
    # Baseline: openpi's own PI0Pytorch and pi05 prompt (no subtask tokens / loss), same data.
    action_only: bool = False


class _HeldOutEval:
    """Builds the offline evaluator (and decodes its windows) in a background thread on rank 0."""

    def __init__(self, config, args: Args):
        self._config, self._args = config, args
        self.evaluator = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._build, name="heldout-eval", daemon=True)
            self._thread.start()

    def _build(self) -> None:
        try:
            from pi05_subtask import offline_eval as _eval

            entry = _cfg._REGISTRY[_cfg.REPO_ID]  # noqa: SLF001
            ds_cfg = dataclasses.replace(entry[1], split="val", action_horizon=self._config.model.action_horizon)
            data_config = self._config.data.create(self._config.assets_dirs, self._config.model)
            inputs, outputs = _eval.make_transforms(data_config, data_config.norm_stats)
            evaluator = _eval.OfflineEvaluator(
                ds_cfg, inputs, outputs, num_samples=self._args.eval_num_samples,
                batch_size=self._args.eval_batch_size, max_token_len=self._config.model.max_token_len,
                action_only=self._args.action_only,
            )
            evaluator.preload()
            self.evaluator = evaluator
        except Exception:  # noqa: BLE001
            log.warning("Held-out eval disabled: could not build the evaluator", exc_info=True)

    def maybe_run(self, model, step: int, wandb_module) -> dict:
        if self.evaluator is None:
            log.warning("step=%s: held-out eval set not ready yet, skipping", step)
            return {}
        from pi05_subtask import offline_eval as _eval

        try:
            t0 = time.time()
            device = next(model.parameters()).device
            summary, records = self.evaluator.run(model, device)
            o = summary["overall"]
            log.info(
                "step=%s held-out eval (%d windows, %.0fs): exact=%s verb=%s xy_px_median=%s joint_l1 pred=%.4f teacher=%s",
                step, o["n"], time.time() - t0, o["exact_match"], o["verb_match"], o["xy_error_px_median"],
                o["pred_joint_l1"], o["teacher_joint_l1"],
            )
            payload = _eval.wandb_payload(summary, records, wandb_module)
            payload["eval/seconds"] = time.time() - t0
            return payload
        except Exception:  # noqa: BLE001
            log.warning("step=%s: held-out eval failed", step, exc_info=True)
            return {}


class _WandbWithSubtaskMetrics:
    """Proxy for the ``wandb`` module used inside openpi's train loop (only rank 0 logs).

    Whenever the loop logs its scalars, we append the subtask / action metrics the
    model buffered since the previous log call, and every ``eval_interval`` steps the
    held-out eval metrics.
    """

    def __init__(self, wandb_module, get_model, heldout: _HeldOutEval | None = None, eval_interval: int = 0):
        self._wandb = wandb_module
        self._get_model = get_model
        self._heldout = heldout
        self._eval_interval = eval_interval

    def __getattr__(self, name):
        return getattr(self._wandb, name)

    def log(self, payload, *args, **kwargs):
        model = self._get_model()
        if model is not None and "loss" in payload:
            extra = model.pop_metrics() if hasattr(model, "pop_metrics") else None  # not on --action-only's PI0Pytorch
            if extra:
                payload = {**payload, **{f"train/{k}": v for k, v in extra.items()}}
                log.info("step=%s %s", kwargs.get("step"), " ".join(f"{k}={v:.4f}" for k, v in extra.items()))
            step = kwargs.get("step")
            if self._heldout is not None and self._eval_interval > 0 and isinstance(step, int):
                self._heldout.start()  # first log call: begin building / decoding the eval set
                if step > 0 and step % self._eval_interval == 0:
                    payload = {**payload, **self._heldout.maybe_run(model, step, self._wandb)}
        return self._wandb.log(payload, *args, **kwargs)


def _log_sample_table(dataset, wandb_module, num_samples: int = 24) -> None:
    n = min(num_samples, len(dataset))
    idx = np.random.default_rng(0).choice(len(dataset), size=n, replace=False)
    table = wandb_module.Table(columns=["prompt", "subtask", "front", "gripper"])
    for i in idx:
        s = dataset[int(i)]
        table.add_data(s["prompt"], s["subtask"], wandb_module.Image(s["image"]), wandb_module.Image(s["wrist_image"]))
    wandb_module.log({"sample_data": table})


def main(args: Args) -> None:
    if args.eval_interval > 0 and args.eval_interval % args.log_interval != 0:
        raise ValueError(f"eval_interval ({args.eval_interval}) must be a multiple of log_interval ({args.log_interval})")
    config = _cfg.build_train_config(
        exp_name=args.exp_name,
        dataset_roots=args.dataset_roots,
        cache_base_dir=args.cache_base_dir,
        action_horizon=args.action_horizon,
        max_token_len=args.max_token_len,
        include_done=args.include_done,
        include_goal_position=args.include_goal_position,
        holdout_frac=args.holdout_frac,
        use_table_crop=args.use_table_crop,
        batch_size=args.batch_size,
        num_train_steps=args.num_train_steps,
        warmup_steps=args.warmup_steps,
        peak_lr=args.peak_lr,
        decay_lr=args.decay_lr,
        num_workers=args.num_workers,
        use_delta_joint_actions=args.use_delta_joint_actions,
        pytorch_weight_path=args.pytorch_weight_path,
        pytorch_training_precision=args.pytorch_training_precision,
        resume=args.resume,
        overwrite=args.overwrite,
        wandb_enabled=args.wandb_enabled,
        wandb_project=args.wandb_project,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
        checkpoint_base_dir=args.checkpoint_base_dir,
        assets_base_dir=args.assets_base_dir,
        seed=args.seed,
        action_only=args.action_only,
    )
    _cfg.install(
        config,
        subtask_loss_weight=args.subtask_loss_weight,
        max_subtask_tokens=args.max_subtask_tokens,
        action_only=args.action_only,
    )

    train_pytorch = _openpi_scripts.load_train_pytorch()
    train_pytorch.init_logging()

    # Capture the model the loop builds so the W&B proxy can read its metric buffer.
    import openpi.models_pytorch.pi0_pytorch as _pi0_pytorch

    model_ref: list = []
    model_cls = _pi0_pytorch.PI0Pytorch

    class _Tracked(model_cls):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            model_ref.append(self)

    _Tracked.__name__ = model_cls.__name__
    _pi0_pytorch.PI0Pytorch = _Tracked
    heldout = _HeldOutEval(config, args) if args.eval_interval > 0 and args.holdout_frac > 0 else None
    train_pytorch.wandb = _WandbWithSubtaskMetrics(
        train_pytorch.wandb, lambda: model_ref[-1] if model_ref else None, heldout, args.eval_interval
    )

    if args.wandb_enabled and not args.resume:
        original_init_wandb = train_pytorch.init_wandb

        def _init_wandb_with_table(cfg, *, resuming, enabled=True):
            original_init_wandb(cfg, resuming=resuming, enabled=enabled)
            if enabled and not resuming:
                try:
                    import openpi.training.data_loader as _dl

                    ds = _dl.create_torch_dataset(cfg.data.create(cfg.assets_dirs, cfg.model), cfg.model.action_horizon, cfg.model)
                    _log_sample_table(ds, train_pytorch.wandb)
                except Exception:  # noqa: BLE001
                    log.warning("Could not log sample table", exc_info=True)

        train_pytorch.init_wandb = _init_wandb_with_table

    train_pytorch.train_loop(config)


if __name__ == "__main__":
    main(tyro.cli(Args))
