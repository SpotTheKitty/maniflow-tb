"""Offline eval of a pi05 + subtask model on the held-out episodes.

The first ``holdout_frac`` (default 5%) of each dataset's episodes are excluded from training
(``ToyBlocksDatasetConfig.split``). For a fixed random sample of their windows the model runs twice
with the same (seeded) noise:

* predicted: the model decodes the subtask itself, then denoises the action chunk (as when deployed);
* teacher:   the ground-truth subtask is given, so the action error isolates the action expert.

Outputs are compared with the recorded subtask text and actions (un-normalized, as served).

``OfflineEvaluator`` is used both by this CLI (a saved checkpoint) and by ``train`` (every
``eval_interval`` steps, logged to W&B under ``eval/``).

    python -m pi05_subtask.offline_eval \
        --checkpoint-dir ./checkpoints/pi05_toyblocks_subtask/<exp>/<step>

Writes ``metrics.json`` and ``samples.jsonl`` (per-window prompt, true/predicted subtask, errors)
to ``--out-dir`` (default ``<checkpoint-dir>/eval_offline_<split>``).
"""

from __future__ import annotations

import collections
import concurrent.futures
import dataclasses
import json
import logging
import pathlib
import re
import time

import numpy as np
import torch
import tyro

import openpi.models.model as _model
import openpi.transforms as _transforms
from openpi.training import checkpoints as _checkpoints

from pi05_subtask.data import cache as toyblocks_cache
from pi05_subtask import config as _cfg
from pi05_subtask import policy as subtask_policy
from pi05_subtask.data.dataset import ToyBlocksDatasetConfig, ToyBlocksSubtaskDataset

log = logging.getLogger(__name__)

_SUBTASK_RE = re.compile(r"^(?P<verb>.*?)(?: at (?P<x>-?\d+), (?P<y>-?\d+))?$")
_OBS_KEYS = ("image", "image_mask", "state", "tokenized_prompt", "tokenized_prompt_mask", "token_ar_mask", "token_loss_mask")


def parse_subtask(text: str) -> tuple[str, tuple[int, int] | None]:
    m = _SUBTASK_RE.match(text.strip())
    if m is None:
        return text.strip(), None
    xy = (int(m["x"]), int(m["y"])) if m["x"] is not None else None
    return m["verb"].strip(), xy


def make_transforms(data_config, norm_stats):
    """Input transforms (raw dataset sample -> model inputs) and output transforms (as served)."""
    norm = dict(norm_stats=norm_stats, use_quantiles=data_config.use_quantile_norm)
    inputs = _transforms.compose(
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            _transforms.Normalize(**norm),
            *data_config.model_transforms.inputs,
        ]
    )
    # Callers pass the raw state; normalize it first so Unnormalize gives it back for AbsoluteActions.
    outputs = _transforms.compose(
        [
            _transforms.Normalize(norm_stats={"state": norm_stats["state"]}, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.outputs,
            _transforms.Unnormalize(**norm),
            *data_config.data_transforms.outputs,
        ]
    )
    return inputs, outputs


def collate(samples: list[dict], device) -> _model.Observation:
    def stack(vals):
        if isinstance(vals[0], dict):
            return {k: stack([v[k] for v in vals]) for k in vals[0]}
        return torch.from_numpy(np.stack([np.asarray(v) for v in vals])).to(device)

    keys = [k for k in _OBS_KEYS if k in samples[0]]  # token_ar/loss masks only with subtask tokenization
    return _model.Observation.from_dict({k: stack([s[k] for s in samples]) for k in keys})


class OfflineEvaluator:
    """Fixed set of held-out windows; ``run(model)`` returns (summary metrics, per-window records)."""

    def __init__(
        self,
        ds_cfg: ToyBlocksDatasetConfig,
        inputs,
        outputs,
        *,
        num_samples: int = 256,
        batch_size: int = 16,
        num_denoise_steps: int = 10,
        max_token_len: int = 96,
        seed: int = 0,
        action_only: bool = False,
    ):
        # action_only: openpi's own PI0Pytorch (baseline) -- one sample_actions pass, no subtask metrics.
        self.action_only = action_only
        self.ds = ToyBlocksSubtaskDataset(ds_cfg)
        self.inputs, self.outputs = inputs, outputs
        self.batch_size, self.num_denoise_steps, self.seed = batch_size, num_denoise_steps, seed
        self.tokenizer = subtask_policy.SubtaskTokenizer(max_token_len)
        rng = np.random.default_rng(seed)
        self.indices = np.sort(rng.choice(len(self.ds), size=min(num_samples, len(self.ds)), replace=False))
        self.train_prompts = self._train_prompts(ds_cfg)
        self.raws: list[dict] | None = None

    def _train_prompts(self, ds_cfg: ToyBlocksDatasetConfig) -> set[str]:
        """Prompts that also occur in training episodes (seen block combination, different scene)."""
        if ds_cfg.split != "val":
            return set()
        prompts: set[str] = set()
        train_views = ToyBlocksSubtaskDataset(dataclasses.replace(ds_cfg, split="train"))._get_views()  # noqa: SLF001
        for view, tview in zip(self.ds._get_views(), train_views, strict=True):  # noqa: SLF001
            first_train_ep = int(tview.arr("episode_pos")[int(tview.samples[0])])
            prompts.update(view.tasks[first_train_ep:])
        return prompts

    def preload(self, num_threads: int = 16) -> None:
        """Decode the eval windows once (video reads dominate); results are reused by every ``run``."""
        t0 = time.time()
        with concurrent.futures.ThreadPoolExecutor(num_threads) as pool:
            self.raws = list(pool.map(lambda i: self.ds[int(i)], self.indices))
        log.info("Offline eval: preloaded %d windows in %.0fs", len(self.raws), time.time() - t0)

    @torch.no_grad()
    def run(self, model, device) -> tuple[dict, list[dict]]:
        if self.raws is None:
            self.preload()
        was_training = model.training
        lm_config = model.paligemma_with_expert.paligemma.language_model.config
        attn_impl = lm_config._attn_implementation  # noqa: SLF001  (inference sets "eager")
        model.eval()
        gen = torch.Generator().manual_seed(self.seed)
        records = []
        try:
            for start in range(0, len(self.raws), self.batch_size):
                raws = self.raws[start : start + self.batch_size]
                idx = self.indices[start : start + self.batch_size]
                # Same keys as training samples; "actions" pass through unused, subtask "" = model decodes it.
                # Each inputs() call gets its own copy of "actions": DeltaActions subtracts the state in place,
                # which would otherwise shift the preloaded ground truth again on every eval.
                base = [{k: r[k] for k in ("image", "wrist_image", "state", "prompt", "actions")} for r in raws]
                shape = (len(raws), model.config.action_horizon, model.config.action_dim)
                noise = torch.randn(shape, generator=gen, dtype=torch.float32).to(device)
                if self.action_only:
                    obs = collate([self.inputs({**b, "actions": b["actions"].copy(), "subtask": ""}) for b in base], device)
                    # Class method, not the instance's torch.compile'd wrapper (a long compile mid-training).
                    act_pred = type(model).sample_actions(model, device, obs, noise=noise, num_steps=self.num_denoise_steps)
                    for j, raw in enumerate(raws):
                        records.append(self._record(int(idx[j]), raw, act_pred[j], None, None))
                    continue
                obs_pred = collate([self.inputs({**b, "actions": b["actions"].copy(), "subtask": ""}) for b in base], device)
                obs_teacher = collate(
                    [self.inputs({**b, "actions": b["actions"].copy(), "subtask": r["subtask"]}) for b, r in zip(base, raws, strict=True)],
                    device,
                )
                act_pred, tokens = model.sample_subtask_and_actions(device, obs_pred, noise=noise, num_steps=self.num_denoise_steps)
                act_teacher, _ = model.sample_subtask_and_actions(
                    device, obs_teacher, noise=noise, num_steps=self.num_denoise_steps
                )
                for j, raw in enumerate(raws):
                    records.append(
                        self._record(int(idx[j]), raw, act_pred[j], act_teacher[j], self.tokenizer.decode(tokens[j].tolist()))
                    )
        finally:
            lm_config._attn_implementation = attn_impl  # noqa: SLF001
            model.train(was_training)
        return summarize(records), records

    def _record(self, index, raw, act_pred, act_teacher, pred_text) -> dict:
        state = np.asarray(raw["state"])
        gt = np.asarray(raw["actions"])[:, : subtask_policy.ACTION_DIM]
        rec = {
            "index": index,
            "prompt": raw["prompt"],
            "prompt_seen_in_train": raw["prompt"] in self.train_prompts,
            "gt_subtask": raw["subtask"],
            "pred_subtask": pred_text,
        }
        if pred_text is not None:
            gt_verb, gt_xy = parse_subtask(raw["subtask"])
            pr_verb, pr_xy = parse_subtask(pred_text)
            rec.update(
                exact_match=pred_text.strip() == raw["subtask"].strip(),
                verb_match=pr_verb == gt_verb,
                xy_error_px=float(np.hypot(pr_xy[0] - gt_xy[0], pr_xy[1] - gt_xy[1])) if gt_xy and pr_xy else None,
                xy_missing=bool(gt_xy) and not pr_xy,
            )
        for name, a in (("pred", act_pred), ("teacher", act_teacher)):
            if a is None:
                continue
            a = self.outputs({"state": state, "actions": a.float().cpu().numpy()})["actions"]
            err = np.abs(a - gt)
            rec[f"{name}_joint_l1"] = float(err[:, :7].mean())  # rad, all steps of the chunk
            rec[f"{name}_joint_l1_step0"] = float(err[0, :7].mean())
            rec[f"{name}_gripper_l1"] = float(err[:, 7].mean())
        return rec


def summarize(records: list[dict]) -> dict:
    def mean(rs, key):
        vals = [r[key] for r in rs if r.get(key) is not None]
        return float(np.mean(vals)) if vals else None

    def agg(rs: list[dict]) -> dict:
        xy = [r["xy_error_px"] for r in rs if r.get("xy_error_px") is not None]
        out = {
            "n": len(rs),
            "exact_match": mean(rs, "exact_match"),
            "verb_match": mean(rs, "verb_match"),
            "xy_error_px_median": float(np.median(xy)) if xy else None,
            "xy_error_px_mean": float(np.mean(xy)) if xy else None,
            "xy_within_10px": float(np.mean([e <= 10 for e in xy])) if xy else None,
            "xy_missing_rate": mean(rs, "xy_missing"),
        }
        for k in ("joint_l1", "joint_l1_step0", "gripper_l1"):
            for name in ("pred", "teacher"):
                out[f"{name}_{k}"] = mean(rs, f"{name}_{k}")
        return out

    by_verb = collections.defaultdict(list)
    for r in records:
        by_verb[parse_subtask(r["gt_subtask"])[0]].append(r)
    seen = [r for r in records if r["prompt_seen_in_train"]]
    unseen = [r for r in records if not r["prompt_seen_in_train"]]
    return {
        "overall": agg(records),
        "prompt_seen_in_train": agg(seen) if seen else None,
        "prompt_unseen_in_train": agg(unseen) if unseen else None,
        "by_gt_verb": {v: agg(rs) for v, rs in sorted(by_verb.items(), key=lambda kv: -len(kv[1]))},
    }


def wandb_payload(summary: dict, records: list[dict], wandb_module=None, num_table_rows: int = 32) -> dict:
    """Flatten a summary for W&B: eval/<metric>, eval_seen/..., eval_unseen/..., eval_verb/<verb>/..."""
    payload = {}
    for group, prefix in (("overall", "eval"), ("prompt_seen_in_train", "eval_seen"), ("prompt_unseen_in_train", "eval_unseen")):
        for k, v in (summary.get(group) or {}).items():
            if v is not None:
                payload[f"{prefix}/{k}"] = v
    for verb, m in summary["by_gt_verb"].items():
        for k in ("n", "exact_match", "verb_match", "xy_error_px_median", "pred_joint_l1", "teacher_joint_l1"):
            if m.get(k) is not None:
                payload[f"eval_verb/{verb.replace(' ', '_')}/{k}"] = m[k]
    if wandb_module is not None and records:
        table = wandb_module.Table(
            columns=["prompt", "gt_subtask", "pred_subtask", "exact", "xy_error_px", "pred_joint_l1", "teacher_joint_l1"]
        )
        for r in records[:num_table_rows]:
            table.add_data(
                r["prompt"], r["gt_subtask"], r["pred_subtask"], r.get("exact_match"), r.get("xy_error_px"),
                r["pred_joint_l1"], r.get("teacher_joint_l1"),
            )
        payload["eval/examples"] = table
    return payload


# ---------------------------------------------------------------------------- CLI


@dataclasses.dataclass
class Args:
    checkpoint_dir: str
    out_dir: str | None = None
    num_samples: int = 1024
    batch_size: int = 32
    seed: int = 0
    # "val" = held-out episodes. Must use the same holdout_frac as training.
    split: str = "val"
    holdout_frac: float = 0.05
    dataset_roots: tuple[str, ...] = _cfg.DEFAULT_DATASET_ROOTS
    cache_base_dir: str = _cfg.DEFAULT_CACHE_BASE_DIR
    # Must match training.
    action_horizon: int = 50
    max_token_len: int = 96
    use_table_crop: bool = True
    max_subtask_tokens: int = 24
    num_denoise_steps: int = 10
    device: str | None = None
    # Checkpoint from an --action-only (openpi PI0Pytorch baseline) run.
    action_only: bool = False
    # Checkpoint trained with --use-delta-joint-actions: its predictions are deltas (AbsoluteActions adds the state).
    use_delta_joint_actions: bool = False


def main(args: Args) -> None:
    if not args.dataset_roots:
        raise SystemExit("Pass --dataset-roots: the LeRobot dataset dirs the checkpoint was trained on.")
    out_dir = pathlib.Path(args.out_dir or pathlib.Path(args.checkpoint_dir) / f"eval_offline_{args.split}")
    out_dir.mkdir(parents=True, exist_ok=True)

    config = _cfg.build_train_config(
        exp_name="eval_offline",
        action_horizon=args.action_horizon,
        max_token_len=args.max_token_len,
        register_dataset=False,
        pytorch_compile_mode=None,
        use_table_crop=args.use_table_crop,
        action_only=args.action_only,
        use_delta_joint_actions=args.use_delta_joint_actions,
    )
    _cfg.install(config, max_subtask_tokens=args.max_subtask_tokens, action_only=args.action_only)
    ckpt = pathlib.Path(args.checkpoint_dir)
    model = config.model.load_pytorch(config, str(ckpt / "model.safetensors"))
    model.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()

    data_config = config.data.create(config.assets_dirs, config.model)
    if (ckpt / "assets").exists():
        norm_stats = _checkpoints.load_norm_stats(ckpt / "assets", data_config.asset_id)
    else:  # e.g. evaluating the base weights: stats computed from the datasets
        log.warning("No assets/ in %s; using dataset norm stats", ckpt)
        norm_stats = _cfg.merge_norm_stats(args.dataset_roots)
    inputs, outputs = make_transforms(data_config, norm_stats)

    cache_dirs = tuple(str(toyblocks_cache.default_cache_dir(args.cache_base_dir, r)) for r in args.dataset_roots)
    ds_cfg = ToyBlocksDatasetConfig(
        cache_dirs=cache_dirs,
        action_horizon=args.action_horizon,
        split=args.split,
        holdout_frac=args.holdout_frac,
    )
    evaluator = OfflineEvaluator(
        ds_cfg, inputs, outputs, num_samples=args.num_samples, batch_size=args.batch_size,
        num_denoise_steps=args.num_denoise_steps, max_token_len=args.max_token_len, seed=args.seed,
        action_only=args.action_only,
    )
    log.info("Evaluating %d %s windows on %s -> %s", len(evaluator.indices), args.split, device, out_dir)
    t0 = time.time()
    metrics, records = evaluator.run(model, device)
    log.info("Eval took %.0fs", time.time() - t0)

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    with open(out_dir / "samples.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(json.dumps(metrics["overall"], indent=2))
    print("by gt verb:")
    for verb, m in metrics["by_gt_verb"].items():
        print(
            f"  {verb:16s} n={m['n']:5d} exact={m['exact_match']} verb={m['verb_match']} "
            f"xy_px={m['xy_error_px_median']} joint_l1 pred={m['pred_joint_l1']:.4f} teacher={m['teacher_joint_l1']}"
        )
    print("wrote", out_dir)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
