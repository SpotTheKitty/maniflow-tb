"""Transforms + policy wrapper for pi05 with subtask (high-level) prediction.

Token layout (pi0.5-paper style), built by :class:`SubtaskTokenizer`::

    [BOS] Task: Stack S 3 D, State: 12 200 ...;\\nSubtask:  | pick at 175, 269 [EOS] | pad ...
    \\_______________ ar=0 (bidirectional w/ images) ______/ \\__ ar=1, loss=1 ___/

* Images + task + state form a bidirectional prefix (exactly as in openpi pi05).
* Subtask tokens are causal and supervised with next-token cross-entropy through
  PaliGemma's (pretrained) ``lm_head``.
* The action expert attends to everything above, so actions are conditioned on
  the subtask: ground truth during training (teacher forcing), the model's own
  decoded subtask at inference (or an externally supplied one).

At inference, leave ``subtask`` out of the request to have the model predict it;
pass ``subtask`` to force one (e.g. to hold a subtask fixed across chunks).
"""

from __future__ import annotations

import dataclasses
import logging
import time

import einops
import numpy as np
from PIL import Image

from openpi import transforms
from openpi.models import model as _model
from openpi.models import tokenizer as _tokenizer
from openpi.policies import policy as _policy

log = logging.getLogger(__name__)

# Real action dims: 7 joint targets + gripper (rest is model padding). The datasets' pd_mode
# (dim 8, almost always 1) is dropped, so the model does not predict it.
ACTION_DIM = 8
SUBTASK_PREFIX = "Subtask:"


def _clean(text: str) -> str:
    return text.strip().replace("_", " ").replace("\n", " ")


class SubtaskTokenizer:
    """PaliGemma tokenizer producing the prefix + subtask layout above."""

    def __init__(self, max_len: int = 96):
        self._max_len = max_len
        self._base = _tokenizer.PaligemmaTokenizer(max_len)  # downloads the sentencepiece model
        self._sp = self._base._tokenizer  # noqa: SLF001

    @property
    def eos_id(self) -> int:
        return int(self._sp.eos_id())

    def decode(self, tokens) -> str:
        ids = [int(t) for t in tokens]
        if self.eos_id in ids:
            ids = ids[: ids.index(self.eos_id)]
        return self._sp.decode(ids).strip()

    def tokenize(self, prompt: str, state: np.ndarray, subtask: str | None = None):
        discretized = np.digitize(state, bins=np.linspace(-1, 1, 256 + 1)[:-1]) - 1
        state_str = " ".join(map(str, discretized))
        prefix = f"Task: {_clean(prompt)}, State: {state_str};\n{SUBTASK_PREFIX}"
        prefix_tokens = self._sp.encode(prefix, add_bos=True)
        sub_tokens = [] if subtask is None else self._sp.encode(" " + _clean(subtask)) + [self.eos_id]

        tokens = prefix_tokens + sub_tokens
        ar = [0] * len(prefix_tokens) + [1] * len(sub_tokens)
        loss = [False] * len(prefix_tokens) + [True] * len(sub_tokens)
        if len(tokens) > self._max_len:
            log.warning("Token length %d exceeds max_token_len %d; truncating.", len(tokens), self._max_len)
            tokens, ar, loss = tokens[: self._max_len], ar[: self._max_len], loss[: self._max_len]
        n = len(tokens)
        pad = self._max_len - n
        return (
            np.asarray(tokens + [0] * pad, dtype=np.int32),
            np.asarray([True] * n + [False] * pad),
            np.asarray(ar + [0] * pad, dtype=np.int32),
            np.asarray(loss + [False] * pad),
        )


@dataclasses.dataclass(frozen=True)
class TokenizePromptWithSubtask(transforms.DataTransformFn):
    """Replaces openpi's ``TokenizePrompt`` for pi05 (state is discretized into the prompt)."""

    tokenizer: SubtaskTokenizer

    def __call__(self, data: dict) -> dict:
        if (prompt := data.pop("prompt", None)) is None:
            raise ValueError("Prompt is required")
        subtask = data.pop("subtask", None)
        if not isinstance(prompt, str):
            prompt = prompt.item()
        if subtask is not None and not isinstance(subtask, str):
            subtask = subtask.item()
        if subtask is not None and not subtask.strip():
            subtask = None
        tokens, mask, ar, loss = self.tokenizer.tokenize(prompt, data["state"], subtask)
        return {
            **data,
            "tokenized_prompt": tokens,
            "tokenized_prompt_mask": mask,
            "token_ar_mask": ar,
            "token_loss_mask": loss,
        }


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


# Table-area crop of the front camera as fractions of the frame: (y0, y1, x0, x1).
# For 640x360 frames this is rows 100-360, cols 60-580.
DEFAULT_TABLE_CROP = (100 / 360, 1.0, 60 / 640, 580 / 640)
IMAGE_SIZE = 224


def squash_resize(image: np.ndarray, size: int = IMAGE_SIZE) -> np.ndarray:
    """Resize to size x size ignoring aspect ratio (antialiased bilinear)."""
    if image.shape[0] == size and image.shape[1] == size:
        return image
    return np.asarray(Image.fromarray(image).resize((size, size), Image.BILINEAR))


def crop_fraction(image: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
    h, w = image.shape[:2]
    y0, y1, x0, x1 = box
    return image[int(round(y0 * h)) : int(round(y1 * h)), int(round(x0 * w)) : int(round(x1 * w))]


@dataclasses.dataclass(frozen=True)
class ToyBlocksInputs(transforms.DataTransformFn):
    """Raw camera frames -> pi05's three 224x224 image slots.

    * base_0_rgb:        full front frame, squash-resized
    * left_wrist_0_rgb:  gripper frame, squash-resized
    * right_wrist_0_rgb: table-area crop of the front frame (``use_table_crop``),
                         otherwise zeros + masked out

    All resizing happens here so training and serving preprocess identically; send
    the raw (e.g. 640x360) frames.
    """

    model_type: _model.ModelType
    use_table_crop: bool = True
    table_crop_box: tuple[float, float, float, float] = DEFAULT_TABLE_CROP

    def __call__(self, data: dict) -> dict:
        front = _parse_image(data["observation/image"])
        wrist = _parse_image(data["observation/wrist_image"])
        base = squash_resize(front)
        if self.use_table_crop:
            third, third_mask = squash_resize(crop_fraction(front, self.table_crop_box)), np.True_
        else:
            third, third_mask = np.zeros_like(base), np.False_
        inputs = {
            "state": data["observation/state"],
            "image": {
                "base_0_rgb": base,
                "left_wrist_0_rgb": squash_resize(wrist),
                "right_wrist_0_rgb": third,
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": third_mask,
            },
        }
        for key in ("actions", "prompt", "subtask"):
            if key in data:
                inputs[key] = data[key]
        if "actions" in inputs:
            inputs["actions"] = np.asarray(inputs["actions"])[..., :ACTION_DIM]
        return inputs


@dataclasses.dataclass(frozen=True)
class ToyBlocksOutputs(transforms.DataTransformFn):
    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][:, :ACTION_DIM])}


def make_toyblocks_example() -> dict:
    """A random request matching the inference contract."""
    return {
        "observation/state": np.random.rand(8).astype(np.float32),
        # Raw 640x360 camera frames; resizing / cropping happens in ToyBlocksInputs.
        "observation/image": np.random.randint(256, size=(360, 640, 3), dtype=np.uint8),
        "observation/wrist_image": np.random.randint(256, size=(360, 640, 3), dtype=np.uint8),
        "prompt": "Stack D 3 S",
        # Optional: "subtask": "pick at 175, 269" to force the subtask instead of predicting it.
    }


class SubtaskPolicy(_policy.Policy):
    """openpi ``Policy`` that also returns the subtask text the model conditioned on."""

    def __init__(self, *args, tokenizer: SubtaskTokenizer | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self._subtask_tokenizer = tokenizer or SubtaskTokenizer()

    def infer(self, obs: dict, *, noise: np.ndarray | None = None) -> dict:  # type: ignore[override]
        if np.ndim(obs["observation/state"]) == 2:
            return self._infer_batched(obs, noise=noise)
        outputs = super().infer(obs, noise=noise)
        if obs.get("subtask"):
            outputs["subtask"] = str(obs["subtask"])
        else:
            tokens = getattr(self._model, "last_subtask_tokens", None)
            outputs["subtask"] = self._subtask_tokenizer.decode(tokens[0].tolist()) if tokens is not None else ""
        return outputs

    def _infer_batched(self, obs: dict, *, noise: np.ndarray | None = None) -> dict:
        """One model call for B envs: ``observation/state`` (B, 8), images (B, H, W, 3), ``prompt`` B strings.

        ``subtask`` (optional) is B strings, all given or none. Returns ``actions``
        (H, B, 8), time first, as batched action-chunk clients expect,
        and ``subtask``, a list of B strings.
        """
        import jax
        import torch

        if not self._is_pytorch_model:
            raise NotImplementedError("batched infer is implemented for the PyTorch model only")
        bsize = int(np.shape(obs["observation/state"])[0])
        prompts = [str(p) for p in np.asarray(obs["prompt"]).reshape(-1)]
        subtasks = obs.get("subtask")
        subtasks = None if subtasks is None else [str(s) for s in np.asarray(subtasks).reshape(-1)]
        if len(prompts) != bsize or (subtasks is not None and len(subtasks) != bsize):
            raise ValueError(f"batched request: {bsize} states but {len(prompts)} prompts / subtasks {subtasks}")
        if subtasks is not None and not all(subtasks):
            raise ValueError("batched request: give a subtask for every env or for none")

        rows = []
        for i in range(bsize):
            row = {
                k: np.asarray(v)[i]
                for k, v in obs.items()
                if k.startswith("observation/") and np.ndim(v) >= 1 and np.shape(v)[0] == bsize
            }
            row["prompt"] = prompts[i]
            if subtasks is not None:
                row["subtask"] = subtasks[i]
            rows.append(self._input_transform(row))
        inputs = jax.tree.map(lambda *xs: np.stack([np.asarray(x) for x in xs]), *rows)
        inputs = jax.tree.map(lambda x: torch.from_numpy(x).to(self._pytorch_device), inputs)

        sample_kwargs = dict(self._sample_kwargs)
        if noise is not None:
            sample_kwargs["noise"] = torch.from_numpy(noise).to(self._pytorch_device)
        start = time.monotonic()
        actions = self._sample_actions(self._pytorch_device, _model.Observation.from_dict(inputs), **sample_kwargs)
        model_time = time.monotonic() - start

        actions = actions.detach().float().cpu().numpy()
        state = inputs["state"].detach().float().cpu().numpy()
        per_env = [self._output_transform({"state": state[i], "actions": actions[i]})["actions"] for i in range(bsize)]
        if subtasks is not None:
            out_subtasks = subtasks
        else:
            tokens = getattr(self._model, "last_subtask_tokens", None)
            out_subtasks = (
                [self._subtask_tokenizer.decode(t.tolist()) for t in tokens] if tokens is not None else [""] * bsize
            )
        return {
            "actions": np.swapaxes(np.stack(per_env), 0, 1),
            "subtask": out_subtasks,
            "policy_timing": {"infer_ms": model_time * 1000},
        }
