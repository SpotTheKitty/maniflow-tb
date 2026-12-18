"""Convert the pi05 base JAX checkpoint to PyTorch for our config.

The PyTorch trainer (``pi05_subtask/train.py``) initializes from a
PyTorch-format ``model.safetensors``. This wrapper runs openpi's
``examples/convert_jax_model_to_pytorch.py`` with this repo's pi05 config. The
subtask model adds no parameters (it reuses PaliGemma's ``lm_head``), so the base
weights load into it unchanged.

    uv run python -m pi05_subtask.tools.convert_base_to_pytorch \
        --output-path /path/to/pi05_base_pytorch

By default it downloads ``gs://openpi-assets/checkpoints/pi05_base`` (cached under
``OPENPI_DATA_HOME`` / ``~/.cache/openpi``) and writes the converted weights to
``--output-path``. Pass that path to ``pi05_subtask.train --pytorch-weight-path``.
"""

from __future__ import annotations

import dataclasses

import tyro

import openpi.shared.download as _download

from pi05_subtask import _openpi_scripts
from pi05_subtask import config as _cfg


@dataclasses.dataclass
class Args:
    # Where to write the converted PyTorch checkpoint (a directory).
    output_path: str
    # gs:// or local path to the pi05 base JAX checkpoint (must contain a params/ subdir).
    checkpoint_dir: str = "gs://openpi-assets/checkpoints/pi05_base"
    # Conversion precision.
    precision: str = "bfloat16"


def main(args: Args) -> None:
    # Register our config so the converter can resolve the exact model definition.
    config = _cfg.build_train_config(exp_name="convert", register_dataset=False, pytorch_weight_path=None)
    _cfg.install(config, action_only=True)  # openpi's own PI0Pytorch: same parameters

    # Download the base checkpoint locally (orbax restore needs a local path).
    checkpoint_dir = str(_download.maybe_download(args.checkpoint_dir))

    convert = _openpi_scripts.load_convert_jax_to_pytorch()
    convert.main(
        checkpoint_dir=checkpoint_dir,
        config_name=config.name,
        output_path=args.output_path,
        precision=args.precision,
    )


if __name__ == "__main__":
    main(tyro.cli(Args))
