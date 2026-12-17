"""Serve a pi05 + subtask checkpoint over openpi's websocket protocol.

    python -m pi05_subtask.serve \
        --checkpoint-dir ./checkpoints/pi05_toyblocks_subtask/<exp>/<step>

Request (same keys as training, see ``policy.make_toyblocks_example``)::

    observation/image        (360, 640, 3) uint8  raw front camera frame
    observation/wrist_image  (360, 640, 3) uint8  raw gripper camera frame
    observation/state        (8,) float32         7 joint positions + gripper
    prompt                   "Stack D 3 S"  (D on 3 on S)
    subtask                  optional; omit to let the model predict it

Response: ``actions`` (H, 8) and ``subtask`` (the text the actions were conditioned on).
A client can feed the returned ``subtask`` back on later calls to hold it fixed.

Batched: send ``observation/*`` with a leading env axis B and ``prompt`` as B strings
(``subtask``, if any, B strings too); the response is ``actions`` (H, B, 8) and ``subtask``
as B strings, from one model call.

``--action-only`` serves a checkpoint from an ``--action-only`` training run (openpi's own
PI0Pytorch and pi05 prompt, no subtask); its ``subtask`` is always ``""``.
"""

from __future__ import annotations

import dataclasses
import functools
import logging
import pathlib
import socket

import tyro
import websockets.asyncio.server as _ws_server

import openpi.transforms as _transforms
from openpi.serving import websocket_policy_server
from openpi.training import checkpoints as _checkpoints

from pi05_subtask import config as _cfg
from pi05_subtask import policy as subtask_policy


@dataclasses.dataclass
class Args:
    checkpoint_dir: str
    port: int = 8000
    action_horizon: int = 50
    max_token_len: int = 96
    max_subtask_tokens: int = 24
    num_denoise_steps: int = 10
    pytorch_device: str | None = None
    # Must match training.
    use_table_crop: bool = True
    # Checkpoint from an --action-only (openpi PI0Pytorch baseline) run.
    action_only: bool = False
    # Checkpoint trained with --use-delta-joint-actions: the server adds the state back (AbsoluteActions).
    use_delta_joint_actions: bool = False


def create_policy(args: Args) -> subtask_policy.SubtaskPolicy:
    import torch

    config = _cfg.build_train_config(
        exp_name="serve",
        action_horizon=args.action_horizon,
        max_token_len=args.max_token_len,
        register_dataset=False,  # norm stats come from the checkpoint's assets
        pytorch_compile_mode=None,
        use_table_crop=args.use_table_crop,
        action_only=args.action_only,
        use_delta_joint_actions=args.use_delta_joint_actions,
    )
    _cfg.install(config, max_subtask_tokens=args.max_subtask_tokens, action_only=args.action_only)

    ckpt = pathlib.Path(args.checkpoint_dir)
    model = config.model.load_pytorch(config, str(ckpt / "model.safetensors"))
    model.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")
    data_config = config.data.create(config.assets_dirs, config.model)
    norm_stats = _checkpoints.load_norm_stats(ckpt / "assets", data_config.asset_id)
    device = args.pytorch_device or ("cuda" if torch.cuda.is_available() else "cpu")

    return subtask_policy.SubtaskPolicy(
        model,
        transforms=[
            *data_config.data_transforms.inputs,
            _transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ],
        output_transforms=[
            *data_config.model_transforms.outputs,
            _transforms.Unnormalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.data_transforms.outputs,
        ],
        sample_kwargs={"num_steps": args.num_denoise_steps},
        metadata=config.policy_metadata,
        is_pytorch=True,
        pytorch_device=device,
        tokenizer=subtask_policy.SubtaskTokenizer(args.max_token_len),
    )


def main(args: Args) -> None:
    policy = create_policy(args)
    logging.info("Serving on %s:%d", socket.gethostname(), args.port)
    # openpi's server leaves websockets' 20 s ping / 20 s timeout. A simulator eval client can go longer
    # than that without answering a ping (many envs, scene resets), and the server then drops it
    # with 1011 keepalive ping timeout. Use 60 s / 180 s instead.
    _ws_server.serve = functools.partial(_ws_server.serve, ping_interval=60, ping_timeout=180)
    websocket_policy_server.WebsocketPolicyServer(
        policy=policy, host="0.0.0.0", port=args.port, metadata=policy.metadata
    ).serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
