# pi05 + subtask prediction

This directory trains [openpi](https://github.com/Physical-Intelligence/openpi)'s **pi05 PyTorch** model to
predict a short language subtask (for example `pick at 175, 269`) before its actions, following the
π0.5 paper. openpi itself is not modified: this package patches its model class, dataset factory and
config registry at runtime.

The data is ToyBlocks, LeRobot v3.0 block-stacking datasets: two cameras, joint-position control, and a prompt such as
`Stack D 3 S`, meaning D on 3 on S.

This is a separate Python package, `pi05_subtask`, next to the ManiFlow package `hvla`. Neither imports the
other, and the two need different environments: openpi needs transformers 4.53.2 (ManiFlow pins 4.57.0), and
step 4 of the setup overwrites files inside the installed transformers. Install it in its own virtual
environment, not in the ManiFlow one.

## Model

```
[img front][img gripper][img table crop] [BOS] Task: Stack D 3 S, State: 122 174 ...;\nSubtask: | pick at 175, 269 <eos> | [actions]
\______________ bidirectional prefix (as in openpi pi05) _______________________________________/ \_ causal, CE loss _/  \_ flow matching _/
```

- **Training** uses one joint forward pass. The loss is the flow-matching MSE plus `subtask_loss_weight`
  times the next-token cross-entropy on the subtask tokens.
  - The cross-entropy uses PaliGemma's pretrained `lm_head`, so the model has no new parameters.
  - The default weight of 0.1 matches the paper's α = 10 on the MSE.
  - The actions attend to the ground-truth subtask (teacher forcing).
- **Inference** first decodes the subtask greedily into the KV cache. The action expert then denoises
  10 steps against that cache, so the actions are conditioned on the model's own subtask. A request that
  includes `subtask` skips decoding and uses that subtask.
- **The `--action-only` baseline** trains openpi's unmodified `PI0Pytorch` with its standard pi05 prompt
  on the same data. Use it to check that the subtask path costs no action quality.

## Setup

Requirements: Python 3.11 and CUDA 12 GPUs. Training used 8×H100. Run the commands from this directory (`pi05/`).

```bash
# 1. openpi from source; the trainer imports openpi's scripts/train_pytorch.py.
git clone https://github.com/Physical-Intelligence/openpi.git
git -C openpi checkout c23745b5ad24e98f66967ea795a07b2588ed6c79   # the commit this code was tested against
uv venv --python 3.11 .venv && source .venv/bin/activate
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e ./openpi

# 2. This package. Its pins keep every dependency on numpy 1.x, which openpi requires.
uv pip install -e .

# 3. Remove the GUI OpenCV build; keep only opencv-python-headless.
uv pip uninstall opencv-python && uv pip install --reinstall "opencv-python-headless<4.12" "numpy<2"

# 4. openpi's PyTorch models need its transformers patches. Run once per environment.
python -m pi05_subtask.tools.install_openpi_extras
```

If openpi is not an editable install, set `OPENPI_ROOT=/path/to/openpi`.

Step 3 matters on machines without libGL. When `opencv-python` fails to import there, spawned data-loader
workers can import `cv2/typing` in place of the standard library's `typing`.

### Base weights

Convert the pi05 base JAX checkpoint to PyTorch once:

```bash
python -m pi05_subtask.tools.convert_base_to_pytorch --output-path ./checkpoints/pi05_base_pytorch
```

## Data

The input is one or more LeRobot v3.0 dataset directories (`meta/`, `data/chunk-*/file-*.parquet`,
`videos/`). The code reads these fields:

| Field | Columns |
| --- | --- |
| state (8) | `observation.state.joint_position` (7), `observation.state.gripper_position` (1) |
| actions (8 used) | `action.joint_target` (7), `action.gripper_position` (1). `action.pd_mode` is cached but neither trained nor predicted |
| images | `observation.images.camera:front_camera`, `observation.images.camera:gripper_camera` (mp4, 640×360) |
| prompt | the episode's `pddl_goal` tower, rendered as `Stack A B C` (A on B on C, top → bottom). Blocks are named through `block_variable_map` |
| subtask | `goal.action` + ` at x, y` from `goal.position` (pixels in the 640×360 front frame). The trailing frames after the last action become `done` |
| norm stats | `meta/stats.json`, merged across datasets and weighted by count |

The images fill pi05's three slots, each 224×224:

- the front camera, resized without keeping the aspect ratio;
- the gripper camera, resized the same way;
- a table crop of the front frame (rows 100–360, cols 60–580), so block labels get about 1.5–1.8× more
  pixels. `--no-use-table-crop` masks this slot, as stock pi05 does.

The first 5% of each dataset's episodes are held out (`--holdout-frac`) for the offline eval.

### Cache

openpi's loader uses `spawn` workers. To keep them cheap, the per-frame columns are written once to
memory-mapped `.npy` files under `<cache-base-dir>/<dataset name>/`. The cache is built automatically on
first use, behind a file lock, or ahead of time:

```bash
python -m pi05_subtask.data.cache --cache-base-dir ./openpi_cache --dataset-roots /data/ds1 /data/ds2
```

## Train

```bash
torchrun --standalone --nnodes=1 --nproc-per-node=8 -m pi05_subtask.train \
    --exp-name stack3_subtask \
    --dataset-roots /data/ds1 /data/ds2 /data/ds3 \
    --pytorch-weight-path ./checkpoints/pi05_base_pytorch \
    --batch-size 256 --num-workers 32
```

The defaults are the settings used for the tech report:

- 50k steps at global batch 256 (8×H100, 32 per GPU); the tech report uses the 40k-step checkpoint;
- AdamW, with 1k warmup steps to a peak LR of 5e-5, then cosine decay to 5e-6 over the 50k steps;
- action horizon 50 (the model predicts 50-step chunks; at rollout the robot executes the first 25
  before querying again), bf16.

Default paths:

| Path | Flag | Environment variable | Default |
| --- | --- | --- | --- |
| cache | `--cache-base-dir` | `PI05_SUBTASK_CACHE_DIR` | `./openpi_cache` |
| base weights | `--pytorch-weight-path` | `PI05_BASE_PYTORCH_DIR` | `./checkpoints/pi05_base_pytorch` |
| checkpoints | `--checkpoint-base-dir` | `PI05_SUBTASK_CHECKPOINT_DIR` | `./checkpoints` |
| assets (norm stats) | `--assets-base-dir` | `PI05_SUBTASK_ASSETS_DIR` | `./assets` |

Other useful flags:

- `--subtask-loss-weight`
- `--use-delta-joint-actions`: joint deltas relative to the current state, with chunk-level norm stats
- `--no-include-done`, `--no-include-goal-position`
- `--max-token-len` (default 96; prompt plus subtask is about 60 tokens)
- `--action-only`

W&B logs `train/action_loss`, `train/subtask_loss`, `train/subtask_token_acc` and
`train/subtask_exact_match` alongside openpi's `loss`.

The offline eval on the held-out episodes runs automatically during training. Every `--eval-interval`
steps (default 1000), rank 0 scores a fixed set of `--eval-num-samples` held-out windows (default 256,
same windows and seeded noise every time, so steps are comparable) and logs the results under `eval/*`,
with an `eval/examples` table of predicted vs. ground-truth subtasks. `--eval-interval 0` turns it off.
The held-out metrics are:

- subtask exact match and verb accuracy;
- the pixel error of the predicted point;
- joint L1, with predicted and with ground-truth subtasks.

## Offline eval

```bash
python -m pi05_subtask.offline_eval \
    --checkpoint-dir ./checkpoints/pi05_toyblocks_subtask/<exp>/<step> \
    --dataset-roots /data/ds1 /data/ds2 /data/ds3
```

This runs the same eval as during training on a saved checkpoint, with more windows (default 1024).
`--holdout-frac`, `--action-horizon` and `--use-delta-joint-actions` must match training. Each window is scored twice:
once with the model's own predicted subtask and once with the ground-truth subtask. The results are written
to `<checkpoint>/eval_offline_val/`.

## Serve

```bash
python -m pi05_subtask.serve --checkpoint-dir ./checkpoints/pi05_toyblocks_subtask/<exp>/<step>
```

The server speaks openpi's websocket protocol, so `openpi_client.websocket_client_policy` works as the
client.

**Request:**

- `observation/image` and `observation/wrist_image`: **raw** 360×640×3 uint8 frames. The server
  resizes and crops them exactly as in training.
- `observation/state`: 8 values.
- `prompt`: for example `Stack D 3 S`.
- `subtask` (optional).

**Response:**

- `actions`: 50×8. Execute the first 25 and query again (the rollout setting we used).
- `subtask`: the text the actions were conditioned on.

For a batch, add a leading env axis to the observations and send B prompts.

## Layout

```
pi05_subtask/
  model.py          PI05SubtaskPytorch: joint subtask CE + flow-matching loss; decodes the subtask, then denoises
  policy.py         input/output transforms (images, table crop, state), tokenizer, policy
  config.py         openpi TrainConfig and data config; install() applies the runtime patches
  train.py          training entry point (wraps openpi's scripts/train_pytorch.py) with in-training held-out eval
  offline_eval.py   held-out eval (CLI and in-training)
  serve.py          websocket policy server
  data/
    cache.py        LeRobot v3.0 -> memory-mapped .npy cache
    dataset.py      torch dataset over the caches
    norm_stats.py   norm stats from meta/stats.json
    video.py        frame decoding (torchcodec -> PyAV -> decord)
  tools/
    convert_base_to_pytorch.py   pi05 base JAX -> PyTorch weights
    install_openpi_extras.py     applies openpi's transformers patches
```

## License

This code is licensed under Apache-2.0 (see the repository's [LICENSE](../LICENSE)). It builds on openpi (Apache-2.0). The PaliGemma/Gemma
weights it fine-tunes are under the [Gemma Terms of Use](https://ai.google.dev/gemma/terms). See `NOTICE`.
