# MiniMax-H3 PDD LoRA Training Guide

This document provides a complete workflow for Parallel Decoding Distillation (PDD, [arXiv 2607.26004](https://arxiv.org/abs/2607.26004)) LoRA training of MiniMax-H3, including environment configuration, conditioning-cache preparation, distributed training, and inference testing.

> MiniMax-H3 generates video and audio together. **Data-free** PDD uses a frozen teacher to supervise the student’s own trajectory on each rank. It needs prompts and, for `ref2va`, reference media. Only the cached route (`--enable_preprocess_training`) skips loading Qwen3-VL during training.

PDD divides the sampling schedule into `N` intervals and advances `L` intervals per evaluation. The default `N = 32` and `L = 4` give 8 evaluations. The student shares the frozen Transformer with the teacher and learns a backbone LoRA plus `N` projections for each of `proj_out` and `audio_proj_out`. For the teacher forward, the trainer disables LoRA and restores both original projections. The student then resumes with its previous settings.

---

## Table of Contents
- [1. Environment Configuration](#1-environment-configuration)
- [2. Data Preparation](#2-data-preparation)
  - [2.1 Data-free Conditioning](#21-data-free-conditioning)
  - [2.2 Cache Structure](#22-cache-structure)
  - [2.3 Generating the Cache](#23-generating-the-cache)
  - [2.4 Annotation JSON Format](#24-annotation-json-format)
  - [2.5 Ref2VA Request Cache](#25-ref2va-request-cache)
- [3. PDD LoRA Training](#3-pdd-lora-training)
  - [3.1 Download Pretrained Model](#31-download-pretrained-model)
  - [3.2 Quick Start (FSDP)](#32-quick-start-fsdp)
    - [3.2.1 Ref2VA Training](#321-ref2va-training)
  - [3.3 PDD Training Parameters](#33-pdd-training-parameters)
  - [3.4 Training Validation](#34-training-validation)
  - [3.5 Checkpoint Layout](#35-checkpoint-layout)
  - [3.6 Training with DeepSpeed-Zero-2](#36-training-with-deepspeed-zero-2)
  - [3.7 Training Without DeepSpeed or FSDP](#37-training-without-deepspeed-or-fsdp)
  - [3.8 Multi-Machine Distributed Training](#38-multi-machine-distributed-training)
- [4. Inference Testing](#4-inference-testing)
  - [4.1 Inference Parameters](#41-inference-parameters)
  - [4.2 Single GPU Inference](#42-single-gpu-inference)
  - [4.3 Multi-GPU Parallel Inference](#43-multi-gpu-parallel-inference)
- [5. Additional Resources](#5-additional-resources)

---

## 1. Environment Configuration

**Method 1: Using requirements.txt**

```bash
pip install -r requirements.txt
```

**Method 2: Manual Dependency Installation**

```bash
pip install Pillow einops safetensors timm tomesd librosa "torch>=2.1.2" torchdiffeq torchsde decord datasets numpy scikit-image
pip install omegaconf SentencePiece imageio[ffmpeg] imageio[pyav] tensorboard beautifulsoup4 ftfy func_timeout onnxruntime
pip install "peft>=0.17.0" "accelerate>=0.25.0" "gradio>=3.41.2" "diffusers>=0.30.1" "transformers>=4.46.2"
pip install yunchang xfuser modelscope openpyxl
pip uninstall opencv-python opencv-contrib-python opencv-python-headless -y
pip install opencv-python-headless
pip install deepspeed==0.17.0 numpy==1.26.4
```

**Method 3: Using Docker**

When using Docker, please ensure that the GPU driver and CUDA environment are correctly installed on your machine, then execute the following commands:

```
# pull image
docker pull mybigpai-public-registry.cn-beijing.cr.aliyuncs.com/easycv/torch_cuda:cogvideox_fun

# enter image
docker run -it -p 7860:7860 --network host --gpus all --security-opt seccomp:unconfined --shm-size 200g mybigpai-public-registry.cn-beijing.cr.aliyuncs.com/easycv/torch_cuda:cogvideox_fun
```

---

## 2. Data Preparation

PDD is **data-free**: the student trajectory is sampled from noise, so no target video/audio media is ever read for the loss. Training consumes only *conditioning* — the prompt for `fl2va`, and the prompt plus reference media for `ref2va`. Both `--train_mode`s support both conditioning routes, selected by `--enable_preprocess_training`:

| `--train_mode` | Conditions on | **Cache route** (`--enable_preprocess_training`) | **Direct-load route** (flag omitted) |
|----------------|---------------|--------------------------------------------------|--------------------------------------|
| `fl2va` | prompt | Pre-encode with `generate_prompt_cache.py`, read the `outputs.json` | Read a `{"text": ...}` annotation (`TextDataset`), encode on the fly |
| `ref2va` | prompt + reference media | Pre-encode with `generate_ref2va_request_cache.py`, read the `outputs.json` | Read a request annotation (`load_requests`), encode the prompt + reference latents on the fly |

- **Cache route** (recommended for long / repeated runs): the Qwen3-VL embeddings — and, for `ref2va`, the VAE-encoded reference latents — are pre-encoded to safetensors **once**, so the ~62 GB conditioner never loads during training.
- **Online encoding** loads Qwen3-VL during training and encodes the prompt at each trajectory reset. For `ref2va`, the video and audio VAEs also encode the references. See §3.3 for `--low_vram` and sharding.

> The examples use the same conditions for training and validation to check the workflow. To evaluate generalization, give `--val_data_meta` separate prompts or requests in the same format.

### 2.1 Data-free Conditioning

`--train_mode=fl2va` (the default recipe, FL2VA / t2va packed layout) needs the prompt conditioning; `--train_mode=ref2va` additionally needs reference media (images / videos / audio) and loads `transformer_ref` by default. On the **cache route**, generate the cache **once** with `scripts/minimax_h3/generate_prompt_cache.sh` (`fl2va`) or `scripts/minimax_h3/generate_ref2va_request_cache.sh` (`ref2va`); both run multi-GPU under `accelerate launch`, and the ~62 GB Qwen3-VL conditioner is then not loaded during PDD training. On the **direct-load route** there is no preprocessing step: point `--train_data_meta` straight at the annotation and the run encodes it on the fly (see **3.2.1** for both `ref2va` routes end to end).

### 2.2 Cache Structure

```
📦 datasets/
├── 📂 X-Fun-Videos-Audios-Demo/          # official demo dataset (source of the `text` captions)
│   └── 📄 metadata_add_width_height.json
└── 📂 minimax_h3_pdd_prompt_cache/       # generated once; feeds both train and validation
    ├── 📄 outputs.json
    ├── 📄 00000.safetensors
    ├── 📄 00001.safetensors
    └── 📄 ...
```

`outputs.json` is a list of `{"file_path": ".../00000.safetensors"}` records that `ImageVideoSafetensorsDataset` reads. `--train_data_dir` is the optional root prepended to each `file_path`; leave it empty when `outputs.json` already stores repo-relative (or absolute) paths, as the generators do. Each `fl2va` `.safetensors` holds:

| Field | Description |
|-------|-------------|
| `prompt_embeds` | Qwen3-VL hidden states at the MiniMax-H3 text-encoder layer (bfloat16) |
| `text_token_tags` | Per-token tags for the packed sequence (int64) |

### 2.3 Generating the Cache

This step is only for the **cache route**; the direct-load route (**3.2.1 Route A**) reads the annotation directly and skips it.

```bash
# fl2va: cache the prompt conditioning of the official demo dataset (multi-GPU)
bash scripts/minimax_h3/generate_prompt_cache.sh

# ref2va: cache the request conditioning (prompt embeds + reference latents)
bash scripts/minimax_h3/generate_ref2va_request_cache.sh
```

Set `MODEL_NAME` and `CACHE_ROOT` in the launcher. Use `DATASET_META` for `fl2va` and `REQUEST_META` for `ref2va`. Each rank processes a slice of the annotations and skips existing `.safetensors` files. Rank 0 writes `outputs.json`.

> 💡 `--pretrained_model_name_or_path` may be either the converted diffusers layout or an original MiniMax-H3 partition (e.g. `MiniMax-H3/FL2VA`). The tokenizer is read from `tokenizer/`, the processor from `processor/`, and the conditioner from `text_encoder/`.

### 2.4 Annotation JSON Format

The `fl2va` generator reads the official demo dataset's annotation JSON — a list of records whose `text` caption is the only field PDD uses (the `file_path` / `audio_path` / `control_file_path` / `width` / `height` fields the audio-visual dataset carries are ignored). A bare list of strings, or `{"prompt": ...}` / `{"examples": [...]}` jobs, are accepted too:

```json
[
  {"file_path": "train/00000001.mp4", "text": "A young woman gently turns her head to the right ...", "audio_path": "wav/00000001.wav", "type": "video"}
]
```

The `ref2va` route — both `generate_ref2va_request_cache.py` (cache) and direct-load training — reads a list of request records instead. Either an explicit `{"prompt": ..., "references": [...]}` request, where each reference is an `"image=..."` / `"video=..."` / `"audio=..."` string (the `predict_ref2va.py` schema, in the order the model reads them):

```json
[
  {"prompt": "The character turns and waves", "references": ["image=ref/face.png", "audio=ref/voice.wav"]}
]
```

or — the default — the *same* audio-visual demo annotation as `fl2va` above: `load_requests` derives the `video=<file_path>` + `audio=<audio_path>` references from each record (relative media paths resolve against the annotation's directory) and uses its `text` as the prompt.

Only the conditioning is encoded. Resolution and duration are training/inference flags (`--video_sample_size` / `--fix_sample_size` / `--video_sample_n_frames`), not cache fields.

### 2.5 Ref2VA Request Cache

`--train_mode=ref2va` loads `transformer_ref` by default. On the **cache route** it reads the request cache written by `generate_ref2va_request_cache.py`: besides `prompt_embeds` / `text_token_tags`, each request `.safetensors` also carries the reference latents for the Ref2VA packed layout, flattened into tensors — `reference_kind_ids` / `reference_has_audio` (per-reference kind and has-audio flag), `num_condition_latents` / `num_audio_condition_latents`, and the indexed `condition_latents_{i}` / `audio_condition_latents_{i}`. On the **direct-load route** the very same latents are produced on the fly instead — `train_pdd_lora.py` reads the request annotation with `load_requests`, encodes the prompt with Qwen3-VL and the references with the two VAEs — so no `.safetensors` cache is needed (`--train_mode=ref2va` without `--enable_preprocess_training`).

---

## 3. PDD LoRA Training

### 3.1 Download Pretrained Model

```bash
# Create model directory
mkdir -p models/Diffusion_Transformer

# Download MiniMax-H3 official weights
hf download MiniMax-AI/MiniMax-H3 --local-dir models/Diffusion_Transformer/MiniMax-H3
```

> 💡 The loader accepts either the converted diffusers layout above or an *original* MiniMax-H3 partition (e.g. `MiniMax-H3/FL2VA`); the original shards are converted on the fly while loading, with no intermediate copy on disk.

### 3.2 Quick Start (FSDP)

If you have generated a conditioning cache as per **2.3** and downloaded the weights as per **3.1**, you can copy and run the command below. `scripts/minimax_h3/train_pdd_lora.sh` is the same launch.

The cached run skips Qwen3-VL, but the frozen BF16 Transformer still takes about 62 GB. We recommend FSDP `FULL_SHARD` to split its weights across GPUs. DeepSpeed ZeRO-2 keeps a full copy on each GPU.

`--mixed_precision=no` is required. The released checkpoint already pins `proj_out` / `audio_proj_out` in float32 (`_keep_in_fp32_modules`); the parallel heads built from them stay float32 master weights over a bfloat16 backbone, and the run does not use autocast.

**fl2va (from a prompt cache — the default recipe):**

```bash
export MODEL_NAME="models/Diffusion_Transformer/MiniMax-H3"
export DATA_DIR=""
export PROMPT_CACHE_META="datasets/minimax_h3_pdd_prompt_cache/outputs.json"
export VAL_PROMPT_CACHE_META="datasets/minimax_h3_pdd_prompt_cache/outputs.json"
# NCCL_IB_DISABLE=1 and NCCL_P2P_DISABLE=1 are used in multi nodes without RDMA.
# export NCCL_IB_DISABLE=1
# export NCCL_P2P_DISABLE=1
NCCL_DEBUG=INFO

accelerate launch --mixed_precision="no" --use_fsdp \
    --fsdp_auto_wrap_policy TRANSFORMER_BASED_WRAP --fsdp_transformer_layer_cls_to_wrap=MiniMaxH3TransformerBlock \
    --fsdp_sharding_strategy "FULL_SHARD" --fsdp_state_dict_type=SHARDED_STATE_DICT \
    --fsdp_backward_prefetch "BACKWARD_PRE" --fsdp_cpu_ram_efficient_loading False \
    scripts/minimax_h3/train_pdd_lora.py \
  --pretrained_model_name_or_path=$MODEL_NAME \
  --enable_preprocess_training \
  --train_data_dir=$DATA_DIR \
  --train_data_meta=$PROMPT_CACHE_META \
  --val_data_meta=$VAL_PROMPT_CACHE_META \
  --video_sample_n_frames=124 \
  --fix_sample_size 768 1344 \
  --train_batch_size=1 \
  --max_train_steps=3000 \
  --checkpointing_steps=200 \
  --learning_rate=1e-5 \
  --lora_learning_rate=1e-4 \
  --seed=43 \
  --output_dir="output_dir_minimax_h3_pdd_lora" \
  --gradient_checkpointing \
  --gradient_checkpointing_save_on_cpu \
  --mixed_precision="no" \
  --adam_weight_decay=0.0 \
  --max_grad_norm=1.0 \
  --rank=64 \
  --network_alpha=64 \
  --low_vram \
  --target_name="to_q,to_k,to_v,to_out.0,ff.net.0.proj,ff.net.2,adaln_proj.linear" \
  --train_mode="fl2va" \
  --pdd_num_steps=32 \
  --pdd_block_size=4 \
  --validation_steps=200
```

#### 3.2.1 Ref2VA Training

`--train_mode=ref2va` conditions on reference media (images / videos / audio) in addition to the prompt, and loads `transformer_ref` by default. It runs on either conditioning route; both commands below are the FSDP Quick Start with only the mode / data flags changed.

**Route A — online encoding.** Set `--train_data_meta` to a list of requests with `prompt` and `references` or the `X-Fun-Videos-Audios-Demo` annotations (§2.4). For the demo, each entry’s video and audio serve as references. The FSDP example below shards Qwen3-VL. With `--low_vram` the VAEs move to the GPU for reference encoding and validation.

```bash
export MODEL_NAME="models/Diffusion_Transformer/MiniMax-H3"
export REQUEST_META="datasets/X-Fun-Videos-Audios-Demo/metadata_add_width_height.json"
NCCL_DEBUG=INFO

accelerate launch --mixed_precision="no" --use_fsdp \
    --fsdp_auto_wrap_policy TRANSFORMER_BASED_WRAP --fsdp_transformer_layer_cls_to_wrap=MiniMaxH3TransformerBlock \
    --fsdp_sharding_strategy "FULL_SHARD" --fsdp_state_dict_type=SHARDED_STATE_DICT \
    --fsdp_backward_prefetch "BACKWARD_PRE" --fsdp_cpu_ram_efficient_loading False \
    scripts/minimax_h3/train_pdd_lora.py \
  --pretrained_model_name_or_path=$MODEL_NAME \
  --train_mode="ref2va" \
  --train_data_meta=$REQUEST_META \
  --val_data_meta=$REQUEST_META \
  --video_sample_n_frames=124 \
  --fix_sample_size 768 1344 \
  --train_batch_size=1 \
  --max_train_steps=3000 \
  --checkpointing_steps=200 \
  --learning_rate=1e-5 \
  --lora_learning_rate=1e-4 \
  --seed=43 \
  --output_dir="output_dir_minimax_h3_pdd_ref2va_lora" \
  --gradient_checkpointing \
  --gradient_checkpointing_save_on_cpu \
  --mixed_precision="no" \
  --adam_weight_decay=0.0 \
  --max_grad_norm=1.0 \
  --rank=64 \
  --network_alpha=64 \
  --low_vram \
  --target_name="to_q,to_k,to_v,to_out.0,ff.net.0.proj,ff.net.2,adaln_proj.linear" \
  --pdd_num_steps=32 \
  --pdd_block_size=4 \
  --validation_steps=200
```

> ⚠️ Route A keeps the ~62 GB Qwen3-VL conditioner resident in the run (sharded by FSDP alongside the transformer) and VAE-encodes each request's references on every trajectory reset. For long or repeated runs, pre-encode once with Route B so training never loads the conditioner.

**Route B — request cache (recommended for long / repeated runs).** Pre-encode the requests once with `generate_ref2va_request_cache.sh` (**2.3**), then train with `--enable_preprocess_training`; the ~62 GB conditioner stays out of the run:

```bash
# 1) Pre-encode the ref2va requests once (multi-GPU): prompt embeds + reference latents → safetensors
bash scripts/minimax_h3/generate_ref2va_request_cache.sh

# 2) Train off the cache — Route A with these flags changed
export MODEL_NAME="models/Diffusion_Transformer/MiniMax-H3"
export REQUEST_CACHE_META="datasets/minimax_h3_pdd_request_cache/outputs.json"
NCCL_DEBUG=INFO

accelerate launch --mixed_precision="no" --use_fsdp \
    --fsdp_auto_wrap_policy TRANSFORMER_BASED_WRAP --fsdp_transformer_layer_cls_to_wrap=MiniMaxH3TransformerBlock \
    --fsdp_sharding_strategy "FULL_SHARD" --fsdp_state_dict_type=SHARDED_STATE_DICT \
    --fsdp_backward_prefetch "BACKWARD_PRE" --fsdp_cpu_ram_efficient_loading False \
    scripts/minimax_h3/train_pdd_lora.py \
  --pretrained_model_name_or_path=$MODEL_NAME \
  --train_mode="ref2va" \
  --enable_preprocess_training \
  --train_data_meta=$REQUEST_CACHE_META \
  --val_data_meta=$REQUEST_CACHE_META \
  --video_sample_n_frames=124 \
  --fix_sample_size 768 1344 \
  --train_batch_size=1 \
  --max_train_steps=3000 \
  --checkpointing_steps=200 \
  --learning_rate=1e-5 \
  --lora_learning_rate=1e-4 \
  --seed=43 \
  --output_dir="output_dir_minimax_h3_pdd_ref2va_cache_lora" \
  --gradient_checkpointing \
  --gradient_checkpointing_save_on_cpu \
  --mixed_precision="no" \
  --adam_weight_decay=0.0 \
  --max_grad_norm=1.0 \
  --rank=64 \
  --network_alpha=64 \
  --low_vram \
  --target_name="to_q,to_k,to_v,to_out.0,ff.net.0.proj,ff.net.2,adaln_proj.linear" \
  --pdd_num_steps=32 \
  --pdd_block_size=4 \
  --validation_steps=200
```

### 3.3 PDD Training Parameters

**PDD / LoRA parameters**:

| Parameter | Description | Example Value |
|-----------|-------------|----------------|
| `--pdd_num_steps` | Number of intervals `N`. Both `--pdd_block_size` and `--validation_nfe` must divide `N` | 32 |
| `--pdd_block_size` | `L_min`: intervals the carried state advances by (`NFE = N / L`) | 4 |
| `--pdd_max_block_size` | `L_max`: widest block a loss target is drawn from. Defaults to `--pdd_block_size` | 4 |
| `--pdd_solver` | Runge-Kutta method for the teacher's mean velocity: `euler` or `midpoint` | `midpoint` |
| `--pdd_num_targets` | How many intra-block indices `k` one student evaluation is supervised at | 2 |
| `--rank` | Dimension of LoRA update matrices | 64 |
| `--network_alpha` | Scale of LoRA update matrices | 64 |
| `--target_name` | Comma-separated suffixes of Linear layer names. The video and audio output heads are trained separately | `to_q,to_k,to_v,to_out.0,ff.net.0.proj,ff.net.2,adaln_proj.linear` |
| `--learning_rate` | Learning rate of the parallel heads | 1e-5 |
| `--lora_learning_rate` | Learning rate of the low-rank updates | 1e-4 |
| `--use_ema` | Keep an EMA of the trainable set; validation and `pdd_ema.safetensors` use it | off |
| `--ema_decay` | EMA decay | 0.99 |

**Common training parameters**:

| Parameter | Description | Example Value |
|-----------|-------------|----------------|
| `--pretrained_model_name_or_path` | Path to pretrained model | `models/Diffusion_Transformer/MiniMax-H3` |
| `--enable_preprocess_training` | Train on the pre-processed safetensors cache instead of encoding the conditioning on the fly; both `fl2va` and `ref2va` support either route | on |
| `--train_data_dir` | Optional root prepended to each `file_path` of `--train_data_meta`; empty when it stores repo-relative/absolute paths | `""` |
| `--train_data_meta` | Required. With `--enable_preprocess_training`, supply the cache index `outputs.json`. Otherwise supply prompt annotations for `fl2va` or requests for `ref2va` | `datasets/minimax_h3_pdd_prompt_cache/outputs.json` |
| `--val_data_meta` | Optional. Use the same input format as `--train_data_meta`. Omit to skip validation | `datasets/minimax_h3_pdd_prompt_cache/outputs.json` |
| `--train_mode` | `fl2va` (t2va layout) or `ref2va` (`transformer_ref` + reference media); both run on the cache or the direct-load route | `fl2va` |
| `--transformer_subfolder` | Transformer subfolder. Default: `transformer_ref` for `ref2va`, else `transformer` | None |
| `--train_batch_size` | Must be 1: each rank carries one trajectory | 1 |
| `--num_train_epochs` | Used to calculate the update budget when `--max_train_steps` is omitted. Each rank draws new conditioning when its trajectory resets | 100 |
| `--max_train_steps` | Total optimization steps. If set, overrides `--num_train_epochs` | 3000 |
| `--video_sample_n_frames` | Number of frames, must follow the `17*n+5` form of the video VAE (duration stays between 0 and 16 seconds) | 124 |
| `--video_sample_size` | Square canvas size (height = width); must be a multiple of 32 | 1280 |
| `--fix_sample_size` | Fixed `[height, width]` overriding `--video_sample_size` for a non-square canvas; both must be multiples of 32 | 768 1344 |
| `--gradient_accumulation_steps` | Gradient accumulation steps | 1 |
| `--checkpointing_steps` | Save every N updates. Set to 0 to save only at the end of training | 200 |
| `--seed` | Random seed | 43 |
| `--output_dir` | Output directory | `output_dir_minimax_h3_pdd_lora` |
| `--gradient_checkpointing` | Enable activation checkpointing | - |
| `--gradient_checkpointing_save_on_cpu` | Offload the activations saved for backward of the transformer blocks to CPU memory | - |
| `--mixed_precision` | Use `no`. The parallel heads stay float32 over a bfloat16 backbone | `no` |
| `--adam_weight_decay` | AdamW weight decay | 0.0 |
| `--max_grad_norm` | Gradient clipping threshold | 1.0 |
| `--low_vram` | Keep VAEs on CPU between reference encoding and validation. Move an unsharded text encoder to GPU only for encoding. A sharded encoder stays on its devices | Enabled |
| `--save_state` | Use Accelerate checkpoints for single-process training or DDP. FSDP and DeepSpeed always use this format | Off by default |
| `--resume_from_checkpoint` | Resume from a `checkpoint-N` directory or use `latest` to select the latest checkpoint in `--output_dir` | Unset |
| `--validation_steps` | Validate every N updates. Set to 0 to skip validation | 200 |
| `--validation_nfe` | Student NFE during validation; must divide `--pdd_num_steps` | 8 |
| `--video_loss_weight` / `--audio_loss_weight` | Weights of the joint video + audio MSE | 0.5 / 0.5 |

### 3.4 Training Validation

Validation reads `--val_data_meta` using the training input format and skips evaluation when the path is empty or `--validation_steps` is 0. It uses the EMA student if `--use_ema` is enabled, otherwise the live student. Validation and inference use the same video and audio sampling plans, reset for each request.

| Parameter | Description | Recommended Value |
|-----------|-------------|-------------------|
| `--validation_steps` | Validate every N steps | 200 |
| `--validation_nfe` | Student evaluations per clip (`N / NFE` must be an integer) | 8 |

Videos are saved under `output_dir/sample/` as `sample-{step}-prompt{index}-{train_mode}-nfe{nfe}.mp4` (with audio).

### 3.5 Checkpoint Layout

Each `checkpoint-{step}/` contains the student weights and configuration. Additional files depend on the training backend and EMA settings.

| File | Role |
|------|------|
| `pdd.safetensors` | Current student weights, including the backbone LoRA and both parallel heads. Inference uses this file when no EMA export is present |
| `pdd_ema.safetensors` | Inference export created with `--use_ema`. The example launchers leave EMA off |
| `pdd_config.json` | LoRA rank, alpha, target layers and PDD grid. Keep it next to the weights |
| `optimizer.pt`, `scheduler.pt` | Compact single-process or DDP state. `scaler.pt` and `ema.pt` are saved when the corresponding features are active |
| Accelerate state | FSDP, DeepSpeed or `--save_state`. Keep the entire directory, including optimizer and scheduler state, shards where applicable and `training_ema_{rank}.pt` when EMA is enabled |

To continue training, keep the original model, LoRA targets, rank, PDD grid and parallel setup. Append `--resume_from_checkpoint=checkpoint-200` or `--resume_from_checkpoint=latest` to the training command with the same `--output_dir`. Set `--max_train_steps` to the desired total. The trainer rebuilds the sampling trajectory on resume.

Older compact checkpoints store live weights in `pdd_live.safetensors` and may store EMA weights in `pdd.safetensors`. Resume prefers the live file. If EMA is enabled without saved EMA state, the trainer initializes it from the restored student.

A standalone export supports inference. To initialize a new run from those weights, set `--transformer_path` in `train_pdd_lora.py` and match the training settings to `pdd_config.json`. This starts a fresh optimizer. Resuming at the saved step requires the optimizer and scheduler state.

### 3.6 Training with DeepSpeed-Zero-2

> ⚠️ **Warning**: DeepSpeed-Zero-2 only partitions optimizer states and gradients, **not the model weights**. The MiniMax-H3 transformer is about 62 GB, so each GPU still holds a full weight replica and this setup usually runs out of memory. Prefer FSDP (**3.2**); the command below is provided for reference only.

```sh
export MODEL_NAME="models/Diffusion_Transformer/MiniMax-H3"
export DATA_DIR=""
export PROMPT_CACHE_META="datasets/minimax_h3_pdd_prompt_cache/outputs.json"
export VAL_PROMPT_CACHE_META="datasets/minimax_h3_pdd_prompt_cache/outputs.json"
NCCL_DEBUG=INFO

accelerate launch --mixed_precision="no" --use_deepspeed --deepspeed_config_file config/zero_stage2_config.json --deepspeed_multinode_launcher standard scripts/minimax_h3/train_pdd_lora.py \
  --pretrained_model_name_or_path=$MODEL_NAME \
  --enable_preprocess_training \
  --train_data_dir=$DATA_DIR \
  --train_data_meta=$PROMPT_CACHE_META \
  --val_data_meta=$VAL_PROMPT_CACHE_META \
  --video_sample_n_frames=124 \
  --fix_sample_size 768 1344 \
  --train_batch_size=1 \
  --max_train_steps=3000 \
  --checkpointing_steps=200 \
  --learning_rate=1e-5 \
  --lora_learning_rate=1e-4 \
  --seed=43 \
  --output_dir="output_dir_minimax_h3_pdd_zero2_lora" \
  --gradient_checkpointing \
  --gradient_checkpointing_save_on_cpu \
  --mixed_precision="no" \
  --adam_weight_decay=0.0 \
  --max_grad_norm=1.0 \
  --rank=64 \
  --network_alpha=64 \
  --low_vram \
  --target_name="to_q,to_k,to_v,to_out.0,ff.net.0.proj,ff.net.2,adaln_proj.linear" \
  --train_mode="fl2va" \
  --pdd_num_steps=32 \
  --pdd_block_size=4 \
  --validation_steps=200
```

### 3.7 Training Without DeepSpeed or FSDP

DDP keeps a full copy of the frozen Transformer (about 62 GB) on each GPU. Online encoding also loads Qwen3-VL. On 80 GB GPUs, prefer the cached FSDP example in §3.2. The command below uses two GPUs and the prompt cache. Adjust `--num_processes` to match the number of GPUs.

```sh
export MODEL_NAME="models/Diffusion_Transformer/MiniMax-H3"
export DATA_DIR=""
export PROMPT_CACHE_META="datasets/minimax_h3_pdd_prompt_cache/outputs.json"
export VAL_PROMPT_CACHE_META="datasets/minimax_h3_pdd_prompt_cache/outputs.json"
NCCL_DEBUG=INFO

accelerate launch --multi_gpu --num_processes=2 --mixed_precision="no" scripts/minimax_h3/train_pdd_lora.py \
  --pretrained_model_name_or_path=$MODEL_NAME \
  --enable_preprocess_training \
  --train_data_dir=$DATA_DIR \
  --train_data_meta=$PROMPT_CACHE_META \
  --val_data_meta=$VAL_PROMPT_CACHE_META \
  --video_sample_n_frames=124 \
  --fix_sample_size 768 1344 \
  --train_batch_size=1 \
  --max_train_steps=3000 \
  --checkpointing_steps=200 \
  --learning_rate=1e-5 \
  --lora_learning_rate=1e-4 \
  --seed=43 \
  --output_dir="output_dir_minimax_h3_pdd_ddp_lora" \
  --gradient_checkpointing \
  --gradient_checkpointing_save_on_cpu \
  --mixed_precision="no" \
  --adam_weight_decay=0.0 \
  --max_grad_norm=1.0 \
  --rank=64 \
  --network_alpha=64 \
  --low_vram \
  --target_name="to_q,to_k,to_v,to_out.0,ff.net.0.proj,ff.net.2,adaln_proj.linear" \
  --train_mode="fl2va" \
  --pdd_num_steps=32 \
  --pdd_block_size=4 \
  --validation_steps=200
```

### 3.8 Multi-Machine Distributed Training

**Suitable for**: more GPUs, faster training

#### 3.8.1 Environment Configuration

Assuming 2 machines with 8 GPUs each:

**Machine 0 (Master)**:

Replace `MASTER_ADDR` with the address of machine 0. Run the same block on both machines, setting `RANK=0` on machine 0 and `RANK=1` on machine 1. Both machines must share the same output directory.
```bash
export MODEL_NAME="models/Diffusion_Transformer/MiniMax-H3"
export DATA_DIR=""
export PROMPT_CACHE_META="datasets/minimax_h3_pdd_prompt_cache/outputs.json"
export VAL_PROMPT_CACHE_META="datasets/minimax_h3_pdd_prompt_cache/outputs.json"
export MASTER_ADDR="192.168.1.100"  # Master machine IP
export MASTER_PORT=10086
export WORLD_SIZE=2                  # Total number of machines
export NUM_PROCESS=16                # Total processes = machines × 8
export RANK=0                        # Current machine rank (0 or 1)
# NCCL_IB_DISABLE=1 and NCCL_P2P_DISABLE=1 are used in multi nodes without RDMA.
# export NCCL_IB_DISABLE=1
# export NCCL_P2P_DISABLE=1
NCCL_DEBUG=INFO

accelerate launch --mixed_precision="no" --main_process_ip=$MASTER_ADDR --main_process_port=$MASTER_PORT --num_machines=$WORLD_SIZE --num_processes=$NUM_PROCESS --machine_rank=$RANK --use_fsdp \
    --fsdp_auto_wrap_policy TRANSFORMER_BASED_WRAP --fsdp_transformer_layer_cls_to_wrap=MiniMaxH3TransformerBlock \
    --fsdp_sharding_strategy "FULL_SHARD" --fsdp_state_dict_type=SHARDED_STATE_DICT \
    --fsdp_backward_prefetch "BACKWARD_PRE" --fsdp_cpu_ram_efficient_loading False \
    scripts/minimax_h3/train_pdd_lora.py \
  --pretrained_model_name_or_path=$MODEL_NAME \
  --enable_preprocess_training \
  --train_data_dir=$DATA_DIR \
  --train_data_meta=$PROMPT_CACHE_META \
  --val_data_meta=$VAL_PROMPT_CACHE_META \
  --video_sample_n_frames=124 \
  --fix_sample_size 768 1344 \
  --train_batch_size=1 \
  --max_train_steps=3000 \
  --checkpointing_steps=200 \
  --learning_rate=1e-5 \
  --lora_learning_rate=1e-4 \
  --seed=43 \
  --output_dir="output_dir_minimax_h3_pdd_multinode_lora" \
  --gradient_checkpointing \
  --gradient_checkpointing_save_on_cpu \
  --mixed_precision="no" \
  --adam_weight_decay=0.0 \
  --max_grad_norm=1.0 \
  --rank=64 \
  --network_alpha=64 \
  --low_vram \
  --target_name="to_q,to_k,to_v,to_out.0,ff.net.0.proj,ff.net.2,adaln_proj.linear" \
  --train_mode="fl2va" \
  --pdd_num_steps=32 \
  --pdd_block_size=4 \
  --validation_steps=200
```

**Machine 1 (Worker)**:
Run the block above on machine 1 with `export RANK=1` in place of `export RANK=0`. Keep the other variables and the launch command unchanged.

#### 3.8.2 Multi-Machine Training Notes

- **Network Requirements**:
   - RDMA/InfiniBand recommended (high performance)
   - Without RDMA, add environment variables:
     ```bash
     export NCCL_IB_DISABLE=1
     export NCCL_P2P_DISABLE=1
     ```

- **Data Synchronization**: All machines must be able to access the same conditioning cache and model paths (NFS/shared storage)

## 4. Inference Testing

In `examples/minimax_h3/predict_t2v.py`, set `pdd_lora_path` to a checkpoint directory and leave `lora_path = None`. A directory loads `pdd_ema.safetensors` first, then `pdd.safetensors`. To compare the live and EMA students, specify each file directly. For a legacy checkpoint, select `pdd_live.safetensors` explicitly to use the live student.

The loader checks the backbone LoRA and both output heads against the model and `pdd_config.json`. The video examples keep LoRA separate unless the memory mode includes `qfloat8`. In that case, they merge LoRA into the backbone before quantization and sharding. Both output heads still follow the sampling plan. A merged student cannot switch back to the frozen teacher.

For `N = 32` and `L = 4`, use **8 steps**. Set `num_inference_steps = None` to use `N / L` or specify a positive divisor of `N`. If the teacher default (40 for T2V or I2V, 50 for Ref2VA) does not divide `N`, the script switches to `N / L`. Other invalid step counts raise an error.

### 4.1 Inference Parameters

**Key Parameter Descriptions**:

| Parameter | Description | Example Value |
|------|------|-------|
| `GPU_memory_mode` | GPU memory mode, see table below for options | `model_cpu_offload` |
| `ulysses_degree` | Head dimension parallelization degree, 1 for single GPU | 1 |
| `ring_degree` | Sequence dimension parallelization degree, 1 for single GPU | 1 |
| `fsdp_dit` | Use FSDP for Transformer in multi-GPU inference to save VRAM | `False` |
| `fsdp_text_encoder` | Use FSDP for the Qwen3-VL text encoder in multi-GPU inference to save VRAM | `False` |
| `compile_dit` | Compile Transformer to accelerate inference (effective at fixed resolution) | `False` |
| `model_name` | Model path | `models/Diffusion_Transformer/MiniMax-H3` |
| `transformer_path` | Path to trained Transformer weights | `None` |
| `vae_path` | Path to trained VAE weights | `None` |
| `pdd_lora_path` | Video PDD checkpoint directory or weights file. Keep `pdd_config.json` alongside the file | `output_dir_minimax_h3_pdd_lora/checkpoint-3000` |
| `lora_path` | Ordinary LoRA weights. Leave unset when using `pdd_lora_path` | `None` |
| `sample_size` | Generated video resolution `[height, width]`; height/width must be multiples of 32. `None` uses MiniMax-H3's own 16:9 canvas (768x1344) | `[768, 1344]` |
| `video_length` | Number of frames to generate, snapped up to the next `17*n+5` the video VAE can decode (duration stays between 0 and 16 seconds) | 124 |
| `fps` | Frames per second (MiniMax-H3 generates at a fixed 24 fps) | 24 |
| `weight_dtype` | Model weight precision, use `torch.float16` for GPUs without bf16 support | `torch.bfloat16` |
| `prompt` | Positive prompt describing the content to generate | `"A red fox trotting..."` |
| `seed` | Random seed for reproducibility | 43 |
| `num_inference_steps` | Student NFE. Default PDD recipe uses 8 (not the teacher's 40) | 8 |
| `guidance_scale` | Guidance strength. The released checkpoint is guidance-distilled: keep it at 1 to run one forward pass per step with no CFG | 1 |
| `flow_shift` | Exponential sigma shift of the video schedule, `None` keeps the one of the checkpoint (12.0) | `None` |
| `audio_flow_shift` | Exponential sigma shift of the audio schedule, `None` keeps the one of the checkpoint (3.0) | `None` |
| `save_path` | Generated video save path | `samples/minimax-h3-videos-t2v` |

**GPU Memory Mode Description**:

| Mode | Description | VRAM Usage |
|------|------|---------|
| `model_full_load` | Load entire model to GPU | Highest |
| `model_full_load_and_qfloat8` | Full load + FP8 quantization | High |
| `model_cpu_offload` | Offload model to CPU after use | Medium |
| `model_cpu_offload_and_qfloat8` | CPU offload + FP8 quantization | Medium-Low |
| `model_group_offload` | Layer group offload between CPU/CUDA | Low |
| `sequential_cpu_offload` | Offload each layer individually (slowest) | Lowest |
| `text_encoder_offload` | Keep the Transformer on the GPU and offload the text encoder | Medium |
| `text_encoder_offload_and_qfloat8` | Keep the FP8 Transformer on the GPU and offload the text encoder | Medium-low |

> Single-GPU inference loads both the BF16 Transformer (about 62 GB) and Qwen3-VL (about 62 GB). On an 80 GB GPU, start with `model_cpu_offload` or `model_group_offload`.

### 4.2 Single GPU Inference

Edit `examples/minimax_h3/predict_t2v.py` according to your needs. For PDD inference, focus on these parameters:

```python
# Choose based on your GPU VRAM
GPU_memory_mode = "model_cpu_offload"
# Your actual model path
model_name = "models/Diffusion_Transformer/MiniMax-H3"
# PDD checkpoint directory or weights file; a directory prefers pdd_ema.safetensors. Rank / alpha / targets / grid are read from pdd_config.json
pdd_lora_path = "output_dir_minimax_h3_pdd_lora/checkpoint-3000"
# Must stay None when pdd_lora_path is set
lora_path = None
# Student NFE; 8 for the default N=32 / L=4 recipe. Left at 40, the script snaps to N / L
num_inference_steps = 8
# Write based on content to generate
prompt = "A red fox trotting through a snowy pine forest, snow crunching underfoot"
```

Run single GPU inference with:

```bash
python examples/minimax_h3/predict_t2v.py
```

`examples/minimax_h3/predict_i2v.py`, `examples/minimax_h3/predict_ref2va.py` and `examples/fastvideo/predict_t2v_minimax_h3.py` also accept `pdd_lora_path`. Match the backbone to the training run. Ref2VA requires a checkpoint trained with `--train_mode=ref2va`. For the six fixed image heads, see the [MiniMax-H3-Image guide](../minimax_h3_image/README_TRAIN_LORA.md).

### 4.3 Multi-GPU Parallel Inference

**Suitable for**: High-resolution generation, accelerated inference

#### Install Parallel Inference Dependencies

```bash
pip install xfuser yunchang
```

#### Configure Parallel Strategy

Edit `examples/minimax_h3/predict_t2v.py`:

```python
# Ensure ulysses_degree × ring_degree = number of GPUs
# For example, using 2 GPUs:
ulysses_degree = 2  # Head dimension parallelization
ring_degree = 1     # Sequence dimension parallelization
```

**Configuration Principles**:
- `ulysses_degree` must evenly divide the model's number of heads
- `ring_degree` splits on sequence dimension, affecting communication overhead; avoid using it when heads can be divided
- With `fsdp_dit = True` and `fsdp_text_encoder = True`, start with `model_full_load` or `model_full_load_and_qfloat8`. For CPU offload without quantization, choose `model_cpu_offload` or `sequential_cpu_offload`. FSDP manages the Transformer and text encoder shards. The pipeline offloads the video and audio VAEs separately.
- For a sharded FP8 Transformer, use `model_full_load_and_qfloat8` to keep the shards on the GPUs. `model_cpu_offload_and_qfloat8` does not enable FSDP CPU offload for those shards.
- Sequence parallel needs a working FlashAttention. Without it, run independent single-GPU jobs (`CUDA_VISIBLE_DEVICES=i`, `ulysses_degree = 1`, `ring_degree = 1`) instead

**Example Configurations**:

| GPU Count | ulysses_degree | ring_degree | Description |
|---------|---------------|-------------|------|
| 1 | 1 | 1 | Single GPU |
| 4 | 4 | 1 | Head parallelization |
| 8 | 2 | 4 | Hybrid parallelization |
| 8 | 8 | 1 | Head parallelization |

#### Run Multi-GPU Inference

```bash
torchrun --nproc_per_node=2 examples/minimax_h3/predict_t2v.py
```

## 5. Additional Resources

- **PDD paper**: https://arxiv.org/abs/2607.26004
- **MiniMax-H3 Official GitHub**: https://github.com/MiniMax-AI/MiniMax-H3
- **Official GitHub**: https://github.com/aigc-apps/VideoX-Fun
- **Base MiniMax-H3 LoRA training**: `scripts/minimax_h3/README_TRAIN_LORA.md`
- **MiniMax-H3 Fun control training**: `scripts/minimax_h3_fun/README_TRAIN.md`
