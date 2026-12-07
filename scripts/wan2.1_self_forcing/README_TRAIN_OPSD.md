# Wan2.1 Self-Forcing OPSD-V Training Guide

This document provides the complete workflow for **OPSD-V post-training** of the causal Wan2.1 Self-Forcing generator, including environment setup, data preparation, distributed training, and inference with the released or self-trained weights.

> **What is OPSD-V Post-Training?**
>
> OPSD-V is an **on-policy self-distillation** stage for a few-step causal video generator:
>
> 1. **Data preparation**: prepare a video dataset in the same format as `train_distill.py` (`metadata.json` + video files); training encodes clean latents with the Wan VAE and prompts with T5 on the fly.
> 2. **Train OPSD-V** (`train_opsd.py`): The student rolls out with its **own generated KV cache**, while an **EMA teacher** scores the same noisy latents and timesteps with a **cleaner GT-history cache**. Only a LoRA adapter and its EMA copy are trained; the base Self-Forcing generator is frozen.
>
> The trainer reuses `WanTransformer3DModel_SelfForcing`, `WanSelfForcingPipeline`, `ImageVideoDataset`, PEFT LoRA and `LORAFSDPEMA`, and follows the same data preparation as `train_distill.py`. **No critic, real-score model, second full transformer, or new inference pipeline is required.**

---

## Table of Contents
- [1. Environment Setup](#1-environment-setup)
- [2. Data Preparation](#2-data-preparation)
  - [2.1 Quick Test Dataset](#21-quick-test-dataset)
  - [2.2 Dataset Structure](#22-dataset-structure)
  - [2.3 metadata.json Format](#23-metadatajson-format)
  - [2.4 Relative vs Absolute Path Usage](#24-relative-vs-absolute-path-usage)
- [3. OPSD-V Training](#3-opsd-v-training)
  - [3.1 Download Pretrained Models](#31-download-pretrained-models)
  - [3.2 Quick Start (FSDP)](#32-quick-start-fsdp)
  - [3.3 Common Training Parameters](#33-common-training-parameters)
  - [3.4 Training Validation](#34-training-validation)
  - [3.5 Training with DeepSpeed-Zero-2](#35-training-with-deepspeed-zero-2)
  - [3.6 Training without DeepSpeed and FSDP](#36-training-without-deepspeed-and-fsdp)
  - [3.7 Multi-Node Distributed Training](#37-multi-node-distributed-training)
- [4. Inference Testing](#4-inference-testing)
  - [4.1 Inference Parameters](#41-inference-parameters)
  - [4.2 Text-to-Video (T2V) Inference](#42-text-to-video-t2v-inference)
  - [4.3 Multi-GPU Parallel Inference](#43-multi-gpu-parallel-inference)
- [5. Additional Resources](#5-additional-resources)

---

## 1. Environment Setup

**Method 1: Using requirements.txt**

```bash
pip install -r requirements.txt
```

**Method 2: Manual Installation**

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

When using Docker, please ensure that your machine has correctly installed GPU drivers and CUDA environment, then execute the following commands:

```bash
# pull image
docker pull mybigpai-public-registry.cn-beijing.cr.aliyuncs.com/easycv/torch_cuda:cogvideox_fun

# enter image
docker run -it -p 7860:7860 --network host --gpus all --security-opt seccomp:unconfined --shm-size 200g mybigpai-public-registry.cn-beijing.cr.aliyuncs.com/easycv/torch_cuda:cogvideox_fun
```

---

## 2. Data Preparation

OPSD-V reuses the same video dataset format as `train_distill.py`: a `metadata.json` annotation plus video files. During training the script encodes videos to clean latents with the Wan VAE and encodes prompts with T5 on the fly, so no extra precomputation step is required.

### 2.1 Quick Test Dataset

We provide a test dataset with several training samples.

```bash
# Download the official demo dataset
modelscope download --dataset PAI/X-Fun-Videos-Demo --local_dir ./datasets/X-Fun-Videos-Demo
```

### 2.2 Dataset Structure

```
📦 datasets/
├── 📂 my_dataset/
│   ├── 📂 train/
│   │   ├── 📄 video001.mp4
│   │   ├── 📄 video002.mp4
│   │   └── 📄 ...
│   └── 📄 metadata.json
```

### 2.3 metadata.json Format

**Relative-path format** (example):
```json
[
  {
    "file_path": "train/video001.mp4",
    "text": "A beautiful sunset over the ocean, golden hour lighting",
    "type": "video",
    "width": 1024,
    "height": 1024
  },
  {
    "file_path": "train/video002.mp4",
    "text": "A person walking through a forest, cinematic view",
    "type": "video",
    "width": 1328,
    "height": 1328
  }
]
```

**Absolute-path format**:
```json
[
  {
    "file_path": "/mnt/data/videos/sunset.mp4",
    "text": "A beautiful sunset over the ocean",
    "type": "video",
    "width": 1024,
    "height": 1024
  }
]
```

**Key fields**:
- `file_path`: video path (relative or absolute)
- `text`: video caption (English prompt)
- `type`: data type, fixed to `"video"`
- `width` / `height`: video width/height (**recommended** for bucket training; if omitted, they are read at training time, which may be slow on systems like OSS).
  - `scripts/process_json_add_width_and_height.py` can extract them from a JSON without `width`/`height`, for both images and videos.
  - Example: `python scripts/process_json_add_width_and_height.py --input_file datasets/X-Fun-Videos-Demo/metadata.json --output_file datasets/X-Fun-Videos-Demo/metadata_add_width_height.json`.

> 💡 The OPSD-V GT-history cache and window length depend directly on the latent frame count. The launcher's short-window setup (81 pixel frames / 21 latent frames) works with the demo dataset; to use the official long-video setup (`--opsd_loss_frames=180 --opsd_max_loss_frames=243 --opsd_loss_start_frame=21`), prepare longer videos (about 969 pixel frames) or lower `--opsd_loss_start_frame` accordingly.

### 2.4 Relative vs Absolute Path Usage

**Relative path**:

If dataset paths are relative, set:

```bash
export DATASET_NAME="datasets/X-Fun-Videos-Demo/"
export DATASET_META_NAME="datasets/X-Fun-Videos-Demo/metadata_add_width_height.json"
```

**Absolute path**:

If dataset paths are absolute, set:

```bash
export DATASET_NAME="datasets/X-Fun-Videos-Demo/"
export DATASET_META_NAME="/mnt/data/metadata_add_width_height.json"
```

> 💡 **Tip**: use relative paths for small local datasets; use absolute paths for external storage (NAS, OSS) or datasets shared across machines.

---

## 3. OPSD-V Training

Once the data is prepared as in Section 2, post-train the causal generator with OPSD-V.

For each training step the script:
1. Encodes the video batch to clean latents (GT) with the Wan VAE and encodes prompts with T5 on the fly.
2. Rolls out the student block by block with its **own generated KV cache**, using the configured few-step denoising schedule.
3. Runs the **EMA teacher** on the same noisy latents and timesteps with a **cleaner GT-history cache**, and matches the student to the teacher output with a flow (or `x0`) loss. Denoising transitions and cache updates are stop-gradient.

The teacher is a **second LoRA state in the same generator**, swapped in only for teacher forwards.

### 3.1 Download Pretrained Models

OPSD-V needs the Wan2.1-T2V-1.3B base model (config / VAE / text encoder), the Self-Forcing DMD generator (the frozen few-step base), and optionally the released OPSD-V LoRA for inference.

```bash
# Create model directory
mkdir -p models/Diffusion_Transformer

# Wan2.1 T2V base model (used by training and validation)
modelscope download --model Wan-AI/Wan2.1-T2V-1.3B --local_dir models/Diffusion_Transformer/Wan2.1-T2V-1.3B

# Self-Forcing DMD generator; train_opsd.sh reads checkpoints/self_forcing_dmd.pt
hf download gdhe17/Self-Forcing --local-dir models/Diffusion_Transformer/Self-Forcing

# Optional: released OPSD-V LoRA for inference
modelscope download --model MeiGen-AI/OPSD-V --include checkpoints/opsdv_self_forcing_lora.pt --local_dir models/Diffusion_Transformer/OPSD-V
```

`train_opsd.py` loads the `generator_ema` weights from `self_forcing_dmd.pt` as the OPSD-V base generator, matching the official `self_forcing_dmd_ema_as_generator.pt`. If your checkpoint lives elsewhere, change `SELF_FORCING_CKPT` in the launcher.

### 3.2 Quick Start (FSDP)

After downloading data according to **2.1 Quick Test Dataset** and downloading weights according to **3.1 Download Pretrained Models**, you can directly copy and run the quick start command.

We recommend using FSDP and DeepSpeed-Zero-2 for training. The launcher uses FSDP as the default backend.

The ready-to-use launcher is [scripts/wan2.1_self_forcing/train_opsd.sh](./train_opsd.sh):

```bash
export MODEL_NAME="models/Diffusion_Transformer/Wan2.1-T2V-1.3B/"
export DATASET_NAME="datasets/X-Fun-Videos-Demo/"
export DATASET_META_NAME="datasets/X-Fun-Videos-Demo/metadata_add_width_height.json"
export SELF_FORCING_CKPT="models/Diffusion_Transformer/Self-Forcing/checkpoints/self_forcing_dmd.pt"
NCCL_DEBUG=INFO

bash scripts/wan2.1_self_forcing/train_opsd.sh
```

The launcher uses FSDP and bf16 with the same sampling setup as `train_distill.sh` (bucket sampling with `--enable_bucket`, `640` training resolution, fixed `480×832` canvas, `video_sample_stride=2`, `81` pixel frames). 81 pixel frames map to 21 latent frames, so the launcher uses a short-window setup (`--opsd_loss_frames=21 --opsd_max_loss_frames=21 --opsd_loss_start_frame=0`). For the official long-video setup (`180` / `243` / `21`, see 3.3), prepare longer videos.

The full launcher command:

```bash
accelerate launch --mixed_precision="bf16" --use_fsdp --fsdp_auto_wrap_policy TRANSFORMER_BASED_WRAP \
    --fsdp_transformer_layer_cls_to_wrap=CasualWanAttentionBlock --fsdp_sharding_strategy "FULL_SHARD" \
    --fsdp_use_orig_params True --fsdp_backward_prefetch "BACKWARD_PRE" \
    --fsdp_cpu_ram_efficient_loading False scripts/wan2.1_self_forcing/train_opsd.py \
  --config_path="config/wan2.1/wan_civitai.yaml" \
  --pretrained_model_name_or_path=$MODEL_NAME \
  --transformer_path=$SELF_FORCING_CKPT \
  --train_data_dir=$DATASET_NAME \
  --train_data_meta=$DATASET_META_NAME \
  --image_sample_size=640 \
  --video_sample_size=640 \
  --token_sample_size=640 \
  --fix_sample_size 480 832 \
  --video_sample_stride=2 \
  --video_sample_n_frames=81 \
  --train_batch_size=1 \
  --video_repeat=1 \
  --gradient_accumulation_steps=1 \
  --dataloader_num_workers=8 \
  --num_train_epochs=100 \
  --checkpointing_steps=50 \
  --learning_rate=1.0e-5 \
  --lr_scheduler="constant_with_warmup" \
  --lr_warmup_steps=100 \
  --seed=42 \
  --output_dir="output_dir_wan2.1_self_forcing_opsd" \
  --gradient_checkpointing \
  --mixed_precision="bf16" \
  --gradient_reduce_dtype fp32 \
  --adam_weight_decay=0.0 \
  --adam_beta1=0.0 \
  --adam_beta2=0.999 \
  --adam_epsilon=1e-10 \
  --vae_mini_batch=1 \
  --max_grad_norm=10.0 \
  --enable_bucket \
  --denoising_step_indices_list 1000 750 500 250 \
  --use_kv_cache_training \
  --num_frame_per_block=3 \
  --context_noise=0 \
  --shift=5.0 \
  --save_state \
  --local_attn_size=12 \
  --sink_size=3 \
  --rank=256 \
  --network_alpha=256 \
  --lora_dropout=0.0 \
  --target_name="q,k,v,o,ffn.0,ffn.2" \
  --use_ema \
  --ema_decay=0.9999 \
  --ema_start_step=0 \
  --opsd_loss_type=flow \
  --opsd_loss_frames=21 \
  --opsd_max_loss_frames=21 \
  --opsd_loss_start_frame=0 \
  --opsd_loss_step_mode=all \
  --opsd_backward_per_chunk \
  --opsd_use_gt_first_chunk \
  --opsd_use_relative_sink \
  --opsd_teacher_context_mode=gt_kv \
  --opsd_student_context_mode=generated_kv \
  --opsd_teacher_trajectory_mode=student \
  --low_vram
```

> 💡 Data preparation matches `train_distill.py`: the dataset, bucket sampler and collate function reuse its data path (`--enable_bucket`, `--token_sample_size`, and the `--use_kv_cache_training` latent-frame alignment), and the trainer calls the Wan VAE and T5 online, with `--train_data_dir` / `--train_data_meta` pointing at the video folder and `metadata*.json`.

> 💡 FSDP saves its own LoRA EMA shards through the registered save/load hooks, so exact resume works the same way as DeepSpeed-Zero-2.

### 3.3 Common Training Parameters

| Parameter | Description | Example Value |
|-----------|-------------|---------------|
| `--pretrained_model_name_or_path` | Base model used to initialize the causal generator and config | `models/Diffusion_Transformer/Wan2.1-T2V-1.3B` |
| `--config_path` | Model config YAML | `config/wan2.1/wan_civitai.yaml` |
| `--train_data_dir` | Training data folder; root of relative `file_path` entries | `datasets/X-Fun-Videos-Demo/` |
| `--transformer_path` | Self-Forcing DMD checkpoint; its `generator_ema` (or `generator`) weights initialize the frozen base generator | `models/Diffusion_Transformer/Self-Forcing/checkpoints/self_forcing_dmd.pt` |
| `--train_data_meta` | Training annotation JSON | `datasets/X-Fun-Videos-Demo/metadata_add_width_height.json` |
| `--image_sample_size` | Maximum image training resolution | 640 |
| `--video_sample_size` | Maximum video training resolution | 640 |
| `--fix_sample_size` | Fixed training / validation canvas `[height, width]`; required by OPSD-V | `480 832` |
| `--video_sample_stride` | Video sampling stride | 2 |
| `--video_sample_n_frames` | Number of video frames to sample | 81 |
| `--video_repeat` | Video sample repeat count | 1 |
| `--token_sample_size` | Token sample size | 640 |
| `--enable_bucket` | Enable bucket training, no cropping, group by resolution | - |
| `--random_hw_adapt` | Auto-scale images/videos to random sizes in `[min_size, max_size]` range | - |
| `--training_with_video_token_length` | Train based on token length, supports arbitrary resolutions | - |
| `--use_kv_cache_training` | Use KV cache block-by-block training (matches original Self-Forcing); required by OPSD-V | enabled |
| `--train_batch_size` | Per-GPU batch size | 1 |
| `--gradient_accumulation_steps` | Gradient accumulation steps | 1 |
| `--dataloader_num_workers` | DataLoader workers | 8 |
| `--num_train_epochs` | Number of training epochs | 100 |
| `--max_train_steps` | Optional hard cap on optimizer steps | `None` |
| `--checkpointing_steps` | Save checkpoint every N steps (no retention limit) | 50 |
| `--learning_rate` | Initial learning rate | 1e-05 |
| `--lr_scheduler` | LR scheduler type | `constant_with_warmup` |
| `--lr_warmup_steps` | LR warmup steps | 100 |
| `--seed` | Random seed | 42 |
| `--output_dir` | Output directory | `output_dir_wan2.1_self_forcing_opsd` |
| `--gradient_checkpointing` | Enable gradient checkpointing | - |
| `--mixed_precision` | `fp16` / `bf16` | `bf16` |
| `--adam_beta1` / `--adam_beta2` | AdamW betas | 0.0 / 0.999 |
| `--adam_weight_decay` | AdamW weight decay | 0.0 |
| `--adam_epsilon` | AdamW epsilon | 1e-10 |
| `--max_grad_norm` | Gradient clipping threshold | 10.0 |
| `--vae_mini_batch` | Mini-batch size for VAE encoding | 1 |
| `--tokenizer_max_length` | Maximum tokenizer length | 512 |
| `--low_vram` | Swap the VAE / text encoder between CPU and GPU to save memory | enabled |
| `--resume_from_checkpoint` | Resume path or `"latest"` | None |

**LoRA / EMA parameters:**

| Parameter | Description | Example Value |
|-----------|-------------|---------------|
| `--rank` | LoRA rank | 256 |
| `--network_alpha` | LoRA alpha | 256 |
| `--lora_dropout` | LoRA dropout | 0.0 |
| `--target_name` | Comma-separated target module suffixes | `q,k,v,o,ffn.0,ffn.2` |
| `--use_ema` / `--no_use_ema` | Train and use the EMA teacher | `--use_ema` |
| `--ema_decay` | Teacher EMA decay | 0.9999 |
| `--ema_start_step` | Start the EMA teacher at this optimization step; before then the teacher falls back to the student | 0 |

**OPSD-V parameters** (defaults match the official long-video setting; the provided launcher overrides the window to 21 for 81-frame demo data):

| Parameter | Description | Example Value |
|-----------|-------------|---------------|
| `--opsd_loss_type` | `flow` or `x0` matching | `flow` |
| `--opsd_loss_frames` | Latent frames in the sampled OPSD window | 180 |
| `--opsd_max_loss_frames` | Maximum latent frames available to the window; `0` uses all GT frames | 243 |
| `--opsd_loss_start_frame` | Skip loss before this window-relative frame | 21 |
| `--opsd_loss_step_mode` | `all`, `prefix`, or `single` | `all` |
| `--opsd_loss_flag` | Selected step for `prefix` / `single`; `-1` samples it | -1 |
| `--opsd_shared_flag_per_window` | Share the sampled step flag across the whole window | on |
| `--opsd_window_start_override` | Fixed start frame of the OPSD window; `-1` samples it | 0 |
| `--opsd_backward_per_chunk` | Backward each selected loss term immediately to reduce activation memory; required with mixed-precision FSDP and gradient checkpointing | on |
| `--opsd_use_gt_first_chunk` | Prime both caches with the first GT chunk | on |
| `--opsd_use_relative_sink` | Re-apply RoPE to the captured first-chunk sink at history-relative frame positions | on |
| `--opsd_teacher_context_mode` | `gt_kv` replaces older teacher history with GT | `gt_kv` |
| `--opsd_student_context_mode` | Student context mode (`generated_kv` only) | `generated_kv` |
| `--opsd_teacher_trajectory_mode` | Teacher follows `student` or its own `teacher` trajectory | `student` |
| `--local_attn_size` | Local attention window in latent frames; `-1` is global | 12 |
| `--sink_size` | Persistent sink size in latent frames | 3 |
| `--shift` | Shift for `FlowMatchEulerDiscreteScheduler` | 5.0 |
| `--num_frame_per_block` | Number of frames per causal block | 3 |
| `--independent_first_frame` | First frame is independent; OPSD training requires `num_frame_per_block=1` | - |
| `--denoising_step_indices_list` | Few-step denoising schedule used during rollout | `1000 750 500 250` |
| `--train_sampling_steps` | Training sampling steps | 1000 |
| `--context_noise` | Context noise level (matches downstream inference config) | 0 |

> 💡 `--opsd_student_context_mode=generated_kv` is the supported student context mode. `--opsd_use_relative_sink` captures the first GT chunk's pre-RoPE sink K/V and re-applies RoPE at a history-relative frame offset, matching the official OPSD-V inference cache policy. The local window must fit both the sink and the current block. For inference with a sink larger than one frame, set `independent_first_frame=False`. The optional upstream future-GT teacher context is not exposed as a separate mode in this integration.

### 3.4 Training Validation

**Validation Parameters (Optional)**:

| Parameter | Description | Example |
|-----------|-------------|---------|
| `--validation_steps` | Run validation every N steps (requires `--validation_prompts`) | 500 |
| `--validation_epochs` | Run validation every N epochs (requires `--validation_prompts`) | 500 |
| `--validation_prompts` | Prompts used for validation video generation | English prompt |
| `--video_sample_size` | Validation sample size | 640 |
| `--video_sample_n_frames` | Number of frames for validation videos | 81 |
| `--fix_sample_size` | Fixed `[height, width]` used during validation | `480 832` |

Validation reuses `WanSelfForcingPipeline` and the OPSD-V cache policy (relative sink) selected by `--opsd_use_relative_sink`.

### 3.5 Training with DeepSpeed-Zero-2

Besides FSDP, DeepSpeed-Zero-2 is also supported (this is the backend used by `train_distill.sh`).

```bash
export MODEL_NAME="models/Diffusion_Transformer/Wan2.1-T2V-1.3B/"
export DATASET_NAME="datasets/X-Fun-Videos-Demo/"
export SELF_FORCING_CKPT="models/Diffusion_Transformer/Self-Forcing/checkpoints/self_forcing_dmd.pt"
export DATASET_META_NAME="datasets/X-Fun-Videos-Demo/metadata_add_width_height.json"
# NCCL_IB_DISABLE=1 and NCCL_P2P_DISABLE=1 are used in multi nodes without RDMA.
# export NCCL_IB_DISABLE=1
# export NCCL_P2P_DISABLE=1
NCCL_DEBUG=INFO

accelerate launch --use_deepspeed --deepspeed_config_file config/zero_stage2_config.json --deepspeed_multinode_launcher standard --mixed_precision="bf16" scripts/wan2.1_self_forcing/train_opsd.py \
  --config_path="config/wan2.1/wan_civitai.yaml" \
  --pretrained_model_name_or_path=$MODEL_NAME \
  --transformer_path=$SELF_FORCING_CKPT \
  --train_data_dir=$DATASET_NAME \
  --train_data_meta=$DATASET_META_NAME \
  --image_sample_size=640 \
  --video_sample_size=640 \
  --token_sample_size=640 \
  --fix_sample_size 480 832 \
  --video_sample_stride=2 \
  --video_sample_n_frames=81 \
  --train_batch_size=1 \
  --video_repeat=1 \
  --gradient_accumulation_steps=1 \
  --dataloader_num_workers=8 \
  --num_train_epochs=100 \
  --checkpointing_steps=50 \
  --learning_rate=1.0e-5 \
  --lr_scheduler="constant_with_warmup" \
  --lr_warmup_steps=100 \
  --seed=42 \
  --output_dir="output_dir_wan2.1_self_forcing_opsd" \
  --gradient_checkpointing \
  --mixed_precision="bf16" \
  --gradient_reduce_dtype fp32 \
  --adam_weight_decay=0.0 \
  --adam_beta1=0.0 \
  --adam_beta2=0.999 \
  --adam_epsilon=1e-10 \
  --vae_mini_batch=1 \
  --max_grad_norm=10.0 \
  --enable_bucket \
  --denoising_step_indices_list 1000 750 500 250 \
  --use_kv_cache_training \
  --num_frame_per_block=3 \
  --context_noise=0 \
  --shift=5.0 \
  --save_state \
  --local_attn_size=12 \
  --sink_size=3 \
  --rank=256 \
  --network_alpha=256 \
  --lora_dropout=0.0 \
  --target_name="q,k,v,o,ffn.0,ffn.2" \
  --use_ema \
  --ema_decay=0.9999 \
  --ema_start_step=0 \
  --opsd_loss_type=flow \
  --opsd_loss_frames=21 \
  --opsd_max_loss_frames=21 \
  --opsd_loss_start_frame=0 \
  --opsd_loss_step_mode=all \
  --opsd_backward_per_chunk \
  --opsd_use_gt_first_chunk \
  --opsd_use_relative_sink \
  --opsd_teacher_context_mode=gt_kv \
  --opsd_student_context_mode=generated_kv \
  --opsd_teacher_trajectory_mode=student \
  --low_vram
```

### 3.6 Training without DeepSpeed and FSDP

**This approach is not recommended because there is no memory-saving backend, which can easily cause out-of-memory errors**. We only provide the training shell for reference.

```bash
export MODEL_NAME="models/Diffusion_Transformer/Wan2.1-T2V-1.3B/"
export DATASET_NAME="datasets/X-Fun-Videos-Demo/"
export SELF_FORCING_CKPT="models/Diffusion_Transformer/Self-Forcing/checkpoints/self_forcing_dmd.pt"
export DATASET_META_NAME="datasets/X-Fun-Videos-Demo/metadata_add_width_height.json"
# NCCL_IB_DISABLE=1 and NCCL_P2P_DISABLE=1 are used in multi nodes without RDMA.
# export NCCL_IB_DISABLE=1
# export NCCL_P2P_DISABLE=1
NCCL_DEBUG=INFO

accelerate launch --mixed_precision="bf16" scripts/wan2.1_self_forcing/train_opsd.py \
  --config_path="config/wan2.1/wan_civitai.yaml" \
  --pretrained_model_name_or_path=$MODEL_NAME \
  --transformer_path=$SELF_FORCING_CKPT \
  --train_data_dir=$DATASET_NAME \
  --train_data_meta=$DATASET_META_NAME \
  --image_sample_size=640 \
  --video_sample_size=640 \
  --token_sample_size=640 \
  --fix_sample_size 480 832 \
  --video_sample_stride=2 \
  --video_sample_n_frames=81 \
  --train_batch_size=1 \
  --video_repeat=1 \
  --gradient_accumulation_steps=1 \
  --dataloader_num_workers=8 \
  --num_train_epochs=100 \
  --checkpointing_steps=50 \
  --learning_rate=1.0e-5 \
  --lr_scheduler="constant_with_warmup" \
  --lr_warmup_steps=100 \
  --seed=42 \
  --output_dir="output_dir_wan2.1_self_forcing_opsd" \
  --gradient_checkpointing \
  --mixed_precision="bf16" \
  --gradient_reduce_dtype fp32 \
  --adam_weight_decay=0.0 \
  --adam_beta1=0.0 \
  --adam_beta2=0.999 \
  --adam_epsilon=1e-10 \
  --vae_mini_batch=1 \
  --max_grad_norm=10.0 \
  --enable_bucket \
  --denoising_step_indices_list 1000 750 500 250 \
  --use_kv_cache_training \
  --num_frame_per_block=3 \
  --context_noise=0 \
  --shift=5.0 \
  --save_state \
  --local_attn_size=12 \
  --sink_size=3 \
  --rank=256 \
  --network_alpha=256 \
  --lora_dropout=0.0 \
  --target_name="q,k,v,o,ffn.0,ffn.2" \
  --use_ema \
  --ema_decay=0.9999 \
  --ema_start_step=0 \
  --opsd_loss_type=flow \
  --opsd_loss_frames=21 \
  --opsd_max_loss_frames=21 \
  --opsd_loss_start_frame=0 \
  --opsd_loss_step_mode=all \
  --opsd_backward_per_chunk \
  --opsd_use_gt_first_chunk \
  --opsd_use_relative_sink \
  --opsd_teacher_context_mode=gt_kv \
  --opsd_student_context_mode=generated_kv \
  --opsd_teacher_trajectory_mode=student \
  --low_vram
```

### 3.7 Multi-Node Distributed Training

**Suitable for**: Ultra-large-scale datasets, faster training speed

#### 3.7.1 Environment Configuration

Assuming 2 machines, each with 8 GPUs:

**Machine 0 (Master)**:

```bash
export MODEL_NAME="models/Diffusion_Transformer/Wan2.1-T2V-1.3B/"
export DATASET_NAME="datasets/X-Fun-Videos-Demo/"
export SELF_FORCING_CKPT="models/Diffusion_Transformer/Self-Forcing/checkpoints/self_forcing_dmd.pt"
export DATASET_META_NAME="datasets/X-Fun-Videos-Demo/metadata_add_width_height.json"
export MASTER_ADDR="192.168.1.100"  # Master machine IP
export MASTER_PORT=10086
export WORLD_SIZE=2                  # Total number of machines
export NUM_PROCESS=16                # Total processes = machines × 8
export RANK=0                        # Rank of this machine (0 or 1)
# NCCL_IB_DISABLE=1 and NCCL_P2P_DISABLE=1 are used in multi nodes without RDMA.
# export NCCL_IB_DISABLE=1
# export NCCL_P2P_DISABLE=1
NCCL_DEBUG=INFO

accelerate launch --mixed_precision="bf16" --main_process_ip=$MASTER_ADDR --main_process_port=$MASTER_PORT --num_machines=$WORLD_SIZE --num_processes=$NUM_PROCESS --machine_rank=$RANK --use_fsdp --fsdp_auto_wrap_policy TRANSFORMER_BASED_WRAP --fsdp_transformer_layer_cls_to_wrap=CasualWanAttentionBlock --fsdp_sharding_strategy "FULL_SHARD" --fsdp_use_orig_params True --fsdp_backward_prefetch "BACKWARD_PRE" --fsdp_cpu_ram_efficient_loading False scripts/wan2.1_self_forcing/train_opsd.py \
  --config_path="config/wan2.1/wan_civitai.yaml" \
  --pretrained_model_name_or_path=$MODEL_NAME \
  --transformer_path=$SELF_FORCING_CKPT \
  --train_data_dir=$DATASET_NAME \
  --train_data_meta=$DATASET_META_NAME \
  --image_sample_size=640 \
  --video_sample_size=640 \
  --token_sample_size=640 \
  --fix_sample_size 480 832 \
  --video_sample_stride=2 \
  --video_sample_n_frames=81 \
  --train_batch_size=1 \
  --video_repeat=1 \
  --gradient_accumulation_steps=1 \
  --dataloader_num_workers=8 \
  --num_train_epochs=100 \
  --checkpointing_steps=50 \
  --learning_rate=1.0e-5 \
  --lr_scheduler="constant_with_warmup" \
  --lr_warmup_steps=100 \
  --seed=42 \
  --output_dir="output_dir_wan2.1_self_forcing_opsd" \
  --gradient_checkpointing \
  --mixed_precision="bf16" \
  --gradient_reduce_dtype fp32 \
  --adam_weight_decay=0.0 \
  --adam_beta1=0.0 \
  --adam_beta2=0.999 \
  --adam_epsilon=1e-10 \
  --vae_mini_batch=1 \
  --max_grad_norm=10.0 \
  --enable_bucket \
  --denoising_step_indices_list 1000 750 500 250 \
  --use_kv_cache_training \
  --num_frame_per_block=3 \
  --context_noise=0 \
  --shift=5.0 \
  --save_state \
  --local_attn_size=12 \
  --sink_size=3 \
  --rank=256 \
  --network_alpha=256 \
  --lora_dropout=0.0 \
  --target_name="q,k,v,o,ffn.0,ffn.2" \
  --use_ema \
  --ema_decay=0.9999 \
  --ema_start_step=0 \
  --opsd_loss_type=flow \
  --opsd_loss_frames=21 \
  --opsd_max_loss_frames=21 \
  --opsd_loss_start_frame=0 \
  --opsd_loss_step_mode=all \
  --opsd_backward_per_chunk \
  --opsd_use_gt_first_chunk \
  --opsd_use_relative_sink \
  --opsd_teacher_context_mode=gt_kv \
  --opsd_student_context_mode=generated_kv \
  --opsd_teacher_trajectory_mode=student \
  --low_vram
```

**Machine 1 (Worker)**:
```bash
export MODEL_NAME="models/Diffusion_Transformer/Wan2.1-T2V-1.3B/"
export DATASET_NAME="datasets/X-Fun-Videos-Demo/"
export SELF_FORCING_CKPT="models/Diffusion_Transformer/Self-Forcing/checkpoints/self_forcing_dmd.pt"
export DATASET_META_NAME="datasets/X-Fun-Videos-Demo/metadata_add_width_height.json"
export MASTER_ADDR="192.168.1.100"  # Same as Master
export MASTER_PORT=10086
export WORLD_SIZE=2
export NUM_PROCESS=16
export RANK=1  # Note this is 1
# NCCL_IB_DISABLE=1 and NCCL_P2P_DISABLE=1 are used in multi nodes without RDMA.
# export NCCL_IB_DISABLE=1
# export NCCL_P2P_DISABLE=1
NCCL_DEBUG=INFO

# Use the same accelerate launch command as Machine 0
```

#### 3.7.2 Multi-Node Training Notes

- **Network Requirements**:
   - RDMA/InfiniBand recommended (high performance)
   - Without RDMA, add environment variables:
     ```bash
     export NCCL_IB_DISABLE=1
     export NCCL_P2P_DISABLE=1
     ```

- **Data Synchronization**: All machines must be able to access the same data paths (NFS/shared storage)

- **Checkpoints**: Checkpoints are kept without a count limit. Add `--resume_from_checkpoint="latest"` when resuming.

---

## 4. Inference Testing

Each `output_dir_wan2.1_self_forcing_opsd/checkpoint-{N}/` contains:

| File | Description |
|------|-------------|
| `lora_diffusion_pytorch_model.safetensors` | Trainable LoRA in PEFT format (drop-in for `lora_path` in `predict_t2v_opsd.py`) |
| `lora_diffusion_pytorch_model_compatible_with_comfyui.safetensors` | Same LoRA converted to Kohya / ComfyUI format |
| `lora_diffusion_pytorch_model_ema.safetensors` | EMA teacher LoRA in PEFT format |
| `lora_diffusion_pytorch_model_ema_compatible_with_comfyui.safetensors` | EMA teacher LoRA in Kohya / ComfyUI format |
| LoRA EMA shards | Per-rank EMA state needed for exact resume |
| Accelerator state | Optimizer / scheduler / scaler state (`--resume_from_checkpoint=latest`) |
| `training_progress.json` | Global step / epoch marker |

The released OPSD-V checkpoint (`opsdv_self_forcing_lora.pt`) stores `generator_lora` plus an optional `generator_ema` branch; `predict_t2v_opsd.py` uses the non-EMA `generator_lora` branch by default (`use_lora_ema=False`).

### 4.1 Inference Parameters

**Key Parameter Descriptions**:

| Parameter | Description | Example Value |
|------|------|-------|
| `GPU_memory_mode` | GPU memory mode, see options below | `model_full_load` |
| `ulysses_degree` | Ulysses parallelism degree for multi-GPU inference | 1 |
| `ring_degree` | Ring parallelism degree for multi-GPU inference | 1 |
| `fsdp_dit` | Use FSDP for Transformer during multi-GPU inference to save memory | `False` |
| `fsdp_text_encoder` | Use FSDP for text encoder during multi-GPU inference | `True` |
| `compile_dit` | Compile Transformer for faster inference (effective at fixed resolution) | `False` |
| `model_name` | Model path | `models/Diffusion_Transformer/Wan2.1-T2V-1.3B` |
| `sampler_name` | Sampler type: `Flow`, `Flow_Unipc`, `Flow_DPM++` | `Flow` |
| `transformer_path` | Self-Forcing DMD base generator (`generator_ema` is loaded) | `"models/Diffusion_Transformer/Self-Forcing/checkpoints/self_forcing_dmd.pt"` |
| `vae_path` | Trained VAE weight path | `None` |
| `lora_path` | OPSD-V LoRA path (released or self-trained) | `models/Diffusion_Transformer/OPSD-V/checkpoints/opsdv_self_forcing_lora.pt` |
| `use_lora_ema` | Use the `generator_ema` branch instead of `generator_lora` | `False` |
| `sample_size` | Generated video resolution `[height, width]` | `[480, 832]` |
| `video_length` | Number of pixel frames | 81 |
| `fps` | Frames per second | `16` |
| `weight_dtype` | Model weight dtype, use `torch.float16` for GPUs that don't support bf16 | `torch.bfloat16` |
| `num_frame_per_block` | Number of frames to generate per block (1 for standard causal, higher for faster but more memory) | 3 |
| `local_attn_size` | Local attention window size (-1 for global attention) | 12 |
| `sink_size` | Persistent sink size for OPSD-V relative-sink attention | 3 |
| `use_relative_sink` | Re-RoPE the captured first-chunk sink at history-relative frame positions | `True` |
| `independent_first_frame` | Whether first frame is generated independently | `False` |
| `context_noise` | Context noise level for generation | 0.0 |
| `prompt` | Positive prompt describing what to generate | `"A stylish woman walks down a Tokyo street..."` |
| `negative_prompt` | Negative prompt to avoid certain content | Chinese negative prompt |
| `guidance_scale` | Guidance strength (distillation models typically use 1.0) | 1.0 |
| `seed` | Random seed | 43 |
| `num_inference_steps` | Number of inference steps (typically 4 for distillation models) | 4 |
| `shift` | Scheduler shift | 5 |
| `stochastic_sampling` | Enable stochastic sampling | `True` |
| `lora_weight` | LoRA weight strength | 1.0 |
| `save_path` | Path to save generated videos | `samples/wan-videos-self-forcing-opsd-t2v` |

**GPU Memory Mode Descriptions**:

| Mode | Description | Memory Usage |
|------|------|---------|
| `model_full_load` | Entire model loaded to GPU | Highest |
| `model_full_load_and_qfloat8` | Full load + FP8 quantization | High |
| `model_cpu_offload` | Offload model to CPU after use | Medium |
| `model_cpu_offload_and_qfloat8` | CPU offload + FP8 quantization | Medium-Low |
| `model_group_offload` | Layer groups switch between CPU/CUDA | Low |
| `sequential_cpu_offload` | Layer-by-layer offload (slowest) | Lowest |

### 4.2 Text-to-Video (T2V) Inference

Run single GPU inference with the released OPSD-V weights:

```bash
python examples/wan2.1_self_forcing/predict_t2v_opsd.py
```

The script loads `self_forcing_dmd.pt` (`generator_ema`) as the base generator and `opsdv_self_forcing_lora.pt` as the OPSD-V LoRA, with `local_attn_size=12`, `sink_size=3`, and relative sink enabled.

Edit `examples/wan2.1_self_forcing/predict_t2v_opsd.py` according to your needs. For first-time inference, focus on the following key parameters. For other parameters, please refer to the inference parameter descriptions above.

```python
# Choose based on GPU memory
GPU_memory_mode = "model_full_load"
# Your actual model path
model_name = "models/Diffusion_Transformer/Wan2.1-T2V-1.3B"
# Self-Forcing DMD base generator
transformer_path = "models/Diffusion_Transformer/Self-Forcing/checkpoints/self_forcing_dmd.pt"
# Released or self-trained OPSD-V LoRA
lora_path = "models/Diffusion_Transformer/OPSD-V/checkpoints/opsdv_self_forcing_lora.pt"
# Distillation models typically use 4 steps
num_inference_steps = 4
# Distillation models guidance_scale is typically 1.0
guidance_scale = 1.0

# OPSD-V causal inference config
num_frame_per_block = 3
local_attn_size = 12
sink_size = 3
use_relative_sink = True
independent_first_frame = False
context_noise = 0.0

# Write according to your generated content
prompt = "A stylish woman walks down a Tokyo street filled with warm glowing neon and animated city signage."
# ...
```

> 💡 To use a self-trained LoRA, point `lora_path` at `output_dir_wan2.1_self_forcing_opsd/checkpoint-500/lora_diffusion_pytorch_model.safetensors`. For the official long-video setting, set `video_length = 969` (243 latent frames). Self-trained checkpoints also provide `lora_diffusion_pytorch_model_ema_compatible_with_comfyui.safetensors`, which existing `predict_t2v*.py` scripts can load through their `lora_path` argument.

### 4.3 Multi-GPU Parallel Inference

**Suitable for**: High-resolution generation, accelerated inference

#### Install Parallel Inference Dependencies

```bash
pip install xfuser==0.4.2 yunchang==0.6.2
```

#### Configure Parallel Strategy

Edit `examples/wan2.1_self_forcing/predict_t2v_opsd.py`:

```python
# Ensure ulysses_degree × ring_degree = number of GPUs used
# For example, using 2 GPUs:
ulysses_degree = 2  # Head dimension parallelism
ring_degree = 1     # Sequence dimension parallelism
```

**Configuration Principles**:
- The model's head count must be divisible by `ulysses_degree`
- `ring_degree` splits on the sequence dimension, which affects communication overhead. Try to avoid using it when heads are evenly divisible.

**Configuration Examples**:

| GPU Count | ulysses_degree | ring_degree | Description |
|---------|---------------|-------------|------|
| 1 | 1 | 1 | Single GPU |
| 4 | 4 | 1 | Head parallelism |
| 8 | 2 | 4 | Hybrid parallelism |
| 8 | 4 | 2 | Hybrid parallelism |

#### Run Multi-GPU Inference

```bash
torchrun --nproc-per-node=2 examples/wan2.1_self_forcing/predict_t2v_opsd.py
```

---

## 5. Additional Resources

- **Official GitHub (VideoX-Fun)**: https://github.com/aigc-apps/VideoX-Fun
- **Self-Forcing**: https://github.com/guandeh17/Self-Forcing
- **OPSD-V**: https://github.com/MeiGen-AI/opsd-v
- **Released OPSD-V weights**: https://modelscope.cn/models/MeiGen-AI/OPSD-V
- **ODE regression guide**: [README_TRAIN_ODE.md](./README_TRAIN_ODE.md)
- **Self-Forcing distillation guide**: [README_TRAIN_DISTILL.md](./README_TRAIN_DISTILL.md)
