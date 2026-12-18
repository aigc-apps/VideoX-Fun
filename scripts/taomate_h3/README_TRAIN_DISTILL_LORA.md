# TaoMate-H3 Streaming DMD LoRA Training

[简体中文](README_TRAIN_DISTILL_LORA_zh-CN.md)

This directory trains an experimental video-and-audio **DMD** (distribution-matching distillation) LoRA for the
TaoMate-H3 *streaming* inference geometry. Three components take part: a trainable **generator** LoRA (EMA-averaged),
a trainable **fake-score** (critic) LoRA on a second frozen copy of the base, and a frozen **real-score** teacher
whose x0 estimate is the distillation target. The output is a kohya-format LoRA usable by the repository's
`merge_lora` inference path (`examples/taomate_h3/predict_t2av_streaming.py`).

The DMD recipe mirrors `scripts/wan2.1_causal_forcing/train_causal_dmd.py`; the streaming contract is the one
`MiniMaxH3StreamingPipeline` runs at inference. The defaults below are this implementation's configuration — they
are **not** a claim that the official training recipe or released adapter has been reproduced, and full end-to-end
training with the 33B model remains to be verified.

---

## Table of Contents
- [1. Environment Configuration](#1-environment-configuration)
- [2. Data Preparation](#2-data-preparation)
  - [2.1 Quick Test Dataset](#21-quick-test-dataset)
  - [2.2 Dataset Structure](#22-dataset-structure)
  - [2.3 metadata.json Format](#23-metadatajson-format)
- [3. DMD LoRA Training](#3-dmd-lora-training)
  - [3.1 Download Pretrained Model](#31-download-pretrained-model)
  - [3.2 Quick Start (FSDP)](#32-quick-start-fsdp)
  - [3.3 DMD Training Parameters](#33-dmd-training-parameters)
  - [3.4 Training Validation](#34-training-validation)
  - [3.5 Checkpoint Layout and Resume](#35-checkpoint-layout-and-resume)
  - [3.6 Training with DeepSpeed-Zero-3](#36-training-with-deepspeed-zero-3)
  - [3.7 Multi-Machine Distributed Training](#37-multi-machine-distributed-training)
- [4. Inference Testing](#4-inference-testing)
  - [4.1 Inference Parameters](#41-inference-parameters)
  - [4.2 Streaming Inference](#42-streaming-inference)
- [5. Additional Resources](#5-additional-resources)

---

## 1. Environment Configuration

**Method 1: Using requirements.txt**

```bash
pip install -r requirements.txt
pip install "peft>=0.17.0"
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

Install FFmpeg for video output, and a torchaudio build matching your PyTorch so audio preprocessing stays aligned
with inference (the dataset otherwise warns and falls back to librosa). Accelerate must support
`--fsdp_use_orig_params`; the launcher selects FSDP1, which older Accelerate releases use by default.

This is a large distributed workload: the generator, critic and teacher **each** load a 33B transformer. The
trainable models keep FP32 master weights with BF16 mixed-precision forward passes and FP32 gradient reduction
(`--gradient_reduce_dtype=fp32`). FSDP `FULL_SHARD` shards the three replicas while LoRA keeps the trainable
parameter count small. Allow substantial GPU memory, CPU memory, shared checkpoint storage and model-loading time;
the eight-GPU command below is an example, not a minimum or a measured memory guarantee.

---

## 2. Data Preparation

### 2.1 Quick Test Dataset

The official audio-visual demo dataset is the reference for the annotation format and the source of example captions:

```bash
# Download official demo dataset
modelscope download --dataset PAI/X-Fun-Videos-Audios-Demo --local_dir ./datasets/X-Fun-Videos-Audios-Demo
```

> ⚠️ **The demo clips cannot feed this trainer directly.** The streaming contract pins every request to exactly
> **124 frames** at 24 fps (`TAOMATE_H3_REQUEST_FRAMES`), and the dataset skips any clip that yields fewer sampled
> frames. The demo clips are **121 frames** — 3 frames short — so prepare your own clips of **at least 124 frames
> at 24 ± 0.5 fps** with paired audio (see **2.3**).

### 2.2 Dataset Structure

```
📦 datasets/
├── 📂 my_dataset/
│   ├── 📂 train/
│   │   ├── 📄 video001.mp4
│   │   ├── 📄 video002.mp4
│   │   └── 📄 ...
│   ├── 📂 wav/
│   │   ├── 📄 audio001.wav
│   │   ├── 📄 audio002.wav
│   │   └── 📄 ...
│   └── 📄 metadata_add_width_height.json
```

### 2.3 metadata.json Format

> ⚠️ **Important**: this trainer reads paired video/audio rows through `VideoSpeechDataset`, so every record
> **must provide the `audio_path` field**. The waveform is kept stereo (mono is upmixed) and resampled to the audio
> VAE's sample rate (32 kHz) over the `num_frames / fps` span the audio latent grid keys off.

**Relative Path Format** (paths resolve against `DATASET_NAME`; absolute paths are also accepted):

```json
[
  {
    "file_path": "train/video001.mp4",
    "audio_path": "wav/audio001.wav",
    "text": "A person speaks to the camera.",
    "type": "video",
    "width": 1280,
    "height": 720
  }
]
```

Each sample needs a readable video of **at least 124 frames** at 24 ± 0.5 fps (default stride 1), a paired audio
file covering the sampled request, a `text` field and `"type": "video"`. The canvas `--fix_sample_size 864 480` is
`height width`; both edges must be divisible by 32 and the short edge must be one of
`TAOMATE_H3_SUPPORTED_SHORT_EDGES` (320 / 480 / 768 / 1088).

Add the `width` / `height` fields to your own annotation with the shipped helper so bucketing does not decode media:

```bash
python scripts/process_json_add_width_and_height.py --input_file datasets/my_dataset/metadata.json --output_file datasets/my_dataset/metadata_add_width_height.json
```

Set the dataset paths before launching training:

```bash
export DATASET_NAME="datasets/my_dataset"
export DATASET_META_NAME="datasets/my_dataset/metadata_add_width_height.json"
```

---

## 3. DMD LoRA Training

### 3.1 Download Pretrained Model

```bash
# Create model directory
mkdir -p models/Diffusion_Transformer

# Download MiniMax-H3 official weights
hf download MiniMaxAI/MiniMax-H3 --local-dir models/Diffusion_Transformer/MiniMax-H3
```

> 💡 The loader accepts either the converted diffusers layout above or an *original* MiniMax-H3 partition (e.g.
> `MiniMax-H3/FL2VA`); the original shards are converted on the fly while loading, with no intermediate copy on disk.

To optionally warm-start the generator from the released TaoMate-H3 adapter (rank 128 / alpha 128, the step-3000
generator EMA):

```bash
hf download TaoLiveAIGC/TaoMate-H3 \
  --include "config.json" "adapter_config.json" "adapter_model.safetensors" \
  --local-dir models/Diffusion_Transformer/TaoMate-H3-adapter
```

Model files are distributed under their own licenses; see the
[MiniMax-H3 model card](https://huggingface.co/MiniMaxAI/MiniMax-H3) and the
[TaoMate-H3 model card](https://huggingface.co/TaoLiveAIGC/TaoMate-H3).

### 3.2 Quick Start (FSDP)

FSDP is required: the three 33B replicas must be sharded (`FULL_SHARD`), which DeepSpeed-Zero-2 cannot do for the
frozen teacher. After preparing the data (**2**) and downloading the weights (**3.1**), copy and run the command
below. `scripts/taomate_h3/train_distill_lora.sh` is the same launch.

```bash
export MODEL_NAME="models/Diffusion_Transformer/MiniMax-H3"
export DATASET_NAME="datasets/my_dataset"
export DATASET_META_NAME="datasets/my_dataset/metadata_add_width_height.json"
NCCL_DEBUG=INFO

accelerate launch --mixed_precision="bf16" --use_fsdp \
    --fsdp_auto_wrap_policy TRANSFORMER_BASED_WRAP --fsdp_transformer_layer_cls_to_wrap=MiniMaxH3TransformerBlock \
    --fsdp_sharding_strategy "FULL_SHARD" --fsdp_state_dict_type=SHARDED_STATE_DICT \
    --fsdp_use_orig_params=True \
    --fsdp_backward_prefetch "BACKWARD_PRE" --fsdp_cpu_ram_efficient_loading False \
    scripts/taomate_h3/train_distill_lora.py \
  --pretrained_model_name_or_path=$MODEL_NAME \
  --train_data_dir=$DATASET_NAME \
  --train_data_meta=$DATASET_META_NAME \
  --fix_sample_size 864 480 \
  --video_sample_size=864 \
  --video_sample_stride=1 \
  --video_sample_n_frames=124 \
  --train_batch_size=1 \
  --video_repeat=1 \
  --gradient_accumulation_steps=1 \
  --dataloader_num_workers=4 \
  --num_train_epochs=100 \
  --checkpointing_steps=50 \
  --learning_rate=1e-5 \
  --learning_rate_critic=2e-6 \
  --lr_scheduler=constant \
  --seed=42 \
  --output_dir="output_dir_taomate_h3_distill_lora" \
  --gradient_checkpointing \
  --gradient_checkpointing_save_on_cpu \
  --mixed_precision="bf16" \
  --adam_beta1=0.0 \
  --adam_weight_decay=0.0 \
  --adam_epsilon=1e-10 \
  --vae_mini_batch=1 \
  --max_grad_norm=1.0 \
  --rank=128 \
  --network_alpha=128 \
  --enable_bucket \
  --use_ema \
  --ema_decay=0.99 \
  --prefix_student_prob=0.1 \
  --history_renoise_max_sigma=0.15 \
  --pcm_loss_weight=0.03 \
  --pcm_start_step=400 \
  --pcm_every_n_steps=2 \
  --low_vram
```

Or run the launcher directly:

```bash
bash scripts/taomate_h3/train_distill_lora.sh
```

Append `--max_train_steps=10` for a short smoke run (remove it for a longer run); `--max_train_samples N` selects the
first N metadata entries before `--video_repeat` is applied. The launcher enables activation checkpointing,
activation CPU offload (`--gradient_checkpointing_save_on_cpu`) and `--low_vram` by default — drop the latter two
flags according to your GPU and host memory. `--low_vram` moves the VAEs around encoding; the sharded teacher and
text encoder have their own CPU-offload behavior. For all options:

```bash
python scripts/taomate_h3/train_distill_lora.py --help
```

### 3.3 DMD Training Parameters

The generator and critic have separate optimizers. Training combines video and audio DMD terms, an optional video
consistency (PCM) term, and critic denoising regression over a four-chunk streaming request. These are implementation
choices; they do not certify equivalence to the official training procedure.

| Parameter | Default | Description |
|------|------|------|
| `--learning_rate` | `1e-5` | Generator LoRA learning rate. |
| `--learning_rate_critic` | `2e-6` | Fake-score critic LoRA learning rate. |
| `--critic_loss_type` | `flow` | Critic loss. Use `flow` for flow matching MSE or `x0` for clean sample MSE. |
| `--rank` / `--network_alpha` | `128` / `128` | LoRA rank / alpha for both adapters; the official adapter ships 128 / 128 (scale 1.0). |
| `--target_name` | `attn.to_q,attn.to_k,attn.to_v,attn.to_out.0,ff.net.0.proj,ff.net.2` | Module substrings the LoRA attaches to (the official adapter's inventory). |
| `--use_ema` / `--ema_decay` | off / `0.99` | Keep a generator LoRA EMA; the launcher enables it. The official release is the step-3000 EMA adapter. |
| `--prefix_student_prob` | `0.1` | Probability a non-anchor history chunk is committed from the student's own rollout instead of ground truth. |
| `--history_renoise_max_sigma` | `0.15` | Upper bound of the uniform re-noise applied to student-committed history rows; the anchor chunk is never perturbed. |
| `--pcm_loss_weight` | `0.03` | Weight of the video PCM consistency term (`0` turns it off). |
| `--pcm_start_step` / `--pcm_every_n_steps` | `400` / `2` | First step the PCM term turns on, and its step interval. |
| `--video_loss_weight` / `--audio_loss_weight` | `0.5` / `0.5` | Weights of the video / audio terms in the joint DMD loss. |
| `--gradient_reduce_dtype` | `fp32` | Gradient communication dtype for both models; `auto` uses the backend default. |
| `--real_score_pretrained_model_name_or_path` | `None` | Teacher checkpoint for the real score; defaults to `--pretrained_model_name_or_path`. |
| `--generator_lora_path` | `None` | Warm-start the generator LoRA (kohya safetensors file or official adapter directory); does not restore critic / optimizer / step. |
| `--fake_score_lora_path` | `None` | Warm-start the critic LoRA, in the same formats. |
| `--fix_sample_size` | `None` | Fixed canvas `[height, width]` (launcher: `864 480`); overrides `--video_sample_size` and turns off the random-resolution paths. |
| `--video_sample_size` | `480` | Square bucket ceiling / streaming short edge; the launcher raises it to `864` to cover the fixed canvas. |
| `--video_sample_n_frames` | `124` | Frames per request; pinned to the streaming contract (`124 = 17 * 7 + 5`). |
| `--checkpointing_steps` | `500` | Save interval; a checkpoint is also written at the final step. |
| `--checkpoints_total_limit` | `None` | Max number of checkpoints to keep. |

### 3.4 Training Validation

Validation is **optional and off by default** — the launcher carries no validation flags. Passing
`--validation_prompts` enables a 124-frame visual check with the ordinary **50-step MiniMax-H3 pipeline**, using
`--fix_sample_size` when set and 864×480 otherwise, and writes MP4 files under `OUTPUT_DIR/sample/`. Under FSDP all
ranks run the check together through the sharded generator; a validation forward failure stops the run so ranks
cannot resume at different collectives. Both the step and epoch intervals fire, including the end of the first epoch.

```bash
export MODEL_NAME="models/Diffusion_Transformer/MiniMax-H3"
export DATASET_NAME="datasets/my_dataset"
export DATASET_META_NAME="datasets/my_dataset/metadata_add_width_height.json"
NCCL_DEBUG=INFO

accelerate launch --mixed_precision="bf16" --use_fsdp \
    --fsdp_auto_wrap_policy TRANSFORMER_BASED_WRAP --fsdp_transformer_layer_cls_to_wrap=MiniMaxH3TransformerBlock \
    --fsdp_sharding_strategy "FULL_SHARD" --fsdp_state_dict_type=SHARDED_STATE_DICT \
    --fsdp_use_orig_params=True \
    --fsdp_backward_prefetch "BACKWARD_PRE" --fsdp_cpu_ram_efficient_loading False \
    scripts/taomate_h3/train_distill_lora.py \
  --pretrained_model_name_or_path=$MODEL_NAME \
  --train_data_dir=$DATASET_NAME \
  --train_data_meta=$DATASET_META_NAME \
  --fix_sample_size 864 480 \
  --video_sample_size=864 \
  --video_sample_stride=1 \
  --video_sample_n_frames=124 \
  --train_batch_size=1 \
  --video_repeat=1 \
  --gradient_accumulation_steps=1 \
  --dataloader_num_workers=4 \
  --num_train_epochs=100 \
  --checkpointing_steps=50 \
  --learning_rate=1e-5 \
  --learning_rate_critic=2e-6 \
  --lr_scheduler=constant \
  --seed=42 \
  --output_dir="output_dir_taomate_h3_distill_lora" \
  --gradient_checkpointing \
  --gradient_checkpointing_save_on_cpu \
  --mixed_precision="bf16" \
  --adam_beta1=0.0 \
  --adam_weight_decay=0.0 \
  --adam_epsilon=1e-10 \
  --vae_mini_batch=1 \
  --max_grad_norm=1.0 \
  --rank=128 \
  --network_alpha=128 \
  --enable_bucket \
  --use_ema \
  --ema_decay=0.99 \
  --prefix_student_prob=0.1 \
  --history_renoise_max_sigma=0.15 \
  --pcm_loss_weight=0.03 \
  --pcm_start_step=400 \
  --pcm_every_n_steps=2 \
  --low_vram \
  --validation_steps=2000 \
  --validation_epochs=5 \
  --validation_prompts "A person speaks to the camera."
```

### 3.5 Checkpoint Layout and Resume

A completed `checkpoint-N` holds the generator's Accelerate state, the critic's state in `fake_score/`, rank-local
training RNG data, the consumed batch count, and the exported LoRA files:

```text
checkpoint-N/
├── lora_diffusion_pytorch_model.safetensors
├── lora_diffusion_pytorch_model_ema.safetensors   # when --use_ema is enabled
├── training_rng.rank<N>.pt
├── training_progress.json
├── fake_score/
│   └── lora_diffusion_pytorch_model.safetensors
└── ... optimizer, scheduler, model and RNG states
```

To continue both models and optimizers, keep the complete directory and the same dataset, seed, distributed
configuration and EMA setting:

```bash
bash scripts/taomate_h3/train_distill_lora.sh --resume_from_checkpoint=latest
# Or use --resume_from_checkpoint=/path/to/checkpoint-N
```

`latest` selects the highest numbered `checkpoint-N` and reports an error if its critic directory is absent — use an
earlier complete checkpoint explicitly when a save was interrupted. Resume restores the consumed batches in the
saved epoch (older checkpoints without that count estimate the position from the optimizer step and epoch length);
checkpoints at or beyond `--max_train_steps` exit without an optimizer update. `--checkpoints_total_limit` applies
after both models have saved. Load checkpoints only from sources you trust.

A **warm start** is different: `--generator_lora_path` loads generator LoRA weights into a new run without restoring
the critic, optimizer or step (it accepts the released adapter directory or a compatible safetensors file);
`--fake_score_lora_path` separately warm-starts the critic.

### 3.6 Training with DeepSpeed-Zero-3

FSDP (**3.2**) is the verified default. DeepSpeed is also supported, but **Zero-3 is required**: Zero-2 replicates
the frozen 33B teacher on every GPU and will not fit. Drop `--use_fsdp` and the FSDP wrap flags and point
`--deepspeed_config_file` at `config/zero_stage3_config.json`:

```bash
export MODEL_NAME="models/Diffusion_Transformer/MiniMax-H3"
export DATASET_NAME="datasets/my_dataset"
export DATASET_META_NAME="datasets/my_dataset/metadata_add_width_height.json"
NCCL_DEBUG=INFO

accelerate launch --mixed_precision="bf16" --use_deepspeed --deepspeed_config_file config/zero_stage3_config.json --deepspeed_multinode_launcher standard scripts/taomate_h3/train_distill_lora.py \
  --pretrained_model_name_or_path=$MODEL_NAME \
  --train_data_dir=$DATASET_NAME \
  --train_data_meta=$DATASET_META_NAME \
  --fix_sample_size 864 480 \
  --video_sample_size=864 \
  --video_sample_stride=1 \
  --video_sample_n_frames=124 \
  --train_batch_size=1 \
  --video_repeat=1 \
  --gradient_accumulation_steps=1 \
  --dataloader_num_workers=4 \
  --num_train_epochs=100 \
  --checkpointing_steps=50 \
  --learning_rate=1e-5 \
  --learning_rate_critic=2e-6 \
  --lr_scheduler=constant \
  --seed=42 \
  --output_dir="output_dir_taomate_h3_distill_lora" \
  --gradient_checkpointing \
  --gradient_checkpointing_save_on_cpu \
  --mixed_precision="bf16" \
  --adam_beta1=0.0 \
  --adam_weight_decay=0.0 \
  --adam_epsilon=1e-10 \
  --vae_mini_batch=1 \
  --max_grad_norm=1.0 \
  --rank=128 \
  --network_alpha=128 \
  --enable_bucket \
  --use_ema \
  --ema_decay=0.99 \
  --prefix_student_prob=0.1 \
  --history_renoise_max_sigma=0.15 \
  --pcm_loss_weight=0.03 \
  --pcm_start_step=400 \
  --pcm_every_n_steps=2 \
  --low_vram
```

### 3.7 Multi-Machine Distributed Training

**Suitable for**: more GPUs, faster training. Assuming 2 machines with 8 GPUs each, all machines must access the
same model, data and output paths (NFS/shared storage).

**Machine 0 (Master)**:

```bash
export MODEL_NAME="models/Diffusion_Transformer/MiniMax-H3"
export DATASET_NAME="datasets/my_dataset"
export DATASET_META_NAME="datasets/my_dataset/metadata_add_width_height.json"
export MASTER_ADDR="192.168.1.100"  # Master machine IP
export MASTER_PORT=10086
export WORLD_SIZE=2                  # Total number of machines
export NUM_PROCESS=16                # Total processes = machines × 8
export RANK=0                        # Current machine rank (0 or 1)
# NCCL_IB_DISABLE=1 and NCCL_P2P_DISABLE=1 are used in multi nodes without RDMA.
# export NCCL_IB_DISABLE=1
# export NCCL_P2P_DISABLE=1
NCCL_DEBUG=INFO

accelerate launch --mixed_precision="bf16" --main_process_ip=$MASTER_ADDR --main_process_port=$MASTER_PORT --num_machines=$WORLD_SIZE --num_processes=$NUM_PROCESS --machine_rank=$RANK --use_fsdp \
    --fsdp_auto_wrap_policy TRANSFORMER_BASED_WRAP --fsdp_transformer_layer_cls_to_wrap=MiniMaxH3TransformerBlock \
    --fsdp_sharding_strategy "FULL_SHARD" --fsdp_state_dict_type=SHARDED_STATE_DICT \
    --fsdp_use_orig_params=True \
    --fsdp_backward_prefetch "BACKWARD_PRE" --fsdp_cpu_ram_efficient_loading False \
    scripts/taomate_h3/train_distill_lora.py \
  --pretrained_model_name_or_path=$MODEL_NAME \
  --train_data_dir=$DATASET_NAME \
  --train_data_meta=$DATASET_META_NAME \
  --fix_sample_size 864 480 \
  --video_sample_size=864 \
  --video_sample_stride=1 \
  --video_sample_n_frames=124 \
  --train_batch_size=1 \
  --video_repeat=1 \
  --gradient_accumulation_steps=1 \
  --dataloader_num_workers=4 \
  --num_train_epochs=100 \
  --checkpointing_steps=50 \
  --learning_rate=1e-5 \
  --learning_rate_critic=2e-6 \
  --lr_scheduler=constant \
  --seed=42 \
  --output_dir="output_dir_taomate_h3_distill_lora" \
  --gradient_checkpointing \
  --gradient_checkpointing_save_on_cpu \
  --mixed_precision="bf16" \
  --adam_beta1=0.0 \
  --adam_weight_decay=0.0 \
  --adam_epsilon=1e-10 \
  --vae_mini_batch=1 \
  --max_grad_norm=1.0 \
  --rank=128 \
  --network_alpha=128 \
  --enable_bucket \
  --use_ema \
  --ema_decay=0.99 \
  --prefix_student_prob=0.1 \
  --history_renoise_max_sigma=0.15 \
  --pcm_loss_weight=0.03 \
  --pcm_start_step=400 \
  --pcm_every_n_steps=2 \
  --low_vram
```

**Machine 1 (Worker)**:

```bash
export RANK=1  # Note this is 1
# Other environment variables identical to Machine 0

# Use the same accelerate launch command as Machine 0
```

**Notes**: RDMA/InfiniBand is recommended; without RDMA add `export NCCL_IB_DISABLE=1` and `export NCCL_P2P_DISABLE=1`.
`NUM_PROCESS` is the total process count across all machines. Configure NCCL networking for your cluster; do not
disable RDMA by default.

---

## 4. Inference Testing

Streaming inference is a two-step workflow: first generate the base-model **audio teacher** artifact with
`examples/taomate_h3/predict_t2audio.py`, then run the distilled video-and-audio stream with
`examples/taomate_h3/predict_t2av_streaming.py`, attaching the trained generator LoRA. The audio-teacher artifact
must match the prompt, seed, canvas and request count of the streaming run; its producer records BF16 base precision.

### 4.1 Inference Parameters

**Key Parameter Descriptions** (`examples/taomate_h3/predict_t2av_streaming.py`):

| Parameter | Description | Example Value |
|------|------|------|
| `GPU_memory_mode` | GPU memory mode; `model_group_offload` is the verified single-card streaming default (the persistent K/V cache pushes the offload modes past 80 GB) | `model_group_offload` |
| `ulysses_degree` / `ring_degree` | Keep both at 1: the persistent K/V cache must stay whole-sequence on one GPU | `1` / `1` |
| `fsdp_dit` / `fsdp_text_encoder` | Keep off for streaming inference | `False` / `False` |
| `model_name` | Model path | `models/Diffusion_Transformer/MiniMax-H3` |
| `transformer_path` | Full-finetune weights (a checkpoint's `transformer` folder or a safetensors file) | `None` |
| `lora_path` | Trained generator LoRA (kohya safetensors) or the official TaoMate-H3 adapter directory | `output_dir_taomate_h3_distill_lora/checkpoint-3000/lora_diffusion_pytorch_model_ema.safetensors` |
| `lora_weight` | LoRA merge weight; the official adapter ships alpha == rank, so 1.0 reproduces the official runtime | `0.55` |
| `sample_size` | Canvas `[height, width]`; short edge in {480, 768, 1088}, both edges 32-aligned | `[864, 480]` |
| `request_count` | Number of 5-second stream requests (first = direct 124-frame plan, rest = 119-frame continuations) | `2` |
| `fps` | Frames per second (fixed 24) | `24` |
| `weight_dtype` | Model weight precision; use `torch.float16` on GPUs without bf16 | `torch.bfloat16` |
| `prompt` | Prompt covering the whole timeline (a list gives one prompt per request) | `"A stylish woman strolls..."` |
| `seed` | Authored seed; request i draws video noise from `seed + i * 1000003` | `43` |
| `audio_teacher_dir` | Offline Base10 audio-teacher artifact directory from `predict_t2audio.py` for this prompt/seed/canvas | `samples/taomate_h3_teacher/00000000` |
| `save_path` | Output video save path | `samples/taomate-h3-videos-t2av-streaming` |

**GPU Memory Mode Description**:

| Mode | Description | VRAM Usage |
|------|------|---------|
| `model_full_load` | Load entire model to GPU | Highest |
| `model_full_load_and_qfloat8` | Full load + FP8 quantization | High |
| `model_cpu_offload` | Offload model to CPU after use | Medium |
| `model_cpu_offload_and_qfloat8` | CPU offload + FP8 quantization | Medium-Low |
| `model_group_offload` | Layer group offload between CPU/CUDA | Low |
| `sequential_cpu_offload` | Offload each layer individually (slowest) | Lowest |

### 4.2 Streaming Inference

First configure `model_name`, `prompt`, `seed`, `sample_size`, `request_count` and `audio_teacher_dir` in
`examples/taomate_h3/predict_t2audio.py` and generate the base-model audio teacher:

```bash
python examples/taomate_h3/predict_t2audio.py
```

Then configure the same request fields in `examples/taomate_h3/predict_t2av_streaming.py`, set `lora_path` to the
saved generator LoRA (or the official adapter directory) and choose `lora_weight`:

```bash
python examples/taomate_h3/predict_t2av_streaming.py
```

Use the checked-in single-prompt example for this workflow. Distribute independent prompts through your own job
launcher if needed, generating a matching audio-teacher artifact for each request configuration.

---

## 5. Additional Resources

- **MiniMax-H3 LoRA Training**: [README_TRAIN_LORA.md](../minimax_h3/README_TRAIN_LORA.md)
- **MiniMax-H3 PDD LoRA Training**: [README_TRAIN_PDD_LORA.md](../minimax_h3/README_TRAIN_PDD_LORA.md)
- **Wan2.1 Causal-Forcing DMD** (the reference DMD recipe): [README_TRAIN_CAUSAL_DMD_DISTILL.md](../wan2.1_causal_forcing/README_TRAIN_CAUSAL_DMD_DISTILL.md)
- **MiniMax-H3 Official GitHub**: https://github.com/MiniMax-AI/MiniMax-H3
- **MiniMax-H3 Model Card**: https://huggingface.co/MiniMaxAI/MiniMax-H3
- **TaoMate-H3 Model Card**: https://huggingface.co/TaoLiveAIGC/TaoMate-H3