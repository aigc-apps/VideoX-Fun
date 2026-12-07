# Wan2.2 GRPO LoRA Training Guide

This document provides the complete process for Wan2.2 GRPO (Group Relative Policy Optimization) LoRA reinforcement fine-tuning, including environment setup, prompt data preparation, reward model configuration, distributed training strategies and inference testing.

> **Note**: Wan2.2 A14B uses high-noise and low-noise Transformers. TI2V-5B uses one Transformer. This guide trains the T2V-A14B high-noise expert by default.

---

## Table of Contents
- [1. Environment Configuration](#1-environment-configuration)
- [2. Data Preparation](#2-data-preparation)
  - [2.1 Quick Test Dataset](#21-quick-test-dataset)
  - [2.2 Dataset Structure](#22-dataset-structure)
  - [2.3 metadata.json Format](#23-metadatajson-format)
  - [2.4 Relative vs Absolute Path Usage](#24-relative-vs-absolute-path-usage)
- [3. GRPO Training](#3-grpo-training)
  - [3.1 Download Pretrained Model and Reward Model](#31-download-pretrained-model-and-reward-model)
  - [3.2 Quick Start (FSDP)](#32-quick-start-fsdp)
  - [3.3 GRPO-Specific Parameters](#33-grpo-specific-parameters)
  - [3.4 Training Validation](#34-training-validation)
  - [3.5 Training with DeepSpeed-Zero-2](#35-training-with-deepspeed-zero-2)
  - [3.6 Other Backends](#36-other-backends)
  - [3.7 Multi-Machine Distributed Training](#37-multi-machine-distributed-training)
- [4. Inference Testing](#4-inference-testing)
  - [4.1 Inference Parameter Parsing](#41-inference-parameter-parsing)
  - [4.2 Text-to-Video (T2V) Inference](#42-text-to-video-t2v-inference)
  - [4.3 Image-to-Video (I2V) Inference](#43-image-to-video-i2v-inference)
  - [4.4 Multi-GPU Parallel Inference](#44-multi-gpu-parallel-inference)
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

**Extra Dependencies for GRPO**

The dependencies required by the reward model depend on the chosen `--reward_fn`:

```bash
# HPSv3Reward (the default example in this document) relies on a Qwen2-VL base model, which needs a recent transformers
pip install "transformers==4.51.3" "peft>=0.17.0" huggingface_hub

# Only required when using HPSReward (HPS v2/v2.1)
pip install hpsv2
```

- `MPSReward` automatically downloads `MPS_overall.pth` from the PAI OSS into the `torch.hub` cache directory on first run.
- `PickScoreReward` and `AestheticReward` automatically download their CLIP/SigLIP base models from Hugging Face on first run.
- If the training machine has no network access, download the weights in advance and fill in local paths in `--reward_fn_kwargs`, see [Reward Model Configuration](#reward-model-configuration).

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

### 2.1 Quick Test Dataset

We provide a test dataset containing several video training samples. Uncomment the image demo download for the I2V inference example in section 4.3.

```bash
modelscope download --dataset PAI/X-Fun-Videos-Demo --local_dir ./datasets/X-Fun-Videos-Demo
# modelscope download --dataset PAI/X-Fun-Images-Demo --local_dir ./datasets/X-Fun-Images-Demo
```

### 2.2 Dataset Structure

Normal mode needs only the metadata; i2v and ti2v also require the corresponding videos or images.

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

Wan2.2 `normal` mode uses `TextDataset` and reads only `text`. `i2v` and `ti2v` use `ImageVideoDataset` and require video or image annotations.

```json
[
  {
    "file_path": "train/00000000.mp4",
    "text": "A beautiful sunset over the ocean, golden hour lighting",
    "type": "video",
    "width": 832,
    "height": 480
  },
  {
    "file_path": "train/00000001.mp4",
    "text": "A person walking through a forest, cinematic view",
    "type": "video",
    "width": 832,
    "height": 480
  }
]
```

**Field Description**:
- `text`: Prompt used for sampling and reward scoring
- `file_path`: Video or image path, relative to `--train_data_dir` when not absolute
- `type`: `video` for video and `image` for image
- `width` / `height`: Media dimensions used for bucketing

`i2v` and `ti2v` use a video's first frame or an image as the condition. Sampling size is controlled by `--video_sample_size`, `--fix_sample_size` and bucketing options.

**Prompt Pool Design Recommendations**

The learning signal of GRPO comes from the relative quality among the multiple samples generated for the same prompt, so the size and diversity of the prompt pool directly determine the training result:

- **Prompt count**: It is recommended to have no fewer than the order of `num_batches_per_epoch × train_batch_size × num_processes ÷ num_image_per_prompt` prompts, otherwise the same prompts keep repeating within one epoch. The number of processes and grouping affect the prompts covered by each round; if the pool is too small, the model easily overfits to a handful of prompts.
- **Monitor `zero_std_ratio`**: This metric is the proportion of prompts whose within-group reward standard deviation is zero. When it stays high, the samples of the same prompt cannot be distinguished (either the model already converged on that prompt, or the reward model is not discriminative enough), and the advantage signal degenerates; expand the prompt pool or change/combine reward models in that case.
- **Prompt style**: Reward models (especially the HPS family) are sensitive to the style distribution they are applied to. The prompt pool should cover the target distribution you want to improve, rather than copying the validation prompts.

### 2.4 Relative vs Absolute Path Usage

**Relative Paths**:

If your data uses relative paths, configure the training script as follows:

```bash
export DATASET_NAME="datasets/X-Fun-Videos-Demo/"
export DATASET_META_NAME="datasets/X-Fun-Videos-Demo/metadata_add_width_height.json"
```

**Absolute Paths**:

If your data uses absolute paths, configure the training script as follows:

```bash
export DATASET_NAME="$PWD/datasets/X-Fun-Videos-Demo"
export DATASET_META_NAME="$DATASET_NAME/metadata_add_width_height.json"
```

---

## 3. GRPO Training

### 3.1 Download Pretrained Model and Reward Model

The first model is used for the quick start. Uncomment the other models as needed.

```bash
mkdir -p models/Diffusion_Transformer
modelscope download --model Wan-AI/Wan2.2-T2V-A14B --local_dir models/Diffusion_Transformer/Wan2.2-T2V-A14B
# modelscope download --model Wan-AI/Wan2.2-I2V-A14B --local_dir models/Diffusion_Transformer/Wan2.2-I2V-A14B
# modelscope download --model Wan-AI/Wan2.2-TI2V-5B --local_dir models/Diffusion_Transformer/Wan2.2-TI2V-5B
huggingface-cli download MizzenAI/HPSv3 --local-dir models/Diffusion_Transformer/HPSv3
huggingface-cli download Qwen/Qwen2-VL-7B-Instruct --local-dir models/Diffusion_Transformer/Qwen2-VL-7B-Instruct
```

> **Note**: If `checkpoint_path` of `HPSv3Reward` is left empty, it is downloaded online via `hf_hub_download("MizzenAI/HPSv3", "HPSv3.safetensors")`; the `Qwen2-VL-7B-Instruct` base model is also fetched online by default. In an offline environment, specify local paths explicitly.

### 3.2 Quick Start (FSDP)

After preparing the dataset and models in sections 2.1 and 3.1, start training with FSDP.

The example requires `num_batches_per_epoch × train_batch_size × GPU count` to be divisible by `num_image_per_prompt`; adjust the batch count when using fewer GPUs.

```bash
export MODEL_NAME="models/Diffusion_Transformer/Wan2.2-T2V-A14B"
export DATASET_NAME="datasets/X-Fun-Videos-Demo/"
export DATASET_META_NAME="datasets/X-Fun-Videos-Demo/metadata_add_width_height.json"
# NCCL_IB_DISABLE=1 and NCCL_P2P_DISABLE=1 are used in multi nodes without RDMA.
# export NCCL_IB_DISABLE=1
# export NCCL_P2P_DISABLE=1
NCCL_DEBUG=INFO

accelerate launch --mixed_precision="bf16" --use_fsdp --fsdp_auto_wrap_policy TRANSFORMER_BASED_WRAP --fsdp_transformer_layer_cls_to_wrap=WanAttentionBlock --fsdp_sharding_strategy "FULL_SHARD" --fsdp_state_dict_type=SHARDED_STATE_DICT --fsdp_backward_prefetch "BACKWARD_PRE" --fsdp_cpu_ram_efficient_loading False --fsdp_use_orig_params true scripts/wan2.2/train_grpo_lora.py \
  --config_path="config/wan2.2/wan_civitai_t2v.yaml" \
  --pretrained_model_name_or_path="$MODEL_NAME" \
  --train_data_dir="$DATASET_NAME" \
  --train_data_meta="$DATASET_META_NAME" \
  --image_sample_size=640 \
  --video_sample_size=640 \
  --token_sample_size=640 \
  --video_sample_stride=1 \
  --video_sample_n_frames=81 \
  --train_batch_size=1 \
  --video_repeat=1 \
  --gradient_accumulation_steps=1 \
  --dataloader_num_workers=8 \
  --num_train_epochs=100 \
  --checkpointing_steps=10 \
  --learning_rate=1e-04 \
  --seed=42 \
  --output_dir="output_dir_wan2.2_grpo_lora" \
  --validation_steps=10 \
  --validation_epochs=500 \
  --validation_prompts="A man walks away from the camera along a curving wooden boardwalk, his posture upright and his stride steady. He is dressed in a light gray short-sleeved shirt and gray shorts, with white sneakers visible beneath his feet. His dark hair is short and neatly trimmed, and his back is turned, obscuring his facial features. The boardwalk, constructed of parallel wooden planks, curves gently to the right, flanked on both sides by dark gray metal railings composed of vertical bars and rounded handrails. Dense, vibrant green foliage envelops the walkway on either side—lush trees and shrubs with broad leaves arch over the path, their canopies forming a natural tunnel. In the distance, beyond the greenery, a cluster of modern high-rise buildings rises against a pale, overcast sky. The buildings are multi-storied, with glass and concrete facades, some featuring balconies and varied rooftop structures. The lighting is soft and diffused, suggesting either early morning or late afternoon under cloudy conditions. The man’s movement along the path creates a sense of forward progression, leading the viewer’s eye toward the distant urban skyline. The composition emphasizes the contrast between the natural, verdant surroundings and the structured, man-made architecture in the background." \
  --gradient_checkpointing \
  --mixed_precision="bf16" \
  --adam_weight_decay=1e-4 \
  --adam_epsilon=1e-8 \
  --vae_mini_batch=1 \
  --max_grad_norm=1 \
  --random_hw_adapt \
  --training_with_video_token_length \
  --enable_bucket \
  --uniform_sampling \
  --rank=128 \
  --network_alpha=64 \
  --grpo_beta 0.00 \
  --noise_level=1.2 \
  --diffusion_clip \
  --diffusion_clip_value=0.45 \
  --clip_range=1e-3 \
  --grpo_num_steps=16 \
  --grpo_cfg_scale=5.0 \
  --same_latent \
  --sde_window_size 5 \
  --sde_window_range 0 10 \
  --num_image_per_prompt=16 \
  --num_batches_per_epoch=2 \
  --target_name="q,k,v,ffn.0,ffn.2" \
  --boundary_type="high" \
  --reward_fn="HPSv3Reward" \
  --reward_fn_kwargs='{"HPSv3Reward": {"checkpoint_path": "models/Diffusion_Transformer/HPSv3/HPSv3.safetensors", "model_name_or_path": "models/Diffusion_Transformer/Qwen2-VL-7B-Instruct"}}' \
  --multi_reward_weights='{"HPSv3Reward": 1}' \
  --frame_sampling_strategy="all" \
  --train_mode="normal" \
  --save_state
```

> **Note**: Frequently tuned arguments that do not appear above are `--clip_range` (default `1e-5`), `--adv_clip_max` (default `5.0`), `--grpo_beta` (default `0.0`, i.e. no KL regularization), `--use_peft_lora` and `--low_vram`. Append them as needed; see [3.3 GRPO-Specific Parameters](#33-grpo-specific-parameters) for their meaning.

Use the same base model, data and distributed configuration when resuming. Use a new `--output_dir` when switching training backends.

### 3.3 GRPO-Specific Parameters

**Core GRPO Parameters**:

| Parameter | Description | Default | Example Value |
|-----|------|--------|-------|
| `--grpo_sde_type` | Stochastic transition method, `sde` or `cps` | `sde` | `sde` |
| `--diffusion_clip` / `--diffusion_clip_value` | Cap the SDE transition noise standard deviation | False / 0.45 | See command |
| `--frame_sampling_strategy` | Frame selection for image rewards. Video rewards receive the generated video | `random_mid` | See command |
| `--grpo_num_steps` | Denoising steps during sampling | 20 | 16 |
| `--grpo_cfg_scale` | CFG scale used for sampling and training replay | 4.5 | 5 |
| `--noise_level` | SDE transition noise strength | 1.2 | 1.2 |
| `--sde_window_size` | Trained stochastic transitions, with zero selecting all eligible transitions | 2 | 5 |
| `--sde_window_range` | SDE candidate interval `[start, end)`, bounded by available transitions | `0 10` | `0 10` |
| `--clip_range` | PPO ratio clipping range | 1e-5 | 1e-3 |
| `--adv_clip_max` | Symmetric clipping bound `±adv_clip_max` of the advantage, prevents outliers from dominating the gradient | 5.0 | 5.0 |
| `--grpo_beta` | Reference-policy regularization coefficient | 0.0 | 0.0 |
| `--num_image_per_prompt` | Number of trajectories from the same metadata row and latent shape in each group. | 16 | 16 |
| `--same_latent` | Share initial noise within a group and sample independent transition noise | False | True |
| `--num_batches_per_epoch` | Target sampling batches per rank, rounded up as needed to fit complete groups | 16 | 2 |
| `--reward_fn` | Reward class name, comma-separated for multiple rewards | `VideoReward` | `HPSv3Reward` |
| `--reward_fn_kwargs` | JSON string of reward model constructor kwargs, see [Reward Model Configuration](#reward-model-configuration) | None | see example |
| `--multi_reward_weights` | JSON weights used to combine the per-reward advantages; equal weights if not provided, and the values are automatically normalized | None | `'{"HPSv3Reward": 1}'` |
| `--per_prompt_stat_tracking` | Normalize advantages within each group. Use `--no-per_prompt_stat_tracking` for global normalization. The script switches to global normalization when the group size is 1. | True | - |
| `--global_std` | Scale group-centered rewards by the standard deviation over complete groups. Groups with identical rewards have zero advantage. Use `--no-global_std` for per-group scaling. | True | - |

**LoRA and Common Training Parameters**:

| Parameter | Description | Example Value |
|-----|------|-------|
| `--config_path` | Configuration matching the pre-trained model | See command |
| `--video_sample_n_frames` | Sampled video frame count | 81 |
| `--train_mode` | `normal` for T2V, `i2v` or `ti2v` for image-conditioned training | `normal` |
| `--save_state` | Save Accelerate state for resuming | Enabled |
| `--validation_paths` | Reference media for image-conditioned validation | See below |
| `--boundary_type` | Select `high` or `low` expert, or `full` for a single model | `high` |
| `--lora_high_path` | Load a high-noise LoRA during low-noise expert training | None |
| `--pretrained_model_name_or_path` | Path to pretrained model | `models/Diffusion_Transformer/Wan2.2-T2V-A14B` |
| `--train_data_meta` | Path of the prompt annotation JSON | `datasets/X-Fun-Videos-Demo/metadata_add_width_height.json` |
| `--train_batch_size` | Samples per batch | 1 |
| `--image_sample_size` / `--video_sample_size` | Image and video sampling sizes | 640 |
| `--fix_sample_size` | Fixed `[height, width]`, used with `--enable_bucket` | None |
| `--random_hw_adapt` | Enable aspect-ratio bucketing | - |
| `--gradient_accumulation_steps` | Scales the accumulation interval over the selected rollout batches and timesteps. | 1 |
| `--dataloader_num_workers` | DataLoader subprocesses | 8 |
| `--num_train_epochs` | Number of data epochs | 100 |
| `--checkpointing_steps` | Save checkpoint every N rollout rounds. A round may perform more than one optimizer update. | 10 |
| `--learning_rate` | Initial learning rate | 1e-04 |
| `--max_grad_norm` | Gradient clipping threshold | 1 |
| `--seed` | Random seed | 42 |
| `--output_dir` | Output directory | `output_dir_wan2.2_grpo_lora` |
| `--gradient_checkpointing` | Enable activation checkpointing | - |
| `--mixed_precision` | Mixed precision: `fp16/bf16` | `bf16` |
| `--rank` | Dimension of LoRA update matrices (higher rank = stronger expressiveness but more VRAM usage) | 128 |
| `--network_alpha` | Scaling factor of LoRA update matrices (typically set to half of rank or same) | 64 |
| `--target_name` | LoRA target modules, comma-separated | `q,k,v,ffn.0,ffn.2` |
| `--use_peft_lora` | Use PEFT module for adding LoRA (more VRAM-efficient), also exports ComfyUI-compatible weights | - |
| `--low_vram` | Enable low-VRAM mode | - |
| `--resume_from_checkpoint` | Pass a checkpoint directory name such as `checkpoint-10` under `--output_dir`. Use `latest` for an output directory containing training checkpoints. | None |
| `--validation_steps` / `--validation_epochs` / `--validation_prompts` | Validation frequency and prompts | see [3.4](#34-training-validation) |

Pair the Wan2.2 base model, YAML, training mode and expert as follows.

| Base model | `--config_path` | `--train_mode` | `--boundary_type` |
|--|--|--|--|
| T2V-A14B | `config/wan2.2/wan_civitai_t2v.yaml` | `normal` | `high` / `low` |
| I2V-A14B | `config/wan2.2/wan_civitai_i2v.yaml` | `i2v` | `high` / `low` |
| TI2V-5B | `config/wan2.2/wan_civitai_5b.yaml` | `ti2v` | `full` |
| Fun-T2V-A14B-2.2VAE | `config/wan2.2/wan_civitai_t2v_2.2vae.yaml` | `normal` | `high` / `low` |

I2V validation needs one media path per prompt. For high-noise I2V training, replace these options in the training command.

```bash
--pretrained_model_name_or_path="models/Diffusion_Transformer/Wan2.2-I2V-A14B" \
--config_path="config/wan2.2/wan_civitai_i2v.yaml" \
--train_mode="i2v" \
--boundary_type="high" \
--output_dir="output_dir_wan2.2_i2v_grpo_lora" \
--validation_prompts="A person walking through a forest" \
--validation_paths="train/00000000.mp4"
```

For TI2V-5B, use its base model, configuration and output directory.

```bash
--pretrained_model_name_or_path="models/Diffusion_Transformer/Wan2.2-TI2V-5B" \
--config_path="config/wan2.2/wan_civitai_5b.yaml" \
--train_mode="ti2v" \
--boundary_type="full" \
--fix_sample_size 480 832 \
--output_dir="output_dir_wan2.2_ti2v_grpo_lora" \
--validation_prompts="A person walking through a forest" \
--validation_paths="train/00000000.mp4"
```

During low-noise expert training, `--lora_high_path` can load a high-noise LoRA. It uses the repository LoRA network with the same rank, alpha and target layers as the exported adapter, without `--use_peft_lora`. Replace these options in the T2V launch command.

```bash
--boundary_type="low" \
--lora_high_path="output_dir_wan2.2_grpo_lora/checkpoint-10/lora_diffusion_pytorch_model.safetensors" \
--output_dir="output_dir_wan2.2_grpo_low"
```

#### Reward Model Configuration

`--reward_fn_kwargs` is a JSON string. For a single reward, either a flat object or a nested `{"RewardName": {...}}` object works; for multiple rewards, the nested form is required.

**Constructor Arguments of the Image and Video Rewards**:

| Reward | Key kwargs | Description |
|--------|-------------|------|
| `VideoAlignReward` | `model_path`, `model_name_or_path`, `reward_dim` | VideoReward with Qwen2-VL-2B scores videos. See the [Reward LoRA guide](../wan2.2/README_TRAIN_REWARD.md#22-reward-model-weights) for weights. |
| `HPSv3Reward` | `checkpoint_path`, `model_name_or_path` | Preference model based on Qwen2-VL-7B; if `checkpoint_path` is empty, `HPSv3.safetensors` is downloaded from `MizzenAI/HPSv3` automatically, and `model_name_or_path` should point to a local `Qwen2-VL-7B-Instruct` |
| `HPSReward` | `model_path`, `version` | HPS v2 / v2.1, `version` takes `"v2.0"` or `"v2.1"`, requires the extra `hpsv2` package |
| `PickScoreReward` | `model_path`, `processor_name_or_path` | Defaults to `yuvalkirstain/PickScore_v1` + `laion/CLIP-ViT-H-14-laion2B-s32B-b79K`, downloaded automatically when online |
| `MPSReward` | `model_path`, `processor_name_or_path` | Downloads `MPS_overall.pth` automatically by default; `model_path` can point to a local `.pth` |
| `AestheticReward` | `encoder_path`, `predictor_path`, `version` | `version` takes `"v2"` (requires `clip-vit-large-patch14` + the aesthetic MLP weights) or `"v2.5"` (requires `siglip-so400m-patch14-384`); pure aesthetics scoring, prompt is not used |

> **Note**: GRPO normalizes the raw scores returned by `get_reward`. `max_reward` and `loss_scale` do not affect these scores, and `differentiable` need not be enabled for `HPSv3Reward` / `VideoAlignReward`. `VideoAlignReward` scores generated videos.

**Single Reward Example**:

```bash
  --reward_fn="HPSv3Reward" \
  --reward_fn_kwargs='{"HPSv3Reward": {"checkpoint_path": "models/Diffusion_Transformer/HPSv3/HPSv3.safetensors", "model_name_or_path": "models/Diffusion_Transformer/Qwen2-VL-7B-Instruct"}}' \
  --multi_reward_weights='{"HPSv3Reward": 1}'
```

**Multi-Reward Example** (advantage is computed per reward first, then combined with the normalized weights):

```bash
  --reward_fn="HPSv3Reward,MPSReward" \
  --reward_fn_kwargs='{"HPSv3Reward": {"checkpoint_path": "models/Diffusion_Transformer/HPSv3/HPSv3.safetensors", "model_name_or_path": "models/Diffusion_Transformer/Qwen2-VL-7B-Instruct"}, "MPSReward": {}}' \
  --multi_reward_weights='{"HPSv3Reward": 0.7, "MPSReward": 0.3}'
```

With multiple rewards, TensorBoard additionally records `{RewardName}_reward_mean`, `{RewardName}_advantage_mean` and `{RewardName}_weight`, which makes it possible to spot conflicts between the two models.

### 3.4 Training Validation

Configure validation parameters to periodically generate test videos and monitor training progress.

| Parameter | Description | Recommended value |
|------|------|--------|
| `--validation_steps` | Validate every N rollout rounds | 100 |
| `--validation_epochs` | Validate every N data epochs | 100 |
| `--validation_prompts` | Prompts for validation videos | English prompts |
| `--validation_paths` | I2V/TI2V reference media, one path per prompt | See section 3.3 |

`--max_train_steps`, `--validation_steps` and checkpoint numbers count rollout rounds. Each round collects trajectories with fixed policy weights and may perform multiple optimizer updates.

Validation uses the corresponding Wan inference pipeline with `--grpo_cfg_scale` and `--grpo_num_steps`. Videos are saved under `output_dir/sample/`.

### 3.5 Training with DeepSpeed-Zero-2

DeepSpeed-Zero-2 can also be used for training.

```bash
export MODEL_NAME="models/Diffusion_Transformer/Wan2.2-T2V-A14B"
export DATASET_NAME="datasets/X-Fun-Videos-Demo/"
export DATASET_META_NAME="datasets/X-Fun-Videos-Demo/metadata_add_width_height.json"
# NCCL_IB_DISABLE=1 and NCCL_P2P_DISABLE=1 are used in multi nodes without RDMA.
# export NCCL_IB_DISABLE=1
# export NCCL_P2P_DISABLE=1
NCCL_DEBUG=INFO

accelerate launch --use_deepspeed --deepspeed_config_file config/zero_stage2_config.json --deepspeed_multinode_launcher standard scripts/wan2.2/train_grpo_lora.py \
  --config_path="config/wan2.2/wan_civitai_t2v.yaml" \
  --pretrained_model_name_or_path="$MODEL_NAME" \
  --train_data_dir="$DATASET_NAME" \
  --train_data_meta="$DATASET_META_NAME" \
  --image_sample_size=640 \
  --video_sample_size=640 \
  --token_sample_size=640 \
  --video_sample_stride=1 \
  --video_sample_n_frames=81 \
  --train_batch_size=1 \
  --video_repeat=1 \
  --gradient_accumulation_steps=1 \
  --dataloader_num_workers=8 \
  --num_train_epochs=100 \
  --checkpointing_steps=10 \
  --learning_rate=1e-04 \
  --seed=42 \
  --output_dir="output_dir_wan2.2_grpo_lora" \
  --validation_steps=10 \
  --validation_epochs=500 \
  --validation_prompts="A man walks away from the camera along a curving wooden boardwalk, his posture upright and his stride steady. He is dressed in a light gray short-sleeved shirt and gray shorts, with white sneakers visible beneath his feet. His dark hair is short and neatly trimmed, and his back is turned, obscuring his facial features. The boardwalk, constructed of parallel wooden planks, curves gently to the right, flanked on both sides by dark gray metal railings composed of vertical bars and rounded handrails. Dense, vibrant green foliage envelops the walkway on either side—lush trees and shrubs with broad leaves arch over the path, their canopies forming a natural tunnel. In the distance, beyond the greenery, a cluster of modern high-rise buildings rises against a pale, overcast sky. The buildings are multi-storied, with glass and concrete facades, some featuring balconies and varied rooftop structures. The lighting is soft and diffused, suggesting either early morning or late afternoon under cloudy conditions. The man’s movement along the path creates a sense of forward progression, leading the viewer’s eye toward the distant urban skyline. The composition emphasizes the contrast between the natural, verdant surroundings and the structured, man-made architecture in the background." \
  --gradient_checkpointing \
  --mixed_precision="bf16" \
  --adam_weight_decay=1e-4 \
  --adam_epsilon=1e-8 \
  --vae_mini_batch=1 \
  --max_grad_norm=1 \
  --random_hw_adapt \
  --training_with_video_token_length \
  --enable_bucket \
  --uniform_sampling \
  --rank=128 \
  --network_alpha=64 \
  --grpo_beta 0.00 \
  --noise_level=1.2 \
  --diffusion_clip \
  --diffusion_clip_value=0.45 \
  --clip_range=1e-3 \
  --grpo_num_steps=16 \
  --grpo_cfg_scale=5.0 \
  --same_latent \
  --sde_window_size 5 \
  --sde_window_range 0 10 \
  --num_image_per_prompt=16 \
  --num_batches_per_epoch=2 \
  --target_name="q,k,v,ffn.0,ffn.2" \
  --boundary_type="high" \
  --reward_fn="HPSv3Reward" \
  --reward_fn_kwargs='{"HPSv3Reward": {"checkpoint_path": "models/Diffusion_Transformer/HPSv3/HPSv3.safetensors", "model_name_or_path": "models/Diffusion_Transformer/Qwen2-VL-7B-Instruct"}}' \
  --multi_reward_weights='{"HPSv3Reward": 1}' \
  --frame_sampling_strategy="all" \
  --train_mode="normal" \
  --save_state
```

### 3.6 Other Backends

#### 3.6.1 Training with DeepSpeed-Zero-3

**DeepSpeed-Zero-3**: The only difference from DeepSpeed-Zero-2 is replacing the config with `config/zero_stage3_config.json` in the launch arguments. Zero-3 and FSDP-3 automatically set `--save_state` to True, so checkpoints are directories `output_dir/checkpoint-{global_step}/` containing the optimizer state; resume training with `--resume_from_checkpoint="latest"`.

#### 3.6.2 Training Without DeepSpeed and FSDP

Training without DeepSpeed or FSDP requires sufficient GPU memory for the model.

```bash
export MODEL_NAME="models/Diffusion_Transformer/Wan2.2-T2V-A14B"
export DATASET_NAME="datasets/X-Fun-Videos-Demo/"
export DATASET_META_NAME="datasets/X-Fun-Videos-Demo/metadata_add_width_height.json"
# NCCL_IB_DISABLE=1 and NCCL_P2P_DISABLE=1 are used in multi nodes without RDMA.
# export NCCL_IB_DISABLE=1
# export NCCL_P2P_DISABLE=1
NCCL_DEBUG=INFO

accelerate launch --mixed_precision="bf16" scripts/wan2.2/train_grpo_lora.py \
  --config_path="config/wan2.2/wan_civitai_t2v.yaml" \
  --pretrained_model_name_or_path="$MODEL_NAME" \
  --train_data_dir="$DATASET_NAME" \
  --train_data_meta="$DATASET_META_NAME" \
  --image_sample_size=640 \
  --video_sample_size=640 \
  --token_sample_size=640 \
  --video_sample_stride=1 \
  --video_sample_n_frames=81 \
  --train_batch_size=1 \
  --video_repeat=1 \
  --gradient_accumulation_steps=1 \
  --dataloader_num_workers=8 \
  --num_train_epochs=100 \
  --checkpointing_steps=10 \
  --learning_rate=1e-04 \
  --seed=42 \
  --output_dir="output_dir_wan2.2_grpo_lora" \
  --validation_steps=10 \
  --validation_epochs=500 \
  --validation_prompts="A man walks away from the camera along a curving wooden boardwalk, his posture upright and his stride steady. He is dressed in a light gray short-sleeved shirt and gray shorts, with white sneakers visible beneath his feet. His dark hair is short and neatly trimmed, and his back is turned, obscuring his facial features. The boardwalk, constructed of parallel wooden planks, curves gently to the right, flanked on both sides by dark gray metal railings composed of vertical bars and rounded handrails. Dense, vibrant green foliage envelops the walkway on either side—lush trees and shrubs with broad leaves arch over the path, their canopies forming a natural tunnel. In the distance, beyond the greenery, a cluster of modern high-rise buildings rises against a pale, overcast sky. The buildings are multi-storied, with glass and concrete facades, some featuring balconies and varied rooftop structures. The lighting is soft and diffused, suggesting either early morning or late afternoon under cloudy conditions. The man’s movement along the path creates a sense of forward progression, leading the viewer’s eye toward the distant urban skyline. The composition emphasizes the contrast between the natural, verdant surroundings and the structured, man-made architecture in the background." \
  --gradient_checkpointing \
  --mixed_precision="bf16" \
  --adam_weight_decay=1e-4 \
  --adam_epsilon=1e-8 \
  --vae_mini_batch=1 \
  --max_grad_norm=1 \
  --random_hw_adapt \
  --training_with_video_token_length \
  --enable_bucket \
  --uniform_sampling \
  --rank=128 \
  --network_alpha=64 \
  --grpo_beta 0.00 \
  --noise_level=1.2 \
  --diffusion_clip \
  --diffusion_clip_value=0.45 \
  --clip_range=1e-3 \
  --grpo_num_steps=16 \
  --grpo_cfg_scale=5.0 \
  --same_latent \
  --sde_window_size 5 \
  --sde_window_range 0 10 \
  --num_image_per_prompt=16 \
  --num_batches_per_epoch=2 \
  --target_name="q,k,v,ffn.0,ffn.2" \
  --boundary_type="high" \
  --reward_fn="HPSv3Reward" \
  --reward_fn_kwargs='{"HPSv3Reward": {"checkpoint_path": "models/Diffusion_Transformer/HPSv3/HPSv3.safetensors", "model_name_or_path": "models/Diffusion_Transformer/Qwen2-VL-7B-Instruct"}}' \
  --multi_reward_weights='{"HPSv3Reward": 1}' \
  --frame_sampling_strategy="all" \
  --train_mode="normal" \
  --save_state
```

### 3.7 Multi-Machine Distributed Training

**Suitable for**: Very large prompt pools, higher sampling throughput

#### 3.7.1 Environment Configuration

Assuming 2 machines with 8 GPUs each:

**Machine 0 (Master)**:
```bash
export MODEL_NAME="models/Diffusion_Transformer/Wan2.2-T2V-A14B"
export DATASET_NAME="datasets/X-Fun-Videos-Demo/"
export DATASET_META_NAME="datasets/X-Fun-Videos-Demo/metadata_add_width_height.json"
export MASTER_ADDR="192.168.1.100"
export MASTER_PORT=10086
export WORLD_SIZE=2
export NUM_PROCESS=16
export RANK=0
# NCCL_IB_DISABLE=1 and NCCL_P2P_DISABLE=1 are used in multi nodes without RDMA.
# export NCCL_IB_DISABLE=1
# export NCCL_P2P_DISABLE=1
NCCL_DEBUG=INFO

accelerate launch --main_process_ip=$MASTER_ADDR --main_process_port=$MASTER_PORT --num_machines=$WORLD_SIZE --num_processes=$NUM_PROCESS --machine_rank=$RANK --use_deepspeed --deepspeed_config_file config/zero_stage2_config.json --deepspeed_multinode_launcher standard scripts/wan2.2/train_grpo_lora.py \
  --config_path="config/wan2.2/wan_civitai_t2v.yaml" \
  --pretrained_model_name_or_path="$MODEL_NAME" \
  --train_data_dir="$DATASET_NAME" \
  --train_data_meta="$DATASET_META_NAME" \
  --image_sample_size=640 \
  --video_sample_size=640 \
  --token_sample_size=640 \
  --video_sample_stride=1 \
  --video_sample_n_frames=81 \
  --train_batch_size=1 \
  --video_repeat=1 \
  --gradient_accumulation_steps=1 \
  --dataloader_num_workers=8 \
  --num_train_epochs=100 \
  --checkpointing_steps=10 \
  --learning_rate=1e-04 \
  --seed=42 \
  --output_dir="output_dir_wan2.2_grpo_lora" \
  --validation_steps=10 \
  --validation_epochs=500 \
  --validation_prompts="A man walks away from the camera along a curving wooden boardwalk, his posture upright and his stride steady. He is dressed in a light gray short-sleeved shirt and gray shorts, with white sneakers visible beneath his feet. His dark hair is short and neatly trimmed, and his back is turned, obscuring his facial features. The boardwalk, constructed of parallel wooden planks, curves gently to the right, flanked on both sides by dark gray metal railings composed of vertical bars and rounded handrails. Dense, vibrant green foliage envelops the walkway on either side—lush trees and shrubs with broad leaves arch over the path, their canopies forming a natural tunnel. In the distance, beyond the greenery, a cluster of modern high-rise buildings rises against a pale, overcast sky. The buildings are multi-storied, with glass and concrete facades, some featuring balconies and varied rooftop structures. The lighting is soft and diffused, suggesting either early morning or late afternoon under cloudy conditions. The man’s movement along the path creates a sense of forward progression, leading the viewer’s eye toward the distant urban skyline. The composition emphasizes the contrast between the natural, verdant surroundings and the structured, man-made architecture in the background." \
  --gradient_checkpointing \
  --mixed_precision="bf16" \
  --adam_weight_decay=1e-4 \
  --adam_epsilon=1e-8 \
  --vae_mini_batch=1 \
  --max_grad_norm=1 \
  --random_hw_adapt \
  --training_with_video_token_length \
  --enable_bucket \
  --uniform_sampling \
  --rank=128 \
  --network_alpha=64 \
  --grpo_beta 0.00 \
  --noise_level=1.2 \
  --diffusion_clip \
  --diffusion_clip_value=0.45 \
  --clip_range=1e-3 \
  --grpo_num_steps=16 \
  --grpo_cfg_scale=5.0 \
  --same_latent \
  --sde_window_size 5 \
  --sde_window_range 0 10 \
  --num_image_per_prompt=16 \
  --num_batches_per_epoch=2 \
  --target_name="q,k,v,ffn.0,ffn.2" \
  --boundary_type="high" \
  --reward_fn="HPSv3Reward" \
  --reward_fn_kwargs='{"HPSv3Reward": {"checkpoint_path": "models/Diffusion_Transformer/HPSv3/HPSv3.safetensors", "model_name_or_path": "models/Diffusion_Transformer/Qwen2-VL-7B-Instruct"}}' \
  --multi_reward_weights='{"HPSv3Reward": 1}' \
  --frame_sampling_strategy="all" \
  --train_mode="normal" \
  --save_state
```

**Machine 1 (Worker)**:
```bash
export MODEL_NAME="models/Diffusion_Transformer/Wan2.2-T2V-A14B"
export DATASET_NAME="datasets/X-Fun-Videos-Demo/"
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

#### 3.7.2 Multi-Machine Training Notes

- **Network Requirements**:
   - RDMA/InfiniBand recommended (high performance)
   - Without RDMA, add environment variables:
     ```bash
     export NCCL_IB_DISABLE=1
     export NCCL_P2P_DISABLE=1
     ```

- **Data Synchronization**: All machines must be able to access the same data paths (NFS/shared storage), including the reward model weight paths.


---

## 4. Inference Testing

### 4.1 Inference Parameter Parsing

**Key Parameters**:

| Parameter | Description | Example Value |
|-----------|-------------|---------------|
| `GPU_memory_mode` | Memory management mode, see table below for options | `model_group_offload` |
| `ulysses_degree` | Head dimension parallelism degree, 1 for single GPU | 1 |
| `ring_degree` | Sequence dimension parallelism degree, 1 for single GPU | 1 |
| `fsdp_dit` | Use FSDP for Transformer during multi-GPU inference to save memory | `False` |
| `fsdp_text_encoder` | Use FSDP for text encoder during multi-GPU inference | `True` |
| `compile_dit` | Compile Transformer for faster inference (effective for fixed resolution) | `False` |
| `model_name` | Model path | `models/Diffusion_Transformer/Wan2.2-T2V-A14B` |
| `sampler_name` | Sampler type: `Flow`, `Flow_Unipc`, `Flow_DPM++` | `Flow_Unipc` |
| `transformer_path` | Path to load trained low-noise Transformer weights | `None` |
| `transformer_high_path` | Path to load trained high-noise Transformer weights (dual-Transformer models only) | `None` |
| `vae_path` | Path to load trained VAE weights | `None` |
| `lora_path` | Low-noise model LoRA weights path | `None` |
| `lora_high_path` | High-noise model LoRA weights path (dual-Transformer models only) | `None` |
| `sample_size` | Generated video resolution `[height, width]` | `[480, 832]` or `[832, 480]` |
| `video_length` | Number of video frames | `81` |
| `fps` | Frames per second | `16` |
| `weight_dtype` | Model weight precision, use `torch.float16` for GPUs without bf16 support | `torch.bfloat16` |
| `validation_image_start` | Reference image path for image-to-video (I2V/TI2V mode) | `"datasets/X-Fun-Images-Demo/train/00031-3640797216.png"` |
| `prompt` | Positive prompt describing generated content | `"A brown dog shaking head..."` |
| `negative_prompt` | Negative prompt to avoid certain content | `"low resolution, low quality..."` |
| `guidance_scale` | Guidance strength | 6.0 |
| `seed` | Random seed for reproducibility | 43 |
| `num_inference_steps` | Number of inference steps | 50 |
| `lora_weight` | Low-noise model LoRA weight strength | 0.55 |
| `lora_high_weight` | High-noise model LoRA weight strength (dual-Transformer models only) | 0.55 |
| `save_path` | Path to save generated videos | `samples/wan-videos-i2v` or `samples/wan-videos-t2v` |

**Memory Management Modes**:

| Mode | Description | Memory Usage |
|------|-------------|--------------|
| `model_full_load` | Entire model loaded to GPU | Highest |
| `model_full_load_and_qfloat8` | Full load + FP8 quantization | High |
| `model_cpu_offload` | Offload model to CPU after use | Medium |
| `model_cpu_offload_and_qfloat8` | CPU offload + FP8 quantization | Medium-Low |
| `model_group_offload` | Layer groups switch between CPU/CUDA | Low |
| `sequential_cpu_offload` | Layer-by-layer offload (slowest) | Lowest |

With `--save_state`, the inference LoRA is `checkpoint-N/lora_diffusion_pytorch_model.safetensors`. Training state is in `checkpoint-N/`. An adapter-only export is `checkpoint-N.safetensors`. For A14B, use `lora_high_path` for the high-noise expert and `lora_path` for the low-noise expert. TI2V-5B uses `lora_path`.

### 4.2 Text-to-Video (T2V) Inference

Set the training base model and LoRA at the top of `examples/wan2.2/predict_t2v.py`, then run it.

```python
model_name = "models/Diffusion_Transformer/Wan2.2-T2V-A14B"
lora_path = None
lora_high_path = "output_dir_wan2.2_grpo_lora/checkpoint-10/lora_diffusion_pytorch_model.safetensors"
lora_high_weight = 0.55
lora_weight = 0.55
```

```bash
python examples/wan2.2/predict_t2v.py
```

### 4.3 Image-to-Video (I2V) Inference

For image-to-video, configure the I2V base model and matching LoRA in `examples/wan2.2/predict_i2v.py`.

```python
model_name = "models/Diffusion_Transformer/Wan2.2-I2V-A14B"
lora_path = None
lora_high_path = "output_dir_wan2.2_i2v_grpo_lora/checkpoint-10/lora_diffusion_pytorch_model.safetensors"
lora_high_weight = 0.55
validation_image_start = "datasets/X-Fun-Images-Demo/train/00031-3640797216.png"
```

```bash
python examples/wan2.2/predict_i2v.py
```

### 4.3.1 Text-Image-to-Video (TI2V) Inference

For TI2V-5B, use `examples/wan2.2/predict_ti2v.py` and load the LoRA through `lora_path`.

```python
model_name = "models/Diffusion_Transformer/Wan2.2-TI2V-5B"
lora_path = "output_dir_wan2.2_ti2v_grpo_lora/checkpoint-10/lora_diffusion_pytorch_model.safetensors"
validation_image_start = "datasets/X-Fun-Images-Demo/train/00031-3640797216.png"
```

```bash
python examples/wan2.2/predict_ti2v.py
```

### 4.4 Multi-GPU Parallel Inference

**Suitable for**: High-resolution generation, accelerated inference

#### Install Parallel Inference Dependencies

```bash
pip install xfuser==0.4.2 yunchang==0.6.2
```

#### Configure Parallel Strategy

Edit `examples/wan2.2/predict_t2v.py`, `examples/wan2.2/predict_i2v.py`, or `examples/wan2.2/predict_ti2v.py`:

```python
# Ensure ulysses_degree × ring_degree = number of GPUs used
# For example, using 2 GPUs:
ulysses_degree = 2  # Head dimension parallelism
ring_degree = 1     # Sequence dimension parallelism
```

**Configuration Principles**:
- `ulysses_degree` must evenly divide the model's head count
- `ring_degree` splits along the sequence dimension, which affects communication overhead. Avoid using it when heads can be evenly divided.

**Configuration Examples**:

| GPU Count | ulysses_degree | ring_degree | Description |
|-----------|----------------|-------------|-------------|
| 1 | 1 | 1 | Single GPU |
| 4 | 4 | 1 | Head parallelism |
| 8 | 8 | 1 | Head parallelism |
| 8 | 4 | 2 | Hybrid parallelism |

#### Run Multi-GPU Inference

```bash
torchrun --nproc-per-node=2 examples/wan2.2/predict_t2v.py
```

---

## 5. Additional Resources

- **Official GitHub**: https://github.com/aigc-apps/VideoX-Fun
- **Supervised LoRA Training**: [README_TRAIN_LORA.md](./README_TRAIN_LORA.md)
- **Full Fine-Tuning Training**: [README_TRAIN.md](./README_TRAIN.md)
