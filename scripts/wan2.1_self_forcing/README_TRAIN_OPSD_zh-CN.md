# Wan2.1 Self-Forcing OPSD-V 训练指南

本文档介绍因果 Wan2.1 Self-Forcing 生成器的 **OPSD-V 后训练** 完整流程，涵盖环境配置、数据准备、分布式训练，以及使用官方或自训练权重进行推理。

> **什么是 OPSD-V 后训练？**
>
> OPSD-V 是面向少步因果视频生成器的 **on-policy 自蒸馏** 阶段：
>
> 1. **数据准备**：按与 `train_distill.py` 相同的格式准备视频数据集（`metadata.json` + 视频文件）；训练时在线用 Wan VAE 编码干净 latent、用 T5 编码 prompt。
> 2. **OPSD-V 训练**（`train_opsd.py`）：学生使用 **自身生成的 KV cache** 进行 rollout，**EMA teacher** 在相同的噪声 latent 与时间步上打分，但使用 **更干净的 GT 历史 cache**。只训练一个 LoRA 适配器及其 EMA 副本，基础 Self-Forcing 生成器保持冻结。
>
> 训练入口复用 `WanTransformer3DModel_SelfForcing`、`WanSelfForcingPipeline`、`ImageVideoDataset`、PEFT LoRA 与 `LORAFSDPEMA`，数据准备与 `train_distill.py` 一致。**不需要 critic、real-score model、第二份完整 transformer 或新的推理 pipeline。**

---

## 目录
- [一、环境配置](#一环境配置)
- [二、数据准备](#二数据准备)
  - [2.1 快速测试数据集](#21-快速测试数据集)
  - [2.2 数据集结构](#22-数据集结构)
  - [2.3 metadata.json 格式](#23-metadatajson-格式)
  - [2.4 相对路径与绝对路径使用方案](#24-相对路径与绝对路径使用方案)
- [三、OPSD-V 训练](#三opsd-v-训练)
  - [3.1 下载预训练模型](#31-下载预训练模型)
  - [3.2 快速开始（FSDP）](#32-快速开始fsdp)
  - [3.3 训练常用参数解析](#33-训练常用参数解析)
  - [3.4 训练验证](#34-训练验证)
  - [3.5 使用 DeepSpeed-Zero-2 训练](#35-使用-deepspeed-zero-2-训练)
  - [3.6 不使用 DeepSpeed 与 FSDP 训练](#36-不使用-deepspeed-与-fsdp-训练)
  - [3.7 多机分布式训练](#37-多机分布式训练)
- [四、推理测试](#四推理测试)
  - [4.1 推理参数解析](#41-推理参数解析)
  - [4.2 文生视频（T2V）推理](#42-文生视频t2v推理)
  - [4.3 多卡并行推理](#43-多卡并行推理)
- [五、更多资源](#五更多资源)

---

## 一、环境配置

**方式 1：使用 requirements.txt**

```bash
pip install -r requirements.txt
```

**方式 2：手动安装依赖**

```bash
pip install Pillow einops safetensors timm tomesd librosa "torch>=2.1.2" torchdiffeq torchsde decord datasets numpy scikit-image
pip install omegaconf SentencePiece imageio[ffmpeg] imageio[pyav] tensorboard beautifulsoup4 ftfy func_timeout onnxruntime
pip install "peft>=0.17.0" "accelerate>=0.25.0" "gradio>=3.41.2" "diffusers>=0.30.1" "transformers>=4.46.2"
pip install yunchang xfuser modelscope openpyxl
pip uninstall opencv-python opencv-contrib-python opencv-python-headless -y
pip install opencv-python-headless
pip install deepspeed==0.17.0 numpy==1.26.4
```

**方式 3：使用 docker**

使用 docker 时，请确保机器中已正确安装显卡驱动与 CUDA 环境，然后依次执行以下命令：

```bash
# 拉取镜像
docker pull mybigpai-public-registry.cn-beijing.cr.aliyuncs.com/easycv/torch_cuda:cogvideox_fun

# 进入容器
docker run -it -p 7860:7860 --network host --gpus all --security-opt seccomp:unconfined --shm-size 200g mybigpai-public-registry.cn-beijing.cr.aliyuncs.com/easycv/torch_cuda:cogvideox_fun
```

---

## 二、数据准备

OPSD-V 复用与 `train_distill.py` 相同的视频数据集格式：`metadata.json` 标注 + 视频文件。训练时脚本在线用 Wan VAE 将视频编码为干净 latent、用 T5 编码 prompt，因此数据只需按下方格式准备好即可，无需额外的预计算步骤。

### 2.1 快速测试数据集

我们提供了一个测试的数据集，其中包含若干训练数据。

```bash
# 下载官方示例数据集
modelscope download --dataset PAI/X-Fun-Videos-Demo --local_dir ./datasets/X-Fun-Videos-Demo
```

### 2.2 数据集结构

```
📦 datasets/
├── 📂 my_dataset/
│   ├── 📂 train/
│   │   ├── 📄 video001.mp4
│   │   ├── 📄 video002.mp4
│   │   └── 📄 ...
│   └── 📄 metadata.json
```

### 2.3 metadata.json 格式

**相对路径格式**（示例格式）：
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

**绝对路径格式**：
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

**关键字段说明**：
- `file_path`：视频路径（相对或绝对路径）
- `text`：视频描述（英文提示词）
- `type`：数据类型，固定为 `"video"`
- `width` / `height`：视频宽高（**最好提供**，用于分桶训练，如果不提供则自动在训练时读取，当数据存储在如oss这样的速度较慢的系统上时，可能会影响训练速度）。
  - 可以使用`scripts/process_json_add_width_and_height.py`文件对无width与height字段的json进行提取，支持处理图片与视频。
  - 使用方案为`python scripts/process_json_add_width_and_height.py --input_file datasets/X-Fun-Videos-Demo/metadata.json --output_file datasets/X-Fun-Videos-Demo/metadata_add_width_height.json`。

> 💡 OPSD-V 的 GT 历史 cache 与 window 长度直接取决于 latent 帧数。按启动脚本的 81 像素帧 / 21 latent 帧短窗口配置可直接使用示例数据；若要使用官方长视频设置（`--opsd_loss_frames=180 --opsd_max_loss_frames=243 --opsd_loss_start_frame=21`），请准备更长的视频（至少约 969 像素帧），或相应调低 `--opsd_loss_start_frame`。

### 2.4 相对路径与绝对路径使用方案

**相对路径**：

如果数据的路径为相对路径，则在训练脚本中设置：

```bash
export DATASET_NAME="datasets/X-Fun-Videos-Demo/"
export DATASET_META_NAME="datasets/X-Fun-Videos-Demo/metadata_add_width_height.json"
```

**绝对路径**：

如果数据的路径为绝对路径，则在训练脚本中设置：

```bash
export DATASET_NAME="datasets/X-Fun-Videos-Demo/"
export DATASET_META_NAME="/mnt/data/metadata_add_width_height.json"
```

> 💡 **建议**：如果数据集较小且存储在本地，推荐使用相对路径；如果数据集存储在外部存储（如 NAS、OSS）或多个机器共享存储，推荐使用绝对路径。

---

## 三、OPSD-V 训练

数据按第二章准备好后，即可对因果生成器进行 OPSD-V 后训练。

每个训练 step 上，训练脚本会：
1. 在线用 Wan VAE 将视频 batch 编码为干净 latent（GT），并用 T5 编码 prompt；
2. 按块执行学生 rollout，学生使用 **自身生成的 KV cache**，并遵循配置好的少步去噪调度；
3. **EMA teacher** 在相同的噪声 latent 与时间步上前向，但使用 **更干净的 GT 历史 cache**，以 flow（或 `x0`）损失让学生对齐 teacher 输出。去噪状态转移与 cache 更新均停止梯度。

Teacher 是 **同一个 generator 中的另一组 LoRA 权重**，仅在 teacher forward 时临时换入。

### 3.1 下载预训练模型

OPSD-V 需要 Wan2.1-T2V-1.3B 基础模型（config / VAE / text encoder）、Self-Forcing DMD 生成器（冻结的少步基础模型），以及可选的官方 OPSD-V LoRA（用于推理）。

```bash
# 创建模型目录
mkdir -p models/Diffusion_Transformer

# Wan2.1 T2V 基础模型（训练与验证都会用到）
modelscope download --model Wan-AI/Wan2.1-T2V-1.3B --local_dir models/Diffusion_Transformer/Wan2.1-T2V-1.3B

# Self-Forcing DMD 生成器；train_opsd.sh 读取 checkpoints/self_forcing_dmd.pt
hf download gdhe17/Self-Forcing --local-dir models/Diffusion_Transformer/Self-Forcing

# 可选：官方 OPSD-V LoRA，用于推理
modelscope download --model MeiGen-AI/OPSD-V --include checkpoints/opsdv_self_forcing_lora.pt --local_dir models/Diffusion_Transformer/OPSD-V
```

`train_opsd.py` 会从 `self_forcing_dmd.pt` 中加载 `generator_ema` 权重作为 OPSD-V 基础生成器，对应官方 `self_forcing_dmd_ema_as_generator.pt`。如果 checkpoint 位于其他位置，修改启动脚本中的 `SELF_FORCING_CKPT`。

### 3.2 快速开始（FSDP）

如果按照 **2.1 快速测试数据集下载数据** 与 **3.1 下载预训练模型下载权重**后，直接复制快速开始的启动指令进行启动。

推荐使用 FSDP 与 DeepSpeed-Zero-2 方案进行训练。启动脚本默认使用 FSDP。

直接复用启动脚本 [scripts/wan2.1_self_forcing/train_opsd.sh](./train_opsd.sh)：

```bash
export MODEL_NAME="models/Diffusion_Transformer/Wan2.1-T2V-1.3B/"
export DATASET_NAME="datasets/X-Fun-Videos-Demo/"
export DATASET_META_NAME="datasets/X-Fun-Videos-Demo/metadata_add_width_height.json"
export SELF_FORCING_CKPT="models/Diffusion_Transformer/Self-Forcing/checkpoints/self_forcing_dmd.pt"
NCCL_DEBUG=INFO

bash scripts/wan2.1_self_forcing/train_opsd.sh
```

启动脚本使用 FSDP 与 bf16，并按 `train_distill.sh` 的采样参数（启用 `--enable_bucket` 分桶采样、`640` 训练分辨率、`480×832` 固定输出、`video_sample_stride=2`、`81` 像素帧）配置数据；81 像素帧对应 21 latent 帧，因此启动脚本使用短 window 配置（`--opsd_loss_frames=21 --opsd_max_loss_frames=21 --opsd_loss_start_frame=0`）。如需使用官方长视频设置（`180` / `243` / `21`，见 3.3），请准备更长的视频。

启动脚本的完整命令如下：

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

> 💡 数据准备与 `train_distill.py` 完全一致：数据集、分桶采样器与 collate 函数复用其数据管线（`--enable_bucket`、`--token_sample_size` 以及 `--use_kv_cache_training` 的 latent 帧对齐），训练脚本在线调用 Wan VAE 与 T5，`--train_data_dir` / `--train_data_meta` 分别指向视频目录与 `metadata*.json`。

> 💡 FSDP 通过注册的 save/load hook 保存自己的 LoRA EMA 分片，精确续训与 DeepSpeed-Zero-2 完全一致。

### 3.3 训练常用参数解析

| 参数 | 说明 | 示例值 |
|-----------|-------------|---------------|
| `--pretrained_model_name_or_path` | 用于初始化因果生成器与配置的基础模型 | `models/Diffusion_Transformer/Wan2.1-T2V-1.3B` |
| `--config_path` | 模型配置 YAML | `config/wan2.1/wan_civitai.yaml` |
| `--train_data_dir` | 训练数据目录；视频路径为相对路径时作为根目录 | `datasets/X-Fun-Videos-Demo/` |
| `--transformer_path` | Self-Forcing DMD checkpoint；其 `generator_ema`（或 `generator`）权重用于初始化冻结的基础生成器 | `models/Diffusion_Transformer/Self-Forcing/checkpoints/self_forcing_dmd.pt` |
| `--train_data_meta` | 训练数据标注 JSON | `datasets/X-Fun-Videos-Demo/metadata_add_width_height.json` |
| `--image_sample_size` | 图像最大训练分辨率 | 640 |
| `--video_sample_size` | 视频最大训练分辨率 | 640 |
| `--fix_sample_size` | 固定训练/验证画布 `[height, width]`；OPSD-V 必需 | `480 832` |
| `--video_sample_stride` | 视频采样步幅 | 2 |
| `--video_sample_n_frames` | 视频采样帧数 | 81 |
| `--video_repeat` | 视频样本重复次数 | 1 |
| `--token_sample_size` | Token 采样尺寸 | 640 |
| `--enable_bucket` | 启用分桶训练，不裁剪图片/视频，按分辨率分组训练 | - |
| `--random_hw_adapt` | 自动缩放图片/视频到 `[min_size, max_size]` 范围内的随机尺寸 | - |
| `--training_with_video_token_length` | 根据 token 长度训练，支持任意分辨率 | - |
| `--use_kv_cache_training` | 使用 KV 缓存逐块训练（匹配原始 Self-Forcing）；OPSD-V 必需 | 开启 |
| `--train_batch_size` | 单卡 batch size | 1 |
| `--gradient_accumulation_steps` | 梯度累积步数 | 1 |
| `--dataloader_num_workers` | DataLoader worker 数 | 8 |
| `--num_train_epochs` | 训练 epoch 数 | 100 |
| `--max_train_steps` | 可选的优化步数硬上限 | `None` |
| `--checkpointing_steps` | 每 N 步保存一次 checkpoint（不设保留数量上限） | 50 |
| `--learning_rate` | 初始学习率 | 1e-05 |
| `--lr_scheduler` | 学习率调度器类型 | `constant_with_warmup` |
| `--lr_warmup_steps` | 学习率 warmup 步数 | 100 |
| `--seed` | 随机种子 | 42 |
| `--output_dir` | 输出目录 | `output_dir_wan2.1_self_forcing_opsd` |
| `--gradient_checkpointing` | 开启 gradient checkpointing | - |
| `--mixed_precision` | `fp16` / `bf16` | `bf16` |
| `--adam_beta1` / `--adam_beta2` | AdamW betas | 0.0 / 0.999 |
| `--adam_weight_decay` | AdamW weight decay | 0.0 |
| `--adam_epsilon` | AdamW epsilon | 1e-10 |
| `--max_grad_norm` | 梯度裁剪阈值 | 10.0 |
| `--vae_mini_batch` | VAE 编码时的迷你批次大小 | 1 |
| `--tokenizer_max_length` | 文本编码最大长度 | 512 |
| `--low_vram` | 在 CPU/GPU 之间换入换出 VAE 与 text encoder 以省显存 | 开启 |
| `--resume_from_checkpoint` | 续训路径或 `"latest"` | None |

**LoRA / EMA 参数：**

| 参数 | 说明 | 示例值 |
|-----------|-------------|---------------|
| `--rank` | LoRA rank | 256 |
| `--network_alpha` | LoRA alpha | 256 |
| `--lora_dropout` | LoRA dropout | 0.0 |
| `--target_name` | 逗号分隔的目标模块后缀 | `q,k,v,o,ffn.0,ffn.2` |
| `--use_ema` / `--no_use_ema` | 是否训练并使用 EMA teacher | `--use_ema` |
| `--ema_decay` | Teacher EMA 衰减 | 0.9999 |
| `--ema_start_step` | 从第几个优化步启动 EMA teacher；此前 teacher 回退为学生 | 0 |

**OPSD-V 参数**（默认值对应官方长视频设置；启动脚本为 81 帧快速数据把 window 覆盖为 21）：

| 参数 | 说明 | 示例值 |
|-----------|-------------|---------------|
| `--opsd_loss_type` | `flow` 或 `x0` matching | `flow` |
| `--opsd_loss_frames` | 采样 OPSD window 的 latent 帧数 | 180 |
| `--opsd_max_loss_frames` | window 可使用的最大 latent 帧数；`0` 表示使用全部 GT 帧 | 243 |
| `--opsd_loss_start_frame` | 跳过此 window 相对帧之前的损失 | 21 |
| `--opsd_loss_step_mode` | `all`、`prefix` 或 `single` | `all` |
| `--opsd_loss_flag` | `prefix` / `single` 的选择步；`-1` 表示随机采样 | -1 |
| `--opsd_shared_flag_per_window` | 整个 window 共享同一个采样步标记 | 开启 |
| `--opsd_window_start_override` | OPSD window 的固定起始帧；`-1` 表示随机采样 | 0 |
| `--opsd_backward_per_chunk` | 每个选中的损失项立即 backward，以降低激活显存；混合精度 FSDP 与梯度检查点同时使用时必须开启 | 开启 |
| `--opsd_use_gt_first_chunk` | 使用首个 GT chunk 初始化两个 cache | 开启 |
| `--opsd_use_relative_sink` | 对捕获的首块 sink 按历史相对帧位置重新施加 RoPE | 开启 |
| `--opsd_teacher_context_mode` | `gt_kv` 将较旧的 teacher 历史替换为 GT | `gt_kv` |
| `--opsd_student_context_mode` | 学生上下文模式（仅支持 `generated_kv`） | `generated_kv` |
| `--opsd_teacher_trajectory_mode` | Teacher 跟随 `student` 或自身 `teacher` 轨迹 | `student` |
| `--local_attn_size` | 局部注意力窗口，单位为 latent frame；`-1` 为全局 | 12 |
| `--sink_size` | 持久 sink 大小，单位为 latent frame | 3 |
| `--shift` | `FlowMatchEulerDiscreteScheduler` 的 shift 值 | 5.0 |
| `--num_frame_per_block` | 每个因果块的帧数 | 3 |
| `--independent_first_frame` | 第一帧独立生成；OPSD 训练要求 `num_frame_per_block=1` | - |
| `--denoising_step_indices_list` | rollout 使用的少步去噪调度 | `1000 750 500 250` |
| `--train_sampling_steps` | 训练采样步数 | 1000 |
| `--context_noise` | Context noise 水平（与下游推理配置一致） | 0 |

> 💡 `--opsd_student_context_mode=generated_kv` 是支持的学生上下文模式。`--opsd_use_relative_sink` 会捕获首个 GT chunk 的 pre-RoPE sink K/V，并在后续 chunk 按历史相对帧位置重新施加 RoPE，与官方 OPSD-V 推理 cache 策略一致。局部窗口需容纳 sink 和当前块；推理时若 sink 大于一帧，设置 `independent_first_frame=False`。上游可选的 future-GT teacher context 没有作为独立模式暴露。

### 3.4 训练验证

**验证参数（可选）：**

| 参数 | 说明 | 示例 |
|-----------|-------------|---------|
| `--validation_steps` | 每 N 步运行一次验证（需同时提供 `--validation_prompts`） | 500 |
| `--validation_epochs` | 每 N 个 epoch 运行一次验证（需同时提供 `--validation_prompts`） | 500 |
| `--validation_prompts` | 验证视频生成使用的 prompt | 英文 prompt |
| `--video_sample_size` | 验证采样尺寸 | 640 |
| `--video_sample_n_frames` | 验证视频帧数 | 81 |
| `--fix_sample_size` | 验证时使用的固定 `[height, width]` | `480 832` |

验证复用 `WanSelfForcingPipeline`，并按 `--opsd_use_relative_sink` 选择 OPSD-V 的 cache 策略（relative sink）。

### 3.5 使用 DeepSpeed-Zero-2 训练

除 FSDP 外，也支持 DeepSpeed-Zero-2（即 `train_distill.sh` 使用的后端）。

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

### 3.6 不使用 DeepSpeed 与 FSDP 训练

**该方案并不被推荐，因为没有显存节约后端，容易造成显存不足**。这里仅提供训练Shell用于参考训练。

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

### 3.7 多机分布式训练

**适合场景**：超大规模数据集、需要更快的训练速度

#### 3.7.1 环境配置

假设有 2 台机器，每台 8 张 GPU：

**Machine 0（Master）**：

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

**Machine 1（Worker）**：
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

#### 3.7.2 多机训练注意事项

- **网络要求**：
   - 推荐 RDMA/InfiniBand（高性能）
   - 无 RDMA 时添加环境变量：
     ```bash
     export NCCL_IB_DISABLE=1
     export NCCL_P2P_DISABLE=1
     ```

- **数据同步**：所有机器必须能够访问相同的数据路径（NFS/共享存储）

- **Checkpoint**：不设数量上限。续训时添加 `--resume_from_checkpoint="latest"`。

---

## 四、推理测试

每个 `output_dir_wan2.1_self_forcing_opsd/checkpoint-{N}/` 包含：

| 文件 | 说明 |
|------|------|
| `lora_diffusion_pytorch_model.safetensors` | PEFT 格式的可训练 LoRA（可直接作为 `predict_t2v_opsd.py` 的 `lora_path`） |
| `lora_diffusion_pytorch_model_compatible_with_comfyui.safetensors` | 同一 LoRA 的 Kohya / ComfyUI 格式 |
| `lora_diffusion_pytorch_model_ema.safetensors` | PEFT 格式的 EMA teacher LoRA |
| `lora_diffusion_pytorch_model_ema_compatible_with_comfyui.safetensors` | EMA teacher LoRA 的 Kohya / ComfyUI 格式 |
| LoRA EMA 分片 | 精确续训所需的逐 rank EMA 状态 |
| Accelerator state | 优化器 / 调度器 / scaler 状态（`--resume_from_checkpoint=latest`） |
| `training_progress.json` | global step / epoch 标记 |

官方 OPSD-V checkpoint（`opsdv_self_forcing_lora.pt`）包含 `generator_lora` 与可选的 `generator_ema` 分支；`predict_t2v_opsd.py` 默认使用非 EMA 的 `generator_lora` 分支（`use_lora_ema=False`）。

### 4.1 推理参数解析

**关键参数说明**：

| 参数 | 说明 | 示例值 |
|------|------|-------|
| `GPU_memory_mode` | GPU 显存模式，见下表 | `model_full_load` |
| `ulysses_degree` | 多卡推理的 Ulysses 并行度 | 1 |
| `ring_degree` | 多卡推理的 Ring 并行度 | 1 |
| `fsdp_dit` | 多卡推理时对 Transformer 使用 FSDP 以省显存 | `False` |
| `fsdp_text_encoder` | 多卡推理时对 text encoder 使用 FSDP | `True` |
| `compile_dit` | 编译 Transformer 加速推理（固定分辨率下有效） | `False` |
| `model_name` | 模型路径 | `models/Diffusion_Transformer/Wan2.1-T2V-1.3B` |
| `sampler_name` | 采样器类型：`Flow`、`Flow_Unipc`、`Flow_DPM++` | `Flow` |
| `transformer_path` | Self-Forcing DMD 基础生成器（加载 `generator_ema`） | `"models/Diffusion_Transformer/Self-Forcing/checkpoints/self_forcing_dmd.pt"` |
| `vae_path` | 训练后的 VAE 权重路径 | `None` |
| `lora_path` | OPSD-V LoRA 路径（官方或自训练） | `models/Diffusion_Transformer/OPSD-V/checkpoints/opsdv_self_forcing_lora.pt` |
| `use_lora_ema` | 使用 `generator_ema` 分支而非 `generator_lora` | `False` |
| `sample_size` | 生成视频分辨率 `[height, width]` | `[480, 832]` |
| `video_length` | 生成的像素帧数 | 81 |
| `fps` | 视频帧率 | `16` |
| `weight_dtype` | 模型权重 dtype，不支持 bf16 的显卡使用 `torch.float16` | `torch.bfloat16` |
| `num_frame_per_block` | 每个 block 生成的帧数（1 为标准 causal，越大越快但更耗显存） | 3 |
| `local_attn_size` | 局部注意力窗口大小（-1 为全局注意力） | 12 |
| `sink_size` | OPSD-V relative-sink 注意力的持久 sink 大小 | 3 |
| `use_relative_sink` | 对捕获的首块 sink 按历史相对帧位置重新施加 RoPE | `True` |
| `independent_first_frame` | 首帧是否独立生成 | `False` |
| `context_noise` | 生成时的 context noise 水平 | 0.0 |
| `prompt` | 描述生成内容的提示词 | `"A stylish woman walks down a Tokyo street..."` |
| `negative_prompt` | 负向提示词 | 中文负向提示词 |
| `guidance_scale` | Guidance 强度（蒸馏模型通常为 1.0） | 1.0 |
| `seed` | 随机种子 | 43 |
| `num_inference_steps` | 推理步数（蒸馏模型通常为 4） | 4 |
| `shift` | 调度器 shift 值 | 5 |
| `stochastic_sampling` | 是否启用随机采样 | `True` |
| `lora_weight` | LoRA 权重强度 | 1.0 |
| `save_path` | 生成视频保存路径 | `samples/wan-videos-self-forcing-opsd-t2v` |

**GPU 显存模式说明**：

| 模式 | 说明 | 显存占用 |
|------|------|---------|
| `model_full_load` | 整个模型加载到 GPU | 最高 |
| `model_full_load_and_qfloat8` | 全量加载 + FP8 量化 | 高 |
| `model_cpu_offload` | 用完后把模型卸载到 CPU | 中等 |
| `model_cpu_offload_and_qfloat8` | CPU 卸载 + FP8 量化 | 中低 |
| `model_group_offload` | 按层组在 CPU/CUDA 之间切换 | 低 |
| `sequential_cpu_offload` | 逐层卸载（最慢） | 最低 |

### 4.2 文生视频（T2V）推理

使用官方 OPSD-V 权重进行单卡推理：

```bash
python examples/wan2.1_self_forcing/predict_t2v_opsd.py
```

脚本以 `self_forcing_dmd.pt` 的 `generator_ema` 作为基础生成器，以 `opsdv_self_forcing_lora.pt` 作为 OPSD-V LoRA，并启用 `local_attn_size=12`、`sink_size=3` 与 relative sink。

按需修改 `examples/wan2.1_self_forcing/predict_t2v_opsd.py`。首次推理时请重点关注以下关键参数，其余参数请参考上文的推理参数说明。

```python
# 根据显存选择
GPU_memory_mode = "model_full_load"
# 你的实际模型路径
model_name = "models/Diffusion_Transformer/Wan2.1-T2V-1.3B"
# Self-Forcing DMD 基础生成器
transformer_path = "models/Diffusion_Transformer/Self-Forcing/checkpoints/self_forcing_dmd.pt"
# 官方或自训练的 OPSD-V LoRA
lora_path = "models/Diffusion_Transformer/OPSD-V/checkpoints/opsdv_self_forcing_lora.pt"
# 蒸馏模型通常使用 4 步
num_inference_steps = 4
# 蒸馏模型的 guidance_scale 通常为 1.0
guidance_scale = 1.0

# OPSD-V 因果推理配置
num_frame_per_block = 3
local_attn_size = 12
sink_size = 3
use_relative_sink = True
independent_first_frame = False
context_noise = 0.0

# 根据生成内容填写
prompt = "A stylish woman walks down a Tokyo street filled with warm glowing neon and animated city signage."
# ...
```

> 💡 使用自训练 LoRA 时，将 `lora_path` 指向 `output_dir_wan2.1_self_forcing_opsd/checkpoint-500/lora_diffusion_pytorch_model.safetensors`；使用官方长视频设置时，将 `video_length` 设为 969（243 latent 帧）。自训练 checkpoint 还提供 `lora_diffusion_pytorch_model_ema_compatible_with_comfyui.safetensors`，现有 `predict_t2v*.py` 脚本可以通过其 `lora_path` 参数直接加载。

### 4.3 多卡并行推理

**适用场景**：高分辨率生成、推理加速

#### 安装并行推理依赖

```bash
pip install xfuser==0.4.2 yunchang==0.6.2
```

#### 配置并行策略

编辑 `examples/wan2.1_self_forcing/predict_t2v_opsd.py`：

```python
# 确保 ulysses_degree × ring_degree = 使用的 GPU 数
# 例如使用 2 张卡：
ulysses_degree = 2  # Head 维度并行
ring_degree = 1     # 序列维度并行
```

**配置原则**：
- 模型 head 数必须能被 `ulysses_degree` 整除
- `ring_degree` 在序列维度切分，会带来通信开销；head 能整除时尽量避免使用

**配置示例**：

| GPU 数 | ulysses_degree | ring_degree | 说明 |
|---------|---------------|-------------|------|
| 1 | 1 | 1 | 单卡 |
| 4 | 4 | 1 | Head 并行 |
| 8 | 2 | 4 | 混合并行 |
| 8 | 4 | 2 | 混合并行 |

#### 运行多卡推理

```bash
torchrun --nproc-per-node=2 examples/wan2.1_self_forcing/predict_t2v_opsd.py
```

---

## 五、更多资源

- **官方 GitHub（VideoX-Fun）**：https://github.com/aigc-apps/VideoX-Fun
- **Self-Forcing**：https://github.com/guandeh17/Self-Forcing
- **OPSD-V**：https://github.com/MeiGen-AI/opsd-v
- **官方 OPSD-V 权重**：https://modelscope.cn/models/MeiGen-AI/OPSD-V
- **ODE 回归预训练指南**：[README_TRAIN_ODE.md](./README_TRAIN_ODE.md)
- **Self-Forcing 蒸馏指南**：[README_TRAIN_DISTILL.md](./README_TRAIN_DISTILL.md)
