# Wan2.2 GRPO LoRA 训练指南

本文档提供 Wan2.2 GRPO（Group Relative Policy Optimization）LoRA 强化微调的完整流程，包括环境配置、Prompt 数据准备、Reward 模型配置、多种分布式训练策略和推理测试。

> **说明**：Wan2.2 A14B 使用高噪声和低噪声两个 Transformer，TI2V-5B 使用单 Transformer。本指南默认训练 T2V-A14B 的高噪声专家。

---

## 目录
- [一、环境配置](#一环境配置)
- [二、数据准备](#二数据准备)
  - [2.1 快速测试数据集](#21-快速测试数据集)
  - [2.2 数据集结构](#22-数据集结构)
  - [2.3 metadata.json 格式](#23-metadatajson-格式)
  - [2.4 相对路径与绝对路径使用方案](#24-相对路径与绝对路径使用方案)
- [三、GRPO 训练](#三grpo-训练)
  - [3.1 下载预训练模型与 Reward 模型](#31-下载预训练模型与-reward-模型)
  - [3.2 快速开始（FSDP）](#32-快速开始fsdp)
  - [3.3 GRPO 专用参数解析](#33-grpo-专用参数解析)
  - [3.4 训练验证](#34-训练验证)
  - [3.5 使用 DeepSpeed-Zero-2 训练](#35-使用-deepspeed-zero-2-训练)
  - [3.6 其他后端](#36-其他后端)
  - [3.7 多机分布式训练](#37-多机分布式训练)
- [四、推理测试](#四推理测试)
  - [4.1 推理参数解析](#41-推理参数解析)
  - [4.2 文生视频（T2V）推理](#42-文生视频t2v推理)
  - [4.3 图生视频（I2V）推理](#43-图生视频i2v推理)
  - [4.4 多卡并行推理](#44-多卡并行推理)
- [五、更多资源](#五更多资源)

---

## 一、环境配置

**方式 1：使用requirements.txt**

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

**GRPO 额外依赖**

Reward 模型的依赖取决于所选的 `--reward_fn`：

```bash
# 使用 HPSv3Reward 时安装 Qwen2-VL 和 LoRA 所需的依赖
pip install "transformers==4.51.3" "peft>=0.17.0" huggingface_hub

# 使用 HPSReward（HPS v2/v2.1）时安装
pip install hpsv2
```

- `MPSReward` 首次运行会自动从 PAI OSS 下载 `MPS_overall.pth` 到 `torch.hub` 缓存目录。
- `PickScoreReward` 与 `AestheticReward` 首次运行会自动从 Hugging Face 下载对应的 CLIP/SigLIP 底座。
- 若训练机器无法联网，请提前把权重下载到本地并在 `--reward_fn_kwargs` 中填入本地路径，详见 [Reward 模型配置](#reward-模型配置)。

**方式 3：使用docker**

使用docker的情况下，请保证机器中已经正确安装显卡驱动与CUDA环境，然后以此执行以下命令：

```
# pull image
docker pull mybigpai-public-registry.cn-beijing.cr.aliyuncs.com/easycv/torch_cuda:cogvideox_fun

# enter image
docker run -it -p 7860:7860 --network host --gpus all --security-opt seccomp:unconfined --shm-size 200g mybigpai-public-registry.cn-beijing.cr.aliyuncs.com/easycv/torch_cuda:cogvideox_fun
```

---

## 二、数据准备

### 2.1 快速测试数据集

我们提供了一个测试数据集，其中包含若干视频训练数据。第 4.3 节的 I2V 推理示例使用图像示例数据集，可按需取消注释后下载。

```bash
modelscope download --dataset PAI/X-Fun-Videos-Demo --local_dir ./datasets/X-Fun-Videos-Demo
# modelscope download --dataset PAI/X-Fun-Images-Demo --local_dir ./datasets/X-Fun-Images-Demo
```

### 2.2 数据集结构

normal 模式只需标注文件；i2v 和 ti2v 模式还需要对应的视频或图片。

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

Wan2.2 的 `normal` 模式使用 `TextDataset`，只读取 `text`。`i2v` 和 `ti2v` 使用 `ImageVideoDataset`，需要视频或图片标注。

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

**字段说明**：
- `text`：采样和 Reward 打分使用的提示词
- `file_path`：视频或图片路径，相对路径以 `--train_data_dir` 为根目录
- `type`：视频使用 `video`，图片使用 `image`
- `width` / `height`：媒体宽高，供分桶使用

`i2v` 和 `ti2v` 从视频起始帧或图片取得图像条件。采样尺寸由 `--video_sample_size`、`--fix_sample_size` 和分桶参数决定。

**Prompt 池设计建议**

GRPO 的学习信号来自「同一个 prompt 的多个采样视频之间的相对好坏」，因此 prompt 池的规模与多样性直接决定训练效果：

- **prompt 数量**：建议不少于 `num_batches_per_epoch × train_batch_size × num_processes ÷ num_image_per_prompt` 的数量级，否则同一个 epoch 内会反复出现同一批 prompt。进程数量和分组情况会影响每轮覆盖的 prompt 数量，若 prompt 池过小，模型很容易过拟合到少数几条提示词上。
- **监控 `zero_std_ratio`**：该指标表示「组内 Reward 标准差为 0 的 prompt 占比」。当占比持续偏高时，说明同一 prompt 的采样结果没有差异（要么模型已经收敛到该 prompt，要么 Reward 模型区分不开），优势信号会退化，此时应扩充 prompt 池或更换/组合 Reward 模型。
- **提示词风格**：Reward 模型（尤其是 HPS 系列）对训练数据风格的分布敏感，prompt 池应尽量覆盖你希望提升的目标分布，而不是照抄验证用的提示词。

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
export DATASET_NAME="$PWD/datasets/X-Fun-Videos-Demo"
export DATASET_META_NAME="$DATASET_NAME/metadata_add_width_height.json"
```

---

## 三、GRPO 训练

### 3.1 下载预训练模型与 Reward 模型

第一个模型用于快速开始，其他模型按需取消注释后下载。

```bash
mkdir -p models/Diffusion_Transformer
modelscope download --model Wan-AI/Wan2.2-T2V-A14B --local_dir models/Diffusion_Transformer/Wan2.2-T2V-A14B
# modelscope download --model Wan-AI/Wan2.2-I2V-A14B --local_dir models/Diffusion_Transformer/Wan2.2-I2V-A14B
# modelscope download --model Wan-AI/Wan2.2-TI2V-5B --local_dir models/Diffusion_Transformer/Wan2.2-TI2V-5B
huggingface-cli download MizzenAI/HPSv3 --local-dir models/Diffusion_Transformer/HPSv3
huggingface-cli download Qwen/Qwen2-VL-7B-Instruct --local-dir models/Diffusion_Transformer/Qwen2-VL-7B-Instruct
```

> **说明**：`HPSv3Reward` 的 `checkpoint_path` 留空时会自动通过 `hf_hub_download("MizzenAI/HPSv3", "HPSv3.safetensors")` 联网下载；`Qwen2-VL-7B-Instruct` 底座同理会走在线下载。离线环境请显式指定本地路径。

### 3.2 快速开始（FSDP）

按照 2.1 和 3.1 准备数据及模型后，可使用 FSDP 启动训练。

本例要求 `num_batches_per_epoch × train_batch_size × GPU 数` 能被 `num_image_per_prompt` 整除；使用更少 GPU 时需相应调整批次数。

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

> **说明**：其他常用参数包括 `--clip_range`（默认 `1e-5`）、`--adv_clip_max`（默认 `5.0`）、`--grpo_beta`（默认 `0.0`，即不加 KL 约束）、`--use_peft_lora`、`--low_vram`，可按需追加，含义见 [3.3 GRPO 专用参数解析](#33-grpo-专用参数解析)。

继续训练时使用相同的基座、数据和分布式配置。切换训练后端时使用新的 `--output_dir`。

### 3.3 GRPO 专用参数解析

**GRPO 核心参数**：

| 参数 | 说明 | 默认值 | 示例值 |
|-----|------|--------|-------|
| `--grpo_sde_type` | 随机转移方式，可选 `sde` 和 `cps` | `sde` | `sde` |
| `--diffusion_clip` / `--diffusion_clip_value` | 限制 SDE 转移噪声标准差 | False / 0.45 | 见命令 |
| `--frame_sampling_strategy` | 图像 Reward 的取帧方式，视频 Reward 接收生成视频 | `random_mid` | 见命令 |
| `--grpo_num_steps` | 采样阶段的去噪步数 | 20 | 16 |
| `--grpo_cfg_scale` | 采样与训练回放使用的 CFG 强度 | 4.5 | 5 |
| `--noise_level` | SDE 转移噪声强度 | 1.2 | 1.2 |
| `--sde_window_size` | 参与训练的随机转移步数，0 使用全部符合条件的转移步 | 2 | 5 |
| `--sde_window_range` | SDE 候选区间 `[start, end)`，窗口受可用转移步约束 | `0 10` | `0 10` |
| `--clip_range` | PPO 比率裁剪范围 | 1e-5 | 1e-3 |
| `--adv_clip_max` | 优势值截断上下限 `±adv_clip_max`，抑制离群样本主导梯度 | 5.0 | 5.0 |
| `--grpo_beta` | 参考策略正则项的系数 | 0.0 | 0.0 |
| `--num_image_per_prompt` | 每组轨迹数量，组内轨迹来自同一条标注且 latent 尺寸相同。 | 16 | 16 |
| `--same_latent` | 组内共享初始噪声，每条轨迹独立抽取转移噪声 | False | True |
| `--num_batches_per_epoch` | 每轮每卡采样批数的目标，组内统计时按需向上调整以容纳完整组 | 16 | 2 |
| `--reward_fn` | Reward 类名，多个模型用逗号分隔 | `VideoReward` | `HPSv3Reward` |
| `--reward_fn_kwargs` | JSON 字符串形式的 Reward 模型构造参数，详见 [Reward 模型配置](#reward-模型配置) | None | 见示例 |
| `--multi_reward_weights` | 多 Reward 时各 Reward 优势的组合权重（JSON），不填则等权，填写后会自动归一化 | None | `'{"HPSv3Reward": 1}'` |
| `--per_prompt_stat_tracking` | 按组归一化优势。`--no-per_prompt_stat_tracking` 切换到全局归一化。组大小为 1 时自动切到全局归一化。 | True | - |
| `--global_std` | 用完整组的奖励标准差缩放组内中心化优势。组内奖励同分时，优势为零。`--no-global_std` 使用各组标准差。 | True | - |

**LoRA 与通用训练参数**：

| 参数 | 说明 | 示例值 |
|-----|------|-------|
| `--config_path` | 与预训练模型匹配的配置文件 | 见训练命令 |
| `--video_sample_n_frames` | 采样视频帧数 | 81 |
| `--train_mode` | T2V 使用 `normal`，图像条件训练使用 `i2v` 或 `ti2v` | `normal` |
| `--save_state` | 保存可继续训练的 Accelerate 状态 | 启用 |
| `--validation_paths` | 图像条件验证的参考媒体路径 | 见下文 |
| `--boundary_type` | 选择 `high`、`low` 专家或单模型的 `full` | `high` |
| `--lora_high_path` | 低噪专家训练时加载高噪 LoRA | None |
| `--pretrained_model_name_or_path` | 预训练模型路径 | `models/Diffusion_Transformer/Wan2.2-T2V-A14B` |
| `--train_data_meta` | Prompt 标注 JSON 路径 | `datasets/X-Fun-Videos-Demo/metadata_add_width_height.json` |
| `--train_batch_size` | 每批次样本数 | 1 |
| `--image_sample_size` / `--video_sample_size` | 图像与视频的采样尺寸 | 640 |
| `--fix_sample_size` | 固定分辨率 `[高度, 宽度]`，与 `--enable_bucket` 配合使用 | None |
| `--random_hw_adapt` | 启用宽高分桶适配 | - |
| `--gradient_accumulation_steps` | 调节采样批次和选中时间步上的梯度累积间隔。 | 1 |
| `--dataloader_num_workers` | DataLoader 子进程数 | 8 |
| `--num_train_epochs` | 数据集训练 epoch 数 | 100 |
| `--checkpointing_steps` | 每 N 个采样轮保存一次。一次采样轮可以包含多次优化器更新。 | 10 |
| `--learning_rate` | 初始学习率 | 1e-04 |
| `--max_grad_norm` | 梯度裁剪阈值 | 1 |
| `--seed` | 随机种子 | 42 |
| `--output_dir` | 输出目录 | `output_dir_wan2.2_grpo_lora` |
| `--gradient_checkpointing` | 激活重计算 | - |
| `--mixed_precision` | 混合精度：`fp16/bf16` | `bf16` |
| `--rank` | LoRA 更新矩阵的维度（rank 越大表达能力越强，但显存占用越高） | 128 |
| `--network_alpha` | LoRA 更新矩阵的缩放系数（通常设置为 rank 的一半或相同） | 64 |
| `--target_name` | 应用 LoRA 的目标模块，逗号分隔 | `q,k,v,ffn.0,ffn.2` |
| `--use_peft_lora` | 使用 PEFT 模块添加 LoRA（更省显存），会额外产出 ComfyUI 兼容权重 | - |
| `--low_vram` | 启用低显存模式 | - |
| `--resume_from_checkpoint` | 传入 `--output_dir` 下的训练状态目录名，例如 `checkpoint-10`。输出目录集中存放训练状态目录时可用 `latest`。 | None |
| `--validation_steps` / `--validation_epochs` / `--validation_prompts` | 验证触发频率与验证提示词 | 见 [3.4](#34-训练验证) |

Wan2.2 的基座、YAML、训练模式和专家需要配套选择。

| 基座 | `--config_path` | `--train_mode` | `--boundary_type` |
|--|--|--|--|
| T2V-A14B | `config/wan2.2/wan_civitai_t2v.yaml` | `normal` | `high` / `low` |
| I2V-A14B | `config/wan2.2/wan_civitai_i2v.yaml` | `i2v` | `high` / `low` |
| TI2V-5B | `config/wan2.2/wan_civitai_5b.yaml` | `ti2v` | `full` |
| Fun-T2V-A14B-2.2VAE | `config/wan2.2/wan_civitai_t2v_2.2vae.yaml` | `normal` | `high` / `low` |

I2V 验证需要一条提示词对应一个媒体路径。训练 I2V 高噪专家时，在训练命令中替换以下参数。

```bash
--pretrained_model_name_or_path="models/Diffusion_Transformer/Wan2.2-I2V-A14B" \
--config_path="config/wan2.2/wan_civitai_i2v.yaml" \
--train_mode="i2v" \
--boundary_type="high" \
--output_dir="output_dir_wan2.2_i2v_grpo_lora" \
--validation_prompts="A person walking through a forest" \
--validation_paths="train/00000000.mp4"
```

训练 TI2V-5B 时，使用对应基座、配置与输出目录。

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

训练低噪专家时，可通过 `--lora_high_path` 加载高噪 LoRA。该路径使用仓库的 LoRA 网络，秩、alpha 和目标层需与导出时一致，并且不使用 `--use_peft_lora`。在 T2V 启动命令中替换以下参数。

```bash
--boundary_type="low" \
--lora_high_path="output_dir_wan2.2_grpo_lora/checkpoint-10/lora_diffusion_pytorch_model.safetensors" \
--output_dir="output_dir_wan2.2_grpo_low"
```

#### Reward 模型配置

`--reward_fn_kwargs` 是 JSON 字符串。单 Reward 时既可以写成扁平结构，也可以写成 `{"Reward名": {...}}` 嵌套结构；多 Reward 时必须使用嵌套结构。

**图像和视频 Reward 的构造参数**：

| Reward | 关键 kwargs | 说明 |
|--------|-------------|------|
| `VideoAlignReward` | `model_path`、`model_name_or_path`、`reward_dim` | 使用 VideoReward 与 Qwen2-VL-2B 对视频打分，权重准备见 [Reward LoRA 指南](../wan2.2/README_TRAIN_REWARD_zh-CN.md#22-reward-模型权重) |
| `HPSv3Reward` | `checkpoint_path`、`model_name_or_path` | 基于 Qwen2-VL-7B 的偏好模型；`checkpoint_path` 留空则自动从 `MizzenAI/HPSv3` 下载 `HPSv3.safetensors`，`model_name_or_path` 指向本地 `Qwen2-VL-7B-Instruct` |
| `HPSReward` | `model_path`、`version` | HPS v2 / v2.1，`version` 取 `"v2.0"` 或 `"v2.1"`，需额外安装 `hpsv2` |
| `PickScoreReward` | `model_path`、`processor_name_or_path` | 默认 `yuvalkirstain/PickScore_v1` + `laion/CLIP-ViT-H-14-laion2B-s32B-b79K`，联网可自动下载 |
| `MPSReward` | `model_path`、`processor_name_or_path` | 默认自动下载 `MPS_overall.pth`；`model_path` 可指定本地 `.pth` |
| `AestheticReward` | `encoder_path`、`predictor_path`、`version` | `version` 取 `"v2"`（需 `clip-vit-large-patch14` + 美学 MLP 权重）或 `"v2.5"`（需 `siglip-so400m-patch14-384`）；纯美学打分，不使用 prompt |

> **注意**：GRPO 使用 `get_reward` 的原始分值并自行归一化。`max_reward` 和 `loss_scale` 不影响该分值，`HPSv3Reward` / `VideoAlignReward` 无需开启 `differentiable`。`VideoAlignReward` 是视频类 Reward，可直接对生成视频打分。

**单 Reward 示例**：

```bash
  --reward_fn="HPSv3Reward" \
  --reward_fn_kwargs='{"HPSv3Reward": {"checkpoint_path": "models/Diffusion_Transformer/HPSv3/HPSv3.safetensors", "model_name_or_path": "models/Diffusion_Transformer/Qwen2-VL-7B-Instruct"}}' \
  --multi_reward_weights='{"HPSv3Reward": 1}'
```

**多 Reward 组合示例**（对每个 Reward 分别计算优势，再按归一化后的权重求和）：

```bash
  --reward_fn="HPSv3Reward,MPSReward" \
  --reward_fn_kwargs='{"HPSv3Reward": {"checkpoint_path": "models/Diffusion_Transformer/HPSv3/HPSv3.safetensors", "model_name_or_path": "models/Diffusion_Transformer/Qwen2-VL-7B-Instruct"}, "MPSReward": {}}' \
  --multi_reward_weights='{"HPSv3Reward": 0.7, "MPSReward": 0.3}'
```

多 Reward 时 TensorBoard 会额外记录 `{Reward名}_reward_mean`、`{Reward名}_advantage_mean`、`{Reward名}_weight` 等指标，便于观察两个模型是否出现互相拉扯。

### 3.4 训练验证

你可以配置验证参数，在训练过程中定期生成测试视频，以便监控训练进度和模型质量。

| 参数 | 说明 | 推荐值 |
|------|------|--------|
| `--validation_steps` | 每 N 个采样轮执行一次验证 | 100 |
| `--validation_epochs` | 每 N 个 epoch 执行一次验证 | 100 |
| `--validation_prompts` | 验证视频的提示词 | 英文提示词 |
| `--validation_paths` | I2V/TI2V 验证使用的参考媒体，每条提示词对应一个路径 | 见 3.3 节 |

`--max_train_steps`、`--validation_steps` 和 checkpoint 编号都以采样轮计数。每轮用固定的策略权重收集轨迹，并可执行多次优化器更新。

验证使用对应的 Wan 推理 pipeline，`guidance_scale` 和去噪步数分别使用 `--grpo_cfg_scale` 和 `--grpo_num_steps`。视频保存在 `output_dir/sample/`。

### 3.5 使用 DeepSpeed-Zero-2 训练

也可使用 DeepSpeed-Zero-2 启动训练。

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

### 3.6 其他后端

#### 3.6.1 使用 DeepSpeed-Zero-3 训练

**DeepSpeed-Zero-3**：与 DeepSpeed-Zero-2 的差别仅在于启动参数换成 `config/zero_stage3_config.json`。Zero-3 与 FSDP-3 会自动把 `--save_state` 置为 True，此时 checkpoint 是包含优化器状态的目录 `output_dir/checkpoint-{global_step}/`，恢复训练使用 `--resume_from_checkpoint="latest"`。

#### 3.6.2 不使用 DeepSpeed 与 FSDP 训练

不使用 DeepSpeed 与 FSDP 时，请根据模型大小确认显存是否足够。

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

### 3.7 多机分布式训练

**适合场景**：超大规模 prompt 池、需要更快的采样吞吐

#### 3.7.1 环境配置

假设有 2 台机器，每台 8 张 GPU：

**机器 0（Master）**：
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

**机器 1（Worker）**：
```bash
export MODEL_NAME="models/Diffusion_Transformer/Wan2.2-T2V-A14B"
export DATASET_NAME="datasets/X-Fun-Videos-Demo/"
export DATASET_META_NAME="datasets/X-Fun-Videos-Demo/metadata_add_width_height.json"
export MASTER_ADDR="192.168.1.100"  # 与 Master 相同
export MASTER_PORT=10086
export WORLD_SIZE=2
export NUM_PROCESS=16
export RANK=1  # 注意这里是 1
# NCCL_IB_DISABLE=1 and NCCL_P2P_DISABLE=1 are used in multi nodes without RDMA.
# export NCCL_IB_DISABLE=1
# export NCCL_P2P_DISABLE=1
NCCL_DEBUG=INFO

# 使用与机器 0 相同的 accelerate launch 命令
```

#### 3.7.2 多机训练注意事项

- **网络要求**：
   - 推荐 RDMA/InfiniBand（高性能）
   - 无 RDMA 时添加环境变量：
     ```bash
     export NCCL_IB_DISABLE=1
     export NCCL_P2P_DISABLE=1
     ```

- **数据同步**：所有机器必须能够访问相同的数据路径（NFS/共享存储），包括 Reward 模型权重路径。


---

## 四、推理测试

### 4.1 推理参数解析

**关键参数说明**：

| 参数 | 说明 | 示例值 |
|------|------|-------|
| `GPU_memory_mode` | 显存管理模式，可选值见下表 | `model_group_offload` |
| `ulysses_degree` | Head 维度并行度，单卡时为 1 | 1 |
| `ring_degree` | Sequence 维度并行度，单卡时为 1 | 1 |
| `fsdp_dit` | 多卡推理时对 Transformer 使用 FSDP 节省显存 | `False` |
| `fsdp_text_encoder` | 多卡推理时对文本编码器使用 FSDP | `True` |
| `compile_dit` | 编译 Transformer 加速推理（固定分辨率下有效） | `False` |
| `model_name` | 模型路径 | `models/Diffusion_Transformer/Wan2.2-T2V-A14B` |
| `sampler_name` | 采样器类型：`Flow`、`Flow_Unipc`、`Flow_DPM++` | `Flow_Unipc` |
| `transformer_path` | 加载训练好的低噪声 Transformer 权重路径 | `None` |
| `transformer_high_path` | 加载训练好的高噪声 Transformer 权重路径（仅双Transformer模型） | `None` |
| `vae_path` | 加载训练好的 VAE 权重路径 | `None` |
| `lora_path` | 低噪声模型 LoRA 权重路径 | `None` |
| `lora_high_path` | 高噪声模型 LoRA 权重路径（仅双Transformer模型） | `None` |
| `sample_size` | 生成视频分辨率 `[高度, 宽度]` | `[480, 832]` 或 `[832, 480]` |
| `video_length` | 生成视频帧数 | `81` |
| `fps` | 每秒帧数 | `16` |
| `weight_dtype` | 模型权重精度，不支持 bf16 的显卡使用 `torch.float16` | `torch.bfloat16` |
| `validation_image_start` | 图生视频的参考图像路径（I2V/TI2V 模式） | `"datasets/X-Fun-Images-Demo/train/00031-3640797216.png"` |
| `prompt` | 正向提示词，描述生成内容 | `"一只棕色的狗摇着头..."` |
| `negative_prompt` | 负向提示词，避免生成的内容 | `"低分辨率，低画质..."` |
| `guidance_scale` | 引导强度 | 6.0 |
| `seed` | 随机种子，用于复现结果 | 43 |
| `num_inference_steps` | 推理步数 | 50 |
| `lora_weight` | 低噪声模型 LoRA 权重强度 | 0.55 |
| `lora_high_weight` | 高噪声模型 LoRA 权重强度（仅双Transformer模型） | 0.55 |
| `save_path` | 生成视频保存路径 | `samples/wan-videos-i2v` 或 `samples/wan-videos-t2v` |

**显存管理模式说明**：

| 模式 | 说明 | 显存占用 |
|------|------|---------|
| `model_full_load` | 整个模型加载到 GPU | 最高 |
| `model_full_load_and_qfloat8` | 全量加载 + FP8 量化 | 高 |
| `model_cpu_offload` | 使用后将模型卸载到 CPU | 中等 |
| `model_cpu_offload_and_qfloat8` | CPU 卸载 + FP8 量化 | 中低 |
| `model_group_offload` | 层组在 CPU/CUDA 间切换 | 低 |
| `sequential_cpu_offload` | 逐层卸载（速度最慢） | 最低 |

启用 `--save_state` 时，推理 LoRA 权重为 `checkpoint-N/lora_diffusion_pytorch_model.safetensors`，训练状态在 `checkpoint-N/`。只导出 LoRA 时，文件为 `checkpoint-N.safetensors`。 A14B 的高噪 LoRA 使用 `lora_high_path`，低噪 LoRA 使用 `lora_path`；TI2V-5B 使用 `lora_path`。

### 4.2 文生视频（T2V）推理

根据训练基座修改 `examples/wan2.2/predict_t2v.py` 顶部参数，然后运行。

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

### 4.3 图生视频（I2V）推理

图生视频使用 I2V 基座与匹配的 LoRA，修改 `examples/wan2.2/predict_i2v.py` 的配置。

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

### 4.3.1 文图生视频（TI2V）推理

TI2V-5B 使用 `examples/wan2.2/predict_ti2v.py`，在该脚本中通过 `lora_path` 加载 LoRA。

```python
model_name = "models/Diffusion_Transformer/Wan2.2-TI2V-5B"
lora_path = "output_dir_wan2.2_ti2v_grpo_lora/checkpoint-10/lora_diffusion_pytorch_model.safetensors"
validation_image_start = "datasets/X-Fun-Images-Demo/train/00031-3640797216.png"
```

```bash
python examples/wan2.2/predict_ti2v.py
```

### 4.4 多卡并行推理

**适合场景**：高分辨率生成、加速推理

#### 安装并行推理依赖

```bash
pip install xfuser==0.4.2 yunchang==0.6.2
```

#### 配置并行策略

编辑 `examples/wan2.2/predict_t2v.py`、`examples/wan2.2/predict_i2v.py` 或 `examples/wan2.2/predict_ti2v.py`：

```python
# 确保 ulysses_degree × ring_degree = 使用的 GPU 数
# 例如使用 2 张 GPU：
ulysses_degree = 2  # Head 维度并行
ring_degree = 1     # Sequence 维度并行
```

**配置原则**：
- `ulysses_degree` 必须能整除模型的 head 数
- `ring_degree` 是在 sequence 维度切分，会影响通信开销，在 head 能整除的情况下尽量不要用

**配置示例**：

| GPU 数量 | ulysses_degree | ring_degree | 说明 |
|---------|---------------|-------------|------|
| 1 | 1 | 1 | 单 GPU |
| 4 | 4 | 1 | Head 并行 |
| 8 | 8 | 1 | Head 并行 |
| 8 | 4 | 2 | 混合并行 |

#### 运行多卡推理

```bash
torchrun --nproc-per-node=2 examples/wan2.2/predict_t2v.py
```

---

## 五、更多资源

- **官方 GitHub**：https://github.com/aigc-apps/VideoX-Fun
- **监督式 LoRA 训练**：[README_TRAIN_LORA_zh-CN.md](./README_TRAIN_LORA_zh-CN.md)
- **全参数训练**：[README_TRAIN_zh-CN.md](./README_TRAIN_zh-CN.md)
