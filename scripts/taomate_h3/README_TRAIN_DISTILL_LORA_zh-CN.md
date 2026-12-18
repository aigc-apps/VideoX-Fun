# TaoMate-H3 流式 DMD LoRA 训练

[English](README_TRAIN_DISTILL_LORA.md)

本目录为 TaoMate-H3 *流式* 推理几何训练实验性的音视频 **DMD**（分布匹配蒸馏）LoRA。三个组件参与训练：可训练的
**生成器** LoRA（做 EMA 平均）、在第二份冻结基座上训练的 **伪分数**（评论家）LoRA，以及冻结的 **真实分数** 教师
（其 x0 估计即蒸馏目标）。输出为 kohya 格式 LoRA，可用于仓库的 `merge_lora` 推理路径
（`examples/taomate_h3/predict_t2av_streaming.py`）。

DMD 配方参照 `scripts/wan2.1_causal_forcing/train_causal_dmd.py`；流式契约即 `MiniMaxH3StreamingPipeline` 推理所用
的那一套。下文默认值是本实现的配置，**不代表**已复现官方训练配方或官方权重，33B 模型的完整端到端训练仍待验证。

---

## 目录
- [一、环境配置](#一环境配置)
- [二、数据准备](#二数据准备)
  - [2.1 快速测试数据集](#21-快速测试数据集)
  - [2.2 数据集结构](#22-数据集结构)
  - [2.3 metadata.json 格式](#23-metadatajson-格式)
- [三、DMD LoRA 训练](#三dmd-lora-训练)
  - [3.1 下载预训练模型](#31-下载预训练模型)
  - [3.2 快速开始（FSDP）](#32-快速开始fsdp)
  - [3.3 DMD 训练参数](#33-dmd-训练参数)
  - [3.4 训练验证](#34-训练验证)
  - [3.5 Checkpoint 布局与续训](#35-checkpoint-布局与续训)
  - [3.6 使用 DeepSpeed-Zero-3 训练](#36-使用-deepspeed-zero-3-训练)
  - [3.7 多机分布式训练](#37-多机分布式训练)
- [四、推理测试](#四推理测试)
  - [4.1 推理参数](#41-推理参数)
  - [4.2 流式推理](#42-流式推理)
- [五、更多资源](#五更多资源)

---

## 一、环境配置

**方式一：使用 requirements.txt**

```bash
pip install -r requirements.txt
pip install "peft>=0.17.0"
```

**方式二：手动安装依赖**

```bash
pip install Pillow einops safetensors timm tomesd librosa "torch>=2.1.2" torchdiffeq torchsde decord datasets numpy scikit-image
pip install omegaconf SentencePiece imageio[ffmpeg] imageio[pyav] tensorboard beautifulsoup4 ftfy func_timeout onnxruntime
pip install "peft>=0.17.0" "accelerate>=0.25.0" "gradio>=3.41.2" "diffusers>=0.30.1" "transformers>=4.46.2"
pip install yunchang xfuser modelscope openpyxl
pip uninstall opencv-python opencv-contrib-python opencv-python-headless -y
pip install opencv-python-headless
pip install deepspeed==0.17.0 numpy==1.26.4
```

**方式三：使用 Docker**

使用 Docker 时，请确保本机已正确安装 GPU 驱动与 CUDA 环境，然后执行以下命令：

```
# 拉取镜像
docker pull mybigpai-public-registry.cn-beijing.cr.aliyuncs.com/easycv/torch_cuda:cogvideox_fun

# 进入镜像
docker run -it -p 7860:7860 --network host --gpus all --security-opt seccomp:unconfined --shm-size 200g mybigpai-public-registry.cn-beijing.cr.aliyuncs.com/easycv/torch_cuda:cogvideox_fun
```

生成视频还需安装 FFmpeg；torchaudio 须与 PyTorch 版本匹配，使音频预处理与推理保持一致（否则数据集会提示并回退到
librosa）。Accelerate 须支持 `--fsdp_use_orig_params`；启动器选择 FSDP1，较旧的 Accelerate 版本默认即使用 FSDP1。

这是一个大型分布式任务：生成器、评论家和教师**各**加载一份 33B Transformer。可训练模型保留 FP32 主权重，前向用
BF16 混合精度，梯度归约用 FP32（`--gradient_reduce_dtype=fp32`）。FSDP `FULL_SHARD` 对三份副本分片，LoRA 则把可训练
参数量压到很小。请预留充足的显存、内存、共享 checkpoint 存储和模型加载时间；下方 8 卡命令仅是示例，不表示最低卡数
或已实测的显存保证。

---

## 二、数据准备

### 2.1 快速测试数据集

官方音视频 demo 数据集是标注格式的参照，也是示例 caption 的来源：

```bash
# 下载官方 demo 数据集
modelscope download --dataset PAI/X-Fun-Videos-Audios-Demo --local_dir ./datasets/X-Fun-Videos-Audios-Demo
```

> ⚠️ **demo 片段不能直接喂给本训练脚本。** 流式契约把每个请求固定为恰好 **124 帧** @24 fps
> （`TAOMATE_H3_REQUEST_FRAMES`），数据集会跳过采样帧数不足的任何片段。demo 片段为 **121 帧**——差 3 帧——因此请
> 自备**至少 124 帧、24 ± 0.5 fps** 且带配对音频的片段（见 **2.3**）。

### 2.2 数据集结构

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

### 2.3 metadata.json 格式

> ⚠️ **重要**：本训练脚本通过 `VideoSpeechDataset` 读取配对的视频/音频行，因此每条记录**必须提供 `audio_path`
> 字段**。波形保留立体声（单声道会上混），并在音频 latent 网格所依据的 `num_frames / fps` 跨度上重采样到音频 VAE
> 的采样率（32 kHz）。

**相对路径格式**（路径相对 `DATASET_NAME` 解析；也接受绝对路径）：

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

每条样本需要一个可读视频（默认步长 1 下**至少 124 帧**、24 ± 0.5 fps）、覆盖采样请求的配对音频、`text` 字段及
`"type": "video"`。画布 `--fix_sample_size 864 480` 的顺序是 `高 宽`；两边须能被 32 整除，短边须为
`TAOMATE_H3_SUPPORTED_SHORT_EDGES`（320 / 480 / 768 / 1088）之一。

用仓库自带工具为自己的标注补上 `width` / `height` 字段，使分桶无需现场解码媒体：

```bash
python scripts/process_json_add_width_and_height.py --input_file datasets/my_dataset/metadata.json --output_file datasets/my_dataset/metadata_add_width_height.json
```

启动训练前设置数据路径：

```bash
export DATASET_NAME="datasets/my_dataset"
export DATASET_META_NAME="datasets/my_dataset/metadata_add_width_height.json"
```

---

## 三、DMD LoRA 训练

### 3.1 下载预训练模型

```bash
# 创建模型目录
mkdir -p models/Diffusion_Transformer

# 下载 MiniMax-H3 官方权重
hf download MiniMaxAI/MiniMax-H3 --local-dir models/Diffusion_Transformer/MiniMax-H3
```

> 💡 加载器既接受上面已转换的 diffusers 布局，也接受*原始* MiniMax-H3 分区（如 `MiniMax-H3/FL2VA`）；原始分片在
> 加载时即时转换，磁盘上不产生中间副本。

如需使用官方发布的 TaoMate-H3 adapter（rank 128 / alpha 128，step-3000 生成器 EMA）热启动生成器，可选下载：

```bash
hf download TaoLiveAIGC/TaoMate-H3 \
  --include "config.json" "adapter_config.json" "adapter_model.safetensors" \
  --local-dir models/Diffusion_Transformer/TaoMate-H3-adapter
```

模型文件按各自许可证发布，请参阅 [MiniMax-H3 模型页](https://huggingface.co/MiniMaxAI/MiniMax-H3)和
[TaoMate-H3 模型页](https://huggingface.co/TaoLiveAIGC/TaoMate-H3)。

### 3.2 快速开始（FSDP）

必须使用 FSDP：三份 33B 副本需要分片（`FULL_SHARD`），而 DeepSpeed-Zero-2 无法对冻结教师分片。准备好数据（**2**）
并下载权重（**3.1**）后，复制运行下方命令。`scripts/taomate_h3/train_distill_lora.sh` 即同一启动。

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

或直接运行启动脚本：

```bash
bash scripts/taomate_h3/train_distill_lora.sh
```

追加 `--max_train_steps=10` 可做短冒烟运行（长时间训练去掉它）；`--max_train_samples N` 先选取元数据的前 N 条，再应用
`--video_repeat`。启动器默认启用激活检查点、激活值 CPU offload（`--gradient_checkpointing_save_on_cpu`）和
`--low_vram`——按显存和内存去掉后两者。`--low_vram` 控制 VAE 在编码时的设备迁移；分片教师和文本编码器另有 CPU
offload 行为。查看所有参数：

```bash
python scripts/taomate_h3/train_distill_lora.py --help
```

### 3.3 DMD 训练参数

生成器和评论家分别有优化器。训练将一个请求划为四个流式片段，结合视频与音频 DMD 项、可选的视频一致性（PCM）项以及
评论家去噪回归。这些是本实现的选择，不代表已验证与官方训练过程完全一致。

| 参数 | 默认值 | 说明 |
|------|------|------|
| `--learning_rate` | `1e-5` | 生成器 LoRA 学习率。 |
| `--learning_rate_critic` | `2e-6` | 伪分数评论家 LoRA 学习率。 |
| `--critic_loss_type` | `flow` | Critic 损失，`flow` 使用流匹配均方误差，`x0` 使用去噪样本均方误差 |
| `--rank` / `--network_alpha` | `128` / `128` | 两套 adapter 的 LoRA 秩 / alpha；官方 adapter 为 128 / 128（缩放 1.0）。 |
| `--target_name` | `attn.to_q,attn.to_k,attn.to_v,attn.to_out.0,ff.net.0.proj,ff.net.2` | LoRA 挂载的模块名子串（官方 adapter 的清单）。 |
| `--use_ema` / `--ema_decay` | 关 / `0.99` | 保留生成器 LoRA 的 EMA；启动器已启用。官方发布的是 step-3000 EMA adapter。 |
| `--prefix_student_prob` | `0.1` | 非锚点历史片段以学生自身 rollout（而非真值）提交的概率。 |
| `--history_renoise_max_sigma` | `0.15` | 对学生提交的历史行施加的均匀重噪声上限；锚点片段永不扰动。 |
| `--pcm_loss_weight` | `0.03` | 视频 PCM 一致性项权重（`0` 关闭）。 |
| `--pcm_start_step` / `--pcm_every_n_steps` | `400` / `2` | PCM 项启用的起始步及其步间隔。 |
| `--video_loss_weight` / `--audio_loss_weight` | `0.5` / `0.5` | 联合 DMD 损失中视频 / 音频项的权重。 |
| `--gradient_reduce_dtype` | `fp32` | 两个模型的梯度通信精度；`auto` 使用后端默认值。 |
| `--real_score_pretrained_model_name_or_path` | `None` | 真实分数的教师 checkpoint；默认取 `--pretrained_model_name_or_path`。 |
| `--generator_lora_path` | `None` | 热启动生成器 LoRA（kohya safetensors 文件或官方 adapter 目录）；不恢复评论家 / 优化器 / 步数。 |
| `--fake_score_lora_path` | `None` | 热启动评论家 LoRA，格式同上。 |
| `--fix_sample_size` | `None` | 固定画布 `[高, 宽]`（启动器：`864 480`）；覆盖 `--video_sample_size` 并关闭随机分辨率路径。 |
| `--video_sample_size` | `480` | 正方形分桶上限 / 流式短边；启动器将其抬到 `864` 以覆盖固定画布。 |
| `--video_sample_n_frames` | `124` | 每请求帧数；固定为流式契约（`124 = 17 * 7 + 5`）。 |
| `--checkpointing_steps` | `500` | 保存间隔；最后一步也会写一个 checkpoint。 |
| `--checkpoints_total_limit` | `None` | 保留的 checkpoint 最大数量。 |

### 3.4 训练验证

验证是**可选功能，默认关闭**——启动器不携带任何验证参数。传入 `--validation_prompts` 后，训练会用普通 **50 步
MiniMax-H3 pipeline** 生成 124 帧画面验证，画布取 `--fix_sample_size`，未设置时使用 864×480，MP4 保存在
`OUTPUT_DIR/sample/`。FSDP 下所有 rank 一起通过分片生成器运行验证；若验证前向失败，训练会报错退出，避免各 rank 进入
不同的集合通信。步数和 epoch 的验证间隔都会生效，包括第一个 epoch 结束时。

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

### 3.5 Checkpoint 布局与续训

完整的 `checkpoint-N` 保存生成器的 Accelerate 状态、`fake_score/` 下的评论家状态、各 rank 的训练随机数状态、实际
消费的 batch 数，以及导出的 LoRA 文件：

```text
checkpoint-N/
├── lora_diffusion_pytorch_model.safetensors
├── lora_diffusion_pytorch_model_ema.safetensors   # 启用 --use_ema 时
├── training_rng.rank<N>.pt
├── training_progress.json
├── fake_score/
│   └── lora_diffusion_pytorch_model.safetensors
└── ... 优化器、调度器、模型和 RNG 状态
```

续训时保留完整目录，并使用相同的数据、种子、分布式配置和 EMA 开关，以恢复两个模型和优化器：

```bash
bash scripts/taomate_h3/train_distill_lora.sh --resume_from_checkpoint=latest
# 也可以传入 --resume_from_checkpoint=/path/to/checkpoint-N
```

`latest` 会选择编号最大的 `checkpoint-N`，若缺少评论家目录则报错——保存被中断时请显式指定之前完整的 checkpoint。
续训按保存的 epoch 和实际消费的 batch 数恢复（旧 checkpoint 缺少该计数时，按优化器步数和当前 epoch 长度推算）；
已达到或超过 `--max_train_steps` 的 checkpoint 会直接退出，不做优化器更新。`--checkpoints_total_limit` 在两个模型都
保存成功后生效。请加载可信来源的 checkpoint。

**热启动**含义不同：`--generator_lora_path` 只把生成器 LoRA 权重加载进新任务，不恢复评论家、优化器或步数（接受官方
adapter 目录或兼容的 safetensors 文件）；`--fake_score_lora_path` 可单独热启动评论家。

### 3.6 使用 DeepSpeed-Zero-3 训练

FSDP（**3.2**）是已验证的默认后端。也支持 DeepSpeed，但**必须用 Zero-3**：Zero-2 会在每张 GPU 上复制冻结的 33B
教师，显存放不下。去掉 `--use_fsdp` 及 FSDP wrap 标志，并把 `--deepspeed_config_file` 指向
`config/zero_stage3_config.json`：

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

### 3.7 多机分布式训练

**适用场景**：更多 GPU、更快训练。假设两机各 8 卡，所有机器须访问相同的模型、数据和输出路径（NFS/共享存储）。

**机器 0（主节点）**：

```bash
export MODEL_NAME="models/Diffusion_Transformer/MiniMax-H3"
export DATASET_NAME="datasets/my_dataset"
export DATASET_META_NAME="datasets/my_dataset/metadata_add_width_height.json"
export MASTER_ADDR="192.168.1.100"  # 主节点 IP
export MASTER_PORT=10086
export WORLD_SIZE=2                  # 机器总数
export NUM_PROCESS=16                # 总进程数 = 机器数 × 8
export RANK=0                        # 当前机器 rank（0 或 1）
# 无 RDMA 的多机环境可设置 NCCL_IB_DISABLE=1 和 NCCL_P2P_DISABLE=1。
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

**机器 1（从节点）**：

```bash
export RANK=1  # 注意这里是 1
# 其余环境变量与机器 0 相同

# 使用与机器 0 相同的 accelerate launch 命令
```

**注意事项**：推荐 RDMA/InfiniBand；无 RDMA 时追加 `export NCCL_IB_DISABLE=1` 和 `export NCCL_P2P_DISABLE=1`。
`NUM_PROCESS` 是所有机器的进程总数。请按实际集群配置 NCCL 网络，不要默认关闭 RDMA。

---

## 四、推理测试

流式推理是两步流程：先用 `examples/taomate_h3/predict_t2audio.py` 生成基座模型的**音频教师**产物，再用
`examples/taomate_h3/predict_t2av_streaming.py` 运行蒸馏后的音视频流，并挂载训练好的生成器 LoRA。音频教师产物必须与
流式运行的 prompt、seed、画布和请求数量匹配；生成脚本记录的基座精度为 BF16。

### 4.1 推理参数

**关键参数说明**（`examples/taomate_h3/predict_t2av_streaming.py`）：

| 参数 | 说明 | 示例值 |
|------|------|------|
| `GPU_memory_mode` | GPU 显存模式；`model_group_offload` 是已验证的单卡流式默认（持久 K/V 缓存使 offload 模式超出 80 GB） | `model_group_offload` |
| `ulysses_degree` / `ring_degree` | 两者均保持 1：持久 K/V 缓存须整序列留在同一 GPU | `1` / `1` |
| `fsdp_dit` / `fsdp_text_encoder` | 流式推理保持关闭 | `False` / `False` |
| `model_name` | 模型路径 | `models/Diffusion_Transformer/MiniMax-H3` |
| `transformer_path` | 全量微调权重（checkpoint 的 `transformer` 目录或 safetensors 文件） | `None` |
| `lora_path` | 训练好的生成器 LoRA（kohya safetensors）或官方 TaoMate-H3 adapter 目录 | `output_dir_taomate_h3_distill_lora/checkpoint-3000/lora_diffusion_pytorch_model_ema.safetensors` |
| `lora_weight` | LoRA 合并权重；官方 adapter 的 alpha == rank，故 1.0 复现官方运行时 | `0.55` |
| `sample_size` | 画布 `[高, 宽]`；短边属于 {480, 768, 1088}，两边 32 对齐 | `[864, 480]` |
| `request_count` | 5 秒流式请求数量（首个 = 直接 124 帧计划，其余 = 119 帧续接） | `2` |
| `fps` | 帧率（固定 24） | `24` |
| `weight_dtype` | 模型权重精度；不支持 bf16 的 GPU 用 `torch.float16` | `torch.bfloat16` |
| `prompt` | 覆盖整条时间线的 prompt（列表则每请求一个 prompt） | `"A stylish woman strolls..."` |
| `seed` | 指定 seed；请求 i 的视频噪声取自 `seed + i * 1000003` | `43` |
| `audio_teacher_dir` | 由 `predict_t2audio.py` 针对该 prompt/seed/画布生成的离线 Base10 音频教师产物目录 | `samples/taomate_h3_teacher/00000000` |
| `save_path` | 输出视频保存路径 | `samples/taomate-h3-videos-t2av-streaming` |

**GPU 显存模式说明**：

| 模式 | 说明 | 显存占用 |
|------|------|---------|
| `model_full_load` | 整个模型加载到 GPU | 最高 |
| `model_full_load_and_qfloat8` | 全量加载 + FP8 量化 | 高 |
| `model_cpu_offload` | 使用后把模型 offload 到 CPU | 中 |
| `model_cpu_offload_and_qfloat8` | CPU offload + FP8 量化 | 中低 |
| `model_group_offload` | 层组在 CPU/CUDA 间 offload | 低 |
| `sequential_cpu_offload` | 逐层单独 offload（最慢） | 最低 |

### 4.2 流式推理

先在 `examples/taomate_h3/predict_t2audio.py` 中设置 `model_name`、`prompt`、`seed`、`sample_size`、`request_count`
和 `audio_teacher_dir`，生成基座音频教师：

```bash
python examples/taomate_h3/predict_t2audio.py
```

然后在 `examples/taomate_h3/predict_t2av_streaming.py` 设置相同的请求参数，将 `lora_path` 指向保存的生成器 LoRA
（或官方 adapter 目录），并设置 `lora_weight`：

```bash
python examples/taomate_h3/predict_t2av_streaming.py
```

该流程使用仓库已跟踪的单 prompt 推理示例。如需多 prompt，可通过自己的任务调度器分发，并为每套请求参数生成匹配的
音频教师产物。

---

## 五、更多资源

- **MiniMax-H3 LoRA 训练**：[README_TRAIN_LORA.md](../minimax_h3/README_TRAIN_LORA.md)
- **MiniMax-H3 PDD LoRA 训练**：[README_TRAIN_PDD_LORA.md](../minimax_h3/README_TRAIN_PDD_LORA.md)
- **Wan2.1 Causal-Forcing DMD**（参照的 DMD 配方）：[README_TRAIN_CAUSAL_DMD_DISTILL.md](../wan2.1_causal_forcing/README_TRAIN_CAUSAL_DMD_DISTILL.md)
- **MiniMax-H3 官方 GitHub**：https://github.com/MiniMax-AI/MiniMax-H3
- **MiniMax-H3 模型页**：https://huggingface.co/MiniMaxAI/MiniMax-H3
- **TaoMate-H3 模型页**：https://huggingface.co/TaoLiveAIGC/TaoMate-H3