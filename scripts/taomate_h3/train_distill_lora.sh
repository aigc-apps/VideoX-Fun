export MODEL_NAME="models/Diffusion_Transformer/MiniMax-H3"
export DATASET_NAME="datasets/my_dataset"
export DATASET_META_NAME="datasets/my_dataset/metadata_add_width_height.json"
NCCL_DEBUG=INFO

# The streaming contract pins one 124-frame request per forward, so the canvas is fixed non-square:
# --fix_sample_size <height> <width> overrides --video_sample_size and turns off --random_hw_adapt /
# --training_with_video_token_length. Both edges must be multiples of 32; the short edge must be one of
# TAOMATE_H3_SUPPORTED_SHORT_EDGES (320 / 480 / 768 / 1088).
# Training clips must supply at least 124 frames at 24 fps (see README_TRAIN_DISTILL_LORA.md §2); the
# official X-Fun-Videos-Audios-Demo clips are 121 frames and are 3 frames short of this request.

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