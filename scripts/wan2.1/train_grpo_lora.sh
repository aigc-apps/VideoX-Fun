export MODEL_NAME="models/Diffusion_Transformer/Wan2.1-T2V-1.3B"
export DATASET_NAME="datasets/X-Fun-Videos-Demo"
export DATASET_META_NAME="datasets/X-Fun-Videos-Demo/metadata_add_width_height.json"
# NCCL_IB_DISABLE=1 and NCCL_P2P_DISABLE=1 are used in multi nodes without RDMA. 
# export NCCL_IB_DISABLE=1
# export NCCL_P2P_DISABLE=1
NCCL_DEBUG=INFO

accelerate launch --mixed_precision="bf16" --use_fsdp --fsdp_auto_wrap_policy TRANSFORMER_BASED_WRAP \
    --fsdp_transformer_layer_cls_to_wrap=WanAttentionBlock --fsdp_sharding_strategy "FULL_SHARD" --fsdp_state_dict_type=SHARDED_STATE_DICT \
    --fsdp_backward_prefetch "BACKWARD_PRE" --fsdp_cpu_ram_efficient_loading False --fsdp_use_orig_params true scripts/wan2.1/train_grpo_lora.py \
  --config_path="config/wan2.1/wan_civitai.yaml" \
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
  --learning_rate=4e-05 \
  --seed=42 \
  --output_dir="output_dir_wan2.1_grpo_lora" \
  --validation_steps=10 \
  --validation_epochs=500 \
  --validation_prompts="1girl, black_hair, brown_eyes, earrings, freckles, grey_background, jewelry, lips, long_hair, looking_at_viewer, nose, piercing, realistic, red_lips, solo, upper_body" \
  --gradient_checkpointing \
  --mixed_precision="bf16" \
  --adam_weight_decay=3e-2 \
  --adam_epsilon=1e-10 \
  --vae_mini_batch=1 \
  --max_grad_norm=1 \
  --random_hw_adapt \
  --training_with_video_token_length \
  --enable_bucket \
  --uniform_sampling \
  --rank=128 \
  --network_alpha=64 \
  --noise_level=0.4 \
  --grpo_num_steps=20 \
  --grpo_cfg_scale=6.0 \
  --sde_window_size 5 \
  --sde_window_range 0 10 \
  --num_image_per_prompt=16 \
  --num_batches_per_epoch=16 \
  --target_name="q,k,v,ffn.0,ffn.2" \
  --reward_fn="HPSv3Reward" \
  --reward_fn_kwargs='{"HPSv3Reward": {"checkpoint_path": "models/Diffusion_Transformer/HPSv3/HPSv3.safetensors", "model_name_or_path": "models/Diffusion_Transformer/Qwen2-VL-7B-Instruct"}}' \
  --multi_reward_weights='{"HPSv3Reward": 1}' \
  --frame_sampling_strategy="first_frame" \
  --train_mode="normal" \
  --save_state
