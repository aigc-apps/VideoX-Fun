export MODEL_NAME="models/Diffusion_Transformer/Wan2.2-T2V-A14B"
export DATASET_NAME="datasets/X-Fun-Videos-Demo"
export DATASET_META_NAME="datasets/X-Fun-Videos-Demo/metadata_add_width_height.json"
# NCCL_IB_DISABLE=1 and NCCL_P2P_DISABLE=1 are used in multi nodes without RDMA. 
# export NCCL_IB_DISABLE=1
# export NCCL_P2P_DISABLE=1
NCCL_DEBUG=INFO

accelerate launch --mixed_precision="bf16" --use_fsdp --fsdp_auto_wrap_policy TRANSFORMER_BASED_WRAP \
    --fsdp_transformer_layer_cls_to_wrap=WanAttentionBlock --fsdp_sharding_strategy "FULL_SHARD" \
    --fsdp_state_dict_type=SHARDED_STATE_DICT \
    --fsdp_backward_prefetch "BACKWARD_PRE" --fsdp_cpu_ram_efficient_loading False --fsdp_use_orig_params true \
    scripts/wan2.2/train_grpo_lora.py \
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
