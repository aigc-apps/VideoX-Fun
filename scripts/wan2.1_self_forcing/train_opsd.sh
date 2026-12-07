export MODEL_NAME="models/Diffusion_Transformer/Wan2.1-T2V-1.3B/"
export DATASET_NAME="datasets/X-Fun-Videos-Demo/"
export DATASET_META_NAME="datasets/X-Fun-Videos-Demo/metadata_add_width_height.json"
export SELF_FORCING_CKPT="models/Diffusion_Transformer/Self-Forcing/checkpoints/self_forcing_dmd.pt"
# NCCL_IB_DISABLE=1 and NCCL_P2P_DISABLE=1 are used in multi nodes without RDMA.
# export NCCL_IB_DISABLE=1
# export NCCL_P2P_DISABLE=1
NCCL_DEBUG=INFO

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
