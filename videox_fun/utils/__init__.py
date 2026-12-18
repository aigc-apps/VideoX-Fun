# Reuse the modules loaded before the optional image/video dependencies.
import sys

_parent = sys.modules[__name__.rpartition(".")[0]]
if hasattr(_parent, "_training_module"):
    training_utils = sys.modules.setdefault(f"{__name__}.training_utils", _parent._training_module)
if hasattr(_parent, "_checkpoint_module"):
    checkpoint = sys.modules.setdefault(f"{__name__}.checkpoint", _parent._checkpoint_module)

from .cfg_optimization import cfg_skip
from .checkpoint import (checkpoint_phase, defer_checkpoint_cleanup,
                         latest_training_checkpoint, load_diffusers_checkpoint,
                         load_ema_checkpoint, load_training_generator_state,
                         prune_lora_exports, register_checkpoint_hooks,
                         register_checkpoint_state, register_ema_hooks,
                         register_reward_lora_hooks, resolve_resume_checkpoint,
                         restore_checkpoint_sampler_seed, resume_from_checkpoint,
                         resume_with_generator, save_checkpoint, save_lora_weights,
                         save_peft_adapter, save_training_generator_state)
from .flex_chunking import (broadcast_chunk_sizes, build_pyramid_partitions,
                            chunk_boundaries, chunk_ends_tensor,
                            chunk_sizes_to_block_kwargs, normalize_chunk_spec,
                            refine_partition, sample_flex_level0,
                            sample_flexible_chunks, uniform_chunks,
                            validate_nested_partitions)
from .fm_solvers import FlowDPMSolverMultistepScheduler
from .fm_solvers_minimax_h3 import MiniMaxH3Scheduler
from .fm_solvers_unipc import FlowUniPCMultistepScheduler
from .fp4_optimization import (convert_float4_weight_dtype_wrapper,
                               convert_model_weight_to_float4,
                               dequantize_weight_from_float4,
                               quantize_weight_to_float4)
from .fp8_optimization import (autocast_model_forward,
                               convert_model_weight_to_float8,
                               convert_weight_dtype_wrapper,
                               replace_parameters_by_name)
from .fsdp_ema import FSDPEMA, LORAFSDPEMA, ema_scope, update_ema
from .fsdp_utils import checkpoint_fsdp_forward
from .gpu_memory_mode import (GPU_MEMORY_MODES, QUANT_MODES,
                              apply_gpu_memory_mode, register_quant_mode,
                              split_gpu_memory_mode)
from .group_offload import (register_auto_device_hook,
                            safe_enable_group_offload,
                            safe_remove_group_offloading)
from .lora_utils import (LoRALinear, LoadedTaomateH3LoRA, TaomateH3LoRACheckpointError,
                         canonical_taomate_h3_lora_targets,
                         convert_peft_lora_to_kohya_lora,
                         convert_taomate_h3_adapter, create_network,
                         disable_lora, inject_lora, merge_lora_layers,
                         load_lora_safetensors, load_taomate_h3_adapter, merge_lora,
                         official_to_kohya_lora_state_dict, unmerge_lora)
from .pdd import (PDD_EMA_WEIGHTS_NAME, PDD_LEGACY_LIVE_WEIGHTS_NAME,
                  PDD_WEIGHTS_NAME, PDDParallelHead, PDDPreFusedHeads,
                  load_pdd_state_dict, pdd_head_timestep_grid,
                  pdd_num_inference_steps, pdd_sampling_plan, pdd_state_dict,
                  pdd_teacher_mode, pdd_time_grid, pdd_training_plan,
                  resolve_pdd_lora_path)
from .losses import (compute_dmd_loss, compute_flow_matching_loss,
                     compute_gan_discriminator_loss, compute_gan_generator_loss,
                     compute_grpo_loss, compute_motion_loss, compute_mse_loss,
                     masked_mean)
from .perf_metrics import install as install_perf_metrics
from .perf_metrics import install_training as install_perf_training
from .perf_metrics import instrument_pipeline
from .sampling import (DiscreteSampling, RectifiedFlow_TrigFlowWrapper,
                       add_flow_noise, convert_flow_pred_to_x0, generate_timestep_with_lognorm,
                       get_critic_prediction_and_target, get_validation_scheduler,
                       randomize_denoising_step_indices,
                       retrieve_timesteps, sample_trigflow_timesteps, sde_step_with_logprob,
                       stochastic_sampling_step, stochastic_sampling_timesteps)
from .tqdm_bar import PauseAwareTqdm
from .training_utils import (add_training_precision_args,
                             apply_trainable_module_learning_rates,
                             build_trainable_optimizer_groups, clip_gradients,
                             configure_gradient_checkpointing_save_on_cpu,
                             configure_training_precision, create_optimizer,
                             finite_float, get_process_group_handlers,
                             initialize_training_seed,
                             linear_decay,
                             move_adamw_moments, parse_trainable_module_learning_rates,
                             positive_float, positive_int,
                             preserve_validation_rng)
from .utils import (SegmentVideoSaver, StreamVideoSaver, calculate_dimensions,
                    filter_kwargs, get_autocast_dtype, get_image,
                    get_image_latent, get_image_to_video_latent,
                    get_video_to_video_latent, merge_video_audio,
                    save_sanity_check, save_videos_grid, save_videos_with_audio_grid)
from .utils_yolo import ObjectDetector, ObjectInstanceDetector
