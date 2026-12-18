"""Training script for Wan Latent Upsampler.

Trains the WanLatentUpsamplerModel to spatially upsample Wan VAE latents.
Training paradigm: pure supervised MSE regression on paired low/high-res latents.
"""
#!/usr/bin/env python
# coding=utf-8
# Copyright 2025 The VideoX-Fun Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and

import argparse
import gc
import logging
import math
import os
import random
import sys

import diffusers
import numpy as np
import torch
import torch.nn.functional as F
import transformers
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.state import AcceleratorState
from accelerate.utils import ProjectConfiguration, set_seed
from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.optimization import get_scheduler
from diffusers.utils import check_min_version, deprecate
from diffusers.utils.torch_utils import is_compiled_module
from einops import rearrange
from omegaconf import OmegaConf
from PIL import Image
from torch.utils.data import RandomSampler
from torch.utils.tensorboard import SummaryWriter
from transformers.utils import ContextManagers

import datasets

current_file_path = os.path.abspath(__file__)
project_roots = [os.path.dirname(current_file_path), os.path.dirname(os.path.dirname(current_file_path)), os.path.dirname(os.path.dirname(os.path.dirname(current_file_path)))]
for project_root in project_roots:
    sys.path.insert(0, project_root) if project_root not in sys.path else None

from videox_fun.data import (limit_train_samples,
                             ASPECT_RATIO_512,
                             AspectRatioBatchImageVideoSampler,
                             ImageVideoSampler, RandomSampler, VideoDataset,
                             get_sample_transform, get_video_sample_length,
                             get_video_sample_size, to_pixel_values)
from videox_fun.models import (AutoencoderKLWan, AutoencoderKLWan3_8,
                               WanLatentUpsamplerModel)
from videox_fun.utils import (get_process_group_handlers,
                              positive_int,
                              preserve_validation_rng, update_ema,
                              add_training_precision_args,
                              defer_checkpoint_cleanup, resume_from_checkpoint, save_checkpoint,
                              compute_mse_loss,
                              FSDPEMA, PauseAwareTqdm,
                              build_trainable_optimizer_groups,
                              clip_gradients,
                              configure_gradient_checkpointing_save_on_cpu,
                              configure_training_precision, create_optimizer,
                              filter_kwargs,
                              initialize_training_seed,
                              parse_trainable_module_learning_rates,
                              save_videos_grid,
                              register_checkpoint_hooks, register_ema_hooks)

# Will error if the minimal version of diffusers is not installed.
check_min_version("0.18.0.dev0")

logger = get_logger(__name__, log_level="INFO")


def log_validation(vae, latent_upsampler, args, accelerator, weight_dtype, global_step):
    """Validation: encode low-res -> upsample -> decode, save comparison videos."""
    try:
        with torch.no_grad(), torch.cuda.amp.autocast(dtype=weight_dtype):
            logger.info("Running validation...")

            if args.validation_paths is None or len(args.validation_paths) == 0:
                logger.info("No validation_paths provided, skipping validation.")
                return

            from decord import VideoReader

            for i, video_path in enumerate(args.validation_paths):
                if not os.path.exists(video_path):
                    logger.warning(f"Validation video not found: {video_path}")
                    continue

                # Load video frames
                vr = VideoReader(video_path)
                num_frames = min(len(vr), args.validation_n_frames)
                # Align to temporal compression ratio
                temporal_ratio = vae.config.temporal_compression_ratio
                num_frames = (num_frames - 1) // temporal_ratio * temporal_ratio + 1
                if num_frames <= 0:
                    num_frames = 1

                indices = list(range(num_frames))
                frames = vr.get_batch(indices).asnumpy()  # [F, H, W, C]

                # Preprocess to tensor [1, C, F, H, W]
                pixel_values = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0
                pixel_values = pixel_values * 2.0 - 1.0  # normalize to [-1, 1]

                # Resize to target high-res size
                h_target = int(args.video_sample_size / 32) * 32
                w_target = h_target  # square for simplicity in validation
                pixel_values = F.interpolate(
                    pixel_values, size=(h_target, w_target), mode='bilinear', align_corners=False
                )
                pixel_values = pixel_values.unsqueeze(0).permute(0, 2, 1, 3, 4)  # [1, C, F, H, W]
                pixel_values = pixel_values.to(device=accelerator.device, dtype=weight_dtype)

                # Encode high-res
                gt_latents = vae.encode(pixel_values).latent_dist.mode()

                # Create low-res input (scale is fixed by upsampler architecture)
                scale = float(accelerator.unwrap_model(latent_upsampler).config.rational_spatial_scale)
                spatial_ratio = vae.config.spatial_compression_ratio
                low_h = int(h_target / scale / spatial_ratio) * spatial_ratio
                low_w = int(w_target / scale / spatial_ratio) * spatial_ratio
                # Downsample spatially
                b, c, f, h, w = pixel_values.shape
                pv_flat = pixel_values.permute(0, 2, 1, 3, 4).reshape(b * f, c, h, w)
                pv_low = F.interpolate(pv_flat, size=(low_h, low_w), mode='bilinear', align_corners=False)
                pixel_values_low = pv_low.reshape(b, f, c, low_h, low_w).permute(0, 2, 1, 3, 4)

                input_latents = vae.encode(pixel_values_low).latent_dist.mode()

                # Upsample
                unwrapped_upsampler = accelerator.unwrap_model(latent_upsampler)
                predicted_latents = unwrapped_upsampler(input_latents)

                # Decode predictions
                decoded_video = vae.decode(predicted_latents, return_dict=False)[0]

                # Also decode low-res for comparison
                decoded_low = vae.decode(input_latents, return_dict=False)[0]

                # Save videos
                os.makedirs(os.path.join(args.output_dir, "sample"), exist_ok=True)

                # Save upsampled result
                save_videos_grid(
                    decoded_video,
                    os.path.join(args.output_dir, f"sample/step{global_step}_val{i}_upsampled.mp4"),
                    rescale=True, fps=24
                )
                # Save low-res decoded for comparison
                save_videos_grid(
                    decoded_low,
                    os.path.join(args.output_dir, f"sample/step{global_step}_val{i}_lowres.mp4"),
                    rescale=True, fps=24
                )
                logger.info(f"Saved validation video {i} at step {global_step}")

    except Exception as e:
        gc.collect()
        torch.cuda.empty_cache()
        print(f"Eval error on rank {accelerator.process_index} with info {e}")


def parse_args():
    parser = argparse.ArgumentParser(description="Training script for Wan Latent Upsampler.")
    parser.add_argument(
        "--pretrained_model_name_or_path",
        type=str,
        default=None,
        required=True,
        help="Path to pretrained model directory (contains vae weights).",
    )
    parser.add_argument(
        "--revision",
        type=str,
        default=None,
        required=False,
        help="Revision of pretrained model identifier from huggingface.co/models.",
    )
    parser.add_argument(
        "--train_data_dir",
        type=str,
        default=None,
        help=("A folder containing the training data."),
    )
    parser.add_argument(
        "--train_data_meta",
        type=str,
        default=None,
        help=("A json/csv containing the training data meta."),
    )
    parser.add_argument("--max_train_samples", type=positive_int, default=None, help="First N samples (default: all).")
    parser.add_argument(
        "--validation_paths",
        type=str,
        default=None,
        nargs="+",
        help=("Video paths for validation (encode low-res -> upsample -> decode)."),
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="output_dir_wan_upsampler",
        help="The output directory where the model predictions and checkpoints will be written.",
    )
    parser.add_argument("--seed", type=int, default=None, help="A seed for reproducible training.")
    parser.add_argument(
        "--use_came", action="store_true", help="Whether or not to use CAME optimizer."
    )
    parser.add_argument(
        "--multi_stream", action="store_true", help="Whether to use cuda multi-stream."
    )
    parser.add_argument(
        "--train_batch_size", type=int, default=1, help="Batch size (per device) for the training dataloader."
    )
    parser.add_argument(
        "--vae_mini_batch", type=int, default=1, help="Mini batch size for VAE encoding."
    )
    parser.add_argument("--num_train_epochs", type=int, default=100)
    parser.add_argument(
        "--max_train_steps",
        type=int,
        default=None,
        help="Total number of training steps to perform. If provided, overrides num_train_epochs.",
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Number of updates steps to accumulate before performing a backward/update pass.",
    )
    parser.add_argument("--distributed_timeout", type=positive_int, default=None, help="Process group timeout (s).")
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="Whether or not to use gradient checkpointing to save memory at the expense of slower backward pass.",
    )
    parser.add_argument(
        "--gradient_checkpointing_save_on_cpu",
        action="store_true",
        help="Save tensors from active gradient checkpoint calls on CPU to reduce accelerator memory.",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-4,
        help="Initial learning rate (after the potential warmup period) to use.",
    )
    parser.add_argument(
        "--low_learning_rate",
        type=float,
        default=None,
        help="Learning rate for selected modules (default: half the main learning rate).",
    )
    parser.add_argument(
        "--scale_lr",
        action="store_true",
        default=False,
        help="Scale the learning rate by the number of GPUs, gradient accumulation steps, and batch size.",
    )
    parser.add_argument(
        "--lr_scheduler",
        type=str,
        default="constant_with_warmup",
        help=(
            'The scheduler type to use. Choose between ["linear", "cosine", "cosine_with_restarts", "polynomial",'
            ' "constant", "constant_with_warmup"]'
        ),
    )
    parser.add_argument(
        "--lr_warmup_steps", type=int, default=100, help="Number of steps for the warmup in the lr scheduler."
    )
    parser.add_argument(
        "--use_8bit_adam", action="store_true", help="Whether or not to use 8-bit Adam from bitsandbytes."
    )
    parser.add_argument(
        "--allow_tf32",
        action="store_true",
        help=(
            "Whether or not to allow TF32 on Ampere GPUs. Can be used to speed up training."
        ),
    )
    parser.add_argument("--use_ema", action="store_true", help="Whether to use EMA model.")
    parser.add_argument("--ema_decay", type=float, default=None, help="EMA decay. Omit to keep the default for this trainer.")
    parser.add_argument("--ema_start_step", type=int, default=0, help="Copy live weights for this many steps before averaging.")
    parser.add_argument(
        "--non_ema_revision",
        type=str,
        default=None,
        required=False,
        help="Revision of pretrained non-ema model identifier.",
    )
    parser.add_argument(
        "--dataloader_num_workers",
        type=int,
        default=0,
        help="Number of subprocesses to use for data loading.",
    )
    parser.add_argument("--adam_beta1", type=float, default=0.9, help="The beta1 parameter for the Adam optimizer.")
    parser.add_argument("--adam_beta2", type=float, default=0.999, help="The beta2 parameter for the Adam optimizer.")
    parser.add_argument("--adam_weight_decay", type=float, default=1e-2, help="Weight decay to use.")
    parser.add_argument("--adam_epsilon", type=float, default=1e-08, help="Epsilon value for the Adam optimizer.")
    parser.add_argument("--max_grad_norm", default=1.0, type=float, help="Max gradient norm.")
    parser.add_argument(
        "--logging_dir",
        type=str,
        default="logs",
        help="TensorBoard log directory.",
    )
    parser.add_argument(
        "--report_model_info", action="store_true", help="Whether or not to report more info about model."
    )
    parser.add_argument(
        "--mixed_precision",
        type=str,
        default=None,
        choices=["no", "fp16", "bf16"],
        help="Whether to use mixed precision. Choose between fp16 and bf16.",
    )
    parser.add_argument(
        "--report_to",
        type=str,
        default="tensorboard",
        help='The integration to report the results and logs to.',
    )
    parser.add_argument("--local_rank", type=int, default=-1, help="For distributed training: local_rank")
    parser.add_argument(
        "--checkpointing_steps",
        type=int,
        default=500,
        help="Save a checkpoint of the training state every X updates.",
    )
    parser.add_argument(
        "--checkpoints_total_limit",
        type=int,
        default=None,
        help=("Max number of checkpoints to store."),
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help="Whether training should be resumed from a previous checkpoint.",
    )
    parser.add_argument(
        "--validation_epochs",
        type=int,
        default=5,
        help="Run validation every X epochs.",
    )
    parser.add_argument(
        "--validation_steps",
        type=int,
        default=2000,
        help="Run validation every X steps.",
    )
    parser.add_argument("--validation_before_training", action="store_true", help="Run validation at step 0 on a new run.")
    parser.add_argument("--validation_n_frames", type=positive_int, default=None, help="Defaults to the training clip length.")
    parser.add_argument(
        "--tracker_project_name",
        type=str,
        default="wan-upsampler-train",
        help="The `project_name` argument passed to Accelerator.init_trackers.",
    )
    parser.add_argument(
        "--enable_bucket", action="store_true", help="Whether enable bucket sample in datasets."
    )
    parser.add_argument(
        "--random_ratio_crop", action="store_true", help="Whether enable random ratio crop sample in datasets."
    )
    parser.add_argument(
        "--random_hw_adapt", action="store_true", help="Whether enable random adapt height and width in datasets."
    )
    parser.add_argument(
        "--video_sample_size",
        type=int,
        default=512,
        help="Target high-res video sample size.",
    )
    parser.add_argument(
        "--video_sample_stride",
        type=int,
        default=4,
        help="Sample stride of the video.",
    )
    parser.add_argument(
        "--video_sample_n_frames",
        type=int,
        default=17,
        help="Num frame of video.",
    )
    parser.add_argument(
        "--video_repeat",
        type=int,
        default=0,
        help="Num of repeat video.",
    )
    parser.add_argument(
        "--config_path",
        type=str,
        default="config/wan2.2/wan_civitai_t2v_2.2vae.yaml",
        help="Path to the model config yaml file (must contain latent_upsampler_kwargs).",
    )
    parser.add_argument(
        "--vae_path",
        type=str,
        default=None,
        help=("If you want to load the weight from other vaes, input its path."),
    )
    parser.add_argument(
        "--latent_upsampler_path",
        type=str,
        default=None,
        help=("If you want to load the weight from other latent upsampler, input its path."),
    )
    parser.add_argument(
        "--save_state", action="store_true", help="Whether to save accelerator state."
    )
    parser.add_argument(
        '--trainable_modules',
        nargs='+',
        default=["."],
        help='Enter a list of trainable modules',
    )
    parser.add_argument(
        '--trainable_modules_low_learning_rate',
        nargs='+',
        default=[],
        help='Trainable module substrings for the low learning rate.',
    )
    parser.add_argument(
        "--use_deepspeed", action="store_true", help="Whether or not to use deepspeed."
    )
    parser.add_argument(
        "--use_fsdp", action="store_true", help="Whether or not to use fsdp."
    )
    parser.add_argument(
        "--low_vram", action="store_true", help="Whether enable low_vram mode."
    )

    # ==================== Noisy Training Args ====================
    parser.add_argument(
        "--enable_noisy_training", action="store_true",
        help="Add flow-matching noise to latents during training, "
             "so the upsampler learns to work at arbitrary denoising steps.",
    )
    parser.add_argument(
        "--noise_sigma_max", type=float, default=0.25,
        help="Maximum sigma (noise level) for noisy training (only used when "
             "--noise_sample_mode=uniform). Ignored in 'scheduler' mode.",
    )
    parser.add_argument(
        "--noise_sigma_min", type=float, default=0.0,
        help="Minimum sigma (noise level) for noisy training (only used when "
             "--noise_sample_mode=uniform). Ignored in 'scheduler' mode.",
    )
    parser.add_argument(
        "--noise_sample_mode", type=str, default="scheduler",
        choices=["uniform", "scheduler"],
        help="How to sample sigma for noisy training. "
             "'uniform': sample sigma uniformly in [sigma_min, sigma_max]. "
             "'scheduler': sample a random timestep from the scheduler's actual schedule "
             "(respects shift), so training distribution matches inference.",
    )
    parser.add_argument(
        "--noise_num_inference_steps", type=int, default=50,
        help="Number of inference steps to simulate when sampling sigma from scheduler. "
             "Only used when --noise_sample_mode=scheduler.",
    )
    parser.add_argument(
        "--noise_step_range", type=int, nargs=2, default=None,
        metavar=("MIN_STEP", "MAX_STEP"),
        help="Range of step indices [min, max) to sample from when using scheduler mode. "
             "E.g. '--noise_step_range 30 50' to only sample sigmas from the later half. "
             "If not specified, samples from all steps (full range).",
    )
    # ==================== Pixel Loss Args ====================
    parser.add_argument(
        "--enable_pixel_loss", action="store_true",
        help="Enable pixel-space MSE loss by decoding predicted latents through frozen VAE decoder.",
    )
    parser.add_argument(
        "--pixel_loss_weight", type=float, default=1.0,
        help="Weight for pixel-space MSE loss relative to latent MSE loss.",
    )
    parser.add_argument(
        "--abnormal_norm_clip_start",
        type=int,
        default=1000,
        help='When do we start doing additional processing on abnormal gradients.',
    )
    parser.add_argument(
        "--initial_grad_norm_ratio",
        type=int,
        default=5,
        help='The initial gradient is relative to the multiple of the max_grad_norm.',
    )

    add_training_precision_args(parser)
    args = parser.parse_args()

    if args.ema_decay is not None and not 0 <= args.ema_decay < 1:
        parser.error("--ema_decay must be in [0, 1).")
    if args.ema_start_step < 0:
        parser.error("--ema_start_step must be non-negative.")

    if args.validation_n_frames is None:
        args.validation_n_frames = args.video_sample_n_frames

    configure_training_precision(args)
    configure_gradient_checkpointing_save_on_cpu(args.gradient_checkpointing_save_on_cpu)
    parse_trainable_module_learning_rates(args, parser)
    env_local_rank = int(os.environ.get("LOCAL_RANK", -1))
    if env_local_rank != -1 and env_local_rank != args.local_rank:
        args.local_rank = env_local_rank

    if args.non_ema_revision is None:
        args.non_ema_revision = args.revision

    return args


def main():
    args = parse_args()

    if args.non_ema_revision is not None:
        deprecate(
            "non_ema_revision!=None", "0.15.0",
            message="Downloading 'non_ema' weights from revision branches of the Hub is deprecated.",
        )
    logging_dir = os.path.join(args.output_dir, args.logging_dir)

    accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=logging_dir)
    accelerator = Accelerator(
        kwargs_handlers=get_process_group_handlers(args.distributed_timeout),
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=args.report_to,
        project_config=accelerator_project_config,
    )
    accelerator.videox_checkpoint_all_ranks = True
    initialize_training_seed(args, accelerator)

    deepspeed_plugin = accelerator.state.deepspeed_plugin if hasattr(accelerator.state, "deepspeed_plugin") else None
    fsdp_plugin = accelerator.state.fsdp_plugin if hasattr(accelerator.state, "fsdp_plugin") else None
    if deepspeed_plugin is not None:
        zero_stage = int(deepspeed_plugin.zero_stage)
        fsdp_stage = 0
        args.use_deepspeed = True
        if zero_stage == 3:
            args.save_state = True
    elif fsdp_plugin is not None:
        from torch.distributed.fsdp import ShardingStrategy
        zero_stage = 0
        if fsdp_plugin.sharding_strategy in (ShardingStrategy.FULL_SHARD, None):
            fsdp_stage = 3
        elif fsdp_plugin.sharding_strategy is ShardingStrategy.SHARD_GRAD_OP:
            fsdp_stage = 2
        else:
            fsdp_stage = 0
        args.use_fsdp = True
        if fsdp_stage == 3:
            args.save_state = True
    else:
        zero_stage = 0
        fsdp_stage = 0

    if accelerator.is_main_process:
        writer = SummaryWriter(log_dir=logging_dir)

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)
    if accelerator.is_local_main_process:
        datasets.utils.logging.set_verbosity_warning()
        transformers.utils.logging.set_verbosity_warning()
        diffusers.utils.logging.set_verbosity_info()
    else:
        datasets.utils.logging.set_verbosity_error()
        transformers.utils.logging.set_verbosity_error()
        diffusers.utils.logging.set_verbosity_error()

    if args.seed is not None:
        set_seed(args.seed)
        rng = np.random.default_rng(np.random.PCG64(args.seed + accelerator.process_index))
        torch_rng = torch.Generator(accelerator.device).manual_seed(args.seed + accelerator.process_index)
    else:
        rng = None
        torch_rng = None
    index_rng = np.random.default_rng(np.random.PCG64(43))
    print(f"Init rng with seed {args.seed + accelerator.process_index if args.seed else 'None'}. Process_index is {accelerator.process_index}")

    if accelerator.is_main_process:
        if args.output_dir is not None:
            os.makedirs(args.output_dir, exist_ok=True)

    # For mixed precision training
    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
        args.mixed_precision = accelerator.mixed_precision
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16
        args.mixed_precision = accelerator.mixed_precision

    # ==================== Load Config ====================
    config = OmegaConf.load(args.config_path)

    # ==================== Load Noise Scheduler (for noisy training) ====================
    noise_scheduler = None
    noise_sigmas_pool = None  # Pre-computed sigma values for scheduler mode
    if args.enable_noisy_training:
        scheduler_kwargs_raw = OmegaConf.to_container(config.get('scheduler_kwargs', {}), resolve=True)
        noise_scheduler = FlowMatchEulerDiscreteScheduler(
            **filter_kwargs(FlowMatchEulerDiscreteScheduler, scheduler_kwargs_raw)
        )

        if args.noise_sample_mode == "scheduler":
            # Pre-compute the sigma schedule so training samples from realistic values
            noise_scheduler.set_timesteps(args.noise_num_inference_steps)
            all_timesteps = noise_scheduler.timesteps  # descending order (high noise -> low noise)
            all_sigmas = all_timesteps.float() / noise_scheduler.config.num_train_timesteps
            # Optionally restrict to a sub-range of steps
            if args.noise_step_range is not None:
                step_min, step_max = args.noise_step_range
                all_sigmas = all_sigmas[step_min:step_max]
            noise_sigmas_pool = all_sigmas.cpu()  # [num_valid_steps]
            logger.info(
                f"Noisy training enabled (scheduler mode). "
                f"num_inference_steps={args.noise_num_inference_steps}, "
                f"step_range={args.noise_step_range}, "
                f"sigma_range=[{noise_sigmas_pool.min().item():.4f}, {noise_sigmas_pool.max().item():.4f}], "
                f"num_sigma_candidates={len(noise_sigmas_pool)}."
            )
        else:
            logger.info(
                f"Noisy training enabled (uniform mode). "
                f"sigma_range=[{args.noise_sigma_min}, {args.noise_sigma_max}]."
            )

    # ==================== Load Models ====================
    # VAE (frozen)
    Chosen_AutoencoderKL = {
        "AutoencoderKLWan": AutoencoderKLWan,
        "AutoencoderKLWan3_8": AutoencoderKLWan3_8,
    }[config['vae_kwargs'].get('vae_type', 'AutoencoderKLWan')]

    vae = Chosen_AutoencoderKL.from_pretrained(
        os.path.join(args.pretrained_model_name_or_path, config['vae_kwargs'].get('vae_subpath', 'vae')),
        additional_kwargs=OmegaConf.to_container(config['vae_kwargs']),
    )
    vae.eval()
    vae.requires_grad_(False)

    if args.vae_path is not None:
        print(f"Loading VAE from checkpoint: {args.vae_path}")
        if args.vae_path.endswith("safetensors"):
            from safetensors.torch import load_file
            state_dict = load_file(args.vae_path)
        else:
            state_dict = torch.load(args.vae_path, map_location="cpu")
        state_dict = state_dict["state_dict"] if "state_dict" in state_dict else state_dict
        m, u = vae.load_state_dict(state_dict, strict=False)
        print(f"VAE missing keys: {len(m)}, unexpected keys: {len(u)}")

    # Latent Upsampler (trainable)
    lu_cfg_raw = config.get('latent_upsampler_kwargs', {}) or {}
    lu_kwargs = OmegaConf.to_container(lu_cfg_raw, resolve=True) if hasattr(lu_cfg_raw, 'keys') and not isinstance(lu_cfg_raw, dict) else dict(lu_cfg_raw)
    latent_upsampler = WanLatentUpsamplerModel(
        in_channels=vae.config.latent_channels,
        **lu_kwargs,
    )

    if args.latent_upsampler_path is not None:
        print(f"Loading latent upsampler from checkpoint: {args.latent_upsampler_path}")
        if args.latent_upsampler_path.endswith("safetensors"):
            from safetensors.torch import load_file
            state_dict = load_file(args.latent_upsampler_path)
        else:
            state_dict = torch.load(args.latent_upsampler_path, map_location="cpu")
        state_dict = state_dict["state_dict"] if "state_dict" in state_dict else state_dict
        # Filter out keys whose shape mismatches the current model (e.g. when
        # rational_spatial_scale changes, `upsampler.conv.*` channel count differs).
        # Such keys will be re-initialized while all other weights are reused.
        model_sd = latent_upsampler.state_dict()
        filtered_state_dict = {
            k: v for k, v in state_dict.items()
            if k in model_sd and v.shape == model_sd[k].shape
        }
        skipped_shape_mismatch = [
            k for k, v in state_dict.items()
            if k in model_sd and v.shape != model_sd[k].shape
        ]
        if skipped_shape_mismatch:
            print(f"Upsampler shape-mismatch skipped keys ({len(skipped_shape_mismatch)}): {skipped_shape_mismatch}")
        m, u = latent_upsampler.load_state_dict(filtered_state_dict, strict=False)
        print(f"Upsampler reused: {len(filtered_state_dict)}/{len(state_dict)}, missing keys: {len(m)}, unexpected keys: {len(u)}")

    # Spatial scale is fixed by the upsampler architecture; read it directly from the model config.
    spatial_scale = float(latent_upsampler.config.rational_spatial_scale)
    if accelerator.is_main_process:
        logger.info(f"Using spatial_scale={spatial_scale} from latent_upsampler.config.rational_spatial_scale.")

    # Set trainable parameters
    latent_upsampler.requires_grad_(False)
    latent_upsampler.train()
    if accelerator.is_main_process:
        accelerator.print(f"Trainable modules '{args.trainable_modules}'.")
    for name, param in latent_upsampler.named_parameters():
        for trainable_module_name in args.trainable_modules + args.trainable_modules_low_learning_rate:
            if trainable_module_name in name:
                param.requires_grad = True
                break

    # Print trainable params info
    trainable_params = list(filter(lambda p: p.requires_grad, latent_upsampler.parameters()))
    total_params = sum(p.numel() for p in latent_upsampler.parameters())
    trainable_count = sum(p.numel() for p in trainable_params)
    if accelerator.is_main_process:
        print(f"Total params: {total_params / 1e6:.2f}M, Trainable params: {trainable_count / 1e6:.2f}M")

    # EMA
    if args.use_ema:
        from diffusers.training_utils import EMAModel
        if zero_stage == 3:
            raise NotImplementedError("DeepSpeed Zero-3 does not support EMA.")
        ema_module = WanLatentUpsamplerModel(
            in_channels=vae.config.latent_channels,
            **lu_kwargs,
        )
        if args.use_fsdp:
            # The EMA copy gets the same FSDP wrap as the live model so that
            # every local shard of the copy pairs 1:1 with the live shard.
            ema_upsampler = FSDPEMA(ema_module, source=latent_upsampler, accelerator=accelerator, fsdp_plugin=fsdp_plugin)
        else:
            ema_module = ema_module.to(torch.float32)
            if args.latent_upsampler_path is not None:
                ema_module.load_state_dict(latent_upsampler.state_dict())
            ema_upsampler = EMAModel(ema_module.parameters(), model_cls=WanLatentUpsamplerModel, model_config=ema_module.config)

    # ==================== Save/Load Hooks ====================
    register_checkpoint_hooks(
        accelerator, args, sampler=lambda: batch_sampler.sampler, get_epoch=lambda: epoch,
        sharded=fsdp_stage != 0 or zero_stage == 3, weight_dtype=weight_dtype,
        model_cls=WanLatentUpsamplerModel, subfolder="latent_upsampler",
        load_kwargs={},
    )
    if args.use_ema:
        register_ema_hooks(
            accelerator, ema_upsampler, model_cls=WanLatentUpsamplerModel,
            subfolder="latent_upsampler_ema", load_kwargs={}, optional=True,
        )

    if args.gradient_checkpointing:
        latent_upsampler.enable_gradient_checkpointing()
        if args.enable_pixel_loss:
            vae.enable_gradient_checkpointing()

    if args.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True

    if args.scale_lr:
        args.learning_rate = (
            args.learning_rate * args.gradient_accumulation_steps * args.train_batch_size * accelerator.num_processes
        )

    # ==================== Optimizer ====================

    trainable_params_optim = build_trainable_optimizer_groups(
        latent_upsampler.named_parameters(), args, accelerator, only_trainable=True
    )

    optimizer = create_optimizer(trainable_params_optim, args)

    # ==================== Dataset ====================
    sample_n_frames_bucket_interval = vae.config.temporal_compression_ratio

    train_dataset = VideoDataset(
        args.train_data_meta, args.train_data_dir,
        sample_size=args.video_sample_size, sample_stride=args.video_sample_stride,
        sample_n_frames=args.video_sample_n_frames,
        enable_bucket=args.enable_bucket, enable_inpaint=False,
    )
    limit_train_samples(train_dataset, args.max_train_samples)

    def worker_init_fn(_seed):
        _seed = _seed * 256
        def _worker_init_fn(worker_id):
            np.random.seed(_seed + worker_id)
            random.seed(_seed + worker_id)
        return _worker_init_fn

    if args.enable_bucket:
        aspect_ratio_sample_size = {key: [x / 512 * args.video_sample_size for x in ASPECT_RATIO_512[key]] for key in ASPECT_RATIO_512.keys()}
        batch_sampler_generator = torch.Generator().manual_seed(args.seed)
        batch_sampler = AspectRatioBatchImageVideoSampler(
            sampler=RandomSampler(train_dataset, generator=batch_sampler_generator),
            dataset=train_dataset.dataset,
            batch_size=args.train_batch_size, train_folder=args.train_data_dir, drop_last=True,
            aspect_ratios=aspect_ratio_sample_size,
        )

        def collate_fn(examples):
            spatial_ratio = vae.config.spatial_compression_ratio
            closest_size, batch_video_length = get_video_sample_size(
                examples,
                args.video_sample_size,
                args.video_sample_n_frames,
                sample_n_frames_bucket_interval,
                random_hw_adapt=args.random_hw_adapt,
                rng=rng,
                original_size_prob=0.75,
                multiple=math.lcm(int(spatial_ratio), int(spatial_ratio * spatial_scale)),
            )
            batch_video_length = get_video_sample_length(
                examples, batch_video_length, sample_n_frames_bucket_interval
            )

            new_examples = {"pixel_values": [], "pixel_values_low": []}

            transform = get_sample_transform(closest_size, examples[0]["pixel_values"].shape[1:3])
            low_size = [int(x / spatial_scale / spatial_ratio) * spatial_ratio for x in closest_size]

            for example in examples:
                pixel_values = transform(to_pixel_values(example["pixel_values"]))[:batch_video_length]
                new_examples["pixel_values"].append(pixel_values)
                new_examples["pixel_values_low"].append(
                    torch.nn.functional.interpolate(pixel_values, size=low_size, mode="bilinear", align_corners=False)
                )

            new_examples["pixel_values"]     = torch.stack(new_examples["pixel_values"])
            new_examples["pixel_values_low"] = torch.stack(new_examples["pixel_values_low"])

            return new_examples

        train_dataloader = torch.utils.data.DataLoader(
            train_dataset,
            batch_sampler=batch_sampler,
            collate_fn=collate_fn,
            persistent_workers=True if args.dataloader_num_workers != 0 else False,
            num_workers=args.dataloader_num_workers,
            worker_init_fn=worker_init_fn(args.seed + accelerator.process_index)
        )
    else:
        batch_sampler_generator = torch.Generator().manual_seed(args.seed)
        batch_sampler = ImageVideoSampler(RandomSampler(train_dataset, generator=batch_sampler_generator), train_dataset, args.train_batch_size)
        train_dataloader = torch.utils.data.DataLoader(
            train_dataset,
            batch_sampler=batch_sampler,
            persistent_workers=True if args.dataloader_num_workers != 0 else False,
            num_workers=args.dataloader_num_workers,
            worker_init_fn=worker_init_fn(args.seed + accelerator.process_index)
        )

    # ==================== LR Scheduler ====================
    overrode_max_train_steps = False
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
        overrode_max_train_steps = True

    lr_scheduler = get_scheduler(
        args.lr_scheduler, optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
        num_training_steps=args.max_train_steps * accelerator.num_processes,
    )

    # ==================== Prepare with Accelerator ====================
    latent_upsampler, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        latent_upsampler, optimizer, train_dataloader, lr_scheduler
    )

    if args.use_ema:
        ema_upsampler.to(accelerator.device)

    vae.to(accelerator.device if not args.low_vram else "cpu", dtype=weight_dtype)
    vae.requires_grad_(False)  # Freeze VAE params but allow gradient flow for pixel loss

    # Recalculate
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if overrode_max_train_steps:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
    args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    if accelerator.is_main_process:
        tracker_config = dict(vars(args))
        keys_to_pop = [k for k, v in tracker_config.items() if isinstance(v, list)]
        for k in keys_to_pop:
            tracker_config.pop(k)
        accelerator.init_trackers(args.tracker_project_name, tracker_config)

    def unwrap_model(model):
        model = accelerator.unwrap_model(model)
        model = model._orig_mod if is_compiled_module(model) else model
        return model

    # ==================== Training ====================
    total_batch_size = args.train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps

    logger.info("***** Running training *****")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Num Epochs = {args.num_train_epochs}")
    logger.info(f"  Instantaneous batch size per device = {args.train_batch_size}")
    logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
    logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {args.max_train_steps}")

    global_step, first_epoch = resume_from_checkpoint(accelerator, args, num_update_steps_per_epoch)

    progress_bar = PauseAwareTqdm(
        range(0, args.max_train_steps), initial=global_step, desc="Steps",
        disable=not accelerator.is_local_main_process,
    )

    epoch = first_epoch
    if args.validation_before_training and global_step == 0 and args.validation_paths:
        with progress_bar.paused(), preserve_validation_rng(accelerator.device):
            log_validation(
                vae, latent_upsampler, args, accelerator, weight_dtype, global_step,
            )
        accelerator.wait_for_everyone()

    for epoch in range(first_epoch, args.num_train_epochs):
        train_loss = 0.0
        batch_sampler.sampler.generator = torch.Generator().manual_seed(args.seed + epoch)
        for step, batch in enumerate(train_dataloader):
            # Sanity check
            # if epoch == first_epoch and step == 0:
            #     pixel_values_check = batch['pixel_values'].cpu()
            #     pixel_values_check = rearrange(pixel_values_check, "b f c h w -> b c f h w")
            #     os.makedirs(os.path.join(args.output_dir, "sanity_check"), exist_ok=True)
            #     for idx, pixel_value in enumerate(pixel_values_check):
            #         save_videos_grid(pixel_value[None, ...], f"{args.output_dir}/sanity_check/rank_{accelerator.process_index}_sample_{idx}_hr.mp4", rescale=True)

            #     pixel_values_low_check = batch['pixel_values_low'].cpu()
            #     pixel_values_low_check = rearrange(pixel_values_low_check, "b f c h w -> b c f h w")
            #     for idx, pixel_value in enumerate(pixel_values_low_check):
            #         save_videos_grid(pixel_value[None, ...], f"{args.output_dir}/sanity_check/rank_{accelerator.process_index}_sample_{idx}_low.mp4", rescale=True)

            with accelerator.accumulate(latent_upsampler):
                pixel_values = batch["pixel_values"]  # [B, F, C, H, W]
                if "pixel_values_low" in batch:
                    pixel_values_low = batch["pixel_values_low"]
                else:
                    # Non-bucket datasets return only HR frames. Match the bucket
                    # path's alignment and downsampling before encoding both pairs.
                    spatial_ratio = int(vae.config.spatial_compression_ratio)
                    align_to = math.lcm(spatial_ratio, int(spatial_ratio * spatial_scale))
                    height, width = pixel_values.shape[-2:]
                    aligned_h = height // align_to * align_to
                    aligned_w = width // align_to * align_to
                    if not aligned_h or not aligned_w:
                        raise ValueError(f"Video size {height}x{width} is too small for alignment {align_to}.")
                    top, left = (height - aligned_h) // 2, (width - aligned_w) // 2
                    pixel_values = pixel_values[..., top:top + aligned_h, left:left + aligned_w]
                    low_h = int(aligned_h / spatial_scale / spatial_ratio) * spatial_ratio
                    low_w = int(aligned_w / spatial_scale / spatial_ratio) * spatial_ratio
                    b, f, c = pixel_values.shape[:3]
                    pixel_values_low = F.interpolate(
                        pixel_values.reshape(b * f, c, aligned_h, aligned_w),
                        size=(low_h, low_w), mode='bilinear', align_corners=False,
                    ).reshape(b, f, c, low_h, low_w)
                pixel_values = rearrange(pixel_values.to(weight_dtype), "b f c h w -> b c f h w")
                pixel_values_low = rearrange(pixel_values_low.to(weight_dtype), "b f c h w -> b c f h w")
                bsz = pixel_values.shape[0]

                if args.low_vram:
                    torch.cuda.empty_cache()
                    vae.to(accelerator.device)

                with torch.no_grad():
                    # 1. VAE encode high-res -> GT latents
                    bs = args.vae_mini_batch
                    gt_latents_list = []
                    for i in range(0, bsz, bs):
                        pv_bs = pixel_values[i:i + bs]
                        encoded = vae.encode(pv_bs).latent_dist.mode()
                        gt_latents_list.append(encoded)
                    gt_latents = torch.cat(gt_latents_list, dim=0)

                    # 2. VAE encode low-res -> input latents
                    input_latents_list = []
                    for i in range(0, bsz, bs):
                        pv_bs = pixel_values_low[i:i + bs]
                        encoded = vae.encode(pv_bs).latent_dist.mode()
                        input_latents_list.append(encoded)
                    input_latents = torch.cat(input_latents_list, dim=0)

                if args.low_vram and not args.enable_pixel_loss:
                    vae.to('cpu')
                    torch.cuda.empty_cache()

                # 2.5 Add flow-matching noise to simulate intermediate denoising latents
                if noise_scheduler is not None:
                    if noise_sigmas_pool is not None:
                        # Scheduler mode: sample sigma from the pre-computed schedule
                        idx = torch.randint(0, len(noise_sigmas_pool), (bsz,))
                        sigma = noise_sigmas_pool[idx].to(device=gt_latents.device, dtype=gt_latents.dtype)
                    else:
                        # Uniform mode: sample sigma uniformly in [sigma_min, sigma_max]
                        sigma = torch.rand(
                            (bsz,), device=gt_latents.device, dtype=gt_latents.dtype
                        ) * (args.noise_sigma_max - args.noise_sigma_min) + args.noise_sigma_min

                    # Expand sigma for broadcasting: [B, 1, 1, 1, 1]
                    sigma_expand = sigma
                    while sigma_expand.ndim < gt_latents.ndim:
                        sigma_expand = sigma_expand.unsqueeze(-1)

                    # Generate independent noise for HR and LR
                    noise_gt = torch.randn_like(gt_latents)
                    noise_lr = torch.randn_like(input_latents)

                    # Flow matching: x_t = (1 - sigma) * x_0 + sigma * noise
                    gt_latents_noisy = (1.0 - sigma_expand) * gt_latents + sigma_expand * noise_gt
                    input_latents_noisy = (1.0 - sigma_expand) * input_latents + sigma_expand * noise_lr

                    # Target: upsampler should predict the noisy GT (same noise level)
                    gt_latents = gt_latents_noisy
                    input_latents = input_latents_noisy

                # 3. Forward through upsampler
                predicted_latents = latent_upsampler(input_latents)

                # 4. Compute loss
                if args.enable_pixel_loss:
                    # Pixel-space MSE: decode predicted latents through frozen VAE decoder
                    # Gradient flows through frozen decoder back to upsampler
                    decoded_pred_list = []
                    for i in range(0, bsz, bs):
                        pred_bs = predicted_latents[i:i + bs].to(weight_dtype)
                        decoded_pred_list.append(vae.decode(pred_bs, return_dict=False)[0])
                    decoded_pred = torch.cat(decoded_pred_list, dim=0)

                    loss = compute_mse_loss(decoded_pred, pixel_values)

                    if args.low_vram:
                        vae.to('cpu')
                        torch.cuda.empty_cache()
                else:
                    # Latent-space MSE (original behavior)
                    loss = compute_mse_loss(predicted_latents, gt_latents)
                # Gather losses for logging
                avg_loss = accelerator.gather(loss.repeat(args.train_batch_size)).mean()
                train_loss += avg_loss.item() / args.gradient_accumulation_steps

                # Backpropagate
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    if args.use_deepspeed or args.use_fsdp:
                        accelerator.clip_grad_norm_(trainable_params, args.max_grad_norm)
                    else:
                        clip_gradients(
                            accelerator, trainable_params, args.max_grad_norm, global_step,
                            initial_grad_norm_ratio=args.initial_grad_norm_ratio,
                            abnormal_norm_clip_start=args.abnormal_norm_clip_start,
                        )
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            # Post-step actions
            if accelerator.sync_gradients:
                if args.use_ema:
                    update_ema(ema_upsampler, latent_upsampler.parameters(), global_step, args.ema_start_step, args.ema_decay)
                progress_bar.update(1)
                global_step += 1
                accelerator.log({"train_loss": train_loss}, step=global_step)
                train_loss = 0.0

                # Checkpointing
                if global_step % args.checkpointing_steps == 0:
                    if (args.use_deepspeed or args.use_fsdp or accelerator.is_main_process) or accelerator.num_processes > 1:
                        defer_checkpoint_cleanup(accelerator, args)

                        gc.collect()
                        torch.cuda.empty_cache()
                        # Keep the checkpoint out of the progress bar rate: a minute-long save would
                        # otherwise land in the next step's interval and be shown as a slow step. The
                        # save also stages the whole state in host RAM (safetensors materializes every
                        # tensor as bytes) and leaves the freed blocks in the allocator caches, so the
                        # cache flushes run inside the same window.
                        with progress_bar.paused():
                            save_path = save_checkpoint(accelerator, args, global_step)
                            gc.collect()
                            torch.cuda.empty_cache()
                        logger.info(f"Saved state to {save_path}")

                # Validation
                if args.validation_steps > 0 and args.validation_paths is not None and global_step % args.validation_steps == 0:
                    with progress_bar.paused():
                        if args.use_ema:
                            ema_upsampler.store(latent_upsampler.parameters())
                            ema_upsampler.copy_to(latent_upsampler.parameters())
                        log_validation(vae, latent_upsampler, args, accelerator, weight_dtype, global_step)
                        if args.use_ema:
                            ema_upsampler.restore(latent_upsampler.parameters())

            logs = {"step_loss": loss.detach().item(), "lr": lr_scheduler.get_last_lr()[0]}
            progress_bar.set_postfix(**logs)

            if global_step >= args.max_train_steps:
                break

        # Epoch-level validation
        if args.validation_paths is not None and epoch % args.validation_epochs == 0:
            with progress_bar.paused():
                if args.use_ema:
                    ema_upsampler.store(latent_upsampler.parameters())
                    ema_upsampler.copy_to(latent_upsampler.parameters())
                log_validation(vae, latent_upsampler, args, accelerator, weight_dtype, global_step)
                if args.use_ema:
                    ema_upsampler.restore(latent_upsampler.parameters())

    # Close the bar before the end-of-run checkpoint: tqdm keeps redrawing a live bar whenever
    # something else writes to the console. PauseAwareTqdm.close() rebases the closing line onto
    # the smoothed rate, so the worker warm-up and the first dataloader fetch do not dilute it.
    progress_bar.close()

    # Final save
    accelerator.wait_for_everyone()
    if args.use_ema and args.use_fsdp:
        # Under FSDP every rank must write its own shards, and the shards only
        # exist while the model is still wrapped, so this runs before the
        # `unwrap_model` below.
        ema_upsampler.copy_to(latent_upsampler.parameters())
    if accelerator.is_main_process:
        latent_upsampler_unwrapped = unwrap_model(latent_upsampler)
        if args.use_ema and not args.use_fsdp:
            ema_upsampler.copy_to(latent_upsampler_unwrapped.parameters())

    if (args.use_deepspeed or args.use_fsdp or accelerator.is_main_process) or accelerator.num_processes > 1:
        gc.collect()
        torch.cuda.empty_cache()
        save_path = save_checkpoint(accelerator, args, global_step)
        logger.info(f"Saved state to {save_path}")

    accelerator.end_training()


if __name__ == "__main__":
    main()
