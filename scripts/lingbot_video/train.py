"""LingBot-Video ti2v full-parameter training script.

Flow-matching training of the LingBot-Video single-stream joint DiT, mirroring
the ti2v inference path of examples/lingbot_video/predict_i2v.py:

  - The first frame is used twice, exactly like at inference time:
      1. as visual input of the frozen Qwen3-VL text encoder
         (<|vision_start|>...<|image_pad|>...<|vision_end|> tokens);
      2. as a clean latent written into the temporal prefix of the noisy latent
         (inpainting-style clamping, see LingBotVideoPipeline._apply_inpainting).
  - Loss is computed on the non-conditioned latent frames only.
  - Sigma is sampled from the same shifted FlowUniPC schedule used at inference
     (sigma' = shift * sigma / (1 + (shift - 1) * sigma)), and the transformer
     receives timestep = sigma * 1000.

Modified from scripts/wan2.2/train.py / scripts/qwenimage/train.py.
"""
#!/usr/bin/env python
# coding=utf-8
# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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
import sys

import accelerate
import diffusers
import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.checkpoint
import transformers
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed
from diffusers.optimization import get_scheduler
from diffusers.training_utils import (EMAModel,
                                      compute_density_for_timestep_sampling,
                                      compute_loss_weighting_for_sd3)
from diffusers.utils import check_min_version, deprecate, is_wandb_available
from diffusers.utils.torch_utils import is_compiled_module
from einops import rearrange
from PIL import Image
from torch.utils.data import RandomSampler as TorchRandomSampler
from torch.utils.tensorboard import SummaryWriter
from transformers import AutoProcessor
from transformers.utils import ContextManagers

import datasets

current_file_path = os.path.abspath(__file__)
project_roots = [os.path.dirname(current_file_path), os.path.dirname(os.path.dirname(current_file_path)), os.path.dirname(os.path.dirname(os.path.dirname(current_file_path)))]
for project_root in project_roots:
    sys.path.insert(0, project_root) if project_root not in sys.path else None

from videox_fun.data import (limit_train_samples,
                             ASPECT_RATIO_512,
                             AspectRatioBatchImageVideoSampler,
                             ImageVideoDataset, ImageVideoSampler,
                             RandomSampler, get_sample_transform,
                             get_video_sample_length, get_video_sample_size,
                             to_pixel_values)
from videox_fun.models import (AutoencoderKLQwenImage,
                               LingBotVideoTransformer3DModel,
                               Qwen3VLForConditionalGeneration)
from videox_fun.pipeline import LingBotVideoI2VPipeline
from videox_fun.pipeline.pipeline_lingbot_video_i2v import (SPATIAL_MERGE_SIZE,
                                                            smart_resize)
from videox_fun.utils import (get_process_group_handlers,
                              finite_float, positive_float, positive_int,
                              preserve_validation_rng, update_ema,
                              add_training_precision_args,
                              defer_checkpoint_cleanup, resume_from_checkpoint, save_checkpoint,
                              FSDPEMA, DiscreteSampling,
                              FlowUniPCMultistepScheduler, PauseAwareTqdm,
                              build_trainable_optimizer_groups,
                              calculate_dimensions,
                              clip_gradients,
                              configure_gradient_checkpointing_save_on_cpu,
                              configure_training_precision, create_optimizer,
                              initialize_training_seed,
                              parse_trainable_module_learning_rates,
                              save_videos_grid,
                              register_checkpoint_hooks,
                              save_sanity_check)

if is_wandb_available():
    import wandb


def build_sigma_table(sigma_max, sigma_min, num_steps, shift):
    """The shifted sigma grid used by FlowUniPC at inference (see
    FlowUniPCMultistepScheduler.set_timesteps and compute_refiner_sigmas)."""
    sigmas = np.linspace(float(sigma_max), float(sigma_min), int(num_steps) + 1)[:-1]
    sigmas = shift * sigmas / (1.0 + (shift - 1.0) * sigmas)
    return torch.from_numpy(sigmas.astype(np.float32))


def vae_latent_to_dit(vae, latents):
    """Normalize raw VAE latents with the per-channel mean/std, matching
    LingBotVideoPipeline._vae_latent_to_dit."""
    device = latents.device
    mean = torch.tensor(vae.config.latents_mean, device=device, dtype=torch.float32).view(1, -1, 1, 1, 1)
    std_inv = (1.0 / torch.tensor(vae.config.latents_std, device=device, dtype=torch.float32)).view(1, -1, 1, 1, 1)
    return (latents.float() - mean) * std_inv


def frame_to_vlm_image(frame):
    """frame: (C, H, W) tensor in [-1, 1]. Returns the PIL image fed to
    Qwen3-VL, resized exactly like LingBotVideoI2VPipeline._vlm_image."""
    frame = (frame.detach().cpu().clamp(-1, 1) * 0.5 + 0.5)
    array = frame.permute(1, 2, 0).mul(255).byte().numpy()
    image = Image.fromarray(array, mode="RGB")
    return image


def resize_vlm_image(image, patch_factor):
    resized_height, resized_width = smart_resize(image.height, image.width, factor=patch_factor)
    return image.resize((resized_width, resized_height))


# Will error if the minimal version of diffusers is not installed. Remove at your own risks.
check_min_version("0.18.0.dev0")

logger = get_logger(__name__, log_level="INFO")

def log_validation(vae, text_encoder, processor, transformer3d, args, accelerator, weight_dtype, global_step):
    try:
        with torch.no_grad(), torch.cuda.amp.autocast(dtype=weight_dtype), torch.cuda.device(device=accelerator.device):
            logger.info("Running validation... ")
            scheduler = FlowUniPCMultistepScheduler.from_pretrained(
                args.pretrained_model_name_or_path,
                subfolder="scheduler",
            )

            # Under FSDP the transformer3d passed here is the wrapped (sharded)
            # module; it must be used as-is because its forward is collective.
            pipeline = LingBotVideoI2VPipeline(
                transformer=transformer3d,
                vae=vae,
                text_encoder=text_encoder,
                processor=processor,
                scheduler=scheduler,
            )
            if not args.use_fsdp:
                pipeline = pipeline.to(accelerator.device)

            if args.seed is None:
                generator = None
            else:
                rank_seed = args.seed + accelerator.process_index
                generator = torch.Generator(device=accelerator.device).manual_seed(rank_seed)
                logger.info(f"Rank {accelerator.process_index} using seed: {rank_seed}")

            video_length = int((args.validation_n_frames - 1) // pipeline.vae_scale_factor_temporal * pipeline.vae_scale_factor_temporal) + 1 if args.validation_n_frames != 1 else 1

            for i in range(len(args.validation_prompts)):
                image = Image.open(args.validation_paths[i]).convert("RGB")
                width, height = calculate_dimensions(
                    args.image_sample_size * args.image_sample_size, image.width / image.height)
                width, height = int(width), int(height)

                sample = pipeline(
                    args.validation_prompts[i],
                    image       = image,
                    num_frames  = video_length,
                    height      = height,
                    width       = width,
                    generator   = generator,
                    guidance_scale = args.validation_guidance_scale,
                    shift       = args.validation_flow_shift or args.train_shift,
                    num_inference_steps = args.validation_num_inference_steps,
                ).videos

                os.makedirs(os.path.join(args.output_dir, "sample"), exist_ok=True)
                save_videos_grid(
                    sample,
                    os.path.join(
                        args.output_dir,
                        f"sample/sample-{global_step}-rank{accelerator.process_index}-image-{i}.mp4"
                    ),
                    fps=24,
                )

            del pipeline
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
            vae.to(accelerator.device if not args.low_vram else "cpu")
            text_encoder.to(accelerator.device if not args.low_vram else "cpu")
    except Exception as e:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        print(f"Eval error on rank {accelerator.process_index} with info {e}")
        vae.to(accelerator.device if not args.low_vram else "cpu")
        text_encoder.to(accelerator.device if not args.low_vram else "cpu")



def parse_args():
    parser = argparse.ArgumentParser(description="LingBot-Video ti2v training script.")
    parser.add_argument(
        "--pretrained_model_name_or_path",
        type=str,
        default=None,
        required=True,
        help="Path to the LingBot-Video model root (contains transformer/ vae/ text_encoder/ processor/ scheduler/).",
    )
    parser.add_argument(
        "--train_data_dir",
        type=str,
        default=None,
        help="A folder containing the training data.",
    )
    parser.add_argument(
        "--train_data_meta",
        type=str,
        default=None,
        help="A json containing the training data.",
    )
    parser.add_argument("--max_train_samples", type=positive_int, default=None, help="First N samples (default: all).")
    parser.add_argument(
        "--validation_prompts",
        type=str,
        default=None,
        nargs="+",
        help="A set of prompts evaluated every `--validation_steps` and logged to `--report_to`. "
             "Must be structured JSON captions (rewriter schema), same as the training data.",
    )
    parser.add_argument(
        "--validation_paths",
        type=str,
        default=None,
        nargs="+",
        help="A set of condition (first-frame) images evaluated every `--validation_steps`, paired with `--validation_prompts`.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="lingbot-video-finetuned",
        help="The output directory where the model predictions and checkpoints will be written.",
    )
    parser.add_argument("--seed", type=int, default=None, help="A seed for reproducible training.")
    parser.add_argument(
        "--train_batch_size", type=int, default=1, help="Batch size (per device) for the training dataloader."
    )
    parser.add_argument(
        "--vae_mini_batch", type=int, default=1, help="mini batch size for vae."
    )
    parser.add_argument("--num_train_epochs", type=int, default=100)
    parser.add_argument(
        "--max_train_steps",
        type=int,
        default=None,
        help="Total number of training steps to perform.  If provided, overrides num_train_epochs.",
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
        default=1e-5,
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
        default="constant",
        help=(
            'The scheduler type to use. Choose between ["linear", "cosine", "cosine_with_restarts", "polynomial",'
            ' "constant", "constant_with_warmup"]'
        ),
    )
    parser.add_argument(
        "--lr_warmup_steps", type=int, default=500, help="Number of steps for the warmup in the lr scheduler."
    )
    parser.add_argument(
        "--use_8bit_adam", action="store_true", help="Whether or not to use 8-bit Adam from bitsandbytes."
    )
    parser.add_argument(
        "--allow_tf32",
        action="store_true",
        help=(
            "Whether or not to allow TF32 on Ampere GPUs. Can be used to speed up training. For more information, see"
            " https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices"
        ),
    )
    parser.add_argument("--use_ema", action="store_true", help="Whether to use EMA model.")
    parser.add_argument("--ema_decay", type=float, default=None, help="EMA decay. Omit to keep the default for this trainer.")
    parser.add_argument("--ema_start_step", type=int, default=0, help="Copy live weights for this many steps before averaging.")
    parser.add_argument(
        "--dataloader_num_workers",
        type=int,
        default=0,
        help=(
            "Number of subprocesses to use for data loading. 0 means that the data will be loaded in the main process."
        ),
    )
    parser.add_argument("--adam_beta1", type=float, default=0.9, help="The beta1 parameter for the Adam optimizer.")
    parser.add_argument("--adam_beta2", type=float, default=0.999, help="The beta2 parameter for the Adam optimizer.")
    parser.add_argument("--adam_weight_decay", type=float, default=1e-2, help="Weight decay to use.")
    parser.add_argument("--adam_epsilon", type=float, default=1e-08, help="Epsilon value for the Adam optimizer")
    parser.add_argument("--max_grad_norm", default=1.0, type=float, help="Max gradient norm.")
    parser.add_argument(
        "--logging_dir",
        type=str,
        default="logs",
        help=(
            "[TensorBoard](https://www.tensorflow.org/tensorboard) log directory. Will default to"
            " *output_dir/runs/**CURRENT_DATETIME_HOSTNAME***."
        ),
    )
    parser.add_argument(
        "--report_model_info", action="store_true", help="Whether or not to report more info about model (such as norm, grad)."
    )
    parser.add_argument(
        "--mixed_precision",
        type=str,
        default=None,
        choices=["no", "fp16", "bf16"],
        help=(
            "Whether to use mixed precision. Choose between fp16 and bf16 (bfloat16). Bf16 requires PyTorch >="
            " 1.10.and an Nvidia Ampere GPU.  Default to the value of accelerate config of the current system or the"
            " flag passed with the `accelerate.launch` command. Use this argument to override the accelerate config."
        ),
    )
    parser.add_argument(
        "--report_to",
        type=str,
        default="tensorboard",
        help=(
            'The integration to report the results and logs to. Supported platforms are `"tensorboard"`'
            ' (default), `"wandb"` and `"comet_ml"`. Use `"all"` to report to all integrations.'
        ),
    )
    parser.add_argument("--local_rank", type=int, default=-1, help="For distributed training: local_rank")
    parser.add_argument(
        "--checkpointing_steps",
        type=int,
        default=500,
        help=(
            "Save a checkpoint of the training state every X updates. These checkpoints are only suitable for resuming"
            " training using `--resume_from_checkpoint`."
        ),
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
        help=(
            "Whether training should be resumed from a previous checkpoint. Use a path saved by"
            ' `--checkpointing_steps`, or `"latest"` to automatically select the last available checkpoint.'
        ),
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
    parser.add_argument("--validation_num_inference_steps", type=positive_int, default=25, help="Denoising steps.")
    parser.add_argument("--validation_guidance_scale", type=finite_float, default=3.0, help="Validation guidance scale.")
    parser.add_argument("--validation_flow_shift", type=positive_float, default=None, help="Validation flow shift.")
    parser.add_argument(
        "--tracker_project_name",
        type=str,
        default="lingbot-video-fine-tune",
        help=(
            "The `project_name` argument passed to Accelerator.init_trackers for"
            " more information see https://huggingface.co/docs/accelerate/v0.17.0/en/package_reference/accelerator#accelerate.Accelerator"
        ),
    )
    parser.add_argument(
        "--uniform_sampling", action="store_true", help="Whether or not to use uniform_sampling."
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
        "--training_with_video_token_length", action="store_true", help="Keep the video token length constant while adapting height and width.",
    )
    parser.add_argument(
        "--train_sampling_steps",
        type=int,
        default=1000,
        help="Number of discrete sigma levels used for training-time sigma sampling.",
    )
    parser.add_argument(
        "--train_shift",
        type=float,
        default=3.0,
        help="Shift of the flow-matching sigma schedule, same as the inference `shift` (3.0 for LingBot-Video).",
    )
    parser.add_argument(
        "--token_sample_size",
        type=int,
        default=512,
        help="Sample size of the token.",
    )
    parser.add_argument(
        "--video_sample_size",
        type=int,
        default=512,
        help="Sample size of the video.",
    )
    parser.add_argument(
        "--image_sample_size",
        type=int,
        default=512,
        help="Sample size of the image.",
    )
    parser.add_argument(
        "--fix_sample_size",
        nargs=2, type=int, default=None,
        help="Fix Sample size [height, width] when using bucket and collate_fn."
    )
    parser.add_argument(
        "--video_sample_stride",
        type=int,
        default=1,
        help="Sample stride of the video.",
    )
    parser.add_argument(
        "--video_sample_n_frames",
        type=int,
        default=81,
        help="Num frame of video.",
    )
    parser.add_argument(
        "--video_repeat",
        type=int,
        default=0,
        help="Num of repeat video.",
    )
    parser.add_argument(
        "--transformer_path",
        type=str,
        default=None,
        help=("If you want to load the weight from other transformers, input its path."),
    )
    parser.add_argument(
        "--vae_path",
        type=str,
        default=None,
        help=("If you want to load the weight from other vaes, input its path."),
    )
    parser.add_argument(
        '--trainable_modules',
        nargs='+',
        default=["."],
        help='Enter a list of trainable modules (substring match).'
    )
    parser.add_argument(
        '--trainable_modules_low_learning_rate',
        nargs='+',
        default=[],
        help='Trainable module substrings for the low learning rate.'
    )
    parser.add_argument(
        "--use_fsdp", action="store_true", help="Whether or not to use fsdp."
    )
    parser.add_argument(
        "--low_vram", action="store_true", help="Whether enable low_vram mode."
    )
    parser.add_argument(
        "--abnormal_norm_clip_start",
        type=int,
        default=1000,
        help=('When do we start doing additional processing on abnormal gradients.'),
    )
    parser.add_argument(
        "--initial_grad_norm_ratio",
        type=int,
        default=5,
        help=('The initial gradient is relative to the multiple of the max_grad_norm.'),
    )
    parser.add_argument(
        "--weighting_scheme",
        type=str,
        default="none",
        choices=["sigma_sqrt", "logit_normal", "mode", "cosmap", "none"],
        help=('We default to the "none" weighting scheme for uniform sampling and uniform loss'),
    )
    parser.add_argument(
        "--logit_mean", type=float, default=0.0, help="mean to use when using the `'logit_normal'` weighting scheme."
    )
    parser.add_argument(
        "--logit_std", type=float, default=1.0, help="std to use when using the `'logit_normal'` weighting scheme."
    )
    parser.add_argument(
        "--mode_scale",
        type=float,
        default=1.29,
        help="Scale of mode weighting scheme. Only effective when using the `'mode'` as the `weighting_scheme`.",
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

    if args.validation_prompts is not None and args.validation_paths is not None:
        assert len(args.validation_prompts) == len(args.validation_paths), \
            "validation_prompts and validation_paths must be paired one-to-one."

    return args



def main():
    args = parse_args()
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

    fsdp_plugin = accelerator.state.fsdp_plugin if hasattr(accelerator.state, "fsdp_plugin") else None
    if fsdp_plugin is not None:
        from torch.distributed.fsdp import ShardingStrategy
        zero_stage = 0
        if fsdp_plugin.sharding_strategy in (ShardingStrategy.FULL_SHARD, None): # The fsdp_plugin.sharding_strategy is None in FSDP 2.
            fsdp_stage = 3
        elif fsdp_plugin.sharding_strategy is ShardingStrategy.SHARD_GRAD_OP:
            fsdp_stage = 2
        else:
            fsdp_stage = 0
        print(f"Using FSDP stage: {fsdp_stage}")

        args.use_fsdp = True
        if fsdp_stage == 3:
            print(f"Auto set save_state to True because fsdp_stage == 3")
            args.save_state = True
    else:
        zero_stage = 0
        fsdp_stage = 0
        print("FSDP is not enabled.")

    if accelerator.is_main_process:
        writer = SummaryWriter(log_dir=logging_dir)

    # Make one log on every process with the configuration for debugging.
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

    # If passed along, set the training seed now.
    if args.seed is not None:
        set_seed(args.seed)
        rng = np.random.default_rng(np.random.PCG64(args.seed + accelerator.process_index))
        torch_rng = torch.Generator(accelerator.device).manual_seed(args.seed + accelerator.process_index)
    else:
        rng = None
        torch_rng = None
    print(f"Init rng with seed {args.seed + accelerator.process_index if args.seed is not None else None}. Process_index is {accelerator.process_index}")

    # Handle the repository creation
    if accelerator.is_main_process:
        if args.output_dir is not None:
            os.makedirs(args.output_dir, exist_ok=True)

    # For mixed precision training we cast all non-trainable weights (vae, text_encoder)
    # to half-precision as these weights are only used for inference, keeping weights in
    # full precision is not required.
    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
        args.mixed_precision = accelerator.mixed_precision
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16
        args.mixed_precision = accelerator.mixed_precision

    # Load the sigma scheduler (only used to build the training sigma table).
    noise_scheduler = FlowUniPCMultistepScheduler.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="scheduler",
    )

    # Get Processor (Qwen3-VL tokenizer + image processor)
    processor = AutoProcessor.from_pretrained(
        os.path.join(args.pretrained_model_name_or_path, "processor"),
    )
    vision_patch_size = getattr(getattr(processor, "image_processor", None), "config", None)
    vision_patch_size = getattr(vision_patch_size, "patch_size", 16) if vision_patch_size is not None else 16
    vlm_patch_factor = int(vision_patch_size) * SPATIAL_MERGE_SIZE

    def deepspeed_zero_init_disabled_context_manager():
        """
        returns a list of context managers to disable deepspeed zero init
        """
        deepspeed_plugin = accelerate.state.AcceleratorState().deepspeed_plugin if accelerate.state.is_initialized() else None
        if deepspeed_plugin is None:
            return []
        return [deepspeed_plugin.zero3_init_context_manager(enable=False)]

    with ContextManagers(deepspeed_zero_init_disabled_context_manager()):
        # Get Text encoder (frozen Qwen3-VL)
        text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
            os.path.join(args.pretrained_model_name_or_path, "text_encoder"),
            low_cpu_mem_usage=True,
            torch_dtype=weight_dtype,
        )
        text_encoder = text_encoder.eval()
        # Get Vae
        vae = AutoencoderKLQwenImage.from_pretrained(
            os.path.join(args.pretrained_model_name_or_path, "vae"),
        )
        vae.eval()

    # Get Transformer. `.to(weight_dtype)` keeps the fp32-sensitive modules
    # (norms / router / modulation / scale_shift_table) in fp32 automatically.
    transformer3d = LingBotVideoTransformer3DModel.from_pretrained(
        os.path.join(args.pretrained_model_name_or_path, "transformer"),
        low_cpu_mem_usage=True,
        torch_dtype=weight_dtype,
    ).to(weight_dtype)

    # FSDP flattens parameters of one wrap unit into a single flat buffer and
    # requires a uniform dtype. The custom `.to()` above keeps fp32-sensitive
    # modules (norms / router / modulation / scale_shift_table) in fp32, so under
    # FSDP we force-cast everything to weight_dtype (matches bf16 inference).
    if fsdp_stage != 0:
        for _name, _param in transformer3d.named_parameters():
            _param.data = _param.data.to(weight_dtype)
        for _name, _buffer in transformer3d.named_buffers():
            _buffer.data = _buffer.data.to(weight_dtype)

    # Freeze vae and text_encoder and set transformer3d to trainable
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    transformer3d.requires_grad_(False)

    if args.transformer_path is not None:
        print(f"From checkpoint: {args.transformer_path}")
        if args.transformer_path.endswith("safetensors"):
            from safetensors.torch import load_file
            state_dict = load_file(args.transformer_path)
        else:
            state_dict = torch.load(args.transformer_path, map_location="cpu")
        state_dict = state_dict["state_dict"] if "state_dict" in state_dict else state_dict

        m, u = transformer3d.load_state_dict(state_dict, strict=False)
        print(f"missing keys: {len(m)}, unexpected keys: {len(u)}")
        assert len(u) == 0

    if args.vae_path is not None:
        print(f"From checkpoint: {args.vae_path}")
        if args.vae_path.endswith("safetensors"):
            from safetensors.torch import load_file
            state_dict = load_file(args.vae_path)
        else:
            state_dict = torch.load(args.vae_path, map_location="cpu")
        state_dict = state_dict["state_dict"] if "state_dict" in state_dict else state_dict

        m, u = vae.load_state_dict(state_dict, strict=False)
        print(f"missing keys: {len(m)}, unexpected keys: {len(u)}")
        assert len(u) == 0

    transformer3d.train()
    if accelerator.is_main_process:
        accelerator.print(
            f"Trainable modules '{args.trainable_modules}'."
        )
    for name, param in transformer3d.named_parameters():
        for trainable_module_name in args.trainable_modules + args.trainable_modules_low_learning_rate:
            if trainable_module_name in name:
                param.requires_grad = True
                break

    # Create EMA for the transformer3d.
    if args.use_ema:
        if fsdp_stage == 3:
            raise NotImplementedError("DeepSpeed Zero-3 does not support EMA.")

        ema_module = LingBotVideoTransformer3DModel.from_pretrained(
            os.path.join(args.pretrained_model_name_or_path, "transformer"),
            low_cpu_mem_usage=True,
            torch_dtype=weight_dtype,
        )
        if args.use_fsdp:
            # The EMA copy gets the same FSDP wrap as the live model so that
            # every local shard of the copy pairs 1:1 with the live shard.
            ema_transformer3d = FSDPEMA(ema_module, source=transformer3d, accelerator=accelerator, fsdp_plugin=fsdp_plugin)
        else:
            ema_module = ema_module.to(torch.float32)
            ema_transformer3d = EMAModel(ema_module.parameters(), model_cls=LingBotVideoTransformer3DModel, model_config=ema_module.config)

    register_checkpoint_hooks(
        accelerator, args, sampler=lambda: batch_sampler.sampler, get_epoch=lambda: epoch,
        sharded=fsdp_stage != 0, weight_dtype=weight_dtype,
        model_cls=LingBotVideoTransformer3DModel,
        ema_model=ema_transformer3d if args.use_ema else None,
    )

    if args.gradient_checkpointing:
        transformer3d.enable_gradient_checkpointing()

    # Enable TF32 for faster training on Ampere GPUs,
    # cf https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices
    if args.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True

    if args.scale_lr:
        args.learning_rate = (
            args.learning_rate * args.gradient_accumulation_steps * args.train_batch_size * accelerator.num_processes
        )

    # Initialize the optimizer

    trainable_params = list(filter(lambda p: p.requires_grad, transformer3d.parameters()))
    trainable_params_optim = build_trainable_optimizer_groups(
        transformer3d.named_parameters(), args, accelerator
    )

    optimizer = create_optimizer(trainable_params_optim, args)

    # Get the training dataset
    # AutoencoderKLQwenImage's config has no compression-ratio fields; the
    # pipeline constants are temporal=4 / spatial=8.
    sample_n_frames_bucket_interval = getattr(vae.config, "temporal_compression_ratio", 4)
    spatial_compression_ratio = getattr(vae.config, "spatial_compression_ratio", 8)

    if args.fix_sample_size is not None and args.enable_bucket:
        args.video_sample_size = max(max(args.fix_sample_size), args.video_sample_size)
        args.image_sample_size = max(max(args.fix_sample_size), args.image_sample_size)
        args.training_with_video_token_length = False
        args.random_hw_adapt = False

    # Get the dataset
    train_dataset = ImageVideoDataset(
        args.train_data_meta, args.train_data_dir,
        video_sample_size=args.video_sample_size, video_sample_stride=args.video_sample_stride, video_sample_n_frames=args.video_sample_n_frames,
        video_repeat=args.video_repeat,
        image_sample_size=args.image_sample_size,
        enable_bucket=args.enable_bucket, enable_inpaint=False,
    )
    limit_train_samples(train_dataset, args.max_train_samples)

    # The DiT was trained on structured JSON captions only; plain natural
    # language captions are out-of-distribution and degrade fine-tuning.
    from videox_fun.models.lingbot_video_rewriter import is_valid_caption
    n_plain = sum(1 for d in train_dataset.dataset if not is_valid_caption(d.get("text", "")))
    if n_plain:
        logger.warning(
            f"{n_plain}/{len(train_dataset.dataset)} dataset captions are NOT structured JSON captions. "
            "LingBot-Video expects rewriter-style JSON captions; training on natural-language text "
            "feeds out-of-distribution prompts to the DiT. All captions must go through the rewriter "
            "(no hand-written captions) — convert the dataset with "
            "scripts/lingbot_video/prepare_captions.py (batch) or "
            "videox_fun.models.lingbot_video_rewriter.ensure_json_caption (single)."
        )

    if args.enable_bucket:
        aspect_ratio_sample_size = {key: [x / 512 * args.video_sample_size for x in ASPECT_RATIO_512[key]] for key in ASPECT_RATIO_512.keys()}
        batch_sampler_generator = torch.Generator().manual_seed(args.seed)
        batch_sampler = AspectRatioBatchImageVideoSampler(
            sampler=RandomSampler(train_dataset, generator=batch_sampler_generator), dataset=train_dataset.dataset,
            batch_size=args.train_batch_size, train_folder=args.train_data_dir, drop_last=True,
            aspect_ratios=aspect_ratio_sample_size,
        )

        def collate_fn(examples):
            closest_size, batch_video_length = get_video_sample_size(
                examples,
                args.video_sample_size,
                args.video_sample_n_frames,
                sample_n_frames_bucket_interval,
                image_size=args.image_sample_size,
                token_size=args.token_sample_size if args.training_with_video_token_length else None,
                random_hw_adapt=args.random_hw_adapt,
                fixed_size=args.fix_sample_size,
                random_crop=args.random_ratio_crop,
                crop_rng=rng,
                rng=rng,
                original_size_prob=0.75,
                multiple=spatial_compression_ratio * 2,
            )
            batch_video_length = get_video_sample_length(
                examples, batch_video_length, sample_n_frames_bucket_interval
            )

            new_examples                        = {"pixel_values": []}
            new_examples["text"]                = [example["text"] for example in examples]
            new_examples["target_token_length"] = args.video_sample_n_frames * args.token_sample_size ** 2

            for example in examples:
                source_size = (
                    example["pixel_values"].shape[1:3]
                    if args.random_ratio_crop
                    else examples[0]["pixel_values"].shape[1:3]
                )
                transform = get_sample_transform(
                    closest_size,
                    source_size,
                    fixed=args.fix_sample_size is not None,
                    random_crop=args.random_ratio_crop,
                )

                pixel_values = transform(to_pixel_values(example["pixel_values"]))[:batch_video_length]
                new_examples["pixel_values"].append(pixel_values)

            new_examples["pixel_values"] = torch.stack(new_examples["pixel_values"])

            return new_examples

        # DataLoaders creation:
        train_dataloader = torch.utils.data.DataLoader(
            train_dataset,
            batch_sampler=batch_sampler,
            collate_fn=collate_fn,
            persistent_workers=True if args.dataloader_num_workers != 0 else False,
            num_workers=args.dataloader_num_workers,
        )
    else:
        # DataLoaders creation:
        batch_sampler_generator = torch.Generator().manual_seed(args.seed)
        batch_sampler = ImageVideoSampler(RandomSampler(train_dataset, generator=batch_sampler_generator), train_dataset, args.train_batch_size)
        train_dataloader = torch.utils.data.DataLoader(
            train_dataset,
            batch_sampler=batch_sampler,
            persistent_workers=True if args.dataloader_num_workers != 0 else False,
            num_workers=args.dataloader_num_workers,
        )

    # Scheduler and math around the number of training steps.
    overrode_max_train_steps = False
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
        overrode_max_train_steps = True

    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
        num_training_steps=args.max_train_steps * accelerator.num_processes,
    )

    # Prepare everything with our `accelerator`.
    transformer3d, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        transformer3d, optimizer, train_dataloader, lr_scheduler
    )

    if fsdp_stage != 0:
        from functools import partial

        from videox_fun.dist import shard_model

        # Qwen3-VL has no `.blocks`; wrap the text decoder layers and vision
        # blocks explicitly via the transformer-class policy.
        shard_fn = partial(
            shard_model, device_id=accelerator.device, param_dtype=weight_dtype,
            transformer_layer_cls_to_wrap=["Qwen3VLTextDecoderLayer", "Qwen3VLVisionBlock"],
        )
        text_encoder = shard_fn(text_encoder)

    if args.use_ema:
        ema_transformer3d.to(accelerator.device)

    # Move text_encoder and vae to gpu and cast to weight_dtype
    vae.to(accelerator.device if not args.low_vram else "cpu", dtype=weight_dtype)
    text_encoder.to(accelerator.device if not args.low_vram else "cpu", dtype=weight_dtype)

    # We need to recalculate our total training steps as the size of the training dataloader may have changed.
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if overrode_max_train_steps:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
    # Afterwards we recalculate our number of training epochs
    args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    # We need to initialize the trackers we use, and also store our configuration.
    # The trackers initializes automatically on the main process.
    if accelerator.is_main_process:
        tracker_config = dict(vars(args))
        keys_to_pop = [k for k, v in tracker_config.items() if isinstance(v, list)]
        for k in keys_to_pop:
            tracker_config.pop(k)
            print(f"Removed tracker_config['{k}']")
        accelerator.init_trackers(args.tracker_project_name, tracker_config)

    # Function for unwrapping if model was compiled with `torch.compile`.
    def unwrap_model(model):
        model = accelerator.unwrap_model(model)
        model = model._orig_mod if is_compiled_module(model) else model
        return model

    # Train!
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
        range(0, args.max_train_steps),
        initial=global_step,
        desc="Steps",
        # Only show the progress bar once on each machine.
        disable=not accelerator.is_local_main_process,
    )

    # Training-time sigma table: the same shifted FlowUniPC grid used at inference.
    sigma_table = build_sigma_table(
        noise_scheduler.sigma_max, noise_scheduler.sigma_min,
        args.train_sampling_steps, args.train_shift,
    )
    idx_sampling = DiscreteSampling(args.train_sampling_steps, uniform_sampling=args.uniform_sampling)

    # A throw-away pipeline used only to reuse the inference-time prompt encoding
    # (chat template + image tokens + system-prefix cropping).
    encode_pipeline = LingBotVideoI2VPipeline(
        transformer=None,
        vae=vae,
        text_encoder=text_encoder,
        processor=processor,
        scheduler=None,
    )

    epoch = first_epoch
    if args.validation_before_training and global_step == 0 and args.validation_prompts:
        with progress_bar.paused(), preserve_validation_rng(accelerator.device):
            log_validation(
                vae, text_encoder, processor, transformer3d, args, accelerator, weight_dtype, global_step,
            )
        accelerator.wait_for_everyone()

    for epoch in range(first_epoch, args.num_train_epochs):
        train_loss = 0.0
        batch_sampler.sampler.generator = torch.Generator().manual_seed(args.seed + epoch)
        for step, batch in enumerate(train_dataloader):
            # Data batch sanity check
            if accelerator.is_main_process and epoch == first_epoch and step == 0:
                save_sanity_check(batch, args.output_dir, global_step)

            with accelerator.accumulate(transformer3d):
                # Convert videos to latent space
                pixel_values = batch["pixel_values"].to(weight_dtype)
                pixel_values = rearrange(pixel_values, "b f c h w -> b c f h w")

                if args.low_vram:
                    torch.cuda.empty_cache()
                    vae.to(accelerator.device)

                with torch.no_grad():
                    # This way is quicker when batch grows up
                    def _batch_encode_vae(pixel_values):
                        bs = args.vae_mini_batch
                        new_pixel_values = []
                        for i in range(0, pixel_values.shape[0], bs):
                            pixel_values_bs = pixel_values[i : i + bs]
                            pixel_values_bs = vae.encode(pixel_values_bs.to(vae.dtype)).latent_dist.sample()
                            new_pixel_values.append(pixel_values_bs)
                        return torch.cat(new_pixel_values, dim=0)

                    latents = vae_latent_to_dit(vae, _batch_encode_vae(pixel_values))

                    # ti2v condition: the first frame encoded on its own, exactly
                    # like LingBotVideoI2VPipeline.encode_image_latent at inference.
                    cond_latent = vae_latent_to_dit(vae, _batch_encode_vae(pixel_values[:, :, :1]))

                if args.low_vram:
                    vae.to('cpu')
                    torch.cuda.empty_cache()

                # Text (+ first-frame image) encoding with the frozen Qwen3-VL.
                with torch.no_grad():
                    if args.low_vram:
                        text_encoder.to(accelerator.device)
                    vlm_images = [
                        resize_vlm_image(frame_to_vlm_image(frame), vlm_patch_factor)
                        for frame in pixel_values[:, :, 0]
                    ]
                    prompt_embeds, prompt_mask = encode_pipeline.encode_prompt(
                        batch['text'], images=vlm_images, device=accelerator.device)
                    prompt_embeds = prompt_embeds.to(device=latents.device)
                    prompt_mask = prompt_mask.to(device=latents.device)
                    if args.low_vram:
                        text_encoder.to('cpu')
                        torch.cuda.empty_cache()

                bsz, channel, num_frames, height, width = latents.size()
                noise = torch.randn(latents.size(), device=latents.device, generator=torch_rng, dtype=weight_dtype)

                # Sample sigmas from the shifted table.
                if not args.uniform_sampling:
                    u = compute_density_for_timestep_sampling(
                        weighting_scheme=args.weighting_scheme,
                        batch_size=bsz,
                        logit_mean=args.logit_mean,
                        logit_std=args.logit_std,
                        mode_scale=args.mode_scale,
                    )
                    indices = (u * args.train_sampling_steps).long()
                else:
                    indices = idx_sampling(bsz, generator=torch_rng, device=latents.device)
                    indices = indices.long().cpu()
                sigmas = sigma_table[indices].to(device=latents.device)

                # Add noise according to flow matching.
                # zt = (1 - sigma) * x0 + sigma * noise
                sigmas = sigmas.view(-1, 1, 1, 1, 1).to(latents.dtype)
                noisy_latents = (1.0 - sigmas) * latents + sigmas * noise

                # Clamp the condition frame(s) back to the clean latent, matching
                # LingBotVideoPipeline._apply_inpainting at inference. The loss is
                # masked on these frames accordingly.
                cond_t = cond_latent.shape[2]
                frame_mask = torch.ones_like(latents[:, :, :1].expand(-1, -1, num_frames, -1, -1))
                if num_frames > cond_t:
                    noisy_latents[:, :, :cond_t] = cond_latent.to(noisy_latents.dtype)
                    frame_mask[:, :, :cond_t] = 0.0
                else:
                    # Degenerate single-latent-frame sample: nothing to generate.
                    frame_mask[:, :, :] = 0.0

                # Predict the noise residual
                timesteps = (sigmas.reshape(-1) * 1000.0).float()
                with torch.cuda.amp.autocast(dtype=weight_dtype), torch.cuda.device(device=accelerator.device):
                    noise_pred = transformer3d(
                        noisy_latents,
                        timesteps,
                        prompt_embeds.to(weight_dtype),
                        encoder_attention_mask=prompt_mask,
                        return_dict=False,
                    )[0]

                target = noise - latents

                weighting = compute_loss_weighting_for_sd3(weighting_scheme=args.weighting_scheme, sigmas=sigmas.squeeze())
                weighting = weighting.view(-1, 1, 1, 1, 1).float()

                mse_loss = F.mse_loss(noise_pred.float(), target.float(), reduction='none')
                masked_loss = mse_loss * frame_mask * weighting
                denom = frame_mask.sum() * channel * height * width
                loss = masked_loss.sum() / denom.clamp(min=1.0)
                loss = loss.mean()

                # Gather the losses across all processes for logging (if we use distributed training).
                avg_loss = accelerator.gather(loss.repeat(args.train_batch_size)).mean()
                train_loss += avg_loss.item() / args.gradient_accumulation_steps

                # Backpropagate
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    if args.use_fsdp:
                        accelerator.clip_grad_norm_(trainable_params, args.max_grad_norm)
                    else:
                        clip_gradients(
                            accelerator, trainable_params, args.max_grad_norm, global_step,
                            initial_grad_norm_ratio=args.initial_grad_norm_ratio,
                            abnormal_norm_clip_start=args.abnormal_norm_clip_start,
                            model=transformer3d, writer=writer if accelerator.is_main_process and args.report_model_info else None,
                        )
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            # Checks if the accelerator has performed an optimization step behind the scenes
            if accelerator.sync_gradients:

                if args.use_ema:
                    update_ema(ema_transformer3d, transformer3d.parameters(), global_step, args.ema_start_step, args.ema_decay)
                progress_bar.update(1)
                global_step += 1
                accelerator.log({"train_loss": train_loss}, step=global_step)
                train_loss = 0.0

                if global_step % args.checkpointing_steps == 0:
                    if (args.use_fsdp or accelerator.is_main_process) or accelerator.num_processes > 1:
                        defer_checkpoint_cleanup(accelerator, args)

                        gc.collect()
                        torch.cuda.empty_cache()
                        torch.cuda.ipc_collect()
                        # Keep the checkpoint out of the progress bar rate: a minute-long save would
                        # otherwise land in the next step's interval and be shown as a slow step. The
                        # save also stages the whole state in host RAM (safetensors materializes every
                        # tensor as bytes) and leaves the freed blocks in the allocator caches, so the
                        # cache flushes run inside the same window.
                        with progress_bar.paused():
                            save_path = save_checkpoint(accelerator, args, global_step)
                            gc.collect()
                            torch.cuda.empty_cache()
                            torch.cuda.ipc_collect()
                        logger.info(f"Saved state to {save_path}")

                if args.validation_steps > 0 and args.validation_prompts is not None and global_step % args.validation_steps == 0:
                    with progress_bar.paused():
                        if args.use_ema:
                            # Store the transformer parameters temporarily and load the EMA parameters to perform inference.
                            ema_transformer3d.store(transformer3d.parameters())
                            ema_transformer3d.copy_to(transformer3d.parameters())
                        log_validation(
                            vae,
                            text_encoder,
                            processor,
                            transformer3d,
                            args,
                            accelerator,
                            weight_dtype,
                            global_step,
                        )
                        if args.use_ema:
                            # Switch back to the original transformer3d parameters.
                            ema_transformer3d.restore(transformer3d.parameters())

            logs = {"step_loss": loss.detach().item(), "lr": lr_scheduler.get_last_lr()[0]}
            progress_bar.set_postfix(**logs)

            if global_step >= args.max_train_steps:
                break

        if args.validation_prompts is not None and epoch % args.validation_epochs == 0:
            with progress_bar.paused():
                if args.use_ema:
                    # Store the transformer parameters temporarily and load the EMA parameters to perform inference.
                    ema_transformer3d.store(transformer3d.parameters())
                    ema_transformer3d.copy_to(transformer3d.parameters())
                log_validation(
                    vae,
                    text_encoder,
                    processor,
                    transformer3d,
                    args,
                    accelerator,
                    weight_dtype,
                    global_step,
                )
                if args.use_ema:
                    # Switch back to the original transformer3d parameters.
                    ema_transformer3d.restore(transformer3d.parameters())

    # Close the bar before the end-of-run checkpoint: tqdm keeps redrawing a live bar whenever
    # something else writes to the console. PauseAwareTqdm.close() rebases the closing line onto
    # the smoothed rate, so the worker warm-up and the first dataloader fetch do not dilute it.
    progress_bar.close()

    # Create the pipeline using the trained modules and save it.
    accelerator.wait_for_everyone()
    if args.use_ema and args.use_fsdp:
        # Under FSDP every rank must write its own shards, and the shards only
        # exist while the model is still wrapped, so this runs before the
        # `unwrap_model` below.
        ema_transformer3d.copy_to(transformer3d.parameters())
    if accelerator.is_main_process:
        transformer3d = unwrap_model(transformer3d)
        if args.use_ema and not args.use_fsdp:
            ema_transformer3d.copy_to(transformer3d.parameters())

    if (args.use_fsdp or accelerator.is_main_process) or accelerator.num_processes > 1:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        save_path = save_checkpoint(accelerator, args, global_step)
        logger.info(f"Saved state to {save_path}")

    accelerator.end_training()


if __name__ == "__main__":
    main()
