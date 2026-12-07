"""Modified from scripts/wan2.1_self_forcing/train_distill.py and https://github.com/guandeh17/Self-Forcing (OPSD-V: https://github.com/MeiGen-AI/opsd-v)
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
# limitations under the License.

import argparse
import gc
import json
import logging
import math
import os
import sys
from contextlib import nullcontext

import accelerate
import diffusers
import numpy as np
import torch
import torch.nn.functional as F
import transformers
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.state import AcceleratorState
from accelerate.utils import AutocastKwargs, ProjectConfiguration, set_seed
from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.optimization import get_scheduler
from diffusers.utils import check_min_version
from einops import rearrange
from omegaconf import OmegaConf
from packaging import version
from peft import LoraConfig, get_peft_model_state_dict, inject_adapter_in_model, set_peft_model_state_dict
from safetensors.torch import load_file, save_file
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms
from transformers import AutoTokenizer
from transformers.utils import ContextManagers

import datasets

current_file_path = os.path.abspath(__file__)
project_roots = [os.path.dirname(current_file_path), os.path.dirname(os.path.dirname(current_file_path)), os.path.dirname(os.path.dirname(os.path.dirname(current_file_path)))]
for project_root in project_roots:
    sys.path.insert(0, project_root) if project_root not in sys.path else None

from videox_fun.data import (ASPECT_RATIO_512, ASPECT_RATIO_RANDOM_CROP_512,
                             ASPECT_RATIO_RANDOM_CROP_PROB,
                             AspectRatioBatchImageVideoSampler,
                             ImageVideoDataset, RandomSampler,
                             get_closest_ratio)
from videox_fun.models import (AutoencoderKLWan, WanT5EncoderModel,
                               WanTransformer3DModel_SelfForcing)
from videox_fun.pipeline import WanSelfForcingPipeline
from videox_fun.utils import (add_training_precision_args, convert_peft_lora_to_kohya_lora,
                              configure_gradient_checkpointing_save_on_cpu,
                              configure_training_precision, create_optimizer,
                              initialize_training_seed, LORAFSDPEMA, PauseAwareTqdm,
                              save_videos_grid)

check_min_version("0.18.0.dev0")

logger = get_logger(__name__, log_level="INFO")


def initialize_kv_cache_for_training(batch_size, num_frames, frame_seq_length, num_layers, num_heads, head_dim, dtype, device):
    """Initialize KV cache for block-by-block training"""
    kv_cache_size = num_frames * frame_seq_length
    kv_cache = []

    for _ in range(num_layers):
        kv_cache.append({
            "k": torch.zeros([batch_size, kv_cache_size, num_heads, head_dim], dtype=dtype, device=device),
            "v": torch.zeros([batch_size, kv_cache_size, num_heads, head_dim], dtype=dtype, device=device),
            "global_end_index": torch.tensor([0], dtype=torch.long, device=device),
            "local_end_index": torch.tensor([0], dtype=torch.long, device=device)
        })

    return kv_cache


def initialize_crossattn_cache_for_training(batch_size, text_len, num_layers, num_heads, head_dim, dtype, device):
    """Initialize cross-attention cache for block-by-block training"""
    crossattn_cache = []

    for _ in range(num_layers):
        crossattn_cache.append({
            "k": torch.zeros([batch_size, text_len, num_heads, head_dim], dtype=dtype, device=device),
            "v": torch.zeros([batch_size, text_len, num_heads, head_dim], dtype=dtype, device=device),
            "is_init": False
        })

    return crossattn_cache


def filter_kwargs(cls, kwargs):
    import inspect
    sig = inspect.signature(cls.__init__)
    valid_params = set(sig.parameters.keys()) - {'self', 'cls'}
    return {k: v for k, v in kwargs.items() if k in valid_params}


def get_random_downsample_ratio(sample_size, image_ratio=[],
                                all_choices=False, rng=None):
    def _create_special_list(length):
        if length == 1:
            return [1.0]
        if length >= 2:
            first_element = 0.75
            remaining_sum = 1.0 - first_element
            other_elements_value = remaining_sum / (length - 1)
            special_list = [first_element] + [other_elements_value] * (length - 1)
            return special_list

    if sample_size >= 1536:
        number_list = [1, 1.25, 1.5, 2, 2.5, 3] + image_ratio
    elif sample_size >= 1024:
        number_list = [1, 1.25, 1.5, 2] + image_ratio
    elif sample_size >= 768:
        number_list = [1, 1.25, 1.5] + image_ratio
    elif sample_size >= 512:
        number_list = [1] + image_ratio
    else:
        number_list = [1]

    if all_choices:
        return number_list

    number_list_prob = np.array(_create_special_list(len(number_list)))
    if rng is None:
        return np.random.choice(number_list, p = number_list_prob)
    else:
        return rng.choice(number_list, p = number_list_prob)


def log_validation(transformer3d, args, config, accelerator, weight_dtype, global_step,
                   fsdp_stage=0, zero_stage=0):
    """Run validation. Loads tokenizer, text_encoder and vae lazily (only when called) and frees them after."""
    text_encoder = None
    vae = None
    try:
        with torch.no_grad(), torch.cuda.amp.autocast(dtype=weight_dtype), torch.cuda.device(device=accelerator.device):
            logger.info("Running validation... ")

            # --- Lazy load tokenizer, text_encoder and vae just for this validation pass ---
            tokenizer = AutoTokenizer.from_pretrained(
                os.path.join(args.pretrained_model_name_or_path, config['text_encoder_kwargs'].get('tokenizer_subpath', 'tokenizer')),
            )

            logger.info("Loading text encoder for validation...")
            if zero_stage == 3:
                ctx = accelerate.state.AcceleratorState().deepspeed_plugin.zero3_init_context_manager(enable=False)
            else:
                ctx = nullcontext()
            with ctx:
                text_encoder = WanT5EncoderModel.from_pretrained(
                    os.path.join(args.pretrained_model_name_or_path, config['text_encoder_kwargs'].get('text_encoder_subpath', 'text_encoder')),
                    additional_kwargs=OmegaConf.to_container(config['text_encoder_kwargs']),
                    low_cpu_mem_usage=True,
                    torch_dtype=weight_dtype,
                )
            text_encoder = text_encoder.eval()
            text_encoder.requires_grad_(False)

            logger.info("Loading VAE for validation...")
            vae = AutoencoderKLWan.from_pretrained(
                os.path.join(args.pretrained_model_name_or_path, config['vae_kwargs'].get('vae_subpath', 'vae')),
                additional_kwargs=OmegaConf.to_container(config['vae_kwargs']),
            ).to(weight_dtype)
            vae.eval()
            vae.requires_grad_(False)

            # Apply FSDP sharding to text_encoder if FSDP/DeepSpeed is enabled
            if fsdp_stage != 0 or zero_stage != 0:
                from functools import partial

                from videox_fun.dist import shard_model
                shard_fn = partial(shard_model, device_id=accelerator.device, param_dtype=weight_dtype)
                text_encoder = shard_fn(text_encoder)

            scheduler_kwargs = OmegaConf.to_container(config['scheduler_kwargs'])
            scheduler_kwargs['shift'] = args.shift
            scheduler = FlowMatchEulerDiscreteScheduler(
                **filter_kwargs(FlowMatchEulerDiscreteScheduler, scheduler_kwargs)
            )
            pipeline = WanSelfForcingPipeline(
                vae=vae,
                text_encoder=text_encoder,
                tokenizer=tokenizer,
                transformer=accelerator.unwrap_model(transformer3d) if type(transformer3d).__name__ == 'DistributedDataParallel' else transformer3d,
                scheduler=scheduler,
            )
            pipeline = pipeline.to(accelerator.device)

            if args.seed is None:
                generator = None
            else:
                rank_seed = args.seed + accelerator.process_index
                generator = torch.Generator(device=accelerator.device).manual_seed(rank_seed)

            for i in range(len(args.validation_prompts)):
                if args.fix_sample_size is not None:
                    height, width = args.fix_sample_size
                else:
                    height, width = args.video_sample_size, args.video_sample_size
                sample = pipeline(
                    args.validation_prompts[i],
                    num_frames=args.video_sample_n_frames,
                    negative_prompt="色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走",
                    height=height,
                    width=width,
                    generator=generator,
                    guidance_scale=1.0,
                    num_inference_steps=len(args.denoising_step_indices_list),
                    shift=args.shift,
                    num_frame_per_block=args.num_frame_per_block,
                    independent_first_frame=args.independent_first_frame,
                    context_noise=args.context_noise,
                    stochastic_sampling=True,
                    use_relative_sink=args.opsd_use_relative_sink,
                ).videos
                os.makedirs(os.path.join(args.output_dir, "sample"), exist_ok=True)
                save_videos_grid(
                    sample,
                    os.path.join(args.output_dir, f"sample/sample-{global_step}-rank{accelerator.process_index}-{i}.mp4")
                )

            # --- Free text_encoder, vae and pipeline to release GPU memory ---
            del pipeline
            del text_encoder
            del vae
            text_encoder = None
            vae = None
            gc.collect()
            torch.cuda.empty_cache()
    except Exception as e:
        if text_encoder is not None:
            del text_encoder
        if vae is not None:
            del vae
        gc.collect()
        torch.cuda.empty_cache()
        print(f"Eval error on rank {accelerator.process_index} with info {e}")


def parse_args():
    parser = argparse.ArgumentParser(description="OPSD-V streaming distillation for Wan2.1 Self-Forcing")
    parser.add_argument(
        "--pretrained_model_name_or_path",
        type=str,
        required=True,
        help="Path to pretrained model or model identifier from huggingface.co/models.",
    )

    parser.add_argument(
        "--train_data_dir",
        type=str,
        default=None,
        help=(
            "A folder containing the training data. "
        ),
    )

    parser.add_argument(
        "--train_data_meta",
        type=str,
        required=True,
        help="A json containing the training data. ",
    )

    parser.add_argument(
        "--validation_prompts",
        type=str,
        default=None,
        nargs="+",
        help="A set of prompts evaluated every `--validation_steps` and logged to `--report_to`.",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="output_wan2.1_self_forcing_opsd",
        help="The output directory where the checkpoints will be written.",
    )

    parser.add_argument("--seed", type=int, default=None, help="A seed for reproducible training.")

    parser.add_argument(
        "--use_came", action="store_true", help="Whether or not to use CAME optimizer."
    )

    parser.add_argument(
        "--train_batch_size", type=int, default=1, help="Batch size (per device) for the training dataloader."
    )

    parser.add_argument(
        "--vae_mini_batch", type=int, default=32, help="mini batch size for vae."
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
        "--use_ema",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Whether to train and use the EMA teacher.",
    )

    parser.add_argument("--ema_decay", type=float, default=0.9999, help="Teacher EMA decay.")

    parser.add_argument(
        "--ema_start_step",
        type=int,
        default=0,
        help="Start the EMA teacher at this optimization step; before then the teacher falls back to the student.",
    )

    parser.add_argument(
        "--allow_tf32",
        action="store_true",
        help=(
            "Whether or not to allow TF32 on Ampere GPUs. Can be used to speed up training. For more information, see"
            " https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices"
        ),
    )

    parser.add_argument(
        "--dataloader_num_workers",
        type=int,
        default=8,
        help="Number of subprocesses to use for data loading. 0 means that the data will be loaded in the main process.",
    )

    parser.add_argument("--adam_beta1", type=float, default=0.0, help="The beta1 parameter for the Adam optimizer.")

    parser.add_argument("--adam_beta2", type=float, default=0.999, help="The beta2 parameter for the Adam optimizer.")

    parser.add_argument("--adam_weight_decay", type=float, default=0.0, help="Weight decay to use.")

    parser.add_argument("--adam_epsilon", type=float, default=1e-10, help="Epsilon value for the Adam optimizer.")

    parser.add_argument("--max_grad_norm", default=10.0, type=float, help="Max gradient norm.")

    parser.add_argument(
        "--logging_dir",
        type=str,
        default="logs",
        help="TensorBoard log directory. Will default to *output_dir/logs*.",
    )

    parser.add_argument(
        "--mixed_precision",
        type=str,
        default=None,
        choices=["no", "fp16", "bf16"],
        help=(
            "Whether to use mixed precision. Choose between fp16 and bf16 (bfloat16). Bf16 requires PyTorch >="
            " 1.10 and an Nvidia Ampere GPU."
        ),
    )

    parser.add_argument(
        "--report_to",
        type=str,
        default="tensorboard",
        help=(
            'The integration to report the results and logs to. Supported platforms are `"tensorboard"`'
            ' (default), `"wandb"` and `"comet_ml"`.'
        ),
    )

    parser.add_argument("--local_rank", type=int, default=-1, help="For distributed training: local_rank.")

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
        default=500,
        help="Run validation every X epochs.",
    )

    parser.add_argument(
        "--validation_steps",
        type=int,
        default=500,
        help="Run validation every X steps.",
    )

    parser.add_argument(
        "--tracker_project_name",
        type=str,
        default="wan2.1-self-forcing-opsd",
        help=(
            "The `project_name` argument passed to Accelerator.init_trackers for"
            " more information see https://huggingface.co/docs/accelerate/v0.17.0/en/package_reference/accelerator#accelerate.Accelerator"
        ),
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
        "--training_with_video_token_length", action="store_true", help="The training stage of the model in training.",
    )

    parser.add_argument(
        "--train_sampling_steps",
        type=int,
        default=1000,
        help="Total number of scheduler timesteps for sampling.",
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
        default=640,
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
        help="Fix Sample size [height, width] when using bucket and collate_fn.",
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
        "--config_path",
        type=str,
        required=True,
        help="The config of the model in training.",
    )

    parser.add_argument(
        "--transformer_path",
        type=str,
        default=None,
        help="If you want to load the weight from other transformers, input its path.",
    )

    parser.add_argument("--rank", type=int, default=256, help="LoRA rank.")

    parser.add_argument("--network_alpha", type=float, default=256.0, help="LoRA alpha.")

    parser.add_argument("--lora_dropout", type=float, default=0.0, help="LoRA dropout.")

    parser.add_argument(
        "--target_name",
        type=str,
        default="q,k,v,o,ffn.0,ffn.2",
        help="Comma-separated target module suffixes for LoRA.",
    )

    parser.add_argument(
        "--tokenizer_max_length",
        type=int,
        default=512,
        help="Max length of tokenizer",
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

    parser.add_argument(
        '--denoising_step_indices_list',
        nargs='+', type=int,
        default=[1000, 750, 500, 250],
        help="The denoising step list.",
    )

    parser.add_argument(
        "--num_frame_per_block",
        type=int,
        default=3,
        help="Number of frames per block for Self-Forcing causal training.",
    )

    parser.add_argument(
        "--independent_first_frame",
        action="store_true",
        help="Whether first frame is independent ([1, N, N, ...] pattern).",
    )

    parser.add_argument(
        "--use_kv_cache_training",
        action="store_true",
        help="Use KV cache block-by-block training (matches original Self-Forcing)",
    )

    parser.add_argument(
        "--context_noise",
        type=int,
        default=0,
        help="Context noise level for KV cache update (matches training config).",
    )

    parser.add_argument(
        "--save_state", action="store_true", help="Whether to save full accelerator state on checkpoint."
    )

    parser.add_argument(
        "--shift",
        type=float,
        default=5.0,
        help="Shift value for FlowMatchEulerDiscreteScheduler. Default: 5.0 (matches released inference).",
    )

    parser.add_argument(
        "--local_attn_size",
        type=int,
        default=12,
        help="Local attention window size in latent frames. -1 means global attention.",
    )

    parser.add_argument(
        "--sink_size",
        type=int,
        default=3,
        help="Persistent sink size in latent frames for OPSD-V relative sink.",
    )

    parser.add_argument(
        "--opsd_loss_type",
        choices=["flow", "x0"],
        default="flow",
        help="Loss type for OPSD-V matching.",
    )

    parser.add_argument(
        "--opsd_loss_frames",
        type=int,
        default=180,
        help="Latent frames in the sampled OPSD window.",
    )

    parser.add_argument(
        "--opsd_max_loss_frames",
        type=int,
        default=243,
        help="Maximum latent frames available to the OPSD window; 0 uses all GT frames.",
    )

    parser.add_argument(
        "--opsd_loss_start_frame",
        type=int,
        default=21,
        help="Skip loss before this window-relative frame.",
    )

    parser.add_argument(
        "--opsd_loss_step_mode",
        choices=["all", "prefix", "single"],
        default="all",
        help="Which denoising steps contribute to the OPSD loss.",
    )

    parser.add_argument(
        "--opsd_loss_flag",
        type=int,
        default=-1,
        help="Selected step for prefix/single loss mode; -1 samples it.",
    )

    parser.add_argument(
        "--opsd_shared_flag_per_window",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Share the sampled step flag across the whole OPSD window.",
    )

    parser.add_argument(
        "--opsd_backward_per_chunk",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Backward each selected loss term immediately to reduce activation memory.",
    )

    parser.add_argument(
        "--opsd_use_gt_first_chunk",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Prime both caches with the first GT chunk.",
    )

    parser.add_argument(
        "--opsd_use_relative_sink",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Re-apply RoPE to the captured first-chunk sink at history-relative frame positions.",
    )

    parser.add_argument(
        "--opsd_teacher_context_mode",
        choices=["gt_kv", "generated_kv"],
        default="gt_kv",
        help="Teacher context mode; gt_kv replaces older teacher history with GT.",
    )

    parser.add_argument(
        "--opsd_student_context_mode",
        choices=["generated_kv"],
        default="generated_kv",
        help="Student context mode (generated_kv only).",
    )

    parser.add_argument(
        "--opsd_teacher_trajectory_mode",
        choices=["student", "teacher"],
        default="student",
        help="Teacher follows the student trajectory or its own teacher trajectory.",
    )

    parser.add_argument(
        "--opsd_window_start_override",
        type=int,
        default=0,
        help="Fixed start frame of the OPSD window; -1 samples it, matching the released config's 0.",
    )

    add_training_precision_args(parser)
    args = parser.parse_args()
    configure_training_precision(args)
    configure_gradient_checkpointing_save_on_cpu(args.gradient_checkpointing_save_on_cpu)
    env_local_rank = int(os.environ.get("LOCAL_RANK", -1))
    if env_local_rank != -1 and env_local_rank != args.local_rank:
        args.local_rank = env_local_rank
    if args.fix_sample_size is None:
        raise ValueError("OPSD-V requires --fix_sample_size [height, width].")
    if not args.use_kv_cache_training:
        raise ValueError("OPSD-V requires --use_kv_cache_training.")
    if args.num_frame_per_block <= 0:
        raise ValueError("--num_frame_per_block must be positive.")
    if args.independent_first_frame and args.num_frame_per_block > 1:
        raise ValueError("OPSD-V training requires equal-sized latent blocks.")
    if args.local_attn_size != -1 and args.local_attn_size <= 0:
        raise ValueError("--local_attn_size must be positive or -1.")
    if args.sink_size < 0:
        raise ValueError("--sink_size cannot be negative.")
    if args.local_attn_size != -1 and args.local_attn_size < args.sink_size + args.num_frame_per_block:
        raise ValueError("--local_attn_size must fit the sink and the current block.")
    if args.opsd_loss_frames < args.num_frame_per_block:
        raise ValueError("--opsd_loss_frames must be at least --num_frame_per_block.")
    if args.opsd_max_loss_frames > 0 and args.opsd_max_loss_frames < args.num_frame_per_block:
        raise ValueError("--opsd_max_loss_frames must be 0 or at least --num_frame_per_block.")
    if args.opsd_loss_flag >= 0 and args.opsd_loss_step_mode == "all":
        raise ValueError("--opsd_loss_flag is only used with prefix or single loss mode.")
    if args.opsd_use_relative_sink and not args.opsd_use_gt_first_chunk:
        raise ValueError("--opsd_use_relative_sink requires --opsd_use_gt_first_chunk.")
    if args.opsd_use_relative_sink and args.sink_size <= 0:
        raise ValueError("--opsd_use_relative_sink requires a positive --sink_size.")
    if args.opsd_use_relative_sink and args.num_frame_per_block < args.sink_size:
        raise ValueError("--opsd_use_relative_sink requires --num_frame_per_block >= --sink_size.")
    return args


def main():
    args = parse_args()

    logging_dir = os.path.join(args.output_dir, args.logging_dir)

    config = OmegaConf.load(args.config_path)
    accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=logging_dir)

    # The OPSD step interleaves no-grad teacher/priming forwards with the grad student forward, so the
    # autocast weight cache must stay off: a cached bf16 cast of the fp32 LoRA weights is detached and
    # would strip the student loss of its gradients.
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=args.report_to,
        project_config=accelerator_project_config,
        kwargs_handlers=[AutocastKwargs(cache_enabled=False)],
    )
    accelerator.videox_checkpoint_all_ranks = True
    initialize_training_seed(args, accelerator)

    deepspeed_plugin = accelerator.state.deepspeed_plugin if hasattr(accelerator.state, "deepspeed_plugin") else None
    fsdp_plugin = accelerator.state.fsdp_plugin if hasattr(accelerator.state, "fsdp_plugin") else None
    if deepspeed_plugin is not None:
        zero_stage = int(deepspeed_plugin.zero_stage)
        fsdp_stage = 0
        print(f"Using DeepSpeed Zero stage: {zero_stage}")

        args.use_deepspeed = True
        if deepspeed_plugin.deepspeed_config.get("gradient_clipping", "auto") == "auto":
            deepspeed_plugin.deepspeed_config["gradient_clipping"] = args.max_grad_norm
        if zero_stage == 3:
            print(f"Auto set save_state to True because zero_stage == 3")
            args.save_state = True
    elif fsdp_plugin is not None:
        from torch.distributed.fsdp import ShardingStrategy
        zero_stage = 0
        if fsdp_plugin.sharding_strategy is ShardingStrategy.FULL_SHARD:
            fsdp_stage = 3
        elif fsdp_plugin.sharding_strategy is None: # The fsdp_plugin.sharding_strategy is None in FSDP 2.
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
        print("DeepSpeed is not enabled.")

    if fsdp_plugin is not None and args.gradient_checkpointing and not args.opsd_backward_per_chunk:
        policy = getattr(fsdp_plugin, "mixed_precision_policy", None)
        param_dtype = policy.get("param_dtype") if isinstance(policy, dict) else getattr(policy, "param_dtype", None)
        if accelerator.mixed_precision != "no" or param_dtype not in (None, torch.float32, "fp32", "float32"):
            raise ValueError(
                "FSDP with mixed precision and gradient checkpointing requires --opsd_backward_per_chunk. "
                "Alternatively, disable gradient checkpointing."
            )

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
    else:
        rng = None

    # Handle the repository creation
    if accelerator.is_main_process:
        if args.output_dir is not None:
            os.makedirs(args.output_dir, exist_ok=True)

    # For mixed precision training we cast all non-trainable weights (non-lora transformer3d) to half-precision
    # as these weights are only used for inference, keeping weights in full precision is not required.
    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
        args.mixed_precision = accelerator.mixed_precision
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16
        args.mixed_precision = accelerator.mixed_precision

    # Load scheduler.
    scheduler_kwargs = OmegaConf.to_container(config['scheduler_kwargs'])
    scheduler_kwargs['shift'] = args.shift
    noise_scheduler = FlowMatchEulerDiscreteScheduler(
        **filter_kwargs(FlowMatchEulerDiscreteScheduler, scheduler_kwargs)
    )

    # Get Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        os.path.join(args.pretrained_model_name_or_path, config['text_encoder_kwargs'].get('tokenizer_subpath', 'tokenizer')),
    )

    def deepspeed_zero_init_disabled_context_manager():
        """
        returns either a context list that includes one that will disable zero.Init or an empty context list
        """
        deepspeed_plugin = AcceleratorState().deepspeed_plugin if accelerate.state.is_initialized() else None
        if deepspeed_plugin is None:
            return []

        return [deepspeed_plugin.zero3_init_context_manager(enable=False)]

    # Currently Accelerate doesn't know how to handle multiple models under Deepspeed ZeRO stage 3.
    # For this to work properly all models must be run through `accelerator.prepare`. But accelerate
    # will try to assign the same optimizer with the same weights to all models during
    # `deepspeed.initialize`, which of course doesn't work.
    #
    # For now the following workaround will partially support Deepspeed ZeRO-3, by excluding the 2
    # frozen models from being partitioned during `zero.Init` which gets called during
    # `from_pretrained` So CLIPTextModel and AutoencoderKL will not enjoy the parameter sharding
    # across multiple gpus and only UNet2DConditionModel will get ZeRO sharded.
    with ContextManagers(deepspeed_zero_init_disabled_context_manager()):
        # Get Text encoder
        text_encoder = WanT5EncoderModel.from_pretrained(
            os.path.join(args.pretrained_model_name_or_path, config['text_encoder_kwargs'].get('text_encoder_subpath', 'text_encoder')),
            additional_kwargs=OmegaConf.to_container(config['text_encoder_kwargs']),
            low_cpu_mem_usage=True,
            torch_dtype=weight_dtype,
        )
        text_encoder = text_encoder.eval()
        # Get Vae
        vae = AutoencoderKLWan.from_pretrained(
            os.path.join(args.pretrained_model_name_or_path, config['vae_kwargs'].get('vae_subpath', 'vae')),
            additional_kwargs=OmegaConf.to_container(config['vae_kwargs']),
        )
        vae.eval()

    # Get causal Transformer (generator)
    transformer_additional_kwargs = OmegaConf.to_container(config['transformer_additional_kwargs'])
    transformer_additional_kwargs['local_attn_size'] = args.local_attn_size
    transformer_additional_kwargs['sink_size'] = args.sink_size
    transformer3d = WanTransformer3DModel_SelfForcing.from_pretrained(
        os.path.join(args.pretrained_model_name_or_path, config['transformer_additional_kwargs'].get('transformer_subpath', 'transformer')),
        transformer_additional_kwargs=transformer_additional_kwargs,
        low_cpu_mem_usage=True,
    ).to(weight_dtype)

    # Freeze vae and text_encoder and set transformer3d to non-trainable initially (only the LoRA adapter is trained below)
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    transformer3d.requires_grad_(False)

    if args.transformer_path is not None:
        print(f"From checkpoint: {args.transformer_path}")
        if args.transformer_path.endswith("safetensors"):
            state_dict = load_file(args.transformer_path)
        else:
            state_dict = torch.load(args.transformer_path, map_location="cpu", weights_only=True)
        state_dict = state_dict["state_dict"] if "state_dict" in state_dict else state_dict
        state_dict = state_dict["generator_ema"] if "generator_ema" in state_dict else state_dict
        state_dict = state_dict["generator"] if "generator" in state_dict else state_dict
        if any(k.startswith("model.") for k in state_dict.keys()):
            state_dict = {k.replace("model.", "", 1) if k.startswith("model.") else k: v for k, v in state_dict.items()}
        m, u = transformer3d.load_state_dict(state_dict, strict=False)
        print(f"Loaded transformer_path. missing keys: {len(m)}, unexpected keys: {len(u)}")
        assert len(u) == 0

    # Set trainable modules
    # OPSD-V trains a LoRA adapter, so only the adapter and its EMA teacher are updated.
    lora_config = LoraConfig(
        r=args.rank,
        lora_alpha=args.network_alpha,
        target_modules=args.target_name.split(","),
        lora_dropout=args.lora_dropout,
        init_lora_weights="gaussian",
    )
    transformer3d = inject_adapter_in_model(lora_config, transformer3d)
    transformer3d.train()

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
    if not trainable_params:
        raise ValueError("No trainable LoRA parameters were created; check --target_name.")
    optimizer = create_optimizer([{"params": trainable_params}], args)

    # Get the training dataset
    sample_n_frames_bucket_interval = vae.config.temporal_compression_ratio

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
        enable_bucket=args.enable_bucket,
    )

    def get_length_to_frame_num(token_length):
        if args.image_sample_size > args.video_sample_size:
            sample_sizes = list(range(args.video_sample_size, args.image_sample_size + 1, 128))

            if sample_sizes[-1] != args.image_sample_size:
                sample_sizes.append(args.image_sample_size)
        else:
            sample_sizes = [args.image_sample_size]

        length_to_frame_num = {
            sample_size: min(token_length / sample_size / sample_size, args.video_sample_n_frames) // sample_n_frames_bucket_interval * sample_n_frames_bucket_interval + 1 for sample_size in sample_sizes
        }

        return length_to_frame_num

    aspect_ratio_sample_size = {key : [x / 512 * args.video_sample_size for x in ASPECT_RATIO_512[key]] for key in ASPECT_RATIO_512.keys()}
    batch_sampler_generator = torch.Generator().manual_seed(args.seed)
    batch_sampler = AspectRatioBatchImageVideoSampler(
        sampler=RandomSampler(train_dataset, generator=batch_sampler_generator), dataset=train_dataset.dataset,
        batch_size=args.train_batch_size, train_folder = args.train_data_dir, drop_last=True,
        aspect_ratios=aspect_ratio_sample_size,
    )

    def collate_fn(examples):
        # Get token length
        target_token_length = args.video_sample_n_frames * args.token_sample_size * args.token_sample_size
        length_to_frame_num = get_length_to_frame_num(target_token_length)

        # Create new output
        new_examples                 = {}
        new_examples["target_token_length"] = target_token_length
        new_examples["pixel_values"] = []
        new_examples["text"]         = []

        # Get downsample ratio in image and videos
        pixel_value     = examples[0]["pixel_values"]
        data_type       = examples[0]["data_type"]
        f, h, w, c      = np.shape(pixel_value)
        if data_type == 'image':
            random_downsample_ratio = 1 if not args.random_hw_adapt else get_random_downsample_ratio(args.image_sample_size, image_ratio=[args.image_sample_size / args.video_sample_size], rng=rng)

            aspect_ratio_sample_size = {key : [x / 512 * args.image_sample_size / random_downsample_ratio for x in ASPECT_RATIO_512[key]] for key in ASPECT_RATIO_512.keys()}
            aspect_ratio_random_crop_sample_size = {key : [x / 512 * args.image_sample_size / random_downsample_ratio for x in ASPECT_RATIO_RANDOM_CROP_512[key]] for key in ASPECT_RATIO_RANDOM_CROP_512.keys()}

            batch_video_length = args.video_sample_n_frames + sample_n_frames_bucket_interval
        else:
            if args.random_hw_adapt:
                if args.training_with_video_token_length:
                    local_min_size = np.min(np.array([np.mean(np.array([np.shape(example["pixel_values"])[1], np.shape(example["pixel_values"])[2]])) for example in examples]))
                    # The video will be resized to a lower resolution than its own.
                    choice_list = [length for length in list(length_to_frame_num.keys()) if length < local_min_size * 1.25]
                    if len(choice_list) == 0:
                        choice_list = list(length_to_frame_num.keys())
                    if rng is None:
                        local_video_sample_size = np.random.choice(choice_list)
                    else:
                        local_video_sample_size = rng.choice(choice_list)
                    batch_video_length = length_to_frame_num[local_video_sample_size]
                    random_downsample_ratio = args.video_sample_size / local_video_sample_size
                else:
                    random_downsample_ratio = get_random_downsample_ratio(
                            args.video_sample_size, rng=rng)
                    batch_video_length = args.video_sample_n_frames + sample_n_frames_bucket_interval
            else:
                random_downsample_ratio = 1
                batch_video_length = args.video_sample_n_frames + sample_n_frames_bucket_interval

            aspect_ratio_sample_size = {key : [x / 512 * args.video_sample_size / random_downsample_ratio for x in ASPECT_RATIO_512[key]] for key in ASPECT_RATIO_512.keys()}
            aspect_ratio_random_crop_sample_size = {key : [x / 512 * args.video_sample_size / random_downsample_ratio for x in ASPECT_RATIO_RANDOM_CROP_512[key]] for key in ASPECT_RATIO_RANDOM_CROP_512.keys()}

        if args.fix_sample_size is not None:
            fix_sample_size = [int(x / 16) * 16 for x in args.fix_sample_size]
        elif args.random_ratio_crop:
            if rng is None:
                random_sample_size = aspect_ratio_random_crop_sample_size[
                    np.random.choice(list(aspect_ratio_random_crop_sample_size.keys()), p = ASPECT_RATIO_RANDOM_CROP_PROB)
                ]
            else:
                random_sample_size = aspect_ratio_random_crop_sample_size[
                    rng.choice(list(aspect_ratio_random_crop_sample_size.keys()), p = ASPECT_RATIO_RANDOM_CROP_PROB)
                ]
            random_sample_size = [int(x / 16) * 16 for x in random_sample_size]
        else:
            closest_size, closest_ratio = get_closest_ratio(h, w, ratios=aspect_ratio_sample_size)
            closest_size = [int(x / 16) * 16 for x in closest_size]

        min_example_length = min(
            [example["pixel_values"].shape[0] for example in examples]
        )
        batch_video_length = int(min(batch_video_length, min_example_length))

        # Magvae needs the number of frames to be 4n + 1.
        batch_video_length = (batch_video_length - 1) // sample_n_frames_bucket_interval * sample_n_frames_bucket_interval + 1

        # KV cache training requires latent frames divisible by num_frame_per_block
        if args.use_kv_cache_training:
            k = (batch_video_length - 1) // sample_n_frames_bucket_interval
            if args.independent_first_frame:
                # latent_frames - 1 = k must be divisible by num_frame_per_block
                k = (k // args.num_frame_per_block) * args.num_frame_per_block
            else:
                # latent_frames = k + 1 must be divisible by num_frame_per_block
                k = ((k + 1) // args.num_frame_per_block) * args.num_frame_per_block - 1
            batch_video_length = k * sample_n_frames_bucket_interval + 1

        if batch_video_length <= 0:
            batch_video_length = 1

        for example in examples:
            if args.fix_sample_size is not None:
                # To 0~1
                pixel_values = torch.from_numpy(example["pixel_values"]).permute(0, 3, 1, 2).contiguous()
                pixel_values = pixel_values / 255.

                # Get adapt hw for resize
                fix_sample_size = list(map(lambda x: int(x), fix_sample_size))
                transform = transforms.Compose([
                    transforms.Resize(fix_sample_size, interpolation=transforms.InterpolationMode.BILINEAR),  # Image.BICUBIC
                    transforms.CenterCrop(fix_sample_size),
                    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True),
                ])
            elif args.random_ratio_crop:
                # To 0~1
                pixel_values = torch.from_numpy(example["pixel_values"]).permute(0, 3, 1, 2).contiguous()
                pixel_values = pixel_values / 255.

                # Get adapt hw for resize
                b, c, h, w = pixel_values.size()
                th, tw = random_sample_size
                if th / tw > h / w:
                    nh = int(th)
                    nw = int(w / h * nh)
                else:
                    nw = int(tw)
                    nh = int(h / w * nw)

                transform = transforms.Compose([
                    transforms.Resize([nh, nw]),
                    transforms.CenterCrop([int(x) for x in random_sample_size]),
                    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True),
                ])
            else:
                # To 0~1
                pixel_values = torch.from_numpy(example["pixel_values"]).permute(0, 3, 1, 2).contiguous()
                pixel_values = pixel_values / 255.

                # Get adapt hw for resize
                closest_size = list(map(lambda x: int(x), closest_size))
                if closest_size[0] / h > closest_size[1] / w:
                    resize_size = closest_size[0], int(w * closest_size[0] / h)
                else:
                    resize_size = int(h * closest_size[1] / w), closest_size[1]

                transform = transforms.Compose([
                    transforms.Resize(resize_size, interpolation=transforms.InterpolationMode.BILINEAR),  # Image.BICUBIC
                    transforms.CenterCrop(closest_size),
                    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True),
                ])

            new_examples["pixel_values"].append(transform(pixel_values)[:batch_video_length])
            new_examples["text"].append(example["text"])

        # Limit the number of frames to the same
        new_examples["pixel_values"] = torch.stack([example for example in new_examples["pixel_values"]])

        return new_examples

    # DataLoaders creation:
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        batch_sampler=batch_sampler,
        collate_fn=collate_fn,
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
    accumulation_models = [] if deepspeed_plugin is not None else [transformer3d]

    # Build the LoRA parameter list and the EMA teacher state.
    unwrapped = accelerator.unwrap_model(transformer3d)
    lora_params = [
        (name, getattr(param, "ds_tensor", param) if zero_stage == 3 else param)
        for name, param in unwrapped.named_parameters() if param.requires_grad
    ]
    def partition_lora_params():
        if zero_stage == 3:
            for param in trainable_params:
                param.partition()

    if args.use_ema:
        partition_lora_params()
    lora_ema = LORAFSDPEMA(lora_params, args.ema_decay) if args.use_ema else None

    # `accelerate` 0.16.0 will have better support for customized saving
    if version.parse(accelerate.__version__) >= version.parse("0.16.0"):
        # create custom saving & loading hooks so that `accelerator.save_state(...)` serializes in a nice format
        def save_model_hook(models, weights, output_dir):
            model = models[-1]
            unwrapped_model = accelerator.unwrap_model(model)
            if zero_stage == 3:
                import deepspeed
                with deepspeed.zero.GatheredParameters(trainable_params, modifier_rank=None):
                    state_dict = {
                        name: param.detach().cpu().clone()
                        for name, param in unwrapped_model.named_parameters() if param.requires_grad
                    } if accelerator.is_main_process else {}
            else:
                state_dict = accelerator.get_state_dict(model, unwrap=True)
            lora_state = get_peft_model_state_dict(unwrapped_model, state_dict)
            del state_dict
            lora_state = {k: v.float() if v.is_floating_point() else v for k, v in lora_state.items()}
            metadata = {"format": "pt", "peft_lora_alpha": str(args.network_alpha)}
            if accelerator.is_main_process:
                save_file(lora_state, os.path.join(output_dir, "lora_diffusion_pytorch_model.safetensors"), metadata=metadata)
                kohya_state = convert_peft_lora_to_kohya_lora(lora_state, alpha=args.network_alpha)
                save_file(kohya_state, os.path.join(output_dir, "lora_diffusion_pytorch_model_compatible_with_comfyui.safetensors"),
                          metadata={"format": "pt"})
                del kohya_state
            del lora_state

            if lora_ema is not None:
                partition_lora_params()
                backup = {name: param.detach().clone() for name, param in lora_params}
                try:
                    lora_ema.copy_to(lora_params)
                    if zero_stage == 3:
                        with deepspeed.zero.GatheredParameters(trainable_params, modifier_rank=None):
                            ema_state_dict = {
                                name: param.detach().cpu().clone()
                                for name, param in unwrapped_model.named_parameters() if param.requires_grad
                            } if accelerator.is_main_process else {}
                    else:
                        ema_state_dict = accelerator.get_state_dict(model, unwrap=True)
                    ema_lora_state = get_peft_model_state_dict(unwrapped_model, ema_state_dict)
                    del ema_state_dict
                finally:
                    partition_lora_params()
                    for name, param in lora_params:
                        param.detach().copy_(backup[name])
                del backup
                ema_lora_state = {k: v.float() if v.is_floating_point() else v for k, v in ema_lora_state.items()}
                if accelerator.is_main_process:
                    save_file(ema_lora_state, os.path.join(output_dir, "lora_diffusion_pytorch_model_ema.safetensors"),
                              metadata=metadata)
                    ema_kohya_state = convert_peft_lora_to_kohya_lora(ema_lora_state, alpha=args.network_alpha)
                    save_file(ema_kohya_state,
                              os.path.join(output_dir, "lora_diffusion_pytorch_model_ema_compatible_with_comfyui.safetensors"),
                              metadata={"format": "pt"})
                    del ema_kohya_state
                del ema_lora_state
                lora_ema.save_shards(output_dir, accelerator.process_index)

            if fsdp_stage == 0 and zero_stage != 3 and not args.use_deepspeed:
                for _ in range(len(weights)):
                    weights.pop()
            if accelerator.is_main_process:
                with open(os.path.join(output_dir, "training_progress.json"), "w", encoding="utf-8") as f:
                    json.dump({"global_step": global_step, "epoch": checkpoint_epoch}, f)
                with open(os.path.join(output_dir, "sampler_pos_start.json"), "w", encoding="utf-8") as f:
                    json.dump([checkpoint_sampler_pos, checkpoint_epoch], f)

        def load_model_hook(models, input_dir):
            if models and fsdp_stage == 0 and zero_stage != 3 and not args.use_deepspeed:
                lora_path = os.path.join(input_dir, "lora_diffusion_pytorch_model.safetensors")
                if not os.path.exists(lora_path):
                    raise FileNotFoundError(f"Missing LoRA weights in {input_dir}.")
                set_peft_model_state_dict(accelerator.unwrap_model(models.pop()), load_file(lora_path))
            sampler_state_path = os.path.join(input_dir, "sampler_pos_start.json")
            if os.path.exists(sampler_state_path):
                with open(sampler_state_path, encoding="utf-8") as f:
                    loaded_number, _ = json.load(f)
                    batch_sampler.sampler._pos_start = max(loaded_number - args.dataloader_num_workers * accelerator.num_processes * 2, 0)
                print(f"Load json from {sampler_state_path}. Get loaded_number = {loaded_number}.")
            if lora_ema is not None and not lora_ema.load_shards(input_dir, accelerator.process_index):
                raise FileNotFoundError(f"Missing LoRA EMA shard for rank {accelerator.process_index} in {input_dir}.")

        accelerator.register_save_state_pre_hook(save_model_hook)
        accelerator.register_load_state_pre_hook(load_model_hook)

    if fsdp_stage != 0 or zero_stage != 0:
        from functools import partial

        from videox_fun.dist import shard_model
        shard_fn = partial(shard_model, device_id=accelerator.device, param_dtype=weight_dtype)
        text_encoder = shard_fn(text_encoder)

    # Move text_encode and vae to gpu and cast to weight_dtype
    vae.to(accelerator.device if not args.low_vram else "cpu", dtype=weight_dtype)
    text_encoder.to(accelerator.device if not args.low_vram else "cpu")

    # Compute denoising_step_list from scheduler
    noise_scheduler.set_timesteps(args.train_sampling_steps, device=accelerator.device)
    denoising_steps = noise_scheduler.timesteps[
        args.train_sampling_steps - torch.tensor(args.denoising_step_indices_list)
    ]
    if accelerator.is_main_process:
        print(f"Denoising step list: {denoising_steps.tolist()}")
        print(f"Dataset size: {len(train_dataset)}")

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

    # Train!
    total_batch_size = args.train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps

    logger.info("***** Running training *****")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Num Epochs = {args.num_train_epochs}")
    logger.info(f"  Instantaneous batch size per device = {args.train_batch_size}")
    logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
    logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {args.max_train_steps}")
    global_step = 0
    first_epoch = 0

    # Potentially load in the weights and states from a previous save
    if args.resume_from_checkpoint == "latest":
        accelerator.recover_checkpoint_directories(args.output_dir)
    if args.resume_from_checkpoint:
        if args.resume_from_checkpoint != "latest":
            path = os.path.basename(args.resume_from_checkpoint)
        else:
            # Get the most recent checkpoint
            dirs = os.listdir(args.output_dir)
            dirs = [d for d in dirs if d.startswith("checkpoint")]
            dirs = sorted(dirs, key=lambda x: int(x.split("-")[1]))
            path = dirs[-1] if len(dirs) > 0 else None

        if path is None:
            accelerator.print(
                f"Checkpoint '{args.resume_from_checkpoint}' does not exist. Starting a new training run."
            )
            args.resume_from_checkpoint = None
            initial_global_step = 0
        else:
            global_step = int(path.split("-")[1])

            initial_global_step = global_step

            sampler_state_path = os.path.join(os.path.join(args.output_dir, path), "sampler_pos_start.json")
            if os.path.exists(sampler_state_path):
                with open(sampler_state_path, encoding="utf-8") as file:
                    _, first_epoch = json.load(file)
            else:
                first_epoch = global_step // num_update_steps_per_epoch
            print(f"Load json from {sampler_state_path}. Get first_epoch = {first_epoch}.")

            accelerator.print(f"Resuming from checkpoint {path}")
            accelerator.load_state(os.path.join(args.output_dir, path))
    else:
        initial_global_step = 0

    progress_bar = PauseAwareTqdm(
        range(0, args.max_train_steps),
        initial=initial_global_step,
        desc="Steps",
        # Only show the progress bar once on each machine.
        disable=not accelerator.is_local_main_process,
    )

    ema_ready = lora_ema is not None and global_step >= args.ema_start_step
    checkpoint_epoch = first_epoch
    checkpoint_sampler_pos = batch_sampler.sampler._pos_start

    # Training loop
    for epoch in range(first_epoch, args.num_train_epochs):
        if global_step >= args.max_train_steps:
            break
        train_loss = 0.0
        batch_sampler.sampler.generator = torch.Generator().manual_seed(args.seed + epoch)
        for step, batch in enumerate(train_dataloader):
            with torch.cuda.amp.autocast(dtype=weight_dtype), torch.cuda.device(device=accelerator.device):
                if args.low_vram:
                    torch.cuda.empty_cache()
                    vae.to(accelerator.device)
                    text_encoder.to("cpu")

                # Convert videos to latent space
                pixel_values = batch["pixel_values"].to(weight_dtype)
                with torch.no_grad():
                    def _batch_encode_vae(pixel_values):
                        pixel_values = rearrange(pixel_values, "b f c h w -> b c f h w")
                        bs = args.vae_mini_batch
                        new_pixel_values = []
                        for i in range(0, pixel_values.shape[0], bs):
                            pixel_values_bs = pixel_values[i : i + bs]
                            pixel_values_bs = vae.encode(pixel_values_bs)[0]
                            pixel_values_bs = pixel_values_bs.sample()
                            new_pixel_values.append(pixel_values_bs)
                        return torch.cat(new_pixel_values, dim = 0)
                    gt_latents = _batch_encode_vae(pixel_values)

                if args.low_vram:
                    vae.to('cpu')
                    torch.cuda.empty_cache()
                    text_encoder.to(accelerator.device)

                # Encode prompts
                with torch.no_grad():
                    prompt_ids = tokenizer(
                        batch['text'],
                        padding="max_length",
                        max_length=args.tokenizer_max_length,
                        truncation=True,
                        add_special_tokens=True,
                        return_tensors="pt"
                    )
                    text_input_ids = prompt_ids.input_ids
                    prompt_attention_mask = prompt_ids.attention_mask

                    seq_lens = prompt_attention_mask.gt(0).sum(dim=1).long()
                    prompt_embeds = text_encoder(text_input_ids.to(accelerator.device), attention_mask=prompt_attention_mask.to(accelerator.device))[0]
                    prompt_embeds = [u[:v] for u, v in zip(prompt_embeds, seq_lens)]

                if args.low_vram:
                    text_encoder.to('cpu')
                    torch.cuda.empty_cache()

            with accelerator.accumulate(*accumulation_models), (
                nullcontext() if args.opsd_backward_per_chunk else torch.autograd.graph.allow_mutation_on_saved_tensors()
            ):
                if deepspeed_plugin is not None:
                    transformer3d.set_gradient_accumulation_boundary(accelerator.sync_gradients)
                if lora_ema is not None and not ema_ready and global_step >= args.ema_start_step:
                    partition_lora_params()
                    lora_ema = LORAFSDPEMA(lora_params, args.ema_decay)
                    ema_ready = True
                active_ema = lora_ema if ema_ready else None

                def sigma_for_timestep(timestep, device, dtype):
                    schedule_timesteps = noise_scheduler.timesteps.to(device)
                    step_indices = torch.argmin(
                        (schedule_timesteps.unsqueeze(0) - timestep.reshape(-1).unsqueeze(1)).abs(), dim=1
                    )
                    sigma = noise_scheduler.sigmas.to(device=device, dtype=torch.float64)[step_indices].to(dtype)
                    sigma[timestep.reshape(-1) == 0] = 0.0
                    return sigma.reshape(*timestep.shape, 1, 1, 1).permute(0, 2, 1, 3, 4)

                def flow_to_x0(noisy_latents, flow_pred, timestep):
                    sigma = sigma_for_timestep(timestep, noisy_latents.device, noisy_latents.dtype)
                    return noisy_latents - sigma * flow_pred

                def add_noise_by_frame(latents, noise, timestep):
                    sigma = sigma_for_timestep(timestep, latents.device, latents.dtype)
                    return (1.0 - sigma) * latents + sigma * noise

                def sample_loss_flag(num_steps, device):
                    if torch.distributed.is_initialized():
                        if torch.distributed.get_rank() == 0:
                            flag = torch.randint(num_steps, (1,), device=device)
                        else:
                            flag = torch.empty(1, device=device, dtype=torch.long)
                        torch.distributed.broadcast(flag, src=0)
                        return int(flag.item())
                    return int(torch.randint(num_steps, (1,), device=device).item())

                with torch.cuda.amp.autocast(dtype=weight_dtype):
                    # OPSD-V on-policy self-distillation
                    # The student rolls out with its own generated KV cache; the
                    # EMA teacher scores the same noisy latents and timesteps with
                    # a cleaner GT-history cache. Denoising transitions and cache
                    # updates are stop-gradient.
                    device = accelerator.device
                    bsz, _, gt_frames, height, width = gt_latents.shape
                    block = args.num_frame_per_block
                    frame_info = torch.tensor([gt_frames, int(gt_frames % block == 0)], device=device, dtype=torch.long)
                    if torch.distributed.is_initialized():
                        torch.distributed.all_reduce(frame_info, op=torch.distributed.ReduceOp.MIN)
                    min_gt_frames, frames_are_aligned = frame_info.tolist()
                    if not frames_are_aligned:
                        raise ValueError(f"Each latent frame count must be divisible by num_frame_per_block={block}.")

                    # 1) Resolve the OPSD window
                    max_loss_frames = min_gt_frames if args.opsd_max_loss_frames <= 0 else min(min_gt_frames, args.opsd_max_loss_frames)
                    max_loss_frames = max(block, (max_loss_frames // block) * block)
                    window_frames = max(block, (min(args.opsd_loss_frames, max_loss_frames) // block) * block)

                    max_start = min_gt_frames - window_frames
                    if max_start < 0:
                        raise ValueError(f"OPSD window {window_frames} exceeds the shortest latent frame count {min_gt_frames}.")
                    if args.opsd_window_start_override >= 0:
                        if args.opsd_window_start_override > max_start:
                            raise ValueError(
                                f"--opsd_window_start_override={args.opsd_window_start_override} is outside [0, {max_start}]."
                            )
                        window_start = (args.opsd_window_start_override // block) * block
                    elif max_start == 0:
                        window_start = 0
                    else:
                        choices = torch.arange(0, max_start + 1, block)
                        window_start = int(choices[torch.randint(len(choices), (1,))].item())

                    # Read cache geometry from the transformer config
                    model_config = accelerator.unwrap_model(transformer3d).config
                    patch_h, patch_w = model_config.patch_size[1:]
                    frame_seq_length = (height * width) // (patch_h * patch_w)
                    seq_len = frame_seq_length * gt_frames
                    num_layers, num_heads = model_config.num_layers, model_config.num_heads
                    head_dim = model_config.dim // num_heads
                    text_len = model_config.text_len
                    student_cache_frames = teacher_cache_frames = window_frames
                    if args.local_attn_size != -1:
                        student_cache_frames = min(window_frames, args.local_attn_size)
                        # GT replacement revisits the preceding block after the current one.
                        teacher_cache_frames = min(
                            window_frames,
                            args.local_attn_size + (block if args.opsd_teacher_context_mode == "gt_kv" else 0),
                        )

                    # 2) Initialize KV / cross-attention caches
                    student_kv = initialize_kv_cache_for_training(
                        batch_size=bsz,
                        num_frames=student_cache_frames,
                        frame_seq_length=frame_seq_length,
                        num_layers=num_layers,
                        num_heads=num_heads,
                        head_dim=head_dim,
                        dtype=weight_dtype,
                        device=device,
                    )
                    teacher_kv = initialize_kv_cache_for_training(
                        batch_size=bsz,
                        num_frames=teacher_cache_frames,
                        frame_seq_length=frame_seq_length,
                        num_layers=num_layers,
                        num_heads=num_heads,
                        head_dim=head_dim,
                        dtype=weight_dtype,
                        device=device,
                    )
                    student_cross = initialize_crossattn_cache_for_training(
                        batch_size=bsz,
                        text_len=text_len,
                        num_layers=num_layers,
                        num_heads=num_heads,
                        head_dim=head_dim,
                        dtype=weight_dtype,
                        device=device,
                    )
                    teacher_cross = initialize_crossattn_cache_for_training(
                        batch_size=bsz,
                        text_len=text_len,
                        num_layers=num_layers,
                        num_heads=num_heads,
                        head_dim=head_dim,
                        dtype=weight_dtype,
                        device=device,
                    )

                    # Anchor both caches at the window start.
                    for cache in (student_kv, teacher_kv):
                        for block_cache in cache:
                            block_cache["global_end_index"].fill_(window_start * frame_seq_length)
                            block_cache["local_end_index"].zero_()
                            if args.sink_size > 0 and not args.opsd_use_relative_sink:
                                block_cache["use_sink_attention"] = True

                    # Enable relative-sink capture on both caches. FSDP rebuilds
                    # forward containers, so the capture is written into
                    # pre-allocated slots instead of new cache entries.
                    if args.opsd_use_relative_sink:
                        sink_tokens = args.sink_size * frame_seq_length
                        for cache in (student_kv, teacher_kv):
                            for block_cache in cache:
                                block_cache["use_relative_sink"] = True
                                block_cache["capture_sink_raw"] = True
                                block_cache["capture_sink_raw_any_start"] = True
                                block_cache["capture_sink_into_slots"] = True
                                block_cache["captured_sink_raw_k"] = torch.zeros(
                                    [bsz, sink_tokens, num_heads, head_dim], dtype=weight_dtype, device=device)
                                block_cache["captured_sink_v"] = torch.zeros(
                                    [bsz, sink_tokens, num_heads, head_dim], dtype=weight_dtype, device=device)
                                block_cache["captured_sink_num_frames"] = torch.zeros(
                                    (), dtype=torch.long, device=device)

                    # 3) Prime both caches with the first GT chunk
                    current_length = 0
                    if args.opsd_use_gt_first_chunk:
                        first_chunk = gt_latents[:, :, window_start:window_start + block]
                        first_timestep = torch.zeros(bsz, block, device=device, dtype=torch.long)
                        with torch.no_grad():
                            # Keep student and teacher forwards on the same RNG state.
                            first_cpu_rng_state = torch.random.get_rng_state()
                            first_cuda_rng_state = torch.cuda.get_rng_state(device) if torch.cuda.is_available() else None
                            transformer3d(
                                x=[first_chunk[i] for i in range(bsz)],
                                context=prompt_embeds,
                                t=first_timestep,
                                seq_len=seq_len,
                                kv_cache=student_kv,
                                crossattn_cache=student_cross,
                                current_start=window_start * frame_seq_length,
                                cache_start=None,
                            )
                            torch.random.set_rng_state(first_cpu_rng_state)
                            if first_cuda_rng_state is not None:
                                torch.cuda.set_rng_state(first_cuda_rng_state, device=device)

                            # Teacher forward with the GT-history cache
                            if active_ema is not None:
                                partition_lora_params()
                                active_ema.store(lora_params)
                                active_ema.copy_to(lora_params)
                            transformer3d(
                                x=[first_chunk[i] for i in range(bsz)],
                                context=prompt_embeds,
                                t=first_timestep,
                                seq_len=seq_len,
                                kv_cache=teacher_kv,
                                crossattn_cache=teacher_cross,
                                current_start=window_start * frame_seq_length,
                                cache_start=None,
                            )
                            if active_ema is not None:
                                partition_lora_params()
                                active_ema.restore(lora_params)
                        # Promote the captured sinks for later chunks.
                        if args.opsd_use_relative_sink:
                            for cache, label in ((student_kv, "student"), (teacher_kv, "teacher")):
                                for block_cache in cache:
                                    captured_k = block_cache.pop("captured_sink_raw_k", None)
                                    captured_v = block_cache.pop("captured_sink_v", None)
                                    captured_frames = block_cache.pop("captured_sink_num_frames", None)
                                    block_cache.pop("capture_sink_raw", None)
                                    block_cache.pop("capture_sink_raw_any_start", None)
                                    block_cache.pop("capture_sink_into_slots", None)
                                    if isinstance(captured_frames, torch.Tensor):
                                        captured_frames = int(captured_frames.item())
                                    if captured_k is None or captured_v is None or not captured_frames:
                                        raise RuntimeError(
                                            f"Failed to capture the {label} relative sink from the first GT chunk."
                                        )
                                    block_cache["persistent_sink_raw_k"] = captured_k
                                    block_cache["persistent_sink_v"] = captured_v
                                    block_cache["persistent_sink_num_frames"] = int(captured_frames)
                        current_length = block

                    remaining_frames = window_frames - current_length
                    total_chunks = (remaining_frames + block - 1) // block
                    num_steps = len(denoising_steps)
                    if num_steps == 0:
                        raise ValueError("OPSD requires at least one denoising step.")
                    configured_flag = min(args.opsd_loss_flag, num_steps - 1) if args.opsd_loss_flag >= 0 else -1
                    shared_flag = None
                    if args.opsd_loss_step_mode != "all" and args.opsd_shared_flag_per_window:
                        shared_flag = configured_flag if configured_flag >= 0 else sample_loss_flag(num_steps, device)

                    # 4) Decide which denoising steps contribute to the loss
                    schedules = []
                    total_loss_terms = 0
                    for chunk_idx in range(total_chunks):
                        if args.opsd_loss_step_mode == "all":
                            flag = -1
                            loss_steps = set(range(num_steps))
                        else:
                            if shared_flag is not None:
                                flag = shared_flag
                            elif configured_flag >= 0:
                                flag = configured_flag
                            else:
                                flag = sample_loss_flag(num_steps, device)
                            if args.opsd_loss_step_mode == "prefix":
                                loss_steps = set(range(1 if flag == 0 else min(flag, num_steps)))
                            else:
                                loss_steps = {flag}
                        scheduled_start = current_length + chunk_idx * block
                        enable_loss = scheduled_start >= args.opsd_loss_start_frame
                        schedules.append((loss_steps, enable_loss))
                        if enable_loss:
                            total_loss_terms += len(loss_steps)

                    if total_loss_terms == 0:
                        raise ValueError(
                            "No OPSD loss terms were selected. Increase --opsd_loss_frames or lower --opsd_loss_start_frame."
                        )

                    # 5) Block-by-block rollout — student generates, EMA teacher scores
                    total_loss = None
                    generated_spans = []
                    chunk_idx = 0
                    while current_length < window_frames:
                        current_num_frames = min(block, window_frames - current_length)
                        abs_chunk_start = window_start + current_length
                        loss_steps, enable_loss = schedules[chunk_idx]
                        chunk_idx += 1

                        noise = torch.randn(bsz, gt_latents.shape[1], current_num_frames, height, width,
                                            device=device, dtype=weight_dtype)
                        noisy_input = noise
                        teacher_noisy_input = noise
                        student_x0 = teacher_x0 = None

                        for step_idx, current_timestep in enumerate(denoising_steps):
                            timestep = torch.full(
                                (bsz, current_num_frames), float(current_timestep), device=device, dtype=torch.float32
                            )
                            need_loss = enable_loss and step_idx in loss_steps

                            # Teacher forward with the GT-history cache
                            step_cpu_rng_state = torch.random.get_rng_state()
                            step_cuda_rng_state = torch.cuda.get_rng_state(device) if torch.cuda.is_available() else None
                            if active_ema is not None:
                                partition_lora_params()
                                active_ema.store(lora_params)
                                active_ema.copy_to(lora_params)
                            with torch.no_grad():
                                teacher_flow = transformer3d(
                                    x=[teacher_noisy_input[i] for i in range(bsz)],
                                    context=prompt_embeds,
                                    t=timestep,
                                    seq_len=seq_len,
                                    kv_cache=teacher_kv,
                                    crossattn_cache=teacher_cross,
                                    current_start=abs_chunk_start * frame_seq_length,
                                    cache_start=None,
                                )
                                if isinstance(teacher_flow, list):
                                    teacher_flow = torch.stack(teacher_flow, dim=0)
                                teacher_x0 = flow_to_x0(teacher_noisy_input, teacher_flow, timestep)
                            if active_ema is not None:
                                partition_lora_params()
                                active_ema.restore(lora_params)

                            torch.random.set_rng_state(step_cpu_rng_state)
                            if step_cuda_rng_state is not None:
                                torch.cuda.set_rng_state(step_cuda_rng_state, device=device)

                            # Student forward with the generated cache
                            student_context = torch.enable_grad() if need_loss else torch.no_grad()
                            with student_context:
                                student_flow = transformer3d(
                                    x=[noisy_input[i] for i in range(bsz)],
                                    context=prompt_embeds,
                                    t=timestep,
                                    seq_len=seq_len,
                                    kv_cache=student_kv,
                                    crossattn_cache=student_cross,
                                    current_start=abs_chunk_start * frame_seq_length,
                                    cache_start=None,
                                )
                                if isinstance(student_flow, list):
                                    student_flow = torch.stack(student_flow, dim=0)
                                student_x0 = flow_to_x0(noisy_input, student_flow, timestep)
                            if need_loss and not args.opsd_backward_per_chunk and args.gradient_checkpointing:
                                student_kv = [
                                    {key: value.detach().clone() if key in ("k", "v", "global_end_index", "local_end_index") else value
                                     for key, value in block_cache.items()}
                                    for block_cache in student_kv
                                ]

                            # Flow / x0 matching loss
                            if need_loss:
                                prediction = student_flow if args.opsd_loss_type == "flow" else student_x0
                                target = teacher_flow if args.opsd_loss_type == "flow" else teacher_x0
                                step_loss = F.mse_loss(prediction.float(), target.detach().float())
                                if args.opsd_backward_per_chunk:
                                    if deepspeed_plugin is not None:
                                        transformer3d.backward(step_loss / float(total_loss_terms))
                                    else:
                                        accelerator.backward(step_loss / float(total_loss_terms))
                                    for cache in (student_kv, teacher_kv, student_cross, teacher_cross):
                                        for block_cache in cache:
                                            for key, value in block_cache.items():
                                                if torch.is_tensor(value) and value.requires_grad:
                                                    block_cache[key] = value.detach()
                                    total_loss = step_loss.detach() if total_loss is None else total_loss + step_loss.detach()
                                else:
                                    total_loss = step_loss if total_loss is None else total_loss + step_loss

                            # Advance to the next denoising step
                            if step_idx < num_steps - 1:
                                next_timestep = denoising_steps[step_idx + 1]
                                next_t = torch.full_like(timestep, float(next_timestep))
                                with torch.no_grad():
                                    transition_noise = torch.randn_like(student_x0)
                                    noisy_input = add_noise_by_frame(student_x0.detach(), transition_noise, next_t)
                                    if args.opsd_teacher_trajectory_mode == "teacher":
                                        teacher_noisy_input = add_noise_by_frame(
                                            teacher_x0.detach(), transition_noise, next_t
                                        )
                                    else:
                                        teacher_noisy_input = noisy_input

                        # 6) Update both caches with the clean context (context_noise)
                        context_timestep = torch.full(
                            (bsz, current_num_frames), args.context_noise, device=device, dtype=torch.long
                        )
                        with torch.no_grad():
                            student_context_latents = add_noise_by_frame(
                                student_x0.detach(), torch.randn_like(student_x0), context_timestep
                            )
                            transformer3d(
                                x=[student_context_latents[i] for i in range(bsz)],
                                context=prompt_embeds,
                                t=context_timestep,
                                seq_len=seq_len,
                                kv_cache=student_kv,
                                crossattn_cache=student_cross,
                                current_start=abs_chunk_start * frame_seq_length,
                                cache_start=None,
                            )

                            if active_ema is not None:
                                partition_lora_params()
                                active_ema.store(lora_params)
                                active_ema.copy_to(lora_params)
                            with torch.no_grad():
                                teacher_context_latents = add_noise_by_frame(
                                    teacher_x0.detach(), torch.randn_like(teacher_x0), context_timestep
                                )
                                transformer3d(
                                    x=[teacher_context_latents[i] for i in range(bsz)],
                                    context=prompt_embeds,
                                    t=context_timestep,
                                    seq_len=seq_len,
                                    kv_cache=teacher_kv,
                                    crossattn_cache=teacher_cross,
                                    current_start=abs_chunk_start * frame_seq_length,
                                    cache_start=None,
                                )
                                generated_spans.append((abs_chunk_start, current_num_frames))
                                if args.opsd_teacher_context_mode == "gt_kv" and len(generated_spans) >= 2:
                                    replace_start, replace_num_frames = generated_spans[-2]
                                    replace_end = replace_start + replace_num_frames
                                    gt_chunk = gt_latents[:, :, replace_start:replace_end]
                                    gt_timestep = torch.full(
                                        (bsz, replace_num_frames), args.context_noise, device=device, dtype=torch.long
                                    )
                                    saved_end_indices = [
                                        (block_cache["global_end_index"].clone(), block_cache["local_end_index"].clone())
                                        for block_cache in teacher_kv
                                    ]
                                    try:
                                        transformer3d(
                                            x=[gt_chunk[i] for i in range(bsz)],
                                            context=prompt_embeds,
                                            t=gt_timestep,
                                            seq_len=seq_len,
                                            kv_cache=teacher_kv,
                                            crossattn_cache=teacher_cross,
                                            current_start=replace_start * frame_seq_length,
                                            cache_start=None,
                                        )
                                    finally:
                                        for block_cache, (global_end, local_end) in zip(teacher_kv, saved_end_indices):
                                            block_cache["global_end_index"] = global_end
                                            block_cache["local_end_index"] = local_end
                            if active_ema is not None:
                                partition_lora_params()
                                active_ema.restore(lora_params)

                        current_length += current_num_frames
                        for cache in (student_kv, teacher_kv, student_cross, teacher_cross):
                            for block_cache in cache:
                                for key, value in block_cache.items():
                                    if torch.is_tensor(value) and value.requires_grad:
                                        block_cache[key] = value.detach()

                    # 7) Aggregate the windowed loss
                    if not args.opsd_backward_per_chunk:
                        accelerator.backward(total_loss / float(total_loss_terms))
                        for cache in (student_kv, teacher_kv, student_cross, teacher_cross):
                            for block_cache in cache:
                                for key, value in block_cache.items():
                                    if torch.is_tensor(value) and value.requires_grad:
                                        block_cache[key] = value.detach()
                    loss = total_loss / float(total_loss_terms)

                avg_loss = accelerator.gather(loss.repeat(args.train_batch_size)).mean()
                train_loss += avg_loss.item() / args.gradient_accumulation_steps

                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(trainable_params, args.max_grad_norm)
                if deepspeed_plugin is not None and args.opsd_backward_per_chunk:
                    transformer3d.step()
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            # Logging and checkpointing
            checkpoint_epoch = epoch + int(accelerator.gradient_state.end_of_dataloader)
            checkpoint_sampler_pos = 0 if accelerator.gradient_state.end_of_dataloader else batch_sampler.sampler._pos_start
            if accelerator.sync_gradients:
                progress_bar.update(1)
                global_step += 1
                if lora_ema is not None and ema_ready:
                    partition_lora_params()
                    lora_ema.step(lora_params)
                accelerator.log({"train_loss": train_loss}, step=global_step)
                train_loss = 0.0

                if global_step % args.checkpointing_steps == 0:
                    if (accelerator.is_main_process or fsdp_stage == 3 or zero_stage == 3) or accelerator.num_processes > 1:
                        gc.collect()
                        torch.cuda.empty_cache()
                        torch.cuda.ipc_collect()
                        save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                        # Keep the checkpoint out of the progress bar rate: a minute-long save would
                        # otherwise land in the next step's interval and be shown as a slow step. The
                        # save also stages the whole state in host RAM (safetensors materializes every
                        # tensor as bytes) and leaves the freed blocks in the allocator caches, so the
                        # cache flushes run inside the same window.
                        with progress_bar.paused():
                            accelerator.save_state(save_path)
                            gc.collect()
                            torch.cuda.empty_cache()
                            torch.cuda.ipc_collect()
                        logger.info(f"Saved state to {save_path}")

                if args.validation_prompts is not None and global_step % args.validation_steps == 0:
                    with progress_bar.paused():
                        log_validation(
                            transformer3d,
                            args, config, accelerator, weight_dtype, global_step,
                            fsdp_stage=fsdp_stage, zero_stage=zero_stage,
                        )

            logs = {"loss": loss.detach().item(), "lr": lr_scheduler.get_last_lr()[0]}
            progress_bar.set_postfix(**logs)

            if global_step >= args.max_train_steps:
                break

        if args.validation_prompts is not None and epoch % args.validation_epochs == 0:
            with progress_bar.paused():
                log_validation(
                    transformer3d,
                    args, config, accelerator, weight_dtype, global_step,
                    fsdp_stage=fsdp_stage, zero_stage=zero_stage,
                )

    # Close the bar before the end-of-run checkpoint: tqdm keeps redrawing a live bar whenever
    # something else writes to the console. PauseAwareTqdm.close() rebases the closing line onto
    # the smoothed rate, so the worker warm-up and the first dataloader fetch do not dilute it.
    progress_bar.close()

    # Create the pipeline using the trained modules and save it.
    accelerator.wait_for_everyone()
    if global_step > initial_global_step and ((accelerator.is_main_process or fsdp_stage == 3 or zero_stage == 3) or accelerator.num_processes > 1):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}")
        accelerator.save_state(save_path)
        logger.info(f"Saved state to {save_path}")

    accelerator.end_training()


if __name__ == "__main__":
    main()
