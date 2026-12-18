"""Modified from https://github.com/huggingface/diffusers/blob/main/examples/text_to_image/train_text_to_image.py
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
import random
import sys

import accelerate
import diffusers
import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.checkpoint
import torchvision.transforms.functional as TF
import transformers
from accelerate import Accelerator, FullyShardedDataParallelPlugin
from accelerate.logging import get_logger
from accelerate.state import AcceleratorState
from accelerate.utils import ProjectConfiguration, set_seed
from diffusers import DDIMScheduler, FlowMatchEulerDiscreteScheduler
from diffusers.optimization import get_scheduler
from diffusers.training_utils import (EMAModel,
                                      compute_density_for_timestep_sampling,
                                      compute_loss_weighting_for_sd3)
from diffusers.utils import check_min_version, deprecate, is_wandb_available
from diffusers.utils.torch_utils import is_compiled_module
from einops import rearrange
from omegaconf import OmegaConf
from torch.utils.data import RandomSampler
from torch.utils.tensorboard import SummaryWriter
from transformers import AutoTokenizer
from transformers.utils import ContextManagers

import datasets

current_file_path = os.path.abspath(__file__)
project_roots = [os.path.dirname(current_file_path), os.path.dirname(os.path.dirname(current_file_path)), os.path.dirname(os.path.dirname(os.path.dirname(current_file_path)))]
for project_root in project_roots:
    sys.path.insert(0, project_root) if project_root not in sys.path else None

from videox_fun.data import (limit_train_samples,
                             ASPECT_RATIO_512,
                             AspectRatioBatchImageVideoSampler,
                             ImageVideoControlDataset, ImageVideoSampler,
                             RandomSampler, crop_video_batch,
                             get_sample_transform, get_video_sample_length,
                             get_random_mask, get_reference_frame_index,
                             get_resize_size, get_video_sample_size,
                             process_pose_params, resize_mask, tile_batch,
                             to_pixel_values)
from videox_fun.models import (AutoencoderKLWan, AutoencoderKLWan3_8,
                               CLIPModel, Wan2_2Transformer3DModel,
                               WanT5EncoderModel)
from videox_fun.pipeline import Wan2_2FunControlPipeline
from videox_fun.utils import (get_process_group_handlers, get_validation_scheduler,
                              finite_float, positive_float, positive_int,
                              preserve_validation_rng, update_ema,
                              add_training_precision_args,
                              defer_checkpoint_cleanup, register_checkpoint_hooks,
                              resume_from_checkpoint, save_checkpoint,
                              compute_flow_matching_loss,
                              FSDPEMA, DiscreteSampling, PauseAwareTqdm,
                              build_trainable_optimizer_groups,
                              calculate_dimensions,
                              clip_gradients,
                              configure_gradient_checkpointing_save_on_cpu,
                              configure_training_precision, create_optimizer,
                              filter_kwargs,
                              get_image_latent, get_image_to_video_latent,
                              get_video_to_video_latent,
                              initialize_training_seed,
                              parse_trainable_module_learning_rates,
                              save_videos_grid,
                              save_sanity_check)

if is_wandb_available():
    import wandb


# Will error if the minimal version of diffusers is not installed. Remove at your own risks.
check_min_version("0.18.0.dev0")

logger = get_logger(__name__, log_level="INFO")


@torch.no_grad()
def encode_prompt(prompt, tokenizer, text_encoder, max_length, device):
    prompt_ids = tokenizer(
        prompt, max_length=max_length, padding="max_length", truncation=True,
        add_special_tokens=True, return_tensors="pt",
    )
    input_ids = prompt_ids.input_ids.to(device)
    attention_mask = prompt_ids.attention_mask.to(device)
    seq_lens = prompt_ids.attention_mask.gt(0).sum(dim=1).tolist()
    prompt_embeds = text_encoder(input_ids, attention_mask=attention_mask)[0]
    prompt_embeds = [embed[:length] for embed, length in zip(prompt_embeds, seq_lens)]
    return prompt_embeds, attention_mask


def log_validation(vae, text_encoder, tokenizer, transformer3d, args, config, accelerator, weight_dtype, global_step):
    try:
        is_deepspeed = type(transformer3d).__name__ == 'DeepSpeedEngine'
        if is_deepspeed:
            origin_config = transformer3d.config
            transformer3d.config = accelerator.unwrap_model(transformer3d).config
        with torch.no_grad(), torch.cuda.amp.autocast(dtype=weight_dtype), torch.cuda.device(device=accelerator.device):
            logger.info("Running validation... ")
            scheduler = FlowMatchEulerDiscreteScheduler(
                **filter_kwargs(FlowMatchEulerDiscreteScheduler, OmegaConf.to_container(config['scheduler_kwargs']))
            )
            scheduler = get_validation_scheduler(scheduler, args.validation_flow_shift)
            if args.boundary_type == "full":
                transformer3d_1 = accelerator.unwrap_model(transformer3d) if type(transformer3d).__name__ == 'DistributedDataParallel' else transformer3d
                transformer3d_2 = None
            else:
                if args.boundary_type == "low":
                    transformer3d_1 = accelerator.unwrap_model(transformer3d) if type(transformer3d).__name__ == 'DistributedDataParallel' else transformer3d
                    
                    sub_path = config['transformer_additional_kwargs'].get('transformer_high_noise_model_subpath', 'transformer')
                    transformer3d_2 = Wan2_2Transformer3DModel.from_pretrained(
                        os.path.join(args.pretrained_model_name_or_path, sub_path),
                        transformer_additional_kwargs=OmegaConf.to_container(config['transformer_additional_kwargs']),
                        low_cpu_mem_usage=True,
                    ).to(weight_dtype)
                    
                else:
                    sub_path = config['transformer_additional_kwargs'].get('transformer_low_noise_model_subpath', 'transformer')
                    transformer3d_1 = Wan2_2Transformer3DModel.from_pretrained(
                        os.path.join(args.pretrained_model_name_or_path, sub_path),
                        transformer_additional_kwargs=OmegaConf.to_container(config['transformer_additional_kwargs']),
                        low_cpu_mem_usage=True,
                    ).to(weight_dtype)

                    transformer3d_2 = accelerator.unwrap_model(transformer3d) if type(transformer3d).__name__ == 'DistributedDataParallel' else transformer3d

            pipeline = Wan2_2FunControlPipeline(
                vae=vae, 
                text_encoder=text_encoder,
                tokenizer=tokenizer,
                transformer=transformer3d_1,
                transformer_2=transformer3d_2,
                scheduler=scheduler,
            )
            pipeline = pipeline.to(accelerator.device)

            if args.seed is None:
                generator = None
            else:
                rank_seed = args.seed + accelerator.process_index
                generator = torch.Generator(device=accelerator.device).manual_seed(rank_seed)
                logger.info(f"Rank {accelerator.process_index} using seed: {rank_seed}")

            for i in range(len(args.validation_prompts)):
                import cv2
                cap = cv2.VideoCapture(args.validation_paths[i])
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                cap.release()

                width, height = calculate_dimensions(args.image_sample_size * args.image_sample_size,  width / height)
                temporal_ratio = vae.config.temporal_compression_ratio
                video_length = (args.validation_n_frames - 1) // temporal_ratio * temporal_ratio + 1
                
                inpaint_video, inpaint_video_mask, clip_image = get_image_to_video_latent(None, None, video_length=video_length, sample_size=[height, width])
                input_video, input_video_mask, ref_image, clip_image = get_video_to_video_latent(args.validation_paths[i], video_length=video_length, sample_size=[height, width])
                sample = pipeline(
                    args.validation_prompts[i], 
                    num_frames = video_length,
                    negative_prompt = "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走",
                    height      = height,
                    width       = width,
                    generator   = generator,

                    control_video   = input_video,
                    video           = inpaint_video,
                    mask_video      = inpaint_video_mask,
                    num_inference_steps = args.validation_num_inference_steps,
                    guidance_scale      = args.validation_guidance_scale,
                    boundary            = config['transformer_additional_kwargs'].get('boundary', 0.900)
                ).videos
                os.makedirs(os.path.join(args.output_dir, "sample"), exist_ok=True)
                save_videos_grid(
                    sample, 
                    os.path.join(
                        args.output_dir, 
                        f"sample/sample-{global_step}-rank{accelerator.process_index}-image-{i}.mp4"
                    )
                )

            del pipeline
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
            vae.to(accelerator.device if not args.low_vram else "cpu", dtype=weight_dtype)
            if not args.enable_text_encoder_in_dataloader:
                text_encoder.to(accelerator.device if not args.low_vram else "cpu", dtype=weight_dtype)
        if is_deepspeed:
            transformer3d.config = origin_config
    except Exception as e:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        print(f"Eval error on rank {accelerator.process_index} with info {e}")
        vae.to(accelerator.device if not args.low_vram else "cpu", dtype=weight_dtype)
        if not args.enable_text_encoder_in_dataloader:
            text_encoder.to(accelerator.device if not args.low_vram else "cpu", dtype=weight_dtype)

def parse_args():
    parser = argparse.ArgumentParser(description="Simple example of a training script.")
    parser.add_argument(
        "--pretrained_model_name_or_path",
        type=str,
        default=None,
        required=True,
        help="Path to pretrained model or model identifier from huggingface.co/models.",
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
        help=(
            "A folder containing the training data. "
        ),
    )
    parser.add_argument(
        "--train_data_meta",
        type=str,
        default=None,
        help=(
            "A csv containing the training data. "
        ),
    )
    parser.add_argument("--max_train_samples", type=positive_int, default=None, help="First N samples (default: all).")
    parser.add_argument(
        "--validation_prompts",
        type=str,
        default=None,
        nargs="+",
        help=("A set of prompts evaluated every `--validation_epochs` and logged to `--report_to`."),
    )
    parser.add_argument(
        "--validation_paths",
        type=str,
        default=None,
        nargs="+",
        help=("A set of control videos evaluated every `--validation_epochs` and logged to `--report_to`."),
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="sd-model-finetuned",
        help="The output directory where the model predictions and checkpoints will be written.",
    )
    parser.add_argument("--seed", type=int, default=None, help="A seed for reproducible training.")
    parser.add_argument(
        "--use_came",
        action="store_true",
        help="whether to use came",
    )
    parser.add_argument(
        "--multi_stream",
        action="store_true",
        help="whether to use cuda multi-stream",
    )
    parser.add_argument(
        "--train_batch_size", type=int, default=16, help="Batch size (per device) for the training dataloader."
    )
    parser.add_argument(
        "--vae_mini_batch", type=int, default=32, help="mini batch size for vae."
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
        "--non_ema_revision",
        type=str,
        default=None,
        required=False,
        help=(
            "Revision of pretrained non-ema model identifier. Must be a branch, tag or git identifier of the local or"
            " remote repository specified with --pretrained_model_name_or_path."
        ),
    )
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
    parser.add_argument("--hub_token", type=str, default=None, help="The token to use to push to the Model Hub.")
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
    parser.add_argument("--validation_guidance_scale", type=finite_float, default=4.5, help="Validation guidance scale.")
    parser.add_argument("--validation_flow_shift", type=positive_float, default=None, help="Validation flow shift.")
    parser.add_argument(
        "--tracker_project_name",
        type=str,
        default="text2image-fine-tune",
        help=(
            "The `project_name` argument passed to Accelerator.init_trackers for"
            " more information see https://huggingface.co/docs/accelerate/v0.17.0/en/package_reference/accelerator#accelerate.Accelerator"
        ),
    )

    parser.add_argument(
        "--uniform_sampling", action="store_true", help="Whether or not to use uniform_sampling."
    )
    parser.add_argument(
        "--enable_text_encoder_in_dataloader", action="store_true", help="Whether or not to use text encoder in dataloader."
    )
    parser.add_argument(
        "--enable_bucket", action="store_true", help="Whether enable bucket sample in datasets."
    )
    parser.add_argument(
        "--random_ratio_crop", action="store_true", help="Whether enable random ratio crop sample in datasets."
    )
    parser.add_argument(
        "--random_frame_crop", action="store_true", help="Whether enable random frame crop sample in datasets."
    )
    parser.add_argument(
        "--random_hw_adapt", action="store_true", help="Whether enable random adapt height and width in datasets."
    )
    parser.add_argument(
        "--training_with_video_token_length", action="store_true", help="The training stage of the model in training.",
    )
    parser.add_argument(
        "--auto_tile_batch_size", action="store_true", help="Whether to auto tile batch size.",
    )
    parser.add_argument(
        "--motion_sub_loss", action="store_true", help="Whether enable motion sub loss."
    )
    parser.add_argument(
        "--motion_sub_loss_ratio", type=float, default=0.25, help="The ratio of motion sub loss."
    )
    parser.add_argument(
        "--train_sampling_steps",
        type=int,
        default=1000,
        help="Run train_sampling_steps.",
    )
    parser.add_argument(
        "--keep_all_node_same_token_length",
        action="store_true", 
        help="Reference of the length token.",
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
        default=None,
        help=(
            "The config of the model in training."
        ),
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
        help='Enter a list of trainable modules'
    )
    parser.add_argument(
        '--trainable_modules_low_learning_rate', 
        nargs='+', 
        default=[],
        help='Trainable module substrings for the low learning rate.'
    )
    parser.add_argument(
        '--tokenizer_max_length', 
        type=int,
        default=512,
        help='Max length of tokenizer'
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
        "--boundary_type",
        type=str,
        default="low",
        help=(
            'The format of training data. Support `"low"` and `"high"`'
        ),
    )
    parser.add_argument(
        "--train_mode",
        type=str,
        default="control",
        help=(
            'The format of training data. Support `"control"`'
            ' (default), `"control_ref"`, `"control_camera_ref"`.'
        ),
    )
    parser.add_argument(
        "--control_ref_image",
        type=str,
        default="first_frame",
        help=(
            'The format of training data. Support `"first_frame"`'
            ' (default), `"random"`.'
        ),
    )
    parser.add_argument(
        "--add_full_ref_image_in_self_attention",
        action="store_true",
        help=(
            'Whether enable add full ref image in self attention.'
        ),
    )
    parser.add_argument(
        "--add_inpaint_info",
        action="store_true",
        help=(
            'Whether enable add inpaint info in self attention.'
        ),
    )
    parser.add_argument(
        "--abnormal_norm_clip_start",
        type=int,
        default=1000,
        help=(
            'When do we start doing additional processing on abnormal gradients. '
        ),
    )
    parser.add_argument(
        "--initial_grad_norm_ratio",
        type=int,
        default=5,
        help=(
            'The initial gradient is relative to the multiple of the max_grad_norm. '
        ),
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

    # default to using the same revision for the non-ema model if not specified
    if args.non_ema_revision is None:
        args.non_ema_revision = args.revision

    return args


def main():
    args = parse_args()

    if args.report_to == "wandb" and args.hub_token is not None:
        raise ValueError(
            "You cannot use both --report_to=wandb and --hub_token due to a security risk of exposing your token."
            " Please use `huggingface-cli login` to authenticate with the Hub."
        )

    if args.non_ema_revision is not None:
        deprecate(
            "non_ema_revision!=None",
            "0.15.0",
            message=(
                "Downloading 'non_ema' weights from revision branches of the Hub is deprecated. Please make sure to"
                " use `--variant=non_ema` instead."
            ),
        )
    logging_dir = os.path.join(args.output_dir, args.logging_dir)

    config = OmegaConf.load(args.config_path)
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
        print(f"Using DeepSpeed Zero stage: {zero_stage}")

        args.use_deepspeed = True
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
    index_rng = np.random.default_rng(np.random.PCG64(43))
    print(f"Init rng with seed {args.seed + accelerator.process_index}. Process_index is {accelerator.process_index}")

    # Handle the repository creation
    if accelerator.is_main_process:
        if args.output_dir is not None:
            os.makedirs(args.output_dir, exist_ok=True)

    # For mixed precision training we cast all non-trainable weigths (vae, non-lora text_encoder and non-lora transformer3d) to half-precision
    # as these weights are only used for inference, keeping weights in full precision is not required.
    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
        args.mixed_precision = accelerator.mixed_precision
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16
        args.mixed_precision = accelerator.mixed_precision

    # Load scheduler, tokenizer and models.
    noise_scheduler = FlowMatchEulerDiscreteScheduler(
        **filter_kwargs(FlowMatchEulerDiscreteScheduler, OmegaConf.to_container(config['scheduler_kwargs']))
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
    # For this to work properly all models must be run through `accelerate.prepare`. But accelerate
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
        Chosen_AutoencoderKL = {
            "AutoencoderKLWan": AutoencoderKLWan,
            "AutoencoderKLWan3_8": AutoencoderKLWan3_8
        }[config['vae_kwargs'].get('vae_type', 'AutoencoderKLWan')]
        vae = Chosen_AutoencoderKL.from_pretrained(
            os.path.join(args.pretrained_model_name_or_path, config['vae_kwargs'].get('vae_subpath', 'vae')),
            additional_kwargs=OmegaConf.to_container(config['vae_kwargs']),
        )
        vae.eval()
            
    # Get Transformer
    if args.boundary_type == "low" or args.boundary_type == "full":
        sub_path = config['transformer_additional_kwargs'].get('transformer_low_noise_model_subpath', 'transformer')
    else:
        sub_path = config['transformer_additional_kwargs'].get('transformer_high_noise_model_subpath', 'transformer')
    transformer3d = Wan2_2Transformer3DModel.from_pretrained(
        os.path.join(args.pretrained_model_name_or_path, sub_path),
        transformer_additional_kwargs=OmegaConf.to_container(config['transformer_additional_kwargs']),
        low_cpu_mem_usage=True,
    ).to(weight_dtype)

    # Freeze vae and text_encoder and set transformer3d to trainable
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    transformer3d.requires_grad_(False)

    if args.transformer_path is not None:
        print(f"From checkpoint: {args.transformer_path}")
        if args.transformer_path.endswith("safetensors"):
            from safetensors.torch import load_file, safe_open
            state_dict = load_file(args.transformer_path)
        else:
            state_dict = torch.load(args.transformer_path, map_location="cpu")
        state_dict = state_dict["state_dict"] if "state_dict" in state_dict else state_dict

        m, u = transformer3d.load_state_dict(state_dict, strict=False)
        print(f"missing keys: {len(m)}, unexpected keys: {len(u)}")

    if args.vae_path is not None:
        print(f"From checkpoint: {args.vae_path}")
        if args.vae_path.endswith("safetensors"):
            from safetensors.torch import load_file, safe_open
            state_dict = load_file(args.vae_path)
        else:
            state_dict = torch.load(args.vae_path, map_location="cpu")
        state_dict = state_dict["state_dict"] if "state_dict" in state_dict else state_dict

        m, u = vae.load_state_dict(state_dict, strict=False)
        print(f"missing keys: {len(m)}, unexpected keys: {len(u)}")
    
    # A good trainable modules is showed below now.
    # For 3D Patch: trainable_modules = ['ff.net', 'pos_embed', 'attn2', 'proj_out', 'timepositionalencoding', 'h_position', 'w_position']
    # For 2D Patch: trainable_modules = ['ff.net', 'attn2', 'timepositionalencoding', 'h_position', 'w_position']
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
        if zero_stage == 3:
            raise NotImplementedError("DeepSpeed Zero-3 does not support EMA.")

        # Load the EMA copy from the same subpath as the live model.
        ema_module = Wan2_2Transformer3DModel.from_pretrained(
            os.path.join(args.pretrained_model_name_or_path, sub_path),
            transformer_additional_kwargs=OmegaConf.to_container(config['transformer_additional_kwargs']),
            low_cpu_mem_usage=True,
        )
        if args.use_fsdp:
            # The EMA copy gets the same FSDP wrap as the live model so that
            # every local shard of the copy pairs 1:1 with the live shard.
            ema_transformer3d = FSDPEMA(ema_module, source=transformer3d, accelerator=accelerator, fsdp_plugin=fsdp_plugin)
        else:
            ema_module = ema_module.to(torch.float32)
            ema_transformer3d = EMAModel(ema_module.parameters(), model_cls=Wan2_2Transformer3DModel, model_config=ema_module.config)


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
    sample_n_frames_bucket_interval = vae.config.temporal_compression_ratio
    spatial_compression_ratio = vae.config.spatial_compression_ratio
    # Determine if the model is 5B by checking the transformer config's dim field.
    # dim == 3072 → 5B model; dim == 5120 → 14B model.
    is_5b = transformer3d.config.dim == 3072
    
    if args.fix_sample_size is not None and args.enable_bucket:
        args.video_sample_size = max(max(args.fix_sample_size), args.video_sample_size)
        args.image_sample_size = max(max(args.fix_sample_size), args.image_sample_size)
        args.training_with_video_token_length = False
        args.random_hw_adapt = False

    # Get the dataset
    train_dataset = ImageVideoControlDataset(
        args.train_data_meta, args.train_data_dir,
        video_sample_size=args.video_sample_size, video_sample_stride=args.video_sample_stride, video_sample_n_frames=args.video_sample_n_frames, 
        video_repeat=args.video_repeat, 
        image_sample_size=args.image_sample_size,
        enable_bucket=args.enable_bucket, 
        enable_camera_info=args.train_mode == "control_camera_ref"
    )
    limit_train_samples(train_dataset, args.max_train_samples)

    def worker_init_fn(_seed):
        _seed = _seed * 256
        def _worker_init_fn(worker_id):
            print(f"worker_init_fn with {_seed + worker_id}")
            np.random.seed(_seed + worker_id)
            random.seed(_seed + worker_id)
        return _worker_init_fn
    
    if args.enable_bucket:
        aspect_ratio_sample_size = {key : [x / 512 * args.video_sample_size for x in ASPECT_RATIO_512[key]] for key in ASPECT_RATIO_512.keys()}
        batch_sampler_generator = torch.Generator().manual_seed(args.seed)
        batch_sampler = AspectRatioBatchImageVideoSampler(
            sampler=RandomSampler(train_dataset, generator=batch_sampler_generator), dataset=train_dataset.dataset, 
            batch_size=args.train_batch_size, train_folder = args.train_data_dir, drop_last=True,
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
                preferred_size=args.token_sample_size,
                multiple=spatial_compression_ratio * 2,
            )
            batch_video_length = get_video_sample_length(
                examples, batch_video_length, sample_n_frames_bucket_interval
            )

            new_examples                        = {"pixel_values": [], "control_pixel_values": []}
            new_examples["text"]                = [example["text"] for example in examples]
            new_examples["target_token_length"] = args.video_sample_n_frames * args.token_sample_size ** 2

            if args.train_mode == "control_camera_ref":
                new_examples["control_camera_values"] = []

            if args.train_mode != "control":
                new_examples["ref_pixel_values"]  = []
                new_examples["clip_idx"]          = []
                new_examples["clip_pixel_values"] = []

            if args.add_inpaint_info:
                new_examples["mask"] = []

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
                new_examples["control_pixel_values"].append(
                    transform(to_pixel_values(example["control_pixel_values"]))[:batch_video_length]
                )

                if args.train_mode == "control_camera_ref":
                    if example.get("control_camera_values") is None:
                        control_camera_values = torch.zeros(len(pixel_values), 6, *pixel_values.shape[-2:])
                    else:
                        transform_no_normalize = get_sample_transform(
                            closest_size,
                            source_size,
                            fixed=args.fix_sample_size is not None,
                            random_crop=args.random_ratio_crop,
                            normalize=False,
                        )
                        height, width = get_resize_size(
                            closest_size, source_size, args.fix_sample_size is not None, args.random_ratio_crop
                        )
                        camera = process_pose_params(example["control_camera_values"], height=height, width=width)
                        control_camera_values = transform_no_normalize(camera.permute(0, 3, 1, 2).contiguous())[
                            :batch_video_length
                        ]
                    new_examples["control_camera_values"].append(control_camera_values)

                if args.train_mode != "control":
                    clip_index = get_reference_frame_index(len(pixel_values), args.control_ref_image == "first_frame")
                    new_examples["clip_idx"].append(clip_index)
                    new_examples["ref_pixel_values"].append(pixel_values[clip_index].unsqueeze(0))
                    clip_pixel_values = pixel_values[clip_index].permute(1, 2, 0).contiguous()
                    new_examples["clip_pixel_values"].append((clip_pixel_values * 0.5 + 0.5) * 255)

                if args.add_inpaint_info:
                    new_examples["mask"].append(get_random_mask(pixel_values.size()))

            new_examples["pixel_values"]         = torch.stack(new_examples["pixel_values"])
            new_examples["control_pixel_values"] = torch.stack(new_examples["control_pixel_values"])

            if args.train_mode == "control_camera_ref":
                new_examples["control_camera_values"] = torch.stack(new_examples["control_camera_values"])

            if args.train_mode != "control":
                new_examples["ref_pixel_values"]  = torch.stack(new_examples["ref_pixel_values"])
                new_examples["clip_idx"]          = torch.tensor(new_examples["clip_idx"])
                new_examples["clip_pixel_values"] = torch.stack(new_examples["clip_pixel_values"])

            if args.add_inpaint_info:
                new_examples["mask"]              = torch.stack(new_examples["mask"])
                new_examples["mask_pixel_values"] = new_examples["pixel_values"] * (1 - new_examples["mask"])

            if args.enable_text_encoder_in_dataloader:
                new_examples["encoder_hidden_states"], new_examples["encoder_attention_mask"] = encode_prompt(
                    new_examples["text"], tokenizer, text_encoder, args.tokenizer_max_length, "cpu",
                )

            return new_examples
        
        # DataLoaders creation:
        train_dataloader = torch.utils.data.DataLoader(
            train_dataset,
            batch_sampler=batch_sampler,
            collate_fn=collate_fn,
            persistent_workers=True if args.dataloader_num_workers != 0 else False,
            num_workers=args.dataloader_num_workers,
            worker_init_fn=worker_init_fn(args.seed + accelerator.process_index)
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
            worker_init_fn=worker_init_fn(args.seed + accelerator.process_index)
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

    if fsdp_stage != 0 or zero_stage != 0:
        from functools import partial

        from videox_fun.dist import set_multi_gpus_devices, shard_model
        shard_fn = partial(shard_model, device_id=accelerator.device, param_dtype=weight_dtype)
        text_encoder = shard_fn(text_encoder)

    if args.use_ema:
        ema_transformer3d.to(accelerator.device)

    # Move text_encode and vae to gpu and cast to weight_dtype
    vae.to(accelerator.device if not args.low_vram else "cpu", dtype=weight_dtype)
    if not args.enable_text_encoder_in_dataloader:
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

    register_checkpoint_hooks(
        accelerator, args, sampler=batch_sampler.sampler, get_epoch=lambda: epoch,
        sharded=fsdp_stage != 0 or zero_stage == 3, weight_dtype=weight_dtype,
        model_cls=Wan2_2Transformer3DModel, ema_model=ema_transformer3d if args.use_ema else None,
        ema_kwargs={
            "transformer_additional_kwargs": OmegaConf.to_container(config["transformer_additional_kwargs"]),
        } if args.use_ema else None,
    )
    global_step, first_epoch = resume_from_checkpoint(accelerator, args, num_update_steps_per_epoch)

    progress_bar = PauseAwareTqdm(
        range(0, args.max_train_steps),
        initial=global_step,
        desc="Steps",
        # Only show the progress bar once on each machine.
        disable=not accelerator.is_local_main_process,
    )

    if args.multi_stream:
        # create extra cuda streams to speedup inpaint vae computation
        vae_stream_1 = torch.cuda.Stream()
        vae_stream_2 = torch.cuda.Stream()
    else:
        vae_stream_1 = None
        vae_stream_2 = None

    # Calculate the index we need
    boundary        = config['transformer_additional_kwargs'].get('boundary', 0.900)
    split_timesteps = args.train_sampling_steps * boundary
    differences     = torch.abs(noise_scheduler.timesteps - split_timesteps)
    closest_index   = torch.argmin(differences).item()
    print(f"The boundary is {boundary} and the boundary_type is {args.boundary_type}. The closest_index we calculate is {closest_index}")
    if args.boundary_type == "high":
        start_num_idx = 0
        train_sampling_steps = closest_index
    elif args.boundary_type == "low":
        start_num_idx = closest_index
        train_sampling_steps = args.train_sampling_steps - closest_index
    else:
        start_num_idx = 0
        train_sampling_steps = args.train_sampling_steps
    idx_sampling = DiscreteSampling(train_sampling_steps, start_num_idx=start_num_idx, uniform_sampling=args.uniform_sampling)

    epoch = first_epoch
    if args.validation_before_training and global_step == 0 and args.validation_prompts:
        with progress_bar.paused(), preserve_validation_rng(accelerator.device):
            log_validation(
                vae, text_encoder, tokenizer, transformer3d, args, config, accelerator, weight_dtype,
                global_step,
            )
        accelerator.wait_for_everyone()

    for epoch in range(first_epoch, args.num_train_epochs):
        train_loss = 0.0
        batch_sampler.sampler.generator = torch.Generator().manual_seed(args.seed + epoch)
        for step, batch in enumerate(train_dataloader):
            # Data batch sanity check
            if accelerator.is_main_process and epoch == first_epoch and step == 0:
                preview_keys = ["control_pixel_values"]
                if args.train_mode != "control":
                    preview_keys.append("ref_pixel_values")
                if args.add_inpaint_info:
                    preview_keys.extend(["clip_pixel_values", "mask_pixel_values"])
                save_sanity_check(batch, args.output_dir, global_step, extra_keys=preview_keys)

            with accelerator.accumulate(transformer3d):
                # Repeat short or low-resolution samples when there is room in the token budget.
                if args.auto_tile_batch_size and args.training_with_video_token_length and zero_stage != 3:
                    tile_batch(batch, args.video_sample_n_frames * args.token_sample_size ** 2)

                # Crop the video and its conditions to the same VAE-aligned frame count.
                if args.random_frame_crop or args.keep_all_node_same_token_length:
                    crop_video_batch(
                        batch, args.video_sample_n_frames, sample_n_frames_bucket_interval,
                        random_frame_crop=args.random_frame_crop,
                        token_sample_size=args.token_sample_size if args.keep_all_node_same_token_length else None,
                        rng=rng, index_rng=index_rng,
                    )

                pixel_values = batch["pixel_values"].to(weight_dtype)
                control_pixel_values = batch["control_pixel_values"].to(weight_dtype)
                if args.train_mode == "control_camera_ref":
                    control_camera_values = batch["control_camera_values"].to(weight_dtype)

                if args.train_mode != "control":
                    ref_pixel_values = batch["ref_pixel_values"].to(weight_dtype)
                    clip_idx = batch["clip_idx"]

                if args.add_inpaint_info:
                    mask_pixel_values = batch["mask_pixel_values"].to(weight_dtype)
                    mask = batch["mask"].to(weight_dtype)

                if args.low_vram:
                    torch.cuda.empty_cache()
                    vae.to(accelerator.device)
                    if not args.enable_text_encoder_in_dataloader:
                        text_encoder.to("cpu")

                with torch.no_grad():
                    # Encode videos in mini-batches to limit VAE memory usage.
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
                    if vae_stream_1 is not None:
                        vae_stream_1.wait_stream(torch.cuda.current_stream())
                        with torch.cuda.stream(vae_stream_1):
                            latents = _batch_encode_vae(pixel_values)
                    else:
                        latents = _batch_encode_vae(pixel_values)

                    if args.train_mode != "control_camera_ref":
                        control_latents = _batch_encode_vae(control_pixel_values)
                        # Make control latents to zero
                        for bs_index in range(control_latents.size()[0]):
                            if rng is None:
                                zero_init_control_latents_conv_in = np.random.choice([0, 1], p = [0.90, 0.10])
                            else:
                                zero_init_control_latents_conv_in = rng.choice([0, 1], p = [0.90, 0.10])

                            if zero_init_control_latents_conv_in:
                                control_latents[bs_index] = control_latents[bs_index] * 0
                        control_camera_latents = None
                    else:
                        control_latents = None
                        control_camera_latents = rearrange(control_camera_values, "b f c h w -> b c f h w")
                        control_camera_latents = torch.concat(
                            [
                                torch.repeat_interleave(control_camera_latents[:, :, 0:1], repeats=4, dim=2), 
                                control_camera_latents[:, :, 1:]
                            ], dim=2
                        ).transpose(1, 2).contiguous()
                        control_camera_latents = control_camera_latents.view(control_camera_latents.shape[0], control_camera_latents.shape[1] // 4, 4, control_camera_latents.shape[2], control_camera_latents.shape[3], control_camera_latents.shape[4])
                        control_camera_latents = control_camera_latents.transpose(2, 3).contiguous()
                        control_camera_latents = control_camera_latents.view(control_camera_latents.shape[0], control_camera_latents.shape[1], control_camera_latents.shape[2] * 4, control_camera_latents.shape[4], control_camera_latents.shape[5])
                        control_camera_latents = control_camera_latents.transpose(1, 2)
                            
                    if args.train_mode != "control":
                        ref_latents = _batch_encode_vae(ref_pixel_values)
                        if args.add_full_ref_image_in_self_attention:
                            full_ref = ref_latents[:, :, 0].clone()

                        ref_latents_conv_in = torch.zeros_like(latents).to(ref_latents.device, ref_latents.dtype)
                        ref_latents_conv_in[:, :, :1] = ref_latents
                        for bs_index in range(ref_latents.size()[0]):
                            if rng is None:
                                zero_init_ref_latents_conv_in = np.random.choice([0, 1], p = [0.90, 0.10])
                            else:
                                zero_init_ref_latents_conv_in = rng.choice([0, 1], p = [0.90, 0.10])

                            if clip_idx[bs_index] != 0 or (zero_init_ref_latents_conv_in and latents.size()[1] != 1):
                                ref_latents_conv_in[bs_index, :, :1] = ref_latents_conv_in[bs_index, :, :1] * 0

                            if args.add_full_ref_image_in_self_attention:
                                if rng is None:
                                    zero_init_full_ref_conv_in = np.random.choice([0, 1], p = [0.90, 0.10])
                                else:
                                    zero_init_full_ref_conv_in = rng.choice([0, 1], p = [0.90, 0.10])
                                if clip_idx[bs_index] == 0 or zero_init_full_ref_conv_in:
                                    full_ref[bs_index] = full_ref[bs_index] * 0

                    if args.add_inpaint_info:
                        t2v_flag = [(_mask == 1).all() for _mask in mask]
                        new_t2v_flag = []
                        for _mask in t2v_flag:
                            if _mask and np.random.rand() < 0.90:
                                new_t2v_flag.append(0)
                            else:
                                new_t2v_flag.append(1)
                        t2v_flag = torch.from_numpy(np.array(new_t2v_flag)).to(accelerator.device, dtype=weight_dtype)
                        
                        mask = rearrange(mask, "b f c h w -> b c f h w")
                        mask = torch.concat(
                            [
                                torch.repeat_interleave(mask[:, :, 0:1], repeats=4, dim=2), 
                                mask[:, :, 1:]
                            ], dim=2
                        )
                        mask = mask.view(mask.shape[0], mask.shape[2] // 4, 4, mask.shape[3], mask.shape[4])
                        mask = mask.transpose(1, 2)
                        mask_conditions = F.interpolate(mask[:, :1], size=latents.size()[-3:], mode='trilinear', align_corners=True).to(accelerator.device, weight_dtype)
                        mask = resize_mask(1 - mask, latents)

                        # Encode inpaint latents.
                        mask_latents = _batch_encode_vae(mask_pixel_values)

                        inpaint_latents = torch.concat([mask, mask_latents], dim=1)
                        inpaint_latents = t2v_flag[:, None, None, None, None] * inpaint_latents
                    else:
                        inpaint_latents = None

                    if control_latents is None:
                        if inpaint_latents is None:
                            control_latents = ref_latents_conv_in
                        else:
                            control_latents = inpaint_latents
                    else:
                        if inpaint_latents is None:
                            control_latents = torch.cat([control_latents, ref_latents_conv_in], dim = 1)
                        else:
                            control_latents = torch.cat([control_latents, inpaint_latents], dim = 1)
                                
                # wait for latents = vae.encode(pixel_values) to complete
                if vae_stream_1 is not None:
                    torch.cuda.current_stream().wait_stream(vae_stream_1)

                if args.low_vram:
                    vae.to('cpu')
                    torch.cuda.empty_cache()
                    if not args.enable_text_encoder_in_dataloader:
                        text_encoder.to(accelerator.device)

                if args.enable_text_encoder_in_dataloader:
                    prompt_embeds = [embed.to(latents.device) for embed in batch["encoder_hidden_states"]]
                else:
                    prompt_embeds, _ = encode_prompt(
                        batch["text"], tokenizer, text_encoder, args.tokenizer_max_length, latents.device,
                    )

                if args.low_vram and not args.enable_text_encoder_in_dataloader:
                    text_encoder.to('cpu')
                    torch.cuda.empty_cache()

                bsz, channel, num_frames, height, width = latents.size()
                noise = torch.randn(latents.size(), device=latents.device, generator=torch_rng, dtype=weight_dtype)

                if not args.uniform_sampling:
                    u = compute_density_for_timestep_sampling(
                        weighting_scheme=args.weighting_scheme,
                        batch_size=bsz,
                        logit_mean=args.logit_mean,
                        logit_std=args.logit_std,
                        mode_scale=args.mode_scale,
                    )
                    indices = (u * noise_scheduler.config.num_train_timesteps).long()
                else:
                    # Sample a random timestep for each image
                    # timesteps = torch.randint(0, args.train_sampling_steps, (bsz,), device=latents.device, generator=torch_rng)
                    indices = idx_sampling(bsz, generator=torch_rng, device=latents.device)
                    indices = indices.long().cpu()
                timesteps = noise_scheduler.timesteps[indices].to(device=latents.device)

                def get_sigmas(timesteps, n_dim=4, dtype=torch.float32):
                    sigmas = noise_scheduler.sigmas.to(device=accelerator.device, dtype=dtype)
                    schedule_timesteps = noise_scheduler.timesteps.to(accelerator.device)
                    timesteps = timesteps.to(accelerator.device)
                    step_indices = [(schedule_timesteps == t).nonzero().item() for t in timesteps]

                    sigma = sigmas[step_indices].flatten()
                    while len(sigma.shape) < n_dim:
                        sigma = sigma.unsqueeze(-1)
                    return sigma

                # Add noise according to flow matching.
                # zt = (1 - texp) * x + texp * z1
                sigmas = get_sigmas(timesteps, n_dim=latents.ndim, dtype=latents.dtype)
                noisy_latents = (1.0 - sigmas) * latents + sigmas * noise

                # Add noise
                target = noise - latents
                
                target_shape = (vae.latent_channels, num_frames, width, height)
                seq_len = math.ceil(
                    (target_shape[2] * target_shape[3]) /
                    (accelerator.unwrap_model(transformer3d).config.patch_size[1] * accelerator.unwrap_model(transformer3d).config.patch_size[2]) *
                    target_shape[1]
                )

                if is_5b:
                    mask_conditions_bs = mask_conditions.size()[0]
                    mask_conditions[:, :, 1:, :, :] = 1
                    if not mask_conditions[:, :, 0, :, :].any():
                        noisy_latents = (1 - mask_conditions) * control_latents[:, -vae.latent_channels:] + mask_conditions * noisy_latents
                        
                        temp_ts = (mask_conditions[:, 0, :, ::2, ::2] * timesteps[:, None, None, None]).flatten(1)
                        timesteps = torch.cat([temp_ts, temp_ts.new_ones(mask_conditions_bs, seq_len - temp_ts.size(1)) * timesteps[:, None,]], dim = 1)
                    else:
                        timesteps = mask_conditions.new_ones(mask_conditions_bs, seq_len) * timesteps[:, None,]

                # Predict the noise residual
                with torch.cuda.amp.autocast(dtype=weight_dtype), torch.cuda.device(device=accelerator.device):
                    noise_pred = transformer3d(
                        x=noisy_latents,
                        context=prompt_embeds,
                        t=timesteps,
                        seq_len=seq_len,
                        y=control_latents,
                        y_camera=control_camera_latents if args.train_mode == "control_camera_ref" else None,
                        full_ref=full_ref if args.add_full_ref_image_in_self_attention else None,
                    )
                
                weighting = compute_loss_weighting_for_sd3(weighting_scheme=args.weighting_scheme, sigmas=sigmas)
                loss = compute_flow_matching_loss(
                    noise_pred, target, weighting,
                    motion_loss_ratio=args.motion_sub_loss_ratio if args.motion_sub_loss else 0.0,
                )

                # Gather the losses across all processes for logging (if we use distributed training).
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
                    if (args.use_deepspeed or args.use_fsdp or accelerator.is_main_process) or accelerator.num_processes > 1:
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
                            # Store the UNet parameters temporarily and load the EMA parameters to perform inference.
                            ema_transformer3d.store(transformer3d.parameters())
                            ema_transformer3d.copy_to(transformer3d.parameters())
                        log_validation(
                            vae,
                            text_encoder,
                            tokenizer,
                            transformer3d,
                            args,
                            config,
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
                    # Store the UNet parameters temporarily and load the EMA parameters to perform inference.
                    ema_transformer3d.store(transformer3d.parameters())
                    ema_transformer3d.copy_to(transformer3d.parameters())
                log_validation(
                    vae,
                    text_encoder,
                    tokenizer,
                    transformer3d,
                    args,
                    config,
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

    if (args.use_deepspeed or args.use_fsdp or accelerator.is_main_process) or accelerator.num_processes > 1:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        save_path = save_checkpoint(accelerator, args, global_step)
        logger.info(f"Saved state to {save_path}")

    accelerator.end_training()


if __name__ == "__main__":
    main()
