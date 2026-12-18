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
import torchaudio
import transformers
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.state import AcceleratorState
from accelerate.utils import ProjectConfiguration, set_seed
from diffusers import DDIMScheduler, FlowMatchEulerDiscreteScheduler
from diffusers.optimization import get_scheduler
from diffusers.training_utils import (compute_density_for_timestep_sampling,
                                      compute_loss_weighting_for_sd3)
from diffusers.utils import check_min_version, deprecate, is_wandb_available
from diffusers.utils.torch_utils import is_compiled_module
from einops import rearrange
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
                             ImageVideoSampler, RandomSampler,
                             VideoSpeechDataset, crop_video_batch,
                             get_sample_transform, get_video_sample_length,
                             get_random_mask, get_video_sample_size, tile_batch,
                             to_pixel_values)
from videox_fun.models import (AutoencoderKLMOVAAudio, AutoencoderKLWan,
                               AutoTokenizer, MOVADualTowerConditionalBridge,
                               MOVAModel, UMT5EncoderModel,
                               WanAudioTransformer3DModel,
                               WanTransformer3DModel)
from videox_fun.pipeline import MOVAPipeline
from videox_fun.utils import (get_process_group_handlers, get_validation_scheduler,
                              finite_float, positive_float, positive_int,
                              preserve_validation_rng,
                              add_training_precision_args,
                              defer_checkpoint_cleanup, resume_from_checkpoint, save_checkpoint,
                              compute_flow_matching_loss,
                              DiscreteSampling, PauseAwareTqdm,
                              calculate_dimensions,
                              configure_gradient_checkpointing_save_on_cpu,
                              configure_training_precision,
                              create_network,
                              create_optimizer, get_image_latent,
                              get_image_to_video_latent,
                              initialize_training_seed, merge_lora,
                              save_videos_with_audio_grid,
                              unmerge_lora,
                              register_checkpoint_hooks, save_lora_weights,
                              save_sanity_check)

if is_wandb_available():
    import wandb

def basic_clean(text):
    """Clean text following MOVA pipeline convention."""
    import html

    import ftfy
    text = ftfy.fix_text(text)
    text = html.unescape(html.unescape(text))
    return text.strip()


def whitespace_clean(text):
    """Clean whitespace following MOVA pipeline convention."""
    import re
    text = re.sub(r"\s+", " ", text)
    text = text.strip()
    return text

# Will error if the minimal version of diffusers is not installed. Remove at your own risks.
check_min_version("0.18.0.dev0")

logger = get_logger(__name__, log_level="INFO")


@torch.no_grad()
def encode_prompt(prompt, tokenizer, text_encoder, max_length, device):
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    prompt = [whitespace_clean(basic_clean(text)) for text in prompt]
    prompt_ids = tokenizer(
        prompt, max_length=max_length, padding="max_length", truncation=True,
        add_special_tokens=True, return_tensors="pt",
    )
    input_ids = prompt_ids.input_ids.to(device)
    attention_mask = prompt_ids.attention_mask.to(device)
    prompt_embeds = text_encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
    seq_lens = prompt_ids.attention_mask.gt(0).sum(dim=1).tolist()
    prompt_embeds = torch.stack([
        torch.cat([embed[:length], embed.new_zeros(max_length - length, embed.size(1))])
        for embed, length in zip(prompt_embeds, seq_lens)
    ])
    return prompt_embeds, attention_mask


def log_validation(vae, audio_vae, text_encoder, tokenizer, transformer, transformer_2, transformer_audio, dual_tower_bridge, mova_model, network, args, accelerator, weight_dtype, global_step):
    try:
        # Unwrap models if needed
        if type(mova_model).__name__ == 'DistributedDataParallel':
            mova_model = accelerator.unwrap_model(mova_model)
            
        print(f"[Validation] boundary_type={args.boundary_type}, transformer={transformer is not None}, transformer_2={transformer_2 is not None}")

        # For boundary_type == "low" or "high", we need to load the missing transformer for validation
        temp_transformer = None
        temp_transformer_2 = None
        
        if args.boundary_type == "high" and transformer is None:
            # Load transformer (low noise) for validation
            print("Loading transformer (low noise) for validation...")
            temp_transformer = WanTransformer3DModel.from_pretrained(
                args.pretrained_model_name_or_path,
                subfolder="video_dit_2",
                low_cpu_mem_usage=True,
                torch_dtype=weight_dtype,
            ).to(accelerator.device)
            mova_model.set_module(temp_transformer, "transformer")
            print(f"[Validation] After loading: transformer device={temp_transformer.device}")
        elif args.boundary_type == "low" and transformer_2 is None:
            # Load transformer_2 (high noise) for validation
            print("Loading transformer_2 (high noise) for validation...")
            temp_transformer_2 = WanTransformer3DModel.from_pretrained(
                args.pretrained_model_name_or_path,
                subfolder="video_dit",
                low_cpu_mem_usage=True,
                torch_dtype=weight_dtype,
            ).to(accelerator.device)
            mova_model.set_module(temp_transformer_2, "transformer_2")
            print(f"[Validation] After loading: transformer_2 device={temp_transformer_2.device}")

        # Use the correct transformers for validation
        val_transformer = transformer if transformer is not None else temp_transformer
        val_transformer_2 = transformer_2 if transformer_2 is not None else temp_transformer_2
        
        with torch.no_grad(), torch.cuda.amp.autocast(dtype=weight_dtype), torch.cuda.device(device=accelerator.device):
            logger.info("Running validation... ")
            scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
                args.pretrained_model_name_or_path,
                subfolder="scheduler"
            )
            scheduler = get_validation_scheduler(scheduler, args.validation_flow_shift)
        
            pipeline = MOVAPipeline(
                vae=vae, 
                audio_vae=audio_vae,
                text_encoder=text_encoder,
                tokenizer=tokenizer,
                scheduler=scheduler,
                transformer=val_transformer,
                transformer_2=val_transformer_2,
                transformer_audio=transformer_audio,
                dual_tower_bridge=dual_tower_bridge,
                audio_vae_type="dac",
            )
            pipeline.mova_model = mova_model
            pipeline = pipeline.to(accelerator.device)

            if args.seed is None:
                generator = None
            else:
                rank_seed = args.seed + accelerator.process_index
                generator = torch.Generator(device=accelerator.device).manual_seed(rank_seed)
                logger.info(f"Rank {accelerator.process_index} using seed: {rank_seed}")

            for i in range(len(args.validation_prompts)):
                # I2V mode: load input image (MOVA only supports I2V)
                if args.validation_paths is None or i >= len(args.validation_paths):
                    raise ValueError(
                        f"MOVA only supports I2V (image-to-video). "
                        f"Please provide --validation_paths for each validation prompt. "
                        f"Missing path for prompt {i}: {args.validation_prompts[i]}"
                    )
                
                start_image = Image.open(args.validation_paths[i])
                width, height = start_image.width, start_image.height
                width, height = calculate_dimensions(args.video_sample_size * args.video_sample_size, width / height)
                
                logger.info(f"Running I2V validation with image: {args.validation_paths[i]} ({width}x{height})")
                
                output = pipeline(
                    prompt=args.validation_prompts[i],
                    image=start_image,
                    negative_prompt="色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指",
                    height=height,
                    width=width,
                    num_frames=args.validation_n_frames,
                    generator=generator,
                    num_inference_steps=args.validation_num_inference_steps,
                    guidance_scale=args.validation_guidance_scale,
                    boundary=args.boundary_ratio,
                )
                
                sample = output.videos
                audio = output.audio
                os.makedirs(os.path.join(args.output_dir, "sample"), exist_ok=True)
                save_videos_with_audio_grid(
                    sample,
                    audio,
                    os.path.join(
                        args.output_dir,
                        f"sample/sample-{global_step}-rank{accelerator.process_index}-image-{i}.mp4"
                    ),
                    fps=24,
                    audio_sample_rate=getattr(audio_vae.config, 'sample_rate', 24000),
                )

            del pipeline
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
            
            # Clean up temporarily loaded transformers for validation
            if temp_transformer is not None:
                print("Cleaning up temp_transformer (low noise) after validation...")
                temp_transformer.to('cpu')
                del temp_transformer
                temp_transformer = None
                mova_model.transformer = None
            if temp_transformer_2 is not None:
                print("Cleaning up temp_transformer_2 (high noise) after validation...")
                temp_transformer_2.to('cpu')
                del temp_transformer_2
                temp_transformer_2 = None
                mova_model.transformer_2 = None
            gc.collect()
            torch.cuda.empty_cache()
            vae.to(accelerator.device if not args.low_vram else "cpu", dtype=weight_dtype)
            audio_vae.to(accelerator.device if not args.low_vram else "cpu")
            mova_model.to(accelerator.device)
            if not args.enable_text_encoder_in_dataloader:
                text_encoder.to(accelerator.device if not args.low_vram else "cpu", dtype=weight_dtype)
    except Exception as e:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        print(f"Eval error on rank {accelerator.process_index} with info {e}")
        
        # Clean up temporarily loaded transformers on error
        try:
            if 'temp_transformer' in locals() and temp_transformer is not None:
                if hasattr(temp_transformer, 'device') and temp_transformer.device.type == 'cuda':
                    temp_transformer.to('cpu')
                del temp_transformer
                temp_transformer = None
                mova_model.transformer = None
            if 'temp_transformer_2' in locals() and temp_transformer_2 is not None:
                if hasattr(temp_transformer_2, 'device') and temp_transformer_2.device.type == 'cuda':
                    temp_transformer_2.to('cpu')
                del temp_transformer_2
                temp_transformer_2 = None
                mova_model.transformer_2 = None
        except:
            pass

        gc.collect()
        torch.cuda.empty_cache()
        vae.to(accelerator.device if not args.low_vram else "cpu", dtype=weight_dtype)
        audio_vae.to(accelerator.device if not args.low_vram else "cpu")
        mova_model.to(accelerator.device)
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
        "--rank",
        type=int,
        default=128,
        help=("The dimension of the LoRA update matrices."),
    )
    parser.add_argument(
        "--network_alpha",
        type=int,
        default=64,
        help=("The dimension of the LoRA update matrices."),
    )
    parser.add_argument(
        "--use_peft_lora", action="store_true", help="Whether or not to use peft lora."
    )
    parser.add_argument(
        "--train_text_encoder",
        action="store_true",
        help="Whether to train the text encoder. If set, the text encoder should be float32 precision.",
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
        "--keep_all_node_same_token_length",
        action="store_true",
        help="Reference of the length token.",
    )
    parser.add_argument(
        "--train_sampling_steps",
        type=int,
        default=1000,
        help="Run train_sampling_steps.",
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
        "--transformer_path",
        type=str,
        default=None,
        help=("If you want to load the weight from other transformers, input its path."),
    )
    parser.add_argument(
        "--transformer_high_path",
        type=str,
        default=None,
        help=("If you want to load the weight from other transformers for transformer_2 (high noise), input its path."),
    )
    parser.add_argument(
        "--vae_path",
        type=str,
        default=None,
        help=("If you want to load the weight from other vaes, input its path."),
    )
    parser.add_argument("--save_state", action="store_true", help="Whether or not to save state.")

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
        "--i2v_ratio",
        type=float,
        default=0.5,
        help=(
            'Ratio of I2V samples in training. 0.0 = pure T2V, 1.0 = pure I2V, '
            '0.5 = 50%% T2V + 50%% I2V (default).'
        ),
    )
    parser.add_argument(
        "--i2v_noise_scale",
        type=float,
        default=0.0,
        help=(
            'Noise scale for I2V first frame conditioning. '
            '0.0 means first frame is kept clean (default). '
            'Higher values add slight noise to the condition frame.'
        ),
    )
    parser.add_argument(
        '--boundary_ratio',
        type=float,
        default=0.9,
        help='Boundary ratio for switching between high-noise and low-noise DiT. Timesteps below this ratio use low-noise DiT.'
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
    parser.add_argument(
        "--lora_skip_name",
        type=str,
        default=None,
        help=("The module is not trained in loras. "),
    )
    parser.add_argument(
        "--target_name",
        type=str,
        default=None,
        help=("The module is trained in loras. "),
    )
    parser.add_argument(
        "--boundary_type",
        type=str,
        default="full",
        choices=["low", "high", "full"],
        help=(
            'Which DiT to train. "low" = only low-noise DiT, '
            '"high" = only high-noise DiT, "full" = both DiTs.'
        ),
    )
    parser.add_argument(
        "--train_components",
        type=str,
        default="all",
        help=(
            'Which components to train LoRA on. Comma-separated list of: '
            '"transformer", "transformer_2", "transformer_audio", "dual_tower_bridge", or "all". '
            'This affects which LoRA weights are saved during checkpointing.'
        ),
    )

    add_training_precision_args(parser)
    args = parser.parse_args()

    if args.use_ema:
        import warnings
        warnings.warn("--use_ema has no effect in this trainer.", stacklevel=2)
    if args.validation_n_frames is None:
        args.validation_n_frames = args.video_sample_n_frames

    configure_training_precision(args)
    configure_gradient_checkpointing_save_on_cpu(args.gradient_checkpointing_save_on_cpu)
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

    # For mixed precision training we cast all non-trainable weigths (vae, non-lora text_encoder and non-lora mova_model) to half-precision
    # as these weights are only used for inference, keeping weights in full precision is not required.
    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
        args.mixed_precision = accelerator.mixed_precision
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16
        args.mixed_precision = accelerator.mixed_precision

    # Load scheduler, tokenizer and models.
    noise_scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="scheduler"
    )

    # Get Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="tokenizer",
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
        text_encoder = UMT5EncoderModel.from_pretrained(
            args.pretrained_model_name_or_path,
            subfolder="text_encoder",
            low_cpu_mem_usage=True,
            torch_dtype=weight_dtype,
        )
        text_encoder = text_encoder.eval()
        # Get Vae
        vae = AutoencoderKLWan.from_pretrained(
            os.path.join(args.pretrained_model_name_or_path, "video_vae/diffusion_pytorch_model.safetensors")
        ).to(weight_dtype)
        vae.eval()
        audio_vae = AutoencoderKLMOVAAudio.from_pretrained(
            args.pretrained_model_name_or_path,
            subfolder="audio_vae",
            torch_dtype=torch.float32,
        )
        audio_vae.eval()
        
    # Get MOVA Model components
    # Load transformers based on boundary_type (similar to wan2.2 training)
    # Convention: transformer = low-noise (video_dit_2), transformer_2 = high-noise (video_dit)
    if args.boundary_type == "high" or args.boundary_type == "full":
        print("Loading Video DiT 2 (High Noise) with WanTransformer3DModel...")
        transformer_2 = WanTransformer3DModel.from_pretrained(
            args.pretrained_model_name_or_path,
            subfolder="video_dit",
            low_cpu_mem_usage=True,
            torch_dtype=weight_dtype,
        )
    else:
        transformer_2 = None
    
    if args.boundary_type == "low" or args.boundary_type == "full":
        print("Loading Video DiT (Low Noise) with WanTransformer3DModel...")
        transformer = WanTransformer3DModel.from_pretrained(
            args.pretrained_model_name_or_path,
            subfolder="video_dit_2",
            low_cpu_mem_usage=True,
            torch_dtype=weight_dtype,
        )
    else:
        transformer = None
    
    # Print which models are loaded
    if args.boundary_type == "low":
        print("Training mode: LOW-NOISE only (transformer loaded)")
    elif args.boundary_type == "high":
        print("Training mode: HIGH-NOISE only (transformer_2 loaded)")
    else:
        print("Training mode: FULL (both transformers loaded)")

    print("Loading Audio DiT with WanAudioTransformer3DModel...")
    transformer_audio = WanAudioTransformer3DModel.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="audio_dit",
        low_cpu_mem_usage=True,
        torch_dtype=weight_dtype,
    )

    print("Loading Dual Tower Bridge...")
    dual_tower_bridge = MOVADualTowerConditionalBridge.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="dual_tower_bridge",
        low_cpu_mem_usage=True,
        torch_dtype=weight_dtype,
    )

    # Build MOVAModel
    print("Building MOVAModel...")
    mova_model = MOVAModel(
        transformer=transformer,
        transformer_2=transformer_2,
        transformer_audio=transformer_audio,
        dual_tower_bridge=dual_tower_bridge,
    )
    mova_model = mova_model.to(weight_dtype)

    # Freeze vae and text_encoder and set models to trainable
    vae.requires_grad_(False)
    audio_vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    
    # Freeze all MOVAModel components first
    if transformer is not None:
        transformer.requires_grad_(False)
    if transformer_2 is not None:
        transformer_2.requires_grad_(False)
    transformer_audio.requires_grad_(False)
    dual_tower_bridge.requires_grad_(False)

    # Parse train_components BEFORE creating LoRA networks
    if args.train_components == "all":
        components_to_train = ["transformer", "transformer_2", "transformer_audio", "dual_tower_bridge"]
    else:
        components_to_train = [c.strip() for c in args.train_components.split(",")]
    
    if accelerator.is_main_process:
        accelerator.print(f"Training LoRA on components: {components_to_train}")

    # Create LoRA networks for each component based on components_to_train
    # Maps component name to (module, network) pairs
    networks = {}  # For non-peft LoRA: {"transformer": network_transformer, ...}
    peft_adapters = {}  # For peft LoRA: track which modules have adapters
    
    if args.use_peft_lora:
        from peft import (LoraConfig, get_peft_model_state_dict,
                          inject_adapter_in_model)
        lora_config = LoraConfig(r=args.rank, lora_alpha=args.network_alpha, target_modules=args.target_name.split(","))
        
        # Apply LoRA to each component in components_to_train
        if "transformer" in components_to_train and transformer is not None:
            transformer = inject_adapter_in_model(lora_config, transformer)
            mova_model.transformer = transformer
            peft_adapters["transformer"] = transformer
            if accelerator.is_main_process:
                accelerator.print("Added peft LoRA to transformer (low-noise)")
        
        if "transformer_2" in components_to_train and transformer_2 is not None:
            transformer_2 = inject_adapter_in_model(lora_config, transformer_2)
            mova_model.transformer_2 = transformer_2
            peft_adapters["transformer_2"] = transformer_2
            if accelerator.is_main_process:
                accelerator.print("Added peft LoRA to transformer_2 (high-noise)")
        
        if "transformer_audio" in components_to_train:
            transformer_audio = inject_adapter_in_model(lora_config, transformer_audio)
            mova_model.transformer_audio = transformer_audio
            peft_adapters["transformer_audio"] = transformer_audio
            if accelerator.is_main_process:
                accelerator.print("Added peft LoRA to transformer_audio")
        
        if "dual_tower_bridge" in components_to_train:
            dual_tower_bridge = inject_adapter_in_model(lora_config, dual_tower_bridge)
            mova_model.dual_tower_bridge = dual_tower_bridge
            peft_adapters["dual_tower_bridge"] = dual_tower_bridge
            if accelerator.is_main_process:
                accelerator.print("Added peft LoRA to dual_tower_bridge")
    else:
        # Create separate LoRA networks for each component using kohya-style LoRA
        # Note: create_network expects a model module, we pass each component separately
        
        if "transformer" in components_to_train and transformer is not None:
            network_transformer = create_network(
                1.0,
                args.rank,
                args.network_alpha,
                None,  # No text encoder for transformer
                transformer,
                neuron_dropout=None,
                target_name=args.target_name,
                skip_name=args.lora_skip_name,
            )
            network_transformer = network_transformer.to(weight_dtype)
            network_transformer.apply_to(None, transformer, False, True)
            networks["transformer"] = network_transformer
            if accelerator.is_main_process:
                accelerator.print("Created kohya LoRA network for transformer (low-noise)")
        
        if "transformer_2" in components_to_train and transformer_2 is not None:
            network_transformer_2 = create_network(
                1.0,
                args.rank,
                args.network_alpha,
                None,
                transformer_2,
                neuron_dropout=None,
                target_name=args.target_name,
                skip_name=args.lora_skip_name,
            )
            network_transformer_2 = network_transformer_2.to(weight_dtype)
            network_transformer_2.apply_to(None, transformer_2, False, True)
            networks["transformer_2"] = network_transformer_2
            if accelerator.is_main_process:
                accelerator.print("Created kohya LoRA network for transformer_2 (high-noise)")
        
        if "transformer_audio" in components_to_train:
            network_audio = create_network(
                1.0,
                args.rank,
                args.network_alpha,
                None,
                transformer_audio,
                neuron_dropout=None,
                target_name=args.target_name,
                skip_name=args.lora_skip_name,
            )
            network_audio = network_audio.to(weight_dtype)
            network_audio.apply_to(None, transformer_audio, False, True)
            networks["transformer_audio"] = network_audio
            if accelerator.is_main_process:
                accelerator.print("Created kohya LoRA network for transformer_audio")
        
        if "dual_tower_bridge" in components_to_train:
            network_bridge = create_network(
                1.0,
                args.rank,
                args.network_alpha,
                None,
                dual_tower_bridge,
                neuron_dropout=None,
                target_name=args.target_name,
                skip_name=args.lora_skip_name,
            )
            network_bridge = network_bridge.to(weight_dtype)
            network_bridge.apply_to(None, dual_tower_bridge, False, True)
            networks["dual_tower_bridge"] = network_bridge
            if accelerator.is_main_process:
                accelerator.print("Created kohya LoRA network for dual_tower_bridge")

    if args.transformer_path is not None:
        print(f"From checkpoint: {args.transformer_path}")
        if args.transformer_path.endswith("safetensors"):
            from safetensors.torch import load_file, safe_open
            state_dict = load_file(args.transformer_path)
        else:
            state_dict = torch.load(args.transformer_path, map_location="cpu")
        state_dict = state_dict["state_dict"] if "state_dict" in state_dict else state_dict

        if transformer is not None:
            m, u = transformer.load_state_dict(state_dict, strict=False)
    
    if args.transformer_high_path is not None:
        print(f"Loading transformer_2 (high noise) from checkpoint: {args.transformer_high_path}")
        if args.transformer_high_path.endswith("safetensors"):
            from safetensors.torch import load_file, safe_open
            state_dict = load_file(args.transformer_high_path)
        else:
            state_dict = torch.load(args.transformer_high_path, map_location="cpu")
        state_dict = state_dict["state_dict"] if "state_dict" in state_dict else state_dict
        
        if transformer_2 is not None:
            m, u = transformer_2.load_state_dict(state_dict, strict=False)
            print(f"transformer_2 (high noise) - missing keys: {len(m)}, unexpected keys: {len(u)}")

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
        assert len(u) == 0

    # Component name -> MOVAModel attribute name mapping
    component_to_attr = {
        "transformer": "transformer",
        "transformer_2": "transformer_2",
        "transformer_audio": "transformer_audio",
        "dual_tower_bridge": "dual_tower_bridge",
    }

    def save_component_adapters(model, state, directory):
        for name in components_to_train:
            prefix = component_to_attr.get(name, name) + "."
            if not args.use_peft_lora:
                prefix += "network."
            adapter = {
                key[len(prefix):]: value.float() if value.is_floating_point() else value
                for key, value in state.items()
                if key.startswith(prefix) and (not args.use_peft_lora or "lora" in key)
            }
            if adapter:
                metadata = {"format": "pt"}
                if args.use_peft_lora:
                    metadata["peft_lora_alpha"] = str(args.network_alpha)
                save_lora_weights(directory / name / "lora_diffusion_pytorch_model.safetensors",
                                  adapter, metadata=metadata)

    register_checkpoint_hooks(
        accelerator, args, sampler=lambda: batch_sampler.sampler, get_epoch=lambda: epoch,
        sharded=fsdp_stage != 0 or zero_stage == 3, is_lora=True, save_adapter_fn=save_component_adapters,
    )

    if args.gradient_checkpointing:
        mova_model.enable_gradient_checkpointing()
    
    if args.low_vram:
        mova_model.enable_model_offload()

    # Enable TF32 for faster training on Ampere GPUs,
    # cf https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices
    if args.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True

    if args.scale_lr:
        args.learning_rate = (
            args.learning_rate * args.gradient_accumulation_steps * args.train_batch_size * accelerator.num_processes
        )

    # Initialize the optimizer

    # Collect trainable parameters from all LoRA networks based on components_to_train
    if args.use_peft_lora:
        logging.info("Add peft parameters from all adapters")
        # Collect parameters from all peft adapters
        trainable_params = []
        for component_name in components_to_train:
            if component_name in peft_adapters:
                component_params = list(filter(lambda p: p.requires_grad, peft_adapters[component_name].parameters()))
                trainable_params.extend(component_params)
                logging.info(f"Added {len(component_params)} trainable params from {component_name}")
        trainable_params_optim = trainable_params
    else:
        logging.info("Add network parameters from all LoRA networks")
        # Collect parameters from all kohya-style LoRA networks
        trainable_params = []
        trainable_params_optim = []
        for component_name, network in networks.items():
            network_params = list(filter(lambda p: p.requires_grad, network.parameters()))
            trainable_params.extend(network_params)
            # Prepare optimizer params with different learning rates
            network_optim_params = network.prepare_optimizer_params(args.learning_rate / 2, args.learning_rate, args.learning_rate)
            trainable_params_optim.extend(network_optim_params)
            logging.info(f"Added {len(network_params)} trainable params from {component_name}")
        
        # If no networks were created, fallback to empty list
        if not trainable_params:
            logging.warning("No LoRA networks were created for training!")


    optimizer = create_optimizer(trainable_params_optim, args)

    # Get the training dataset
    sample_n_frames_bucket_interval = vae.config.temporal_compression_ratio
    
    if args.fix_sample_size is not None and args.enable_bucket:
        args.video_sample_size = max(max(args.fix_sample_size), args.video_sample_size)
        args.image_sample_size = max(max(args.fix_sample_size), args.image_sample_size)
        args.training_with_video_token_length = False
        args.random_hw_adapt = False

    # Get the dataset
    train_dataset = VideoSpeechDataset(
        args.train_data_meta, args.train_data_dir,
        video_sample_size=args.video_sample_size, video_sample_stride=args.video_sample_stride, video_sample_n_frames=args.video_sample_n_frames, 
        enable_bucket=args.enable_bucket, enable_inpaint=True, audio_sr=getattr(audio_vae.config, 'sample_rate', 24000),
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
                token_size=args.token_sample_size if args.training_with_video_token_length else None,
                random_hw_adapt=args.random_hw_adapt,
                fixed_size=args.fix_sample_size,
                random_crop=args.random_ratio_crop,
                crop_rng=rng,
                multiple=16 if args.fix_sample_size is not None else 64,
            )
            batch_video_length = get_video_sample_length(
                examples, batch_video_length, sample_n_frames_bucket_interval
            )

            new_examples                        = {"pixel_values": [], "audio": [], "mask": [], "clip_pixel_values": []}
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

                batch_audio_length = int(len(example["audio"]) / len(example["pixel_values"]) * batch_video_length)
                new_examples["audio"].append(example["audio"][:batch_audio_length])

                new_examples["mask"].append(get_random_mask(pixel_values.size(), image_start_only=True))
                clip_pixel_values = pixel_values[0].permute(1, 2, 0).contiguous()
                new_examples["clip_pixel_values"].append((clip_pixel_values * 0.5 + 0.5) * 255)

            new_examples["pixel_values"]      = torch.stack(new_examples["pixel_values"])
            new_examples["audio"]             = torch.stack(new_examples["audio"])
            new_examples["mask"]              = torch.stack(new_examples["mask"])
            new_examples["clip_pixel_values"] = torch.stack(new_examples["clip_pixel_values"])
            new_examples["mask_pixel_values"] = new_examples["pixel_values"] * (1 - new_examples["mask"])

            new_examples["fps"] = [example.get("fps", 24) for example in examples]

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
    if args.use_peft_lora:
        mova_model, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
            mova_model, optimizer, train_dataloader, lr_scheduler
        )
    else:
        # Attach each network to its component model (like transformer3d.network = network in ltx2)
        for component_name, network in networks.items():
            attr_name = component_to_attr[component_name]
            component_module = getattr(mova_model, attr_name)
            if component_module is not None:
                component_module.network = network
        mova_model = mova_model.to(dtype=weight_dtype)
        mova_model, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
            mova_model, optimizer, train_dataloader, lr_scheduler
        )
    
    if fsdp_stage != 0 or zero_stage != 0:
        from functools import partial

        from videox_fun.dist import set_multi_gpus_devices, shard_model
        shard_fn = partial(shard_model, device_id=accelerator.device, param_dtype=weight_dtype, module_to_wrapper=text_encoder.encoder.block)
        text_encoder = shard_fn(text_encoder)

    # Move text_encode and vae to gpu and cast to weight_dtype
    vae.to(accelerator.device if not args.low_vram else "cpu", dtype=weight_dtype)
    audio_vae.to(accelerator.device if not args.low_vram else "cpu")
    mova_model.to(accelerator.device)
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
    global_step, first_epoch = resume_from_checkpoint(accelerator, args, num_update_steps_per_epoch)

    def save_model(ckpt_file, unwrapped_nw):
        os.makedirs(args.output_dir, exist_ok=True)
        accelerator.print(f"\nsaving checkpoint: {ckpt_file}")
        if isinstance(unwrapped_nw, dict):
            from safetensors.torch import save_file
            save_file(unwrapped_nw, ckpt_file, metadata={"format": "pt"})
            return ckpt_file
        unwrapped_nw.save_weights(ckpt_file, weight_dtype, None)

    progress_bar = PauseAwareTqdm(
        range(0, args.max_train_steps),
        initial=global_step,
        desc="Steps",
        # Only show the progress bar once on each machine.
        disable=not accelerator.is_local_main_process,
    )

    if args.multi_stream:
        # create extra cuda streams to speedup vae computation
        vae_stream_1 = torch.cuda.Stream()
    else:
        vae_stream_1 = None

    # Calculate sampling range based on boundary_type (similar to wan2.2)
    boundary = args.boundary_ratio
    split_timesteps = args.train_sampling_steps * boundary
    differences = torch.abs(noise_scheduler.timesteps - split_timesteps)
    closest_index = torch.argmin(differences).item()
    
    if args.boundary_type == "high":
        # High noise model: sample from [0, boundary]
        start_num_idx = 0
        train_sampling_steps = closest_index
        print(f"Training HIGH-NOISE only (transformer_2): boundary={boundary}, sampling timesteps [0, {closest_index}]")
    elif args.boundary_type == "low":
        # Low noise model: sample from [boundary, max]
        start_num_idx = closest_index
        train_sampling_steps = args.train_sampling_steps - closest_index
        print(f"Training LOW-NOISE only (transformer): boundary={boundary}, sampling timesteps [{closest_index}, {args.train_sampling_steps}]")
    else:
        # Full: sample from all timesteps
        start_num_idx = 0
        train_sampling_steps = args.train_sampling_steps
        print(f"Training FULL: sampling all timesteps [0, {args.train_sampling_steps}]")
    
    idx_sampling = DiscreteSampling(train_sampling_steps, start_num_idx=start_num_idx, uniform_sampling=args.uniform_sampling)


    epoch = first_epoch
    if args.validation_before_training and global_step == 0 and args.validation_prompts:
        with progress_bar.paused(), preserve_validation_rng(accelerator.device):
            log_validation(
                vae, audio_vae, text_encoder, tokenizer, transformer, transformer_2, transformer_audio,
                dual_tower_bridge, mova_model, networks if not args.use_peft_lora else None, args,
                accelerator, weight_dtype, global_step,
            )
        accelerator.wait_for_everyone()

    for epoch in range(first_epoch, args.num_train_epochs):
        train_loss = 0.0
        batch_sampler.sampler.generator = torch.Generator().manual_seed(args.seed + epoch)
        for step, batch in enumerate(train_dataloader):
            # Data batch sanity check
            if accelerator.is_main_process and epoch == first_epoch and step == 0:
                save_sanity_check(batch, args.output_dir, global_step)

            with accelerator.accumulate(mova_model):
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
                audio = batch["audio"]
                fps = batch["fps"][0] if batch["fps"] else 24  # Use fps from dataset

                if args.low_vram:
                    torch.cuda.empty_cache()
                    vae.to(accelerator.device)
                    audio_vae.to(accelerator.device)
                    if not args.enable_text_encoder_in_dataloader:
                        text_encoder.to("cpu")

                # 50% probability: first frame only or first+last frame conditioning
                use_last_frame = random.random() < 0.5
                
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
                    
                    # Encode condition video to latent space using same batch encoding as latents
                    if use_last_frame:
                        # First + last frame conditioning
                        video_condition_pixel = torch.cat([
                            pixel_values[:, 0:1, :, :, :],  # First frame
                            torch.zeros_like(pixel_values[:, 1:-1, :, :, :]),  # Zeros for middle frames
                            pixel_values[:, -1:, :, :, :]  # Last frame
                        ], dim=1)
                    else:
                        # First frame only conditioning (last_image = None case)
                        video_condition_pixel = torch.cat([
                            pixel_values[:, 0:1, :, :, :],  # First frame
                            torch.zeros_like(pixel_values[:, 1:, :, :, :])  # Zeros for remaining frames
                        ], dim=1)
                    
                    latent_condition = _batch_encode_vae(video_condition_pixel)
                                                
                # wait for latents = vae.encode(pixel_values) to complete
                if vae_stream_1 is not None:
                    torch.cuda.current_stream().wait_stream(vae_stream_1)

                # Get latent dimensions from VAE output for later use
                bsz, _, latent_num_frames, latent_height, latent_width = latents.size()
                
                # Encode audio to latents
                with torch.no_grad():
                    audio_batch = audio.to(device=accelerator.device, dtype=torch.float32)
                    # audio_batch shape: [batch, channels, samples] or [batch, samples]
                    if audio_batch.ndim == 2:
                        audio_batch = audio_batch.unsqueeze(1)  # [batch, 1, samples]
                    
                    # Preprocess audio (padding to match hop_length) following official MOVA
                    audio_batch = audio_vae.preprocess(audio_batch, sample_rate=getattr(audio_vae.config, 'sample_rate', 24000))
                    
                    # Encode audio using audio_vae
                    # audio_latents_raw shape: [batch, latent_channels, latent_time]
                    audio_latents_raw = audio_vae.encode(audio_batch)[0].mode()

                if args.low_vram:
                    vae.to('cpu')
                    audio_vae.to('cpu')
                    torch.cuda.empty_cache()
                    if not args.enable_text_encoder_in_dataloader:
                        text_encoder.to(accelerator.device)

                if args.enable_text_encoder_in_dataloader:
                    prompt_embeds = batch["encoder_hidden_states"].to(latents.device)
                    prompt_attention_mask = batch["encoder_attention_mask"].to(latents.device)
                else:
                    prompt_embeds, prompt_attention_mask = encode_prompt(
                        batch["text"], tokenizer, text_encoder, args.tokenizer_max_length, latents.device,
                    )
                prompt_embeds = prompt_embeds.to(dtype=weight_dtype)

                if args.low_vram and not args.enable_text_encoder_in_dataloader:
                    text_encoder.to('cpu')
                    torch.cuda.empty_cache()

                noise = torch.randn(latents.size(), device=latents.device, generator=torch_rng, dtype=weight_dtype)
                audio_noise = torch.randn(audio_latents_raw.size(), device=latents.device, generator=torch_rng, dtype=weight_dtype)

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

                # ------------------ I2V Conditioning ------------------
                # Create mask following pipeline logic (prepare_latents method)
                # Supports both first-frame and last-frame conditioning
                temporal_compression_ratio = vae.config.temporal_compression_ratio
                num_pixel_frames = pixel_values.shape[1]
                
                # Build mask: frame dim is pixel, spatial dims are latent (same as pipeline)
                mask_pixel = torch.ones(
                    bsz, 1, num_pixel_frames, latent_height, latent_width,
                    device=latents.device, dtype=latents.dtype
                )
                
                if use_last_frame:
                    # First and last frame are condition (middle frames are 0)
                    mask_pixel[:, :, 1:-1, :, :] = 0
                else:
                    # Only first frame is condition
                    mask_pixel[:, :, 1:, :, :] = 0
                
                # Extract first frame mask and repeat (same as pipeline line 281-282)
                first_frame_mask = mask_pixel[:, :, 0:1, :, :]  # [B, 1, 1, H, W]
                first_frame_mask = torch.repeat_interleave(
                    first_frame_mask, dim=2, repeats=temporal_compression_ratio
                )  # [B, 1, 4, H, W]
                
                # Concatenate and reshape to latent temporal dim (same as pipeline line 283-285)
                mask_pixel = torch.cat([first_frame_mask, mask_pixel[:, :, 1:, :]], dim=2)
                # View: [B, 1, F_pixel+3, H, W] -> [B, num_latent_frames, 4, H_latent, W_latent]
                mask_lat_size = mask_pixel.view(
                    bsz, -1, temporal_compression_ratio, latent_height, latent_width
                )
                mask_lat_size = mask_lat_size.transpose(1, 2)  # [B, 4, F_latent, H, W]
                mask_lat_size = mask_lat_size.to(latent_condition.device)
                
                # Concatenate mask and condition latents
                # Result: [B, temporal_compression_ratio + C, F, H, W]
                conditioning_latents = torch.concat([mask_lat_size, latent_condition], dim=1)

                # ------------------ Video Latents ------------------
                # Add noise according to flow matching
                # zt = (1 - sigma) * x + sigma * noise
                sigmas = get_sigmas(timesteps, n_dim=latents.ndim, dtype=latents.dtype)
                noisy_latents = (1.0 - sigmas) * latents + sigmas * noise
                target = noise - latents
                
                # Pack: [noisy_latents + condition]
                # This matches inference: latents (noisy) + condition [mask, first_frame_latent]
                latent_model_input = torch.cat([noisy_latents, conditioning_latents], dim=1)
                
                # ------------------ Audio Latents ------------------
                # Add noise to audio latents for training (flow matching)
                audio_sigmas = get_sigmas(timesteps, n_dim=audio_latents_raw.ndim, dtype=audio_latents_raw.dtype)
                noisy_audio_latents = (1.0 - audio_sigmas) * audio_latents_raw + audio_sigmas * audio_noise
                audio_target = audio_noise - audio_latents_raw

                # -------- Forward --------
                # Predict the noise residual using MOVA model
                # Wan2.2 convention: transformer_2 = high-noise (large t), transformer = low-noise (small t)
                # For boundary_type == "low" or "high", we always use the loaded model
                # For boundary_type == "full", we switch based on timestep
                if args.boundary_type == "high":
                    use_low_noise_dit = False  # Always use transformer_2 (high noise)
                elif args.boundary_type == "low":
                    use_low_noise_dit = True   # Always use transformer (low noise)
                else:
                    # Full mode: switch based on timestep
                    boundary_timestep = args.boundary_ratio * noise_scheduler.config.num_train_timesteps
                    use_low_noise_dit = timesteps[0].item() < boundary_timestep  # small t = low noise = transformer
                
                with torch.cuda.amp.autocast(dtype=weight_dtype), torch.cuda.device(device=accelerator.device):
                    noise_pred_video, noise_pred_audio = mova_model(
                        visual_latents=latent_model_input,
                        audio_latents=noisy_audio_latents,
                        context=prompt_embeds,
                        timestep=timesteps,
                        audio_timestep=timesteps,
                        frame_rate=fps,
                        use_low_noise_dit=use_low_noise_dit,
                    )
                
                weighting = compute_loss_weighting_for_sd3(weighting_scheme=args.weighting_scheme, sigmas=sigmas)
                
                # Video loss
                video_loss = compute_flow_matching_loss(
                    noise_pred_video, target, weighting,
                    motion_loss_ratio=args.motion_sub_loss_ratio if args.motion_sub_loss else 0.0,
                )
                
                # Audio loss
                audio_weighting = compute_loss_weighting_for_sd3(weighting_scheme=args.weighting_scheme, sigmas=audio_sigmas)
                audio_loss = compute_flow_matching_loss(noise_pred_audio, audio_target, audio_weighting)
                
                # Combined video and audio loss
                loss = video_loss + 0.1 * audio_loss

                # Gather the losses across all processes for logging (if we use distributed training).
                avg_loss = accelerator.gather(loss.repeat(args.train_batch_size)).mean()
                train_loss += avg_loss.item() / args.gradient_accumulation_steps

                # Backpropagate
                # Ensure mova_model components are on the correct device before backward (for gradient checkpointing + offload)
                if args.low_vram:
                    if transformer is not None:
                        transformer.to(accelerator.device)
                    if transformer_2 is not None:
                        transformer_2.to(accelerator.device)
                    transformer_audio.to(accelerator.device)
                    dual_tower_bridge.to(accelerator.device)
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(trainable_params, args.max_grad_norm)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            # Checks if the accelerator has performed an optimization step behind the scenes
            if accelerator.sync_gradients:
                progress_bar.update(1)
                global_step += 1
                accelerator.log({"train_loss": train_loss}, step=global_step)
                train_loss = 0.0

                if global_step % args.checkpointing_steps == 0:
                    if (args.use_deepspeed or args.use_fsdp or accelerator.is_main_process) or (args.save_state and accelerator.num_processes > 1):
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
                            if not args.save_state:
                                if args.use_peft_lora:
                                    # Save peft adapter weights for each component separately
                                    for component_name in components_to_train:
                                        if component_name in peft_adapters:
                                            module = peft_adapters[component_name]
                                            safetensor_save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}-{component_name}.safetensors")
                                            network_state_dict = get_peft_model_state_dict(accelerator.unwrap_model(module))
                                            save_model(safetensor_save_path, network_state_dict)
                                            logger.info(f"Saved {component_name} safetensor to {safetensor_save_path}")
                                else:
                                    # Save each component's LoRA weights separately
                                    for component_name, network in networks.items():
                                        safetensor_save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}-{component_name}.safetensors")
                                        save_model(safetensor_save_path, accelerator.unwrap_model(network))
                                        logger.info(f"Saved {component_name} safetensor to {safetensor_save_path}")
                            else:
                                accelerator_save_path = save_checkpoint(accelerator, args, global_step)
                                logger.info(f"Saved state to {accelerator_save_path}")
                            gc.collect()
                            torch.cuda.empty_cache()
                            torch.cuda.ipc_collect()

                if args.validation_steps > 0 and args.validation_prompts is not None and global_step % args.validation_steps == 0:
                    with progress_bar.paused():
                        log_validation(
                            vae,
                            audio_vae,
                            text_encoder,
                            tokenizer,
                            transformer,
                            transformer_2,
                            transformer_audio,
                            dual_tower_bridge,
                            mova_model,
                            networks if not args.use_peft_lora else None,
                            args,
                            accelerator,
                            weight_dtype,
                            global_step,
                        )

            logs = {"step_loss": loss.detach().item(), "lr": lr_scheduler.get_last_lr()[0]}
            progress_bar.set_postfix(**logs)

            if global_step >= args.max_train_steps:
                break

        if args.validation_prompts is not None and epoch % args.validation_epochs == 0:
            with progress_bar.paused():
                log_validation(
                    vae,
                    audio_vae,
                    text_encoder,
                    tokenizer,
                    transformer,
                    transformer_2,
                    transformer_audio,
                    dual_tower_bridge,
                    mova_model,
                    networks if not args.use_peft_lora else None,
                    args,
                    accelerator,
                    weight_dtype,
                    global_step,
                )

    # Close the bar before the end-of-run checkpoint: tqdm keeps redrawing a live bar whenever
    # something else writes to the console. PauseAwareTqdm.close() rebases the closing line onto
    # the smoothed rate, so the worker warm-up and the first dataloader fetch do not dilute it.
    progress_bar.close()

    # Create the pipeline using the trained modules and save it.
    accelerator.wait_for_everyone()
    if (args.use_deepspeed or args.use_fsdp or accelerator.is_main_process) or (args.save_state and accelerator.num_processes > 1):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        if not args.save_state:
            if args.use_peft_lora:
                # Save peft adapter weights for each component separately
                for component_name in components_to_train:
                    if component_name in peft_adapters:
                        module = peft_adapters[component_name]
                        safetensor_save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}-{component_name}.safetensors")
                        network_state_dict = get_peft_model_state_dict(accelerator.unwrap_model(module))
                        save_model(safetensor_save_path, network_state_dict)
                        logger.info(f"Saved {component_name} safetensor to {safetensor_save_path}")
            else:
                # Save each component's LoRA weights separately
                for component_name, network in networks.items():
                    safetensor_save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}-{component_name}.safetensors")
                    save_model(safetensor_save_path, accelerator.unwrap_model(network))
                    logger.info(f"Saved {component_name} safetensor to {safetensor_save_path}")
        else:
            accelerator_save_path = save_checkpoint(accelerator, args, global_step)
            logger.info(f"Saved state to {accelerator_save_path}")

    accelerator.end_training()


if __name__ == "__main__":
    main()
