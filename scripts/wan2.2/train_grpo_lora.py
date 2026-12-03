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
import contextlib
import copy
import gc
from collections import Counter
import inspect
import logging
import math
import os
from pathlib import Path
import pickle
import re
import random
import shutil
import sys
import time

import accelerate
import diffusers
import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.checkpoint
import torchvision.transforms.functional as TF
import transformers
from accelerate import Accelerator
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
from packaging import version
from PIL import Image
from torch.utils.data import BatchSampler, RandomSampler
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms
from tqdm.auto import tqdm
from transformers import AutoTokenizer
from transformers.utils import ContextManagers

import datasets

current_file_path = os.path.abspath(__file__)
project_roots = [os.path.dirname(current_file_path), os.path.dirname(os.path.dirname(current_file_path)), os.path.dirname(os.path.dirname(os.path.dirname(current_file_path)))]
for project_root in project_roots:
    sys.path.insert(0, project_root) if project_root not in sys.path else None
from videox_fun.data.bucket_sampler import (ASPECT_RATIO_512,
                                            ASPECT_RATIO_RANDOM_CROP_512,
                                            ASPECT_RATIO_RANDOM_CROP_PROB,
                                            AspectRatioBatchImageVideoSampler,
                                            RandomSampler, get_closest_ratio)
from videox_fun.data.dataset_image_video import (ImageVideoDataset,
                                                 ImageVideoSampler, TextDataset,
                                                 get_random_mask)
from videox_fun.data.utils import VideoReader_contextmanager, get_video_reader_batch
from videox_fun.models import (AutoencoderKLWan, AutoencoderKLWan3_8, CLIPModel,
                               WanT5EncoderModel, Wan2_2Transformer3DModel)
from videox_fun.pipeline import Wan2_2I2VPipeline, Wan2_2Pipeline, Wan2_2TI2VPipeline
from videox_fun.utils import (DiscreteSampling, add_training_precision_args,
                              calculate_dimensions,
                              configure_gradient_checkpointing_save_on_cpu,
                              configure_training_precision,
                              convert_peft_lora_to_kohya_lora, create_network,
                              create_optimizer,
                              get_image_latent, get_image_to_video_latent,
                              initialize_training_seed,
                              latest_training_checkpoint, mean_over_action,
                              merge_lora, prune_lora_exports,
                              register_checkpoint_state, save_lora_weights,
                              save_videos_grid, sde_step_with_logprob,
                              unmerge_lora)

if is_wandb_available():
    import wandb


def filter_kwargs(cls, kwargs):
    import inspect
    sig = inspect.signature(cls.__init__)
    valid_params = set(sig.parameters.keys()) - {'self', 'cls'}
    filtered_kwargs = {k: v for k, v in kwargs.items() if k in valid_params}
    return filtered_kwargs


class DualTransformerWrapper:
    """Routes forward calls to low/high noise transformer based on timestep boundary."""
    def __init__(self, low_model, high_model, boundary, low_vram=False, device=None,
                 low_is_fsdp_prepared=False, high_is_fsdp_prepared=False):
        self.low_model = low_model
        self.high_model = high_model
        self.boundary = boundary
        self.num_train_timesteps = 1000
        self.low_vram = low_vram
        self._device = device
        self.config = low_model.config
        # Models wrapped by accelerator.prepare() manage their own device placement;
        # calling .to() on them triggers FSDP flat-param re-registration errors.
        self.low_is_fsdp_prepared = low_is_fsdp_prepared
        self.high_is_fsdp_prepared = high_is_fsdp_prepared

    def to(self, *args, **kwargs):
        self.low_model.to(*args, **kwargs)
        self.high_model.to(*args, **kwargs)
        if args and hasattr(args[0], 'type'):
            self._device = args[0]
        return self

    def eval(self):
        self.low_model.eval()
        self.high_model.eval()
        return self

    def train(self, mode=True):
        self.low_model.train(mode)
        self.high_model.train(mode)
        return self

    def __call__(self, x, context, t, seq_len, y=None, clip_fea=None, **kwargs):
        # TI2V passes per-token timesteps where condition frames carry t=0; taking
        # element 0 would misroute those calls to the low-noise expert. The max is
        # the scalar timestep of the step for both per-token and plain layouts.
        t_val = t.flatten().max().item()
        use_high = t_val >= self.boundary * self.num_train_timesteps
        if use_high:
            if self.low_vram:
                if not self.high_is_fsdp_prepared:
                    self.high_model.to(self._device)
                if not self.low_is_fsdp_prepared:
                    self.low_model.to("cpu")
                torch.cuda.empty_cache()
            model = self.high_model
        else:
            if self.low_vram:
                if not self.low_is_fsdp_prepared:
                    self.low_model.to(self._device)
                if not self.high_is_fsdp_prepared:
                    self.high_model.to("cpu")
                torch.cuda.empty_cache()
            model = self.low_model
        forward_kwargs = dict(x=x, context=context, t=t, seq_len=seq_len)
        if y is not None:
            forward_kwargs['y'] = y
        if clip_fea is not None:
            forward_kwargs['clip_fea'] = clip_fea
        return model(**forward_kwargs)


# GRPO helper classes and functions
class PerPromptStatTracker:
    def __init__(self, global_std=False, group_size=1):
        self.global_std = global_std
        self.group_size = group_size
        self.stats = {}
        self.history_prompts = set()

    def update(self, prompts, rewards, type='grpo'):
        prompts = np.array(prompts)
        rewards = np.array(rewards, dtype=np.float64)
        unique, counts = np.unique(prompts, return_counts=True)
        unique = unique[counts >= self.group_size]
        advantages = np.zeros_like(rewards)
        if not len(unique):
            return advantages
        if self.global_std:
            global_std = np.std(rewards[np.isin(prompts, unique)], axis=0, keepdims=True) + 1e-4
        for prompt in unique:
            prompt_rewards = rewards[prompts == prompt]
            if prompt not in self.stats:
                self.stats[prompt] = []
            self.stats[prompt].extend(prompt_rewards)
            self.history_prompts.add(hash(prompt))
        for prompt in unique:
            self.stats[prompt] = np.stack(self.stats[prompt])
            prompt_rewards = rewards[prompts == prompt]
            mean = np.mean(self.stats[prompt], axis=0, keepdims=True)
            if self.global_std:
                std = global_std
            else:
                std = np.std(self.stats[prompt], axis=0, keepdims=True) + 1e-4
            if type == 'grpo':
                advantages[prompts == prompt] = (prompt_rewards - mean) / std
        return advantages

    def get_stats(self):
        avg_group_size = sum(len(v) for v in self.stats.values()) / len(self.stats) if self.stats else 0
        history_prompts = len(self.history_prompts)
        return avg_group_size, history_prompts
    
    def clear(self):
        self.stats = {}
        # history_prompts is intentionally NOT reset: it is a cumulative count of
        # distinct prompts seen over training (reported as trained_prompt_num), not a
        # per-epoch stat. Only stats must be cleared so the next update starts fresh.


def calculate_zero_std_ratio(prompts, gathered_rewards):
    """Calculate the proportion of unique prompts whose reward standard deviation is zero."""
    prompt_array = np.array(prompts)
    unique_prompts, inverse_indices, counts = np.unique(
        prompt_array, return_inverse=True, return_counts=True
    )
    grouped_rewards = gathered_rewards['ori_avg'][np.argsort(inverse_indices)]
    split_indices = np.cumsum(counts)[:-1]
    reward_groups = np.split(grouped_rewards, split_indices)
    prompt_std_devs = np.array([np.std(group) for group in reward_groups])
    zero_std_count = np.count_nonzero(prompt_std_devs == 0)
    zero_std_ratio = zero_std_count / len(prompt_std_devs)
    return zero_std_ratio, prompt_std_devs.mean()


def retrieve_timesteps(scheduler, num_inference_steps=None, device=None, timesteps=None, sigmas=None, **kwargs):
    """Retrieve timesteps from scheduler."""
    if timesteps is not None and sigmas is not None:
        raise ValueError("Only one of `timesteps` or `sigmas` can be passed. Please choose one to set custom values")
    if timesteps is not None:
        accepts_timesteps = "timesteps" in set(inspect.signature(scheduler.set_timesteps).parameters.keys())
        if not accepts_timesteps:
            raise ValueError(
                f"The current scheduler class {scheduler.__class__}'s `set_timesteps` does not support custom"
                f" timestep schedules. Please check whether you are using the correct scheduler."
            )
        scheduler.set_timesteps(timesteps=timesteps, device=device, **kwargs)
        timesteps = scheduler.timesteps
        num_inference_steps = len(timesteps)
    elif sigmas is not None:
        accept_sigmas = "sigmas" in set(inspect.signature(scheduler.set_timesteps).parameters.keys())
        if not accept_sigmas:
            raise ValueError(
                f"The current scheduler class {scheduler.__class__}'s `set_timesteps` does not support custom"
                f" sigmas schedules. Please check whether you are using the correct scheduler."
            )
        scheduler.set_timesteps(sigmas=sigmas, device=device, **kwargs)
        timesteps = scheduler.timesteps
        num_inference_steps = len(timesteps)
    else:
        scheduler.set_timesteps(num_inference_steps, device=device, **kwargs)
        timesteps = scheduler.timesteps
    return timesteps, num_inference_steps


def _build_ti2v_timestep(mask, timestep, seq_len, batch_size, apply_cfg):
    """Build per-token timestep for TI2V mode.
    
    mask: [B, 1, F, H, W] where 1=generate, 0=condition
    timestep: [B] or [2B] (if apply_cfg) scalar timesteps
    batch_size: original batch size B (before CFG doubling)
    Returns: [B, seq_len] or [2B, seq_len] if apply_cfg
    """
    # When apply_cfg, timestep is already [2B] but mask is [B]; use first B elements
    ts_for_mask = timestep[:batch_size]
    # Downsample spatial dims by 2 (matching patch_size) and flatten
    temp_ts = (mask[:, 0, :, ::2, ::2] * ts_for_mask[:, None, None, None]).flatten(1)
    result = torch.cat([
        temp_ts,
        temp_ts.new_ones(batch_size, seq_len - temp_ts.size(1)) * ts_for_mask[:, None]
    ], dim=1)
    if apply_cfg:
        result = torch.cat([result, result], dim=0)
    return result


def _select_image_reward_frames(videos, sampling_strategy, frame_interval, num_reward_frames=3):
    """Select frames from videos [B, C, T, H, W] for image reward computation.

    Args:
        videos: [B, C, T, H, W] tensor of decoded video frames in [0, 1].
        sampling_strategy: 'random_mid', 'uniform_interval', or 'all'.
        frame_interval: interval for 'uniform_interval' strategy.
        num_reward_frames: number of frames for 'random_mid' (default 3: first + random mid + last).
    Returns:
        selected_videos: [B, C, T', H, W] tensor with selected frames.
    """
    num_frames = videos.size(2)
    if sampling_strategy == "all" or num_frames <= 1:
        return videos
    elif sampling_strategy == "first_frame":
        return videos[:, :, :1]
    elif sampling_strategy == "random_mid":
        n = max(1, min(num_reward_frames, num_frames))
        if n == 1:
            # Single frame: pick random
            idx = random.randint(0, num_frames - 1)
            return videos[:, :, idx:idx+1]
        elif n == 2 or num_frames == 2:
            # Two frames: first + last
            return torch.cat([videos[:, :, :1], videos[:, :, -1:]], dim=2)
        else:
            # N frames: first + (N-2) random middle + last
            mid_indices = random.sample(range(1, num_frames - 1), min(n - 2, num_frames - 2))
            mid_indices.sort()
            parts = [videos[:, :, :1]]
            for idx in mid_indices:
                parts.append(videos[:, :, idx:idx+1])
            parts.append(videos[:, :, -1:])
            return torch.cat(parts, dim=2)
    elif sampling_strategy == "uniform_interval":
        selected_indices = list(range(0, num_frames, frame_interval))
        if 0 not in selected_indices:
            selected_indices.insert(0, 0)
        if (num_frames - 1) not in selected_indices:
            selected_indices.append(num_frames - 1)
        selected_indices = sorted(set(selected_indices))
        return torch.cat([videos[:, :, idx:idx+1] for idx in selected_indices], dim=2)
    else:
        raise ValueError(f"Unknown frame sampling strategy: {sampling_strategy}")


@torch.no_grad()
def sample_with_cfg(
    model,
    vae,
    noise,
    prompt_embeds,
    neg_prompt_embeds=None,
    num_steps=25,
    cfg_scale=4.5,
    noise_scheduler=None,
    device='cuda',
    dtype=torch.float32,
    noise_level: float = 0.7,
    sde_window_size=0,
    sde_window_range=(0, 5),
    sde_type='sde',
    seq_len=None,
    train_mode="normal",
    inpaint_latents=None,
    clip_context=None,
    mask=None,
    ref_model=None,
    kl_reward=0.0,
    noise_generator=None,
    diffusion_clip=False,
    diffusion_clip_value=0.45,
):
    """Sample videos using CFG and collect latents/log_probs for GRPO training.

    noise_generator: rank-aware torch.Generator driving the rollout stochasticity, i.e. the
    SDE window start and the per-step variance noise. When it is None the previous behaviour
    is kept (draws from the process-global `random` / torch RNGs).
    """
    batch_size = noise.shape[0]
    latents = noise.clone().to(torch.float32)
    
    # TI2V: blend condition latents into initial noise
    if train_mode == "ti2v" and inpaint_latents is not None and mask is not None:
        latents = (1 - mask) * inpaint_latents + mask * latents
    
    timesteps, num_inference_steps = retrieve_timesteps(noise_scheduler, num_steps, device, sigmas=None, mu=1)
    
    if len(timesteps) < 2:
        raise ValueError("GRPO requires at least two inference timesteps")
    if sde_window_size > 0:
        lo = max(0, sde_window_range[0])
        hi = min(len(timesteps) - 1, sde_window_range[1])
        if lo >= hi:
            raise ValueError("The SDE window contains no stochastic transitions")
        sde_window_size = min(sde_window_size, hi - lo)
        start = torch.randint(lo, hi - sde_window_size + 1, (1,), generator=noise_generator, device=device)
        # Keep reference and policy forward calls in the same order on sharded ranks.
        if kl_reward > 0 and ref_model is not None and torch.distributed.is_initialized():
            torch.distributed.broadcast(start, src=0)
        start = start.item()
        sde_window = (start, start + sde_window_size)
    else:
        sde_window = (0, len(timesteps) - 1)

    all_latents   = []
    all_log_probs = []
    all_timesteps = []
    all_kls       = []

    apply_cfg = cfg_scale > 1.0
    
    sampling_bar = tqdm(
        enumerate(timesteps), total=len(timesteps), desc="Sampling",
        leave=False,
        disable=(torch.distributed.is_initialized() and torch.distributed.get_rank() != 0),
    )
    for i, t in sampling_bar:
        stochastic = sde_window[0] <= i < sde_window[1]
        if i == sde_window[0]:
            all_latents.append(latents.clone())
        
        timestep = t.expand(batch_size)
        
        if apply_cfg:
            latents_typed = latents.to(dtype)
            latent_model_input = torch.cat([latents_typed, latents_typed], dim=0)
            timestep_input = timestep.repeat(2)
            combined_prompt_embeds = neg_prompt_embeds + prompt_embeds
        else:
            latent_model_input = latents.to(dtype)
            timestep_input = timestep
            combined_prompt_embeds = prompt_embeds
        
        # Scale model input if scheduler supports it (consistent with pipeline)
        if hasattr(noise_scheduler, "scale_model_input"):
            latent_model_input = noise_scheduler.scale_model_input(latent_model_input, t)
        
        if train_mode == "ti2v":
            # TI2V: per-token timesteps, no y input (condition via mask blending)
            timestep_input = _build_ti2v_timestep(mask, timestep_input, seq_len, batch_size, apply_cfg)
            with torch.amp.autocast("cuda", dtype=dtype):
                model_out = model(
                    x=latent_model_input,
                    context=combined_prompt_embeds,
                    t=timestep_input,
                    seq_len=seq_len,
                )
        elif train_mode != "normal":
            # I2V/inpaint: concat [mask, mask_latents] as y
            if apply_cfg:
                combined_inpaint = torch.cat([inpaint_latents, inpaint_latents], dim=0) if inpaint_latents is not None else None
                combined_clip = torch.cat([clip_context, clip_context], dim=0) if clip_context is not None else None
            else:
                combined_inpaint = inpaint_latents
                combined_clip = clip_context
            with torch.amp.autocast("cuda", dtype=dtype):
                model_out = model(
                    x=latent_model_input,
                    context=combined_prompt_embeds,
                    t=timestep_input,
                    seq_len=seq_len,
                    y=combined_inpaint,
                    clip_fea=combined_clip,
                )
        else:
            with torch.amp.autocast("cuda", dtype=dtype):
                model_out = model(
                    x=latent_model_input,
                    context=combined_prompt_embeds,
                    t=timestep_input,
                    seq_len=seq_len,
                )
        
        if apply_cfg:
            neg_out = model_out[:batch_size]
            pos_out = model_out[batch_size:]
            noise_pred = neg_out.float() + cfg_scale * (pos_out.float() - neg_out.float())
        else:
            noise_pred = model_out.float()

        if not stochastic:
            dt = (noise_scheduler.sigmas[i + 1] - noise_scheduler.sigmas[i]).to(latents.device)
            latents = latents + dt * noise_pred
            if train_mode == 'ti2v' and inpaint_latents is not None and mask is not None:
                latents = (1 - mask) * inpaint_latents + mask * latents
            continue

        latents_ori = latents
        latents, log_prob, prev_latents_mean, std_dev_t, sqrt_dt = sde_step_with_logprob(
            noise_scheduler,
            noise_pred.float(),
            t.unsqueeze(0).repeat(batch_size),
            latents.float(),
            noise_level=noise_level,
            sde_type=sde_type,
            return_sqrt_dt=True,
            action_mask=mask if train_mode == "ti2v" else None,
            diffusion_clip=diffusion_clip,
            diffusion_clip_value=diffusion_clip_value,
            # Rank-aware noise for the transition actually taken. The training side later
            # re-evaluates log_prob of the *recorded* transition (prev_sample=next_latents),
            # so no matching draw is needed there and on-policy consistency is preserved.
            generator=noise_generator,
        )
        
        # TI2V: re-apply condition blending after SDE step
        if train_mode == "ti2v" and inpaint_latents is not None and mask is not None:
            latents = (1 - mask) * inpaint_latents + mask * latents

        # Compute per-step KL divergence using ref model for reward shaping
        if kl_reward > 0 and ref_model is not None:
            with torch.no_grad():
                if train_mode == "ti2v":
                    # timestep_input was already converted to the per-token layout above.
                    with torch.amp.autocast("cuda", dtype=dtype):
                        ref_model_out = ref_model(
                            x=latent_model_input,
                            context=combined_prompt_embeds,
                            t=timestep_input,
                            seq_len=seq_len,
                        )
                elif train_mode != "normal":
                    if apply_cfg:
                        ref_combined_inpaint = torch.cat([inpaint_latents, inpaint_latents], dim=0) if inpaint_latents is not None else None
                        ref_combined_clip = torch.cat([clip_context, clip_context], dim=0) if clip_context is not None else None
                    else:
                        ref_combined_inpaint = inpaint_latents
                        ref_combined_clip = clip_context
                    with torch.amp.autocast("cuda", dtype=dtype):
                        ref_model_out = ref_model(
                            x=latent_model_input,
                            context=combined_prompt_embeds,
                            t=timestep_input,
                            seq_len=seq_len,
                            y=ref_combined_inpaint,
                            clip_fea=ref_combined_clip,
                        )
                else:
                    with torch.amp.autocast("cuda", dtype=dtype):
                        ref_model_out = ref_model(
                            x=latent_model_input,
                            context=combined_prompt_embeds,
                            t=timestep_input,
                            seq_len=seq_len,
                        )

                if apply_cfg:
                    ref_neg_out = ref_model_out[:batch_size]
                    ref_pos_out = ref_model_out[batch_size:]
                    ref_noise_pred = ref_neg_out.float() + cfg_scale * (ref_pos_out.float() - ref_neg_out.float())
                else:
                    ref_noise_pred = ref_model_out.float()

                _, _, ref_prev_latents_mean, _, _ = sde_step_with_logprob(
                    noise_scheduler,
                    ref_noise_pred.float(),
                    t.unsqueeze(0).repeat(batch_size),
                    latents_ori.float(),
                    prev_sample=latents.float(),
                    noise_level=noise_level,
                    sde_type=sde_type,
                    return_sqrt_dt=True,
                    action_mask=mask if train_mode == "ti2v" else None,
                    diffusion_clip=diffusion_clip,
                    diffusion_clip_value=diffusion_clip_value,
                )
                squared_error = (prev_latents_mean - ref_prev_latents_mean).square()
                if sde_type != "cps":
                    squared_error = squared_error / (2 * (std_dev_t * sqrt_dt).square() + 1e-8)
                kl = mean_over_action(squared_error, mask if train_mode == "ti2v" else None)
                all_kls.append(kl)

        all_latents.append(latents.clone())
        all_log_probs.append(log_prob)
        all_timesteps.append(t)
    
    vae_device = next(vae.parameters()).device
    vae_was_on_cpu = (vae_device.type == 'cpu')
    if vae_was_on_cpu:
        # Move VAE to GPU for faster 3D video decode; will restore below.
        vae.to(device)
    videos = vae.decode(latents.to(device=device, dtype=vae.dtype)).sample
    videos = (videos / 2 + 0.5).clamp(0, 1).to(device)
    if vae_was_on_cpu:
        # Restore VAE to CPU to free GPU memory for subsequent training.
        vae.to("cpu")
        torch.cuda.empty_cache()
    return {
        "latents": latents.double(),
        "all_latents": all_latents,
        "all_log_probs": all_log_probs,
        "all_timesteps": all_timesteps,
        "all_kls": all_kls,
        "prompt_embeds": prompt_embeds,
        "negative_prompt_embeds": neg_prompt_embeds,
        "videos": videos,
    }


def compute_log_prob(
    model,
    vae,
    sample,
    step_idx,
    noise_scheduler,
    prompt_embeds,
    neg_prompt_embeds,
    cfg_scale=4.5,
    noise_level=0.7,
    dtype=torch.float32,
    ref_model=None,
    sde_type='sde',
    seq_len=None,
    train_mode="normal",
    inpaint_latents=None,
    clip_context=None,
    mask=None,
    diffusion_clip=False,
    diffusion_clip_value=0.45,
):
    """Compute log probability for GRPO training."""
    batch_size = sample["latents"].shape[0]
    latents = sample["latents"][:, step_idx]
    next_latents = sample["next_latents"][:, step_idx]
    timesteps = sample["timesteps"][:, step_idx]
    
    apply_cfg = cfg_scale > 1.0
    
    if apply_cfg:
        latents_typed = latents.to(dtype)
        latent_model_input = torch.cat([latents_typed, latents_typed], dim=0)
        timestep_input = timesteps.repeat(2)
        combined_prompt_embeds = neg_prompt_embeds + prompt_embeds
    else:
        latent_model_input = latents.to(dtype)
        timestep_input = timesteps
        combined_prompt_embeds = prompt_embeds
    
    # Scale model input if scheduler supports it (consistent with pipeline)
    if hasattr(noise_scheduler, "scale_model_input"):
        latent_model_input = noise_scheduler.scale_model_input(latent_model_input, timesteps[0])
    
    if train_mode == "ti2v":
        # TI2V: per-token timesteps, no y input (condition via mask blending)
        ti2v_timestep_input = _build_ti2v_timestep(mask, timestep_input, seq_len, batch_size, apply_cfg)
        with torch.amp.autocast("cuda", dtype=dtype):
            model_out = model(
                x=latent_model_input,
                context=combined_prompt_embeds,
                t=ti2v_timestep_input,
                seq_len=seq_len,
            )
    elif train_mode != "normal":
        # I2V/inpaint: concat [mask, mask_latents] as y
        if apply_cfg:
            combined_inpaint = torch.cat([inpaint_latents, inpaint_latents], dim=0) if inpaint_latents is not None else None
            combined_clip = torch.cat([clip_context, clip_context], dim=0) if clip_context is not None else None
        else:
            combined_inpaint = inpaint_latents
            combined_clip = clip_context
        with torch.amp.autocast("cuda", dtype=dtype):
            model_out = model(
                x=latent_model_input,
                context=combined_prompt_embeds,
                t=timestep_input,
                seq_len=seq_len,
                y=combined_inpaint,
                clip_fea=combined_clip,
            )
    else:
        with torch.amp.autocast("cuda", dtype=dtype):
            model_out = model(
                x=latent_model_input,
                context=combined_prompt_embeds,
                t=timestep_input,
                seq_len=seq_len,
            )
    
    if apply_cfg:
        neg_out = model_out[:batch_size]
        pos_out = model_out[batch_size:]
        noise_pred = neg_out.float() + cfg_scale * (pos_out.float() - neg_out.float())
    else:
        noise_pred = model_out.float()
    
    _, log_prob, prev_sample_mean, std_dev_t, sqrt_dt = sde_step_with_logprob(
        noise_scheduler,
        noise_pred.float(),
        timesteps,
        latents.float(),
        prev_sample=next_latents.float(),
        noise_level=noise_level,
        sde_type=sde_type,
        return_sqrt_dt=True,
        action_mask=mask if train_mode == "ti2v" else None,
        diffusion_clip=diffusion_clip,
        diffusion_clip_value=diffusion_clip_value,
    )
    
    ref_prev_sample_mean = None
    ref_sqrt_dt = None
    if ref_model is not None:
        with torch.no_grad():
            if train_mode == "ti2v":
                # TI2V: per-token timesteps, no y input
                ref_timestep_input = _build_ti2v_timestep(mask, timestep_input, seq_len, batch_size, apply_cfg)
                with torch.amp.autocast("cuda", dtype=dtype):
                    ref_model_out = ref_model(
                        x=latent_model_input,
                        context=combined_prompt_embeds,
                        t=ref_timestep_input,
                        seq_len=seq_len,
                    )
            elif train_mode != "normal":
                # I2V/inpaint: concat [mask, mask_latents] as y
                if apply_cfg:
                    ref_combined_inpaint = torch.cat([inpaint_latents, inpaint_latents], dim=0) if inpaint_latents is not None else None
                    ref_combined_clip = torch.cat([clip_context, clip_context], dim=0) if clip_context is not None else None
                else:
                    ref_combined_inpaint = inpaint_latents
                    ref_combined_clip = clip_context
                with torch.amp.autocast("cuda", dtype=dtype):
                    ref_model_out = ref_model(
                        x=latent_model_input,
                        context=combined_prompt_embeds,
                        t=timestep_input,
                        seq_len=seq_len,
                        y=ref_combined_inpaint,
                        clip_fea=ref_combined_clip,
                    )
            else:
                with torch.amp.autocast("cuda", dtype=dtype):
                    ref_model_out = ref_model(
                        x=latent_model_input,
                        context=combined_prompt_embeds,
                        t=timestep_input,
                        seq_len=seq_len,
                    )
            
            if apply_cfg:
                ref_neg_out = ref_model_out[:batch_size]
                ref_pos_out = ref_model_out[batch_size:]
                ref_noise_pred = ref_neg_out.float() + cfg_scale * (ref_pos_out.float() - ref_neg_out.float())
            else:
                ref_noise_pred = ref_model_out.float()
            
            _, _, ref_prev_sample_mean, _, ref_sqrt_dt = sde_step_with_logprob(
                noise_scheduler,
                ref_noise_pred.float(),
                timesteps,
                latents.float(),
                prev_sample=next_latents.float(),
                noise_level=noise_level,
                sde_type=sde_type,
                return_sqrt_dt=True,
                action_mask=mask if train_mode == "ti2v" else None,
                diffusion_clip=diffusion_clip,
                diffusion_clip_value=diffusion_clip_value,
            )
    
    return log_prob, prev_sample_mean, std_dev_t, sqrt_dt, ref_prev_sample_mean, ref_sqrt_dt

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

def resize_mask(mask, latent, process_first_frame_only=True):
    latent_size = latent.size()
    batch_size, channels, num_frames, height, width = mask.shape

    if process_first_frame_only:
        target_size = list(latent_size[2:])
        target_size[0] = 1
        first_frame_resized = F.interpolate(
            mask[:, :, 0:1, :, :],
            size=target_size,
            mode='trilinear',
            align_corners=False
        )
        
        target_size = list(latent_size[2:])
        target_size[0] = target_size[0] - 1
        if target_size[0] != 0:
            remaining_frames_resized = F.interpolate(
                mask[:, :, 1:, :, :],
                size=target_size,
                mode='trilinear',
                align_corners=False
            )
            resized_mask = torch.cat([first_frame_resized, remaining_frames_resized], dim=2)
        else:
            resized_mask = first_frame_resized
    else:
        target_size = list(latent_size[2:])
        resized_mask = F.interpolate(
            mask,
            size=target_size,
            mode='trilinear',
            align_corners=False
        )
    return resized_mask

# Will error if the minimal version of diffusers is not installed. Remove at your own risks.
check_min_version("0.18.0.dev0")

logger = get_logger(__name__, log_level="INFO")

def log_validation(vae, text_encoder, tokenizer, transformer3d, network, args, config, accelerator, weight_dtype, global_step, transformer3d_2=None):
    is_deepspeed = type(transformer3d).__name__ == 'DeepSpeedEngine'
    if is_deepspeed:
        origin_config = transformer3d.config
    try:
        if is_deepspeed:
            transformer3d.config = accelerator.unwrap_model(transformer3d).config
        with contextlib.ExitStack() as cleanup, torch.no_grad(), torch.amp.autocast(
            accelerator.device.type, dtype=weight_dtype, enabled=accelerator.native_amp
        ):
            for model in (transformer3d_2,):
                if type(model).__name__ == "DeepSpeedEngine":
                    cleanup.callback(setattr, model, "config", model.config)
                    model.config = accelerator.unwrap_model(model).config
            if args.low_vram:
                vae.to(accelerator.device, dtype=weight_dtype)
            logger.info("Running validation... ")
            scheduler = FlowMatchEulerDiscreteScheduler(
                **filter_kwargs(FlowMatchEulerDiscreteScheduler, OmegaConf.to_container(config['scheduler_kwargs']))
            )

            # For the 14B dual-expert model (boundary_type low/high), `transformer3d` is the
            # low noise model and `transformer3d_2` is the high noise model. Both must be passed
            # to the pipeline, otherwise a single (partially specialized) expert would be used
            # for ALL timesteps and the validation videos would look broken.
            _transformer_2 = None
            if transformer3d_2 is not None:
                _transformer_2 = accelerator.unwrap_model(transformer3d_2) if type(transformer3d_2).__name__ == 'DistributedDataParallel' else transformer3d_2

            if args.train_mode == "ti2v":
                _transformer = accelerator.unwrap_model(transformer3d) if type(transformer3d).__name__ == 'DistributedDataParallel' else transformer3d
                pipeline = Wan2_2TI2VPipeline(
                    vae=vae, 
                    text_encoder=text_encoder,
                    tokenizer=tokenizer,
                    transformer=_transformer,
                    transformer_2=_transformer_2,
                    scheduler=scheduler,
                )
            elif args.train_mode != "normal":
                _transformer = accelerator.unwrap_model(transformer3d) if type(transformer3d).__name__ == 'DistributedDataParallel' else transformer3d
                pipeline = Wan2_2I2VPipeline(
                    vae=vae, 
                    text_encoder=text_encoder,
                    tokenizer=tokenizer,
                    transformer=_transformer,
                    transformer_2=_transformer_2,
                    scheduler=scheduler,
                )
            else:
                pipeline = Wan2_2Pipeline(
                    vae=vae, 
                    text_encoder=text_encoder,
                    tokenizer=tokenizer,
                    transformer=accelerator.unwrap_model(transformer3d) if type(transformer3d).__name__ == 'DistributedDataParallel' else transformer3d,
                    transformer_2=_transformer_2,
                    scheduler=scheduler,
                )
            from accelerate import cpu_offload_with_hook

            offloaded = [
                name for name, module in pipeline.components.items()
                if isinstance(module, torch.nn.Module) and module is not vae and (
                    module is text_encoder and (args.low_vram or args.enable_text_encoder_in_dataloader)
                    or args.low_vram and args.boundary_type != "full" and module is (
                        _transformer_2 if args.boundary_type == "low" else transformer3d
                    )
                )
            ]
            if offloaded:
                pipeline._exclude_from_cpu_offload = [name for name in pipeline.components if name not in offloaded]
                for name in offloaded:
                    module, hook = cpu_offload_with_hook(getattr(pipeline, name), execution_device=accelerator.device)
                    cleanup.callback(hook.remove)
                    cleanup.callback(hook.offload)
                    handle = module.register_forward_hook(lambda *_, hook=hook: hook.offload())
                    cleanup.callback(handle.remove)

            if args.seed is None:
                generator = None
            else:
                rank_seed = args.seed + accelerator.process_index
                generator = torch.Generator(device=accelerator.device).manual_seed(rank_seed)
                logger.info(f"Rank {accelerator.process_index} using seed: {rank_seed}")

            for i in range(len(args.validation_prompts)):
                height, width = args.fix_sample_size or (args.video_sample_size,) * 2
                if args.train_mode != "normal":
                    if args.force_t2v:
                        validation_path = None
                    else:
                        validation_path = args.validation_paths[i]
                    start_image = None
                    if validation_path is not None:
                        validation_path = Path(args.train_data_dir or ".") / validation_path
                        if validation_path.suffix.lower() in {".mp4", ".avi", ".webm", ".mkv", ".mov"}:
                            with VideoReader_contextmanager(str(validation_path), num_threads=1) as reader:
                                start_image = Image.fromarray(get_video_reader_batch(reader, [0])[0]).convert("RGB")
                        else:
                            with Image.open(validation_path) as image:
                                start_image = image.convert("RGB")
                        width, height = calculate_dimensions(args.image_sample_size ** 2, start_image.width / start_image.height)
                    if args.fix_sample_size is not None or start_image is None:
                        height, width = args.fix_sample_size or (args.video_sample_size,) * 2
                    if start_image is not None:
                        start_image = [start_image]

                    video_length = int((args.video_sample_n_frames - 1) // vae.config.temporal_compression_ratio * vae.config.temporal_compression_ratio) + 1 if args.video_sample_n_frames != 1 else 1
                    input_video, input_video_mask, _ = get_image_to_video_latent(start_image, None, video_length=video_length, sample_size=[height, width])
                    sample = pipeline(
                        args.validation_prompts[i],
                        num_frames = video_length,
                        negative_prompt = "bad detailed",
                        height      = height,
                        width       = width,
                        generator   = generator,

                        video        = input_video,
                        mask_video   = input_video_mask,
                        num_inference_steps = 25,
                        guidance_scale      = 4.5,
                        boundary            = config['transformer_additional_kwargs'].get('boundary', 0.900),
                    ).videos

                    os.makedirs(os.path.join(args.output_dir, "sample"), exist_ok=True)
                    save_videos_grid(
                        sample, 
                        os.path.join(
                            args.output_dir, 
                            f"sample/sample-{global_step}-rank{accelerator.process_index}-image-{i}.mp4"
                        )
                    )
                else:
                    sample = pipeline(
                        args.validation_prompts[i],
                        num_frames = args.video_sample_n_frames,
                        negative_prompt = "bad detailed",
                        height      = height,
                        width       = width,
                        generator   = generator,
                        num_inference_steps = 25,
                        guidance_scale      = 4.5,
                        boundary            = config['transformer_additional_kwargs'].get('boundary', 0.900),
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
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
            vae.to(accelerator.device if not args.low_vram else "cpu", dtype=weight_dtype)
            transformer3d.to(accelerator.device)
            if not args.enable_text_encoder_in_dataloader:
                text_encoder.to(accelerator.device if not args.low_vram else "cpu", dtype=weight_dtype)
    except Exception as e:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        print(f"Eval error on rank {accelerator.process_index} with info {e}")
        vae.to(accelerator.device if not args.low_vram else "cpu", dtype=weight_dtype)
        transformer3d.to(accelerator.device)
        if not args.enable_text_encoder_in_dataloader:
            text_encoder.to(accelerator.device if not args.low_vram else "cpu", dtype=weight_dtype)
    finally:
        if is_deepspeed:
            transformer3d.config = origin_config

def linear_decay(initial_value, final_value, total_steps, current_step):
    if current_step >= total_steps:
        return final_value
    current_step = max(0, current_step)
    step_size = (final_value - initial_value) / total_steps
    current_value = initial_value + step_size * current_step
    return current_value

def generate_timestep_with_lognorm(low, high, shape, device="cpu", generator=None):
    u = torch.normal(mean=0.0, std=1.0, size=shape, device=device, generator=generator)
    t = 1 / (1 + torch.exp(-u)) * (high - low) + low
    return torch.clip(t.to(torch.int32), low, high - 1)

def parse_args():
    parser = argparse.ArgumentParser(description="Simple example of a training script.")
    parser.add_argument(
        "--input_perturbation", type=float, default=0, help="The scale of input perturbation. Recommended 0.1."
    )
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
        "--variant",
        type=str,
        default=None,
        help="Variant of the model files of the pretrained model identifier from huggingface.co/models, 'e.g.' fp16",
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
    parser.add_argument(
        "--max_train_samples",
        type=int,
        default=None,
        help=(
            "For debugging purposes or quicker training, truncate the number of training examples to this "
            "value if set."
        ),
    )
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
    parser.add_argument(
        "--cache_dir",
        type=str,
        default=None,
        help="The directory where the downloaded models and datasets will be stored.",
    )
    parser.add_argument("--seed", type=int, default=None, help="A seed for reproducible training.")
    parser.add_argument(
        "--random_flip",
        action="store_true",
        help="whether to randomly flip images horizontally",
    )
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
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="Whether or not to use gradient checkpointing to save memory at the expense of slower backward pass.",
    )
    parser.add_argument(
        "--gradient_checkpointing_save_on_cpu", action="store_true",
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
    parser.add_argument("--push_to_hub", action="store_true", help="Whether or not to push the model to the Hub.")
    parser.add_argument("--hub_token", type=str, default=None, help="The token to use to push to the Model Hub.")
    parser.add_argument(
        "--prediction_type",
        type=str,
        default=None,
        help="The prediction_type that shall be used for training. Choose between 'epsilon' or 'v_prediction' or leave `None`. If left to `None` the default prediction type of the scheduler: `noise_scheduler.config.prediciton_type` is chosen.",
    )
    parser.add_argument(
        "--hub_model_id",
        type=str,
        default=None,
        help="The name of the repository to keep in sync with the local `output_dir`.",
    )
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
    parser.add_argument("--noise_offset", type=float, default=0, help="The scale of noise offset.")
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
        "--snr_loss", action="store_true", help="Whether or not to use snr_loss."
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
        "--noise_share_in_frames", action="store_true", help="Whether enable noise share in frames."
    )
    parser.add_argument(
        "--noise_share_in_frames_ratio", type=float, default=0.5, help="Noise share ratio.",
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
        "--lora_high_path",
        type=str,
        default=None,
        help=("If you want to load a trained lora into the frozen high noise model, input its path."),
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
        "--boundary_type",
        type=str,
        default="low",
        help=(
            'The training boundary type for dual-Transformer architecture. '
            'Support `"low"` (train low-noise model), `"high"` (train high-noise model), '
            'and `"full"` (single model, e.g. 5B).'
        ),
    )
    parser.add_argument(
        "--train_mode",
        type=str,
        default="normal",
        help=(
            'The training mode. Support `"normal"` (T2V, default), '
            '`"i2v"` (Image-to-Video), and `"ti2v"` (Text-Image-to-Video).'
        ),
    )
    parser.add_argument(
        "--force_t2v",
        action="store_true",
        help=(
            'When `train_mode` is `"i2v"`/`"inpaint"` or `"ti2v"`, train as pure T2V while '
            'keeping the model architecture: I2V/inpaint receives an all-zero `y` condition, '
            'and TI2V skips mask blending / per-token timesteps entirely.'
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
    
    # GRPO specific arguments
    parser.add_argument(
        "--grpo_num_steps",
        type=int,
        default=20,
        help="Number of inference steps for GRPO sampling.",
    )
    parser.add_argument(
        "--grpo_cfg_scale",
        type=float,
        default=4.5,
        help="Classifier-free guidance scale for GRPO sampling.",
    )
    parser.add_argument(
        "--noise_level",
        type=float,
        default=1.2,
        help="Noise level for SDE sampling in GRPO.",
    )
    parser.add_argument(
        "--grpo_sde_type",
        type=str,
        default='sde',
        choices=['sde', 'cps'],
        help="SDE type for GRPO sampling. 'sde' for standard SDE, 'cps' for CPS method.",
    )
    parser.add_argument(
        "--diffusion_clip",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Truncated noise schedule (GenRL/flow_grpo): cap the per-step transition noise "
             "std (std_dev_t*sqrt(-dt)) at --diffusion_clip_value. Tames overshoot at high "
             "noise_level / high-noise steps. 0-effect when disabled.",
    )
    parser.add_argument(
        "--diffusion_clip_value",
        type=float,
        default=0.45,
        help="Max per-step transition noise std when --diffusion_clip is enabled.",
    )
    parser.add_argument(
        "--kl_reward",
        type=float,
        default=0.0,
        help="KL reward coefficient for reward shaping. Per-step KL divergence between learner and ref model "
             "is subtracted from rewards: adjusted_reward = reward - kl_reward * kl_per_step. "
             "0 means no KL reward shaping.",
    )
    parser.add_argument(
        "--same_latent",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="GRPO variance reduction: make every rollout of the same prompt start from an "
             "identical initial latent (seeded by epoch+prompt) instead of an independent draw, "
             "mirroring GenRL/flow_grpo same_latent.",
    )
    parser.add_argument(
        "--sde_window_size",
        type=int,
        default=2,
        help="SDE window size for GRPO training. 0 means use all steps.",
    )
    parser.add_argument(
        "--sde_window_range",
        nargs=2,
        type=int,
        default=[0, 10],
        help="SDE window range [start, end] for GRPO training.",
    )
    parser.add_argument(
        "--clip_range",
        type=float,
        default=1e-5,
        help="PPO clip range for GRPO training.",
    )
    parser.add_argument(
        "--adv_clip_max",
        type=float,
        default=5.0,
        help="Maximum value for advantage clipping.",
    )
    parser.add_argument(
        "--grpo_beta",
        type=float,
        default=0.0,
        help="KL divergence coefficient for GRPO. 0 means no KL regularization.",
    )
    parser.add_argument(
        "--per_prompt_stat_tracking",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Whether to use per-prompt statistics tracking for advantage normalization. "
             "Pass --no-per_prompt_stat_tracking to disable it (store_true with default=True "
             "could never be turned off from the command line).",
    )
    parser.add_argument(
        "--global_std",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Whether to use the batch-wide std for advantage normalization. Pass "
             "--no-global_std to get the Flow-GRPO per-group std instead.",
    )
    parser.add_argument(
        "--num_image_per_prompt",
        type=int,
        default=16,
        help="Number of images to generate per prompt for GRPO group comparison. "
             "train_batch_size must be divisible by this value.",
    )
    parser.add_argument(
        "--num_batches_per_epoch",
        type=int,
        default=16,
        help="Number of sampling batches to collect per epoch before training. "
             "All batches are sampled with the same model, then concatenated for advantage computation and training.",
    )
    parser.add_argument(
        "--reward_fn",
        type=str,
        default="VideoReward",
        help="Reward function to use for GRPO training. For multiple rewards, use comma-separated names like 'HPSReward,MPSReward'.",
    )
    parser.add_argument(
        "--reward_fn_kwargs",
        type=str,
        default=None,
        help="JSON string of kwargs for the reward function. For multiple rewards, use JSON dict like '{\"HPSReward\": {\"version\": \"v2.1\"}, \"MPSReward\": {}}'.",
    )
    parser.add_argument(
        "--multi_reward_weights",
        type=str,
        default=None,
        help="JSON string of weights for combining advantages from multiple rewards, e.g., '{\"HPSReward\": 0.5, \"MPSReward\": 0.5}'. If None, use equal weights.",
    )
    parser.add_argument(
        "--frame_sampling_strategy",
        type=str,
        default="random_mid",
        choices=["random_mid", "uniform_interval", "all", "first_frame"],
        help=(
            "Frame sampling strategy for image reward computation (ignored for video rewards). "
            "'random_mid' selects first, random middle, and last frame. "
            "'uniform_interval' samples frames at uniform intervals. "
            "'all' uses all frames without sampling."
        ),
    )
    parser.add_argument(
        "--frame_interval",
        type=int,
        default=4,
        help="Frame interval for 'uniform_interval' sampling strategy. Number of frames to skip between samples.",
    )
    parser.add_argument(
        "--num_reward_frames",
        type=int,
        default=3,
        help="Number of frames to select for 'random_mid' strategy. Always includes first and last frame, fills the rest with random middle frames. Min 1, default 3.",
    )

    add_training_precision_args(parser)
    args = parser.parse_args()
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
    if args.train_batch_size < 1:
        raise ValueError("--train_batch_size must be positive")
    if args.num_batches_per_epoch < 1 or args.gradient_accumulation_steps < 1:
        raise ValueError("GRPO accumulation and collection sizes must be positive")
    if args.num_image_per_prompt < 1:
        raise ValueError("--num_image_per_prompt must be positive")
    if not math.isfinite(args.noise_level) or args.noise_level <= 0:
        raise ValueError("--noise_level must be positive for GRPO")
    if args.grpo_sde_type == "cps" and args.noise_level >= 2:
        raise ValueError("--noise_level must be less than 2 for CPS")
    if args.diffusion_clip and (not math.isfinite(args.diffusion_clip_value) or args.diffusion_clip_value <= 0):
        raise ValueError("--diffusion_clip_value must be positive")
    if (args.train_mode != "normal" and not args.force_t2v and args.per_prompt_stat_tracking
            and args.num_image_per_prompt > 1
            and args.num_image_per_prompt % args.train_batch_size != 0
            and args.train_batch_size % args.num_image_per_prompt != 0):
        raise ValueError("--train_batch_size and --num_image_per_prompt must divide each other for consistent GRPO groups")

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

    import json
    import videox_fun.reward.reward_fn as reward_fn

    # Parse reward function names
    reward_fn_names = [name.strip() for name in args.reward_fn.split(',')]
    is_multi_reward = len(reward_fn_names) > 1

    # Parse kwargs for each reward function
    reward_fn_kwargs_all = {}
    if args.reward_fn_kwargs is not None:
        parsed_kwargs = json.loads(args.reward_fn_kwargs)
        if isinstance(parsed_kwargs, dict):
            # Check if it's a nested dict (multi-reward format) or flat dict (single reward)
            if is_multi_reward or any(name in parsed_kwargs for name in reward_fn_names):
                reward_fn_kwargs_all = parsed_kwargs
            else:
                # Single reward with flat kwargs
                reward_fn_kwargs_all = {reward_fn_names[0]: parsed_kwargs}
        else:
            reward_fn_kwargs_all = {reward_fn_names[0]: parsed_kwargs}

    # Parse weights for multi-reward advantage combination
    multi_reward_weights = {}
    if args.multi_reward_weights is not None:
        multi_reward_weights = json.loads(args.multi_reward_weights)
    # Normalize weights to sum to 1
    if is_multi_reward:
        if not multi_reward_weights:
            # Equal weights by default
            multi_reward_weights = {name: 1.0 / len(reward_fn_names) for name in reward_fn_names}
        else:
            total = sum(multi_reward_weights.values())
            multi_reward_weights = {name: multi_reward_weights.get(name, 0.0) / total for name in reward_fn_names}

    accelerator = Accelerator(
        # The GRPO update loop controls accumulation and scales each loss.
        gradient_accumulation_steps=1,
        mixed_precision=args.mixed_precision,
        log_with=args.report_to,
        project_config=accelerator_project_config,
    )

    deepspeed_plugin = accelerator.state.deepspeed_plugin if hasattr(accelerator.state, "deepspeed_plugin") else None
    fsdp_plugin = accelerator.state.fsdp_plugin if hasattr(accelerator.state, "fsdp_plugin") else None
    accelerator.videox_checkpoint_all_ranks = True
    if deepspeed_plugin is not None:
        deepspeed_plugin.deepspeed_config["gradient_accumulation_steps"] = 1
        if deepspeed_plugin.deepspeed_config.get("train_micro_batch_size_per_gpu", "auto") == "auto":
            deepspeed_plugin.deepspeed_config["train_micro_batch_size_per_gpu"] = args.train_batch_size
        if deepspeed_plugin.deepspeed_config.get("gradient_clipping", "auto") == "auto":
            deepspeed_plugin.deepspeed_config["gradient_clipping"] = args.max_grad_norm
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

    initialize_training_seed(args, accelerator)
    set_seed(args.seed)
    rank_seed = args.seed + accelerator.process_index
    rng = np.random.default_rng(rank_seed)
    torch_rng = torch.Generator(accelerator.device).manual_seed(rank_seed)
    sde_rng = torch.Generator(accelerator.device).manual_seed(rank_seed + 1_000_003)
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

    # When num_image_per_prompt == 1, per-prompt stat tracking is meaningless (no group to compare)
    if args.num_image_per_prompt == 1:
        args.per_prompt_stat_tracking = False
        logger.info(f"num_image_per_prompt=1, auto-disabling per_prompt_stat_tracking")
    else:
        logger.info(f"num_image_per_prompt={args.num_image_per_prompt})")

    # Initialize per-prompt stat tracker(s) for advantage normalization
    if is_multi_reward and args.per_prompt_stat_tracking:
        # Multi-reward: one tracker per reward. Each reward's advantage is computed
        # independently then combined by a weighted sum (GenRL weight_advantages mode).
        # The combined advantage is intentionally NOT re-normalized -- an extra per-prompt
        # renorm would silently override the configured multi_reward_weights ratio.
        stat_trackers = {
            fn_name: PerPromptStatTracker(global_std=args.global_std, group_size=args.num_image_per_prompt)
            for fn_name in reward_fn_names
        }
        stat_tracker = None  # single-reward tracker not used
        logger.info(f"Created {len(stat_trackers)} per-reward stat trackers")
    elif args.per_prompt_stat_tracking:
        # Single reward: one tracker
        stat_tracker = PerPromptStatTracker(global_std=args.global_std, group_size=args.num_image_per_prompt)
        stat_trackers = None
    else:
        stat_tracker = None
        stat_trackers = None

    if args.per_prompt_stat_tracking:
        global_batch_size = args.train_batch_size * accelerator.num_processes
        batches_per_group = args.num_image_per_prompt // math.gcd(args.num_image_per_prompt, global_batch_size)
        if args.num_batches_per_epoch % batches_per_group:
            raise ValueError(
                f"--num_batches_per_epoch must be a multiple of {batches_per_group} "
                "to keep each GRPO group in one collection round."
            )

    # Calculate number of train timesteps based on SDE window
    if args.sde_window_size > 0:
        num_train_timesteps = args.sde_window_size
    else:
        num_train_timesteps = args.grpo_num_steps - 1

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

    accelerator.wait_for_everyone()
    # In low_vram mode, keep reward model on CPU; load to GPU only when needed.
    reward_device = "cpu" if args.low_vram else accelerator.device

    # Initialize all reward functions
    loss_fns = {}
    for fn_name in reward_fn_names:
        fn_kwargs = reward_fn_kwargs_all.get(fn_name, {})
        logger.info(f"Loading reward function: {fn_name} with kwargs: {fn_kwargs}")
        loss_fns[fn_name] = getattr(reward_fn, "VideoAlignReward" if fn_name == "VideoReward" else fn_name)(device=reward_device, dtype=weight_dtype, **fn_kwargs)

    if is_multi_reward:
        logger.info(f"Multi-reward enabled with {len(reward_fn_names)} rewards: {reward_fn_names}")
        logger.info(f"Advantage combination weights: {multi_reward_weights}")
    else:
        logger.info(f"Single reward function: {reward_fn_names[0]}")

    # For backward compatibility, keep loss_fn as the first reward function
    loss_fn = loss_fns[reward_fn_names[0]]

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
    # To unify the LoRA training for the 5/14B (including the high and low noise model),
    # the script contains numerous transformer3d variables.
    # `transformer3d` refers to the (sub)model currently being trained.
    # `low_transformer3d` is an instance of the 14B low noise model.
    # `high_transformer3d` is an instance of the 14B high noise model.
    sub_path = config['transformer_additional_kwargs'].get('transformer_low_noise_model_subpath', 'transformer')
    if args.boundary_type != "full":
        # 14B
        sub_path_2 = config['transformer_additional_kwargs'].get('transformer_high_noise_model_subpath', 'transformer')
        low_transformer3d = Wan2_2Transformer3DModel.from_pretrained(
            os.path.join(args.pretrained_model_name_or_path, sub_path),
            transformer_additional_kwargs=OmegaConf.to_container(config['transformer_additional_kwargs']),
            low_cpu_mem_usage=True
        ).to(weight_dtype)
        high_transformer3d = Wan2_2Transformer3DModel.from_pretrained(
            os.path.join(args.pretrained_model_name_or_path, sub_path_2),
            transformer_additional_kwargs=OmegaConf.to_container(config['transformer_additional_kwargs']),
            low_cpu_mem_usage=True
        ).to(weight_dtype)
    else:
        # 5B
        transformer3d = Wan2_2Transformer3DModel.from_pretrained(
            os.path.join(args.pretrained_model_name_or_path, sub_path),
            transformer_additional_kwargs=OmegaConf.to_container(config['transformer_additional_kwargs']),
            low_cpu_mem_usage=True
        ).to(weight_dtype)

    # Determine if the model is 5B by checking the transformer config's dim field.
    # dim == 3072 → 5B model; dim == 5120 → 14B model.
    with open(os.path.join(args.pretrained_model_name_or_path, sub_path, "config.json")) as f:
        _transformer_config = json.load(f)
    is_5b = _transformer_config.get("dim") == 3072

    # Freeze vae and text_encoder and set transformer3d to trainable
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    if args.boundary_type != "full":
        low_transformer3d.requires_grad_(False)
        high_transformer3d.requires_grad_(False)
        if args.boundary_type == "low":
            transformer3d = low_transformer3d
        else:
            transformer3d = high_transformer3d
    else:
        transformer3d.requires_grad_(False)
    reference_transformer3d = None
    if args.transformer_path is not None and (args.grpo_beta > 0 or args.kl_reward > 0):
        reference_sub_path = sub_path_2 if args.boundary_type == "high" else sub_path
        with ContextManagers(deepspeed_zero_init_disabled_context_manager()):
            reference_transformer3d = Wan2_2Transformer3DModel.from_pretrained(
                os.path.join(args.pretrained_model_name_or_path, reference_sub_path),
                transformer_additional_kwargs=OmegaConf.to_container(config['transformer_additional_kwargs']),
                low_cpu_mem_usage=True,
            ).to(weight_dtype)
        reference_transformer3d.requires_grad_(False)
        reference_transformer3d.eval()

    # Lora will work with this...
    if args.use_peft_lora:
        from peft import (LoraConfig, get_peft_model_state_dict,
                          inject_adapter_in_model)
        lora_config = LoraConfig(r=args.rank, lora_alpha=args.network_alpha, target_modules=args.target_name.split(","))
        transformer3d = inject_adapter_in_model(lora_config, transformer3d)

        network = None
    else:
        network = create_network(
            1.0,
            args.rank,
            args.network_alpha,
            text_encoder,
            transformer3d,
            neuron_dropout=None,
            target_name=args.target_name,
            skip_name=args.lora_skip_name,
        )
        network = network.to(weight_dtype)
        network.apply_to(text_encoder, transformer3d, args.train_text_encoder and not args.training_with_video_token_length, True)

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
        assert len(u) == 0

    # Load a trained lora into the frozen high noise model so low expert rollouts match deployment.
    if args.lora_high_path is not None:
        assert args.boundary_type == "low", "--lora_high_path loads the frozen high noise model, use it with --boundary_type=low."
        assert not args.use_peft_lora, "--lora_high_path only supports the network lora path, drop --use_peft_lora."
        print(f"From high lora: {args.lora_high_path}")
        network_high = create_network(
            1.0,
            args.rank,
            args.network_alpha,
            text_encoder,
            high_transformer3d,
            neuron_dropout=None,
            target_name=args.target_name,
            skip_name=args.lora_skip_name,
        )
        network_high = network_high.to(weight_dtype)
        network_high.apply_to(text_encoder, high_transformer3d, False, True)

        m, u = network_high.load_weights(args.lora_high_path)
        print(f"missing keys: {len(m)}, unexpected keys: {len(u)}")
        network_high.requires_grad_(False)
        high_transformer3d.requires_grad_(False)
        high_transformer3d.network = network_high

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

    rng_state = {"seed": args.seed, "data": rng.bit_generator.state, "index": index_rng.bit_generator.state}
    # Accelerate 0.16.0 provides customized saving hooks.
    if version.parse(accelerate.__version__) >= version.parse("0.16.0"):
        # create custom saving & loading hooks so accelerator.save_state serializes in a nice format
        if fsdp_stage != 0 or zero_stage == 3:
            def save_model_hook(models, weights, output_dir):
                accelerate_state_dict = accelerator.get_lora_state_dict(models[-1])
                if accelerator.is_main_process:
                    safetensor_save_path = os.path.join(output_dir, "lora_diffusion_pytorch_model.safetensors")
                    metadata = {"format": "pt"}
                    if args.use_peft_lora:
                        lora_model = accelerator.unwrap_model(models[-1])
                        network_state_dict = get_peft_model_state_dict(lora_model, accelerate_state_dict)
                        network_state_dict = {key: value.detach().cpu().contiguous().clone() for key, value in network_state_dict.items()}
                        alpha = lora_model.peft_config["default"].lora_alpha
                        metadata["peft_lora_alpha"] = str(alpha)
                        network_state_dict_kohya = convert_peft_lora_to_kohya_lora(network_state_dict, alpha=alpha)
                        safetensor_kohya_format_save_path = os.path.join(output_dir, "lora_diffusion_pytorch_model_compatible_with_comfyui.safetensors")
                        save_model(safetensor_kohya_format_save_path, network_state_dict_kohya)
                    else:
                        network_state_dict = {}
                        for key in accelerate_state_dict:
                            if "network." in key:
                                network_state_dict[key.split("network.", 1)[1]] = accelerate_state_dict[key].detach().cpu().contiguous().clone()
                    save_model(safetensor_save_path, network_state_dict, metadata=metadata)

                    with open(os.path.join(output_dir, "sampler_pos_start.pkl"), 'wb') as file:
                        position = 0 if resume_epoch != epoch else batch_sampler.sampler._pos_start
                        pickle.dump([position, resume_epoch], file)
                        pickle.dump({"consumed_batches": resume_batch, "buckets": resume_buckets}, file)
                rng_state.update(seed=args.seed, data=rng.bit_generator.state, index=index_rng.bit_generator.state)

            def load_model_hook(models, input_dir):
                pkl_path = os.path.join(input_dir, "sampler_pos_start.pkl")
                if os.path.exists(pkl_path):
                    with open(pkl_path, 'rb') as file:
                        loaded_number, _ = pickle.load(file)
                        batch_sampler.sampler._pos_start = max(loaded_number - args.dataloader_num_workers * accelerator.num_processes * 2, 0)
                    print(f"Load pkl from {pkl_path}. Get loaded_number = {loaded_number}.")

        else:
            def save_model_hook(models, weights, output_dir):
                accelerate_state_dict = accelerator.get_lora_state_dict(models[-1])
                if accelerator.is_main_process:
                    safetensor_save_path = os.path.join(output_dir, "lora_diffusion_pytorch_model.safetensors")
                    metadata = {"format": "pt"}
                    if args.use_peft_lora:
                        lora_model = accelerator.unwrap_model(models[-1])
                        network_state_dict = get_peft_model_state_dict(lora_model, accelerate_state_dict)
                        network_state_dict = {key: value.detach().cpu().contiguous().clone() for key, value in network_state_dict.items()}
                        alpha = lora_model.peft_config["default"].lora_alpha
                        metadata["peft_lora_alpha"] = str(alpha)
                        network_state_dict_kohya = convert_peft_lora_to_kohya_lora(network_state_dict, alpha=alpha)
                        safetensor_kohya_format_save_path = os.path.join(output_dir, "lora_diffusion_pytorch_model_compatible_with_comfyui.safetensors")
                        save_model(safetensor_kohya_format_save_path, network_state_dict_kohya)
                    else:
                        network_state_dict = {}
                        for key in accelerate_state_dict:
                            if "network." in key:
                                network_state_dict[key.split("network.", 1)[1]] = accelerate_state_dict[key].detach().cpu().contiguous().clone()
                    save_model(safetensor_save_path, network_state_dict, metadata=metadata)

                    with open(os.path.join(output_dir, "sampler_pos_start.pkl"), 'wb') as file:
                        position = 0 if resume_epoch != epoch else batch_sampler.sampler._pos_start
                        pickle.dump([position, resume_epoch], file)
                        pickle.dump({"consumed_batches": resume_batch, "buckets": resume_buckets}, file)
                if accelerator.distributed_type.name in ("NO", "MULTI_CPU", "MULTI_GPU"):
                    for _ in range(len(weights)):
                        weights.pop()
                rng_state.update(seed=args.seed, data=rng.bit_generator.state, index=index_rng.bit_generator.state)

            def load_model_hook(models, input_dir):
                pkl_path = os.path.join(input_dir, "sampler_pos_start.pkl")
                if os.path.exists(pkl_path):
                    with open(pkl_path, 'rb') as file:
                        loaded_number, _ = pickle.load(file)
                        batch_sampler.sampler._pos_start = max(loaded_number - args.dataloader_num_workers * accelerator.num_processes * 2, 0)
                    print(f"Load pkl from {pkl_path}. Get loaded_number = {loaded_number}.")

        accelerator.register_save_state_pre_hook(save_model_hook)
        accelerator.register_load_state_pre_hook(load_model_hook)

    register_checkpoint_state(accelerator, {"latents": torch_rng, "sde": sde_rng}, rng_state)

    if args.gradient_checkpointing:
        transformer3d.enable_gradient_checkpointing()
        # When training the high noise model, the low noise transformer is also in the computation graph.
        if args.boundary_type == "high":
            low_transformer3d.enable_gradient_checkpointing()

    # Enable TF32 for faster training on Ampere GPUs,
    # cf https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices
    if args.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True

    if args.scale_lr:
        args.learning_rate = (
            args.learning_rate * args.gradient_accumulation_steps * args.train_batch_size * accelerator.num_processes
        )

    # Initialize the optimizer

    if args.use_peft_lora:
        logging.info("Add peft parameters")
        trainable_params = list(filter(lambda p: p.requires_grad, transformer3d.parameters()))
        trainable_params_optim = list(filter(lambda p: p.requires_grad, transformer3d.parameters()))
    else:
        logging.info("Add network parameters")
        trainable_params = list(filter(lambda p: p.requires_grad, network.parameters()))
        trainable_params_optim = network.prepare_optimizer_params(args.learning_rate / 2, args.learning_rate, args.learning_rate)

    optimizer = create_optimizer(trainable_params_optim, args)

    # Get the training dataset
    sample_n_frames_bucket_interval = vae.config.temporal_compression_ratio
    spatial_compression_ratio = vae.config.spatial_compression_ratio
    
    if args.fix_sample_size is not None and args.enable_bucket:
        args.video_sample_size = max(max(args.fix_sample_size), args.video_sample_size)
        args.image_sample_size = max(max(args.fix_sample_size), args.image_sample_size)
        args.training_with_video_token_length = False
        args.random_hw_adapt = False

    # Get the dataset
    # For pure T2V ("normal") and --force_t2v, GRPO only needs prompts: rollouts are
    # generated from noise and scored by the reward model, so no real media is loaded.
    # This mirrors scripts/z_image/train_grpo_lora.py (TextDataset). I2V/inpaint that is
    # NOT forced to T2V still uses ImageVideoDataset for the conditioning frames/masks.
    # NOTE: in text-only mode --train_data_meta must be a JSON array of {"text": ...}.
    text_only = (args.train_mode == "normal") or args.force_t2v
    # GRPO requires all k_repeat copies of the same prompt to share identical
    # text for fair group advantage comparison.  The default text_drop_ratio=0.1
    # randomly replaces text with '' which splits one group into two and reduces
    if text_only:
        train_dataset = TextDataset(
            args.train_data_meta,
            text_drop_ratio=0.0,
        )
        group_epoch = torch.zeros((), dtype=torch.int64).share_memory_()
    else:
        train_dataset = ImageVideoDataset(
            args.train_data_meta, args.train_data_dir,
            video_sample_size=args.video_sample_size, video_sample_stride=args.video_sample_stride, video_sample_n_frames=args.video_sample_n_frames, 
            video_repeat=args.video_repeat, 
            image_sample_size=args.image_sample_size,
            enable_bucket=args.enable_bucket, 
            enable_inpaint=args.train_mode != "normal",
            inpaint_image_start_only=True,
            video_sample_seed=args.seed,
            text_drop_ratio=0.0,
        )
        group_epoch = train_dataset.video_sample_epoch

    if args.max_train_samples is not None:
        if args.max_train_samples < 1:
            raise ValueError('--max_train_samples must be positive')
        train_dataset.dataset = train_dataset.dataset[:args.max_train_samples]
        train_dataset.length = len(train_dataset.dataset)

    def worker_init_fn(worker_id):
        worker_seed = ((args.seed + accelerator.process_index) * 256 + worker_id) % (2**32)
        print(f"worker_init_fn with {worker_seed}")
        np.random.seed(worker_seed)
        random.seed(worker_seed)
    
    if text_only:
        # Prompt-only pipeline (pure T2V / --force_t2v): the batch carries just text
        # (and optionally pre-computed text-encoder states). Latent shape is derived
        # from args inside the training loop, so no bucket / aspect-ratio logic is needed.
        def collate_fn(examples):
            new_examples = {}
            new_examples["text"] = [example["text"] for example in examples]
            new_examples["idx"] = [example["idx"] for example in examples]

            # Encode prompts when enable_text_encoder_in_dataloader=True
            if args.enable_text_encoder_in_dataloader:
                prompt_ids = tokenizer(
                    new_examples['text'], 
                    max_length=args.tokenizer_max_length, 
                    padding="max_length", 
                    add_special_tokens=True, 
                    truncation=True, 
                    return_tensors="pt"
                )
                text_input_ids = prompt_ids.input_ids
                prompt_attention_mask = prompt_ids.attention_mask

                seq_lens = prompt_attention_mask.gt(0).sum(dim=1).long()
                prompt_embeds = text_encoder(text_input_ids.to("cpu"), attention_mask=prompt_attention_mask.to("cpu"))[0]
                prompt_embeds = [u[:v] for u, v in zip(prompt_embeds, seq_lens)]

                new_examples['encoder_attention_mask'] = prompt_ids.attention_mask
                new_examples['encoder_hidden_states'] = prompt_embeds

                neg_txt = [
                    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走" for text in new_examples['text']
                ]
                neg_prompt_ids = tokenizer(
                    neg_txt, 
                    max_length=args.tokenizer_max_length, 
                    padding="max_length", 
                    add_special_tokens=True, 
                    truncation=True, 
                    return_tensors="pt"
                )
                neg_text_input_ids = neg_prompt_ids.input_ids
                neg_prompt_attention_mask = neg_prompt_ids.attention_mask

                neg_seq_lens = neg_prompt_attention_mask.gt(0).sum(dim=1).long()
                neg_prompt_embeds = text_encoder(neg_text_input_ids.to("cpu"), attention_mask=neg_prompt_attention_mask.to("cpu"))[0]
                neg_prompt_embeds = [u[:v] for u, v in zip(neg_prompt_embeds, neg_seq_lens)]

                new_examples['neg_encoder_attention_mask'] = neg_prompt_ids.attention_mask
                new_examples['neg_encoder_hidden_states'] = neg_prompt_embeds

            return new_examples

        batch_sampler_generator = torch.Generator().manual_seed(args.seed)
        batch_sampler = BatchSampler(
            RandomSampler(train_dataset, generator=batch_sampler_generator, k_repeat=args.num_image_per_prompt),
            batch_size=args.train_batch_size, drop_last=True,
        )
        train_dataloader = torch.utils.data.DataLoader(
            train_dataset,
            batch_sampler=batch_sampler,
            collate_fn=collate_fn,
            persistent_workers=True if args.dataloader_num_workers != 0 else False,
            num_workers=args.dataloader_num_workers,
            worker_init_fn=worker_init_fn
        )
    elif args.enable_bucket:
        aspect_ratio_sample_size = {key : [x / 512 * args.video_sample_size for x in ASPECT_RATIO_512[key]] for key in ASPECT_RATIO_512.keys()}
        batch_sampler_generator = torch.Generator().manual_seed(args.seed)
        batch_sampler = AspectRatioBatchImageVideoSampler(
            sampler=RandomSampler(train_dataset, generator=batch_sampler_generator, k_repeat=args.num_image_per_prompt), dataset=train_dataset.dataset, 
            batch_size=args.train_batch_size, train_folder = args.train_data_dir, drop_last=True,
            aspect_ratios=aspect_ratio_sample_size,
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

        def collate_fn(examples):
            # Keep spatial augmentation identical across repeats of the input.
            group_rng = np.random.default_rng(args.seed + int(group_epoch.item()) * len(train_dataset) + examples[0]["idx"])
            # Get token length
            target_token_length = args.video_sample_n_frames * args.token_sample_size * args.token_sample_size
            length_to_frame_num = get_length_to_frame_num(target_token_length)

            # Create new output
            new_examples                 = {}
            new_examples["target_token_length"] = target_token_length
            new_examples["pixel_values"] = []
            new_examples["text"]         = []
            new_examples["idx"] = [example["idx"] for example in examples]
            # Used in Inpaint mode 
            if args.train_mode != "normal":
                new_examples["mask_pixel_values"] = []
                new_examples["mask"] = []
                new_examples["clip_pixel_values"] = []

            # Get downsample ratio in image and videos
            pixel_value     = examples[0]["pixel_values"]
            data_type       = examples[0]["data_type"]
            f, h, w, c      = np.shape(pixel_value)
            if data_type == 'image':
                random_downsample_ratio = 1 if not args.random_hw_adapt else get_random_downsample_ratio(args.image_sample_size, image_ratio=[args.image_sample_size / args.video_sample_size], rng=group_rng)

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
                        local_video_sample_size = group_rng.choice(choice_list)
                        batch_video_length = length_to_frame_num[local_video_sample_size]
                        random_downsample_ratio = args.video_sample_size / local_video_sample_size
                    else:
                        random_downsample_ratio = get_random_downsample_ratio(
                                args.video_sample_size, rng=group_rng)
                        batch_video_length = args.video_sample_n_frames + sample_n_frames_bucket_interval
                else:
                    random_downsample_ratio = 1
                    batch_video_length = args.video_sample_n_frames + sample_n_frames_bucket_interval

                aspect_ratio_sample_size = {key : [x / 512 * args.video_sample_size / random_downsample_ratio for x in ASPECT_RATIO_512[key]] for key in ASPECT_RATIO_512.keys()}
                aspect_ratio_random_crop_sample_size = {key : [x / 512 * args.video_sample_size / random_downsample_ratio for x in ASPECT_RATIO_RANDOM_CROP_512[key]] for key in ASPECT_RATIO_RANDOM_CROP_512.keys()}

            if args.fix_sample_size is not None:
                fix_sample_size = [int(x / spatial_compression_ratio / 2) * spatial_compression_ratio * 2 for x in args.fix_sample_size]
            elif args.random_ratio_crop:
                random_sample_size = aspect_ratio_random_crop_sample_size[
                    group_rng.choice(list(aspect_ratio_random_crop_sample_size.keys()), p=ASPECT_RATIO_RANDOM_CROP_PROB)
                ]
                random_sample_size = [int(x / spatial_compression_ratio / 2) * spatial_compression_ratio * 2 for x in random_sample_size]
            else:
                closest_size, closest_ratio = get_closest_ratio(h, w, ratios=aspect_ratio_sample_size)
                closest_size = [int(x / spatial_compression_ratio / 2) * spatial_compression_ratio * 2 for x in closest_size]

            min_example_length = min(
                [example["pixel_values"].shape[0] for example in examples]
            )
            batch_video_length = int(min(batch_video_length, min_example_length))
            
            # Magvae needs the number of frames to be 4n + 1.
            batch_video_length = (batch_video_length - 1) // sample_n_frames_bucket_interval * sample_n_frames_bucket_interval + 1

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

                if args.train_mode != "normal":
                    mask = get_random_mask(new_examples["pixel_values"][-1].size(), image_start_only=True)
                    mask_pixel_values = new_examples["pixel_values"][-1] * (1 - mask) 
                    # Wan 2.1 use 0 for masked pixels
                    # + torch.ones_like(new_examples["pixel_values"][-1]) * -1 * mask
                    new_examples["mask_pixel_values"].append(mask_pixel_values)
                    new_examples["mask"].append(mask)
                    
                    clip_pixel_values = new_examples["pixel_values"][-1][0].permute(1, 2, 0).contiguous()
                    clip_pixel_values = (clip_pixel_values * 0.5 + 0.5) * 255
                    new_examples["clip_pixel_values"].append(clip_pixel_values)

            # Limit the number of frames to the same
            new_examples["pixel_values"] = torch.stack([example for example in new_examples["pixel_values"]])
            if args.train_mode != "normal":
                new_examples["mask_pixel_values"] = torch.stack([example for example in new_examples["mask_pixel_values"]])
                new_examples["mask"] = torch.stack([example for example in new_examples["mask"]])
                new_examples["clip_pixel_values"] = torch.stack([example for example in new_examples["clip_pixel_values"]])

            # Encode prompts when enable_text_encoder_in_dataloader=True
            if args.enable_text_encoder_in_dataloader:
                prompt_ids = tokenizer(
                    new_examples['text'], 
                    max_length=args.tokenizer_max_length, 
                    padding="max_length", 
                    add_special_tokens=True, 
                    truncation=True, 
                    return_tensors="pt"
                )
                text_input_ids = prompt_ids.input_ids
                prompt_attention_mask = prompt_ids.attention_mask

                seq_lens = prompt_attention_mask.gt(0).sum(dim=1).long()
                prompt_embeds = text_encoder(text_input_ids.to("cpu"), attention_mask=prompt_attention_mask.to("cpu"))[0]
                prompt_embeds = [u[:v] for u, v in zip(prompt_embeds, seq_lens)]

                new_examples['encoder_attention_mask'] = prompt_ids.attention_mask
                new_examples['encoder_hidden_states'] = prompt_embeds
        
                neg_txt = [
                    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走" for text in new_examples['text']
                ]
                neg_prompt_ids = tokenizer(
                    neg_txt, 
                    max_length=args.tokenizer_max_length, 
                    padding="max_length", 
                    add_special_tokens=True, 
                    truncation=True, 
                    return_tensors="pt"
                )
                neg_text_input_ids = neg_prompt_ids.input_ids
                neg_prompt_attention_mask = neg_prompt_ids.attention_mask

                neg_seq_lens = neg_prompt_attention_mask.gt(0).sum(dim=1).long()
                neg_prompt_embeds = text_encoder(neg_text_input_ids.to("cpu"), attention_mask=neg_prompt_attention_mask.to("cpu"))[0]
                neg_prompt_embeds = [u[:v] for u, v in zip(neg_prompt_embeds, neg_seq_lens)]

                new_examples['neg_encoder_attention_mask'] = neg_prompt_ids.attention_mask
                new_examples['neg_encoder_hidden_states'] = neg_prompt_embeds

            return new_examples
        
        # DataLoaders creation:
        train_dataloader = torch.utils.data.DataLoader(
            train_dataset,
            batch_sampler=batch_sampler,
            collate_fn=collate_fn,
            persistent_workers=True if args.dataloader_num_workers != 0 else False,
            num_workers=args.dataloader_num_workers,
            worker_init_fn=worker_init_fn
        )
    else:
        # DataLoaders creation:
        batch_sampler_generator = torch.Generator().manual_seed(args.seed)
        batch_sampler = ImageVideoSampler(RandomSampler(train_dataset, generator=batch_sampler_generator, k_repeat=args.num_image_per_prompt), train_dataset, args.train_batch_size)
        train_dataloader = torch.utils.data.DataLoader(
            train_dataset,
            batch_sampler=batch_sampler, 
            persistent_workers=True if args.dataloader_num_workers != 0 else False,
            num_workers=args.dataloader_num_workers,
            worker_init_fn=worker_init_fn
        )

    # Scheduler and math around the number of training steps.
    overrode_max_train_steps = False
    num_update_steps_per_epoch = max(1, math.ceil(len(train_dataloader) / args.num_batches_per_epoch))
    if args.max_train_steps is None:
        # The scheduler is created before prepare(), so use the per-rank loader length.
        batches_per_rank = len(train_dataloader)
        if not accelerator.split_batches:
            if batch_sampler.drop_last:
                batches_per_rank //= accelerator.num_processes
            else:
                batches_per_rank = math.ceil(batches_per_rank / accelerator.num_processes)
        num_update_steps_per_epoch = max(1, math.ceil(batches_per_rank / args.num_batches_per_epoch))
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
        overrode_max_train_steps = True

    scheduler_scale = 1 if accelerator.split_batches else accelerator.num_processes
    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps * scheduler_scale,
        num_training_steps=args.max_train_steps * scheduler_scale,
    )

    # Prepare everything with our `accelerator`.
    if args.use_peft_lora:
        transformer3d, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
            transformer3d, optimizer, train_dataloader, lr_scheduler
        )
    else:
        transformer3d.network = network
        transformer3d = transformer3d.to(dtype=weight_dtype)
        transformer3d, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
            transformer3d, optimizer, train_dataloader, lr_scheduler
        )
    # FSDP returns a new wrapper object; re-sync low/high_transformer3d references
    # so that the training loop's `local_transformer` uses the FSDP-wrapped model.
    if args.boundary_type != "full":
        if args.boundary_type == "low":
            low_transformer3d = transformer3d
        else:
            high_transformer3d = transformer3d

    if (fsdp_stage != 0 or zero_stage != 0) and not args.low_vram:
        from functools import partial

        from videox_fun.dist import shard_model

        shard_fn = partial(shard_model, device_id=accelerator.device, param_dtype=weight_dtype)
        if not args.enable_text_encoder_in_dataloader:
            text_encoder = shard_fn(text_encoder)
        if args.boundary_type == "high":
            low_transformer3d = shard_fn(low_transformer3d)
        elif args.boundary_type == "low":
            high_transformer3d = shard_fn(high_transformer3d)
    elif not args.low_vram:
        if args.boundary_type == "high":
            low_transformer3d.to(accelerator.device)
        elif args.boundary_type == "low":
            high_transformer3d.to(accelerator.device)

    if reference_transformer3d is not None and not args.low_vram:
        if fsdp_stage or zero_stage:
            from videox_fun.dist import shard_model

            reference_transformer3d = shard_model(reference_transformer3d, device_id=accelerator.device, param_dtype=weight_dtype)
        else:
            reference_transformer3d.to(accelerator.device)

    vae.to(accelerator.device if not args.low_vram else "cpu", dtype=weight_dtype)
    if not args.enable_text_encoder_in_dataloader and not (fsdp_stage or zero_stage):
        text_encoder.to(accelerator.device if not args.low_vram else "cpu", dtype=weight_dtype)

    # We need to recalculate our total training steps as the size of the training dataloader may have changed.
    num_update_steps_per_epoch = max(1, math.ceil(len(train_dataloader) / args.num_batches_per_epoch))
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
    global_step = 0
    first_epoch = 0
    resume_batch = 0
    resume_buckets = None

    if args.resume_from_checkpoint:
        if args.resume_from_checkpoint == "latest":
            accelerator.recover_checkpoint_directories(args.output_dir)
            checkpoint = latest_training_checkpoint(args.output_dir)
        else:
            checkpoint = Path(args.resume_from_checkpoint).expanduser()
            if not checkpoint.is_absolute() and not checkpoint.is_dir():
                checkpoint = Path(args.output_dir) / checkpoint

        if checkpoint is None:
            accelerator.print("No training checkpoint found. Starting a new run.")
        else:
            checkpoint = Path(checkpoint)
            global_step = int(checkpoint.name.replace("_", "-").rsplit("-", 1)[-1])
            accelerator.load_state(str(checkpoint))
            if rng_state.get("restored"):
                args.seed = rng_state["seed"]
                if isinstance(train_dataset, ImageVideoDataset):
                    train_dataset.video_sample_seed = args.seed
                rng.bit_generator.state = rng_state["data"]
                index_rng.bit_generator.state = rng_state["index"]
            sampler_state = checkpoint / "sampler_pos_start.pkl"
            if sampler_state.is_file():
                with sampler_state.open("rb") as file:
                    loaded_number, first_epoch = pickle.load(file)
                    try:
                        sampler_progress = pickle.load(file)
                    except EOFError:
                        sampler_progress = None
                if sampler_progress is not None:
                    resume_batch = sampler_progress["consumed_batches"]
                    resume_buckets = sampler_progress.get("buckets")
                    batch_sampler.sampler._pos_start = 0
                    if resume_buckets is not None:
                        batch_sampler.bucket = copy.deepcopy(resume_buckets)
                else:
                    # Older checkpoints only stored the prefetch-advanced sampler position.
                    prefetch = args.dataloader_num_workers * accelerator.num_processes * 2
                    batch_sampler.sampler._pos_start = max(loaded_number - prefetch, 0)
            else:
                first_epoch = global_step // num_update_steps_per_epoch
            accelerator.print(f"Resumed from {checkpoint} at step {global_step}, epoch {first_epoch}.")

    epoch = resume_epoch = first_epoch
    initial_global_step = global_step

    # function for saving/removing
    def save_model(ckpt_file, unwrapped_nw, metadata=None):
        os.makedirs(args.output_dir, exist_ok=True)
        accelerator.print(f"\nsaving checkpoint: {ckpt_file}")
        if isinstance(unwrapped_nw, dict):
            save_lora_weights(ckpt_file, unwrapped_nw, metadata=metadata or {"format": "pt"})
            return ckpt_file
        unwrapped_nw.save_weights(ckpt_file, weight_dtype, None)

    def reference_model(**kwargs):
        if reference_transformer3d is not None:
            return reference_transformer3d(**kwargs)
        # The frozen base is already in the prepared policy model.
        if args.use_peft_lora:
            from peft.helpers import rescale_adapter_scale

            with rescale_adapter_scale(accelerator.unwrap_model(transformer3d), 0.0):
                return transformer3d(**kwargs)
        multiplier = network.multiplier
        network.set_multiplier(0)
        try:
            return transformer3d(**kwargs)
        finally:
            network.set_multiplier(multiplier)


    progress_bar = tqdm(
        range(0, args.max_train_steps),
        initial=initial_global_step,
        desc="Steps",
        # Only show the progress bar once on each machine.
        disable=not accelerator.is_local_main_process,
        dynamic_ncols=True,
    )

    if args.multi_stream and args.train_mode != "normal":
        # create extra cuda streams to speedup inpaint vae computation
        vae_stream_1 = torch.cuda.Stream()
        vae_stream_2 = torch.cuda.Stream()
    else:
        vae_stream_1 = None
        vae_stream_2 = None

    # Create DualTransformerWrapper for boundary-based model routing (Wan2.2 14B)
    boundary = config['transformer_additional_kwargs'].get('boundary', 0.900)
    if args.boundary_type != "full":
        sampling_model = DualTransformerWrapper(
            low_transformer3d, high_transformer3d,
            boundary=boundary, low_vram=args.low_vram, device=accelerator.device,
            low_is_fsdp_prepared=(args.boundary_type == "low"),
            high_is_fsdp_prepared=(args.boundary_type == "high"),
        )
    else:
        sampling_model = transformer3d

    # With --force_t2v, TI2V degenerates to a plain T2V forward (no mask blending /
    # per-token timestep), while I2V/inpaint keeps its `y` input but receives
    # all-zero condition latents.
    effective_train_mode = "normal" if (args.force_t2v and args.train_mode == "ti2v") else args.train_mode

    training_start_time = time.time()

    for epoch in range(first_epoch, args.num_train_epochs):
        group_epoch.fill_(epoch)
        if global_step >= args.max_train_steps:
            break
        train_loss = 0.0
        batch_sampler.sampler.generator = torch.Generator().manual_seed(args.seed + epoch)
        epoch_buckets = copy.deepcopy(getattr(batch_sampler, "bucket", None))
        logger.info(f"===== Epoch {epoch}/{args.num_train_epochs - 1} =====")
        epoch_start_time = time.time()
        transformer3d.eval()
        all_samples = []
        
        skip_batches = resume_batch if epoch == first_epoch else 0
        epoch_dataloader = accelerator.skip_first_batches(train_dataloader, skip_batches) if skip_batches else train_dataloader
        for step, batch in enumerate(epoch_dataloader, start=skip_batches):
            group_rng = np.random.default_rng(args.seed + epoch * len(train_dataset) + int(batch["idx"][0]))
            #################### SAMPLING (eval mode, fixed model params) ####################
            # Data batch sanity check
            if (not text_only) and epoch == first_epoch and step == 0:
                pixel_values, texts = batch['pixel_values'].cpu(), batch['text']
                pixel_values = rearrange(pixel_values, "b f c h w -> b c f h w")
                os.makedirs(os.path.join(args.output_dir, "sanity_check"), exist_ok=True)
                for idx, (pixel_value, text) in enumerate(zip(pixel_values, texts)):
                    pixel_value = pixel_value[None, ...]
                    gif_name = '-'.join(text.replace('/', '').split()[:10]) if not text == '' else f'{global_step}-{idx}'
                    save_videos_grid(pixel_value, f"{args.output_dir}/sanity_check/{gif_name[:10]}.mp4", rescale=True)
                if args.train_mode != "normal":
                    mask_pixel_values, texts = batch['mask_pixel_values'].cpu(), batch['text']
                    mask_pixel_values = rearrange(mask_pixel_values, "b f c h w -> b c f h w")
                    for idx, (pixel_value, text) in enumerate(zip(mask_pixel_values, texts)):
                        pixel_value = pixel_value[None, ...]
                        save_videos_grid(pixel_value, f"{args.output_dir}/sanity_check/mask_{gif_name[:10] if not text == '' else f'{global_step}-{idx}'}.mp4", rescale=True)

            with contextlib.nullcontext():
                # Convert images to latent space
                text = batch["text"]
                if not text_only:
                    pixel_values = batch["pixel_values"].to(weight_dtype)

                if args.auto_tile_batch_size and args.training_with_video_token_length and zero_stage != 3 and not text_only:
                    budget = args.video_sample_n_frames * args.token_sample_size ** 2
                    tokens = pixel_values.shape[1] * pixel_values.shape[3] * pixel_values.shape[4]
                    tiles = 4 if tokens * 16 <= budget else 2 if tokens * 4 <= budget else 1
                    # Every rank must contribute the same batch size to the reward gather.
                    count = torch.tensor(tiles, device=accelerator.device)
                    if torch.distributed.is_initialized():
                        torch.distributed.all_reduce(count, op=torch.distributed.ReduceOp.MIN)
                    tiles = count.item()
                    if tiles > 1:
                        for key, value in batch.items():
                            if isinstance(value, list):
                                batch[key] = value * tiles
                            elif torch.is_tensor(value):
                                batch[key] = value.repeat((tiles,) + (1,) * (value.ndim - 1))
                        text = batch["text"]
                        pixel_values = batch["pixel_values"].to(weight_dtype)

                if args.train_mode != "normal" and not text_only:
                    mask_pixel_values = batch["mask_pixel_values"].to(weight_dtype)
                    mask = batch["mask"].to(weight_dtype)

                    # Align to VAE temporal compression and pad single image to full video.
                    tc_ratio = vae.config.temporal_compression_ratio
                    raw_n_frames = mask.shape[1]  # [B, F, C, H, W]
                    actual_n_frames = ((raw_n_frames - 1) // tc_ratio) * tc_ratio + 1
                    if raw_n_frames > actual_n_frames:
                        pixel_values = pixel_values[:, :actual_n_frames]
                        mask_pixel_values = mask_pixel_values[:, :actual_n_frames]
                        mask = mask[:, :actual_n_frames]
                    # Single image cannot be trained directly (reward model needs generated frames).
                    # Pad to video_sample_n_frames so the model generates a full video from the image.
                    if actual_n_frames == 1:
                        target_n_frames = ((args.video_sample_n_frames - 1) // tc_ratio) * tc_ratio + 1
                        # Fix first frame: set mask=0 (condition) and restore pixel values.
                        mask[:, 0:1] = 0
                        mask_pixel_values[:, 0:1] = pixel_values[:, 0:1]
                        # Pad remaining frames for pixel_values.
                        pad_pv = torch.zeros(
                            pixel_values.shape[0], target_n_frames - 1,
                            pixel_values.shape[2], pixel_values.shape[3], pixel_values.shape[4],
                            dtype=pixel_values.dtype, device=pixel_values.device
                        )
                        pixel_values = torch.cat([pixel_values, pad_pv], dim=1)
                        # Pad remaining frames: mask=1 (generate), pixels=0.
                        pad_mask = torch.ones(
                            mask.shape[0], target_n_frames - 1, mask.shape[2], mask.shape[3], mask.shape[4],
                            dtype=mask.dtype, device=mask.device
                        )
                        mask = torch.cat([mask, pad_mask], dim=1)
                        pad_pixels = torch.zeros(
                            mask_pixel_values.shape[0], target_n_frames - 1,
                            mask_pixel_values.shape[2], mask_pixel_values.shape[3], mask_pixel_values.shape[4],
                            dtype=mask_pixel_values.dtype, device=mask_pixel_values.device
                        )
                        mask_pixel_values = torch.cat([mask_pixel_values, pad_pixels], dim=1)
                        actual_n_frames = target_n_frames

                if args.random_frame_crop and not text_only:
                    def _create_special_list(length):
                        if length == 1:
                            return [1.0]
                        if length >= 2:
                            last_element = 0.90
                            remaining_sum = 1.0 - last_element
                            other_elements_value = remaining_sum / (length - 1)
                            special_list = [other_elements_value] * (length - 1) + [last_element]
                            return special_list
                    select_frames = [_tmp for _tmp in list(range(sample_n_frames_bucket_interval + 1, args.video_sample_n_frames + sample_n_frames_bucket_interval, sample_n_frames_bucket_interval))]
                    select_frames_prob = np.array(_create_special_list(len(select_frames)))
                    
                    if len(select_frames) != 0:
                        temp_n_frames = group_rng.choice(select_frames, p=select_frames_prob)
                    else:
                        temp_n_frames = 1

                    # Magvae needs the number of frames to be 4n + 1.
                    temp_n_frames = min(temp_n_frames, pixel_values.shape[1])
                    temp_n_frames = (temp_n_frames - 1) // sample_n_frames_bucket_interval * sample_n_frames_bucket_interval + 1

                    pixel_values = pixel_values[:, :temp_n_frames, :, :]

                    if args.train_mode != "normal":
                        mask_pixel_values = mask_pixel_values[:, :temp_n_frames, :, :]
                        mask = mask[:, :temp_n_frames, :, :]
                    
                # Keep all node same token length to accelerate the traning when resolution grows.
                if args.keep_all_node_same_token_length and not text_only:
                    if args.token_sample_size > 256:
                        numbers_list = list(range(256, args.token_sample_size + 1, 128))

                        if numbers_list[-1] != args.token_sample_size:
                            numbers_list.append(args.token_sample_size)
                    else:
                        numbers_list = [256]
                    numbers_list = [_number * _number * args.video_sample_n_frames for _number in  numbers_list]
            
                    if not all_samples:
                        actual_token_length = index_rng.choice(numbers_list)
                    actual_video_length = (min(
                            actual_token_length / pixel_values.size()[-1] / pixel_values.size()[-2], args.video_sample_n_frames
                    ) - 1) // sample_n_frames_bucket_interval * sample_n_frames_bucket_interval + 1
                    actual_video_length = int(max(actual_video_length, 1))

                    pixel_values = pixel_values[:, :actual_video_length, :, :]
                    if args.train_mode != "normal":
                        mask_pixel_values = mask_pixel_values[:, :actual_video_length, :, :]
                        mask = mask[:, :actual_video_length, :, :]

                # Make the inpaint latents to be zeros.
                if args.train_mode != "normal" and not args.force_t2v:
                    t2v_flag = [(_mask == 1).all() for _mask in mask]
                    new_t2v_flag = []
                    for _mask in t2v_flag:
                        if _mask and group_rng.random() < 0.90:
                            new_t2v_flag.append(0)
                        else:
                            new_t2v_flag.append(1)
                    t2v_flag = torch.from_numpy(np.array(new_t2v_flag)).to(accelerator.device, dtype=weight_dtype)

                if args.low_vram and not text_only:
                    torch.cuda.empty_cache()
                    if not args.enable_text_encoder_in_dataloader:
                        text_encoder.to("cpu")
                    # Move VAE back to GPU for encoding, then back to CPU after.
                    vae.to(accelerator.device)

                with torch.no_grad():
                    # This way is quicker when batch grows up
                    def _batch_encode_vae(pixel_values):
                        pixel_values = rearrange(pixel_values, "b f c h w -> b c f h w")
                        bs = args.vae_mini_batch
                        new_pixel_values = []
                        for i in range(0, pixel_values.shape[0], bs):
                            pixel_values_bs = pixel_values[i : i + bs]
                            pixel_values_bs = vae.encode(pixel_values_bs)[0]
                            generators = [
                                torch.Generator(device=pixel_values_bs.mean.device).manual_seed(
                                    args.seed + epoch * len(train_dataset) + int(idx) + 2_000_003
                                )
                                for idx in batch["idx"][i:i + bs]
                            ]
                            pixel_values_bs = pixel_values_bs.sample(generator=generators)
                            new_pixel_values.append(pixel_values_bs)
                        return torch.cat(new_pixel_values, dim = 0)

                    if text_only:
                        # Pure T2V / --force_t2v: no real pixels, so derive the frame/spatial
                        # size from args (mirrors the validation force_t2v path). target_shape
                        # below is then built from these, exactly like the pixel path.
                        if args.fix_sample_size is not None:
                            _h, _w = args.fix_sample_size
                        elif args.random_ratio_crop or args.random_hw_adapt:
                            ratios = ASPECT_RATIO_RANDOM_CROP_512 if args.random_ratio_crop else ASPECT_RATIO_512
                            probabilities = ASPECT_RATIO_RANDOM_CROP_PROB if args.random_ratio_crop else None
                            size_rng = np.random.default_rng(args.seed + global_step)
                            ratio = size_rng.choice(list(ratios), p=probabilities)
                            _h, _w = [size * args.video_sample_size / 512 for size in ratios[ratio]]
                        else:
                            _h = _w = args.video_sample_size
                        _h = int(_h // spatial_compression_ratio / 2) * spatial_compression_ratio * 2
                        _w = int(_w // spatial_compression_ratio / 2) * spatial_compression_ratio * 2
                        local_sample_size = (_h, _w)
                        # Magvae needs the number of frames to be 4n + 1.
                        actual_n_frames = ((args.video_sample_n_frames - 1) // sample_n_frames_bucket_interval) * sample_n_frames_bucket_interval + 1
                    else:
                        local_sample_size = (pixel_values.size()[-2], pixel_values.size()[-1])
                        actual_n_frames = pixel_values.size()[1]
                    target_shape = (
                        len(text),
                        vae.config.latent_channels, 
                        (actual_n_frames - 1) // vae.config.temporal_compression_ratio + 1, 
                        int(local_sample_size[0] // vae.config.spatial_compression_ratio),
                        int(local_sample_size[1] // vae.config.spatial_compression_ratio), 
                    )

                    # Pre-create latents tensor for resize_mask (used before shared_noise)
                    latents = torch.randn(*target_shape, device=accelerator.device, dtype=weight_dtype)

                    if args.train_mode != "normal" and not text_only:
                        mask = rearrange(mask, "b f c h w -> b c f h w")
                        mask = torch.concat(
                            [
                                torch.repeat_interleave(mask[:, :, 0:1], repeats=4, dim=2), 
                                mask[:, :, 1:]
                            ], dim=2
                        )
                        mask = mask.view(mask.shape[0], mask.shape[2] // 4, 4, mask.shape[3], mask.shape[4])
                        mask = mask.transpose(1, 2)

                        if args.train_mode != "ti2v":
                            # I2V: resize mask to latent size, concat with mask_latents
                            mask = resize_mask(1 - mask, latents)
                        else:
                            # Each latent location is either generated or fixed to the condition.
                            mask = F.interpolate(mask[:, :1], size=latents.shape[-3:], mode='nearest')

                        # Encode inpaint latents.
                        if args.force_t2v:
                            # Pure T2V: zero out the image condition, no need to encode
                            # the masked pixels. TI2V uses no condition at all.
                            if args.train_mode != "ti2v":
                                inpaint_latents = torch.zeros_like(torch.concat([mask, latents], dim=1))
                            else:
                                inpaint_latents = None
                        else:
                            mask_latents = _batch_encode_vae(mask_pixel_values)
                            if vae_stream_2 is not None:
                                torch.cuda.current_stream().wait_stream(vae_stream_2) 

                            if args.train_mode != "ti2v":
                                inpaint_latents = torch.concat([mask, mask_latents], dim=1)
                                inpaint_latents = t2v_flag[:, None, None, None, None] * inpaint_latents
                            else:
                                inpaint_latents = mask_latents

                if text_only and effective_train_mode == "i2v":
                    # force_t2v on I2V/inpaint keeps the `y` input but feeds an all-zero
                    # condition: channels = packed mask (4) + latent channels, matching
                    # zeros_like(cat([mask, latents])) in the pixel path above.
                    inpaint_latents = torch.zeros(
                        target_shape[0], 4 + target_shape[1], target_shape[2], target_shape[3], target_shape[4],
                        device=accelerator.device, dtype=weight_dtype,
                    )

                if args.low_vram:
                    if not text_only:
                        vae.to("cpu")
                        torch.cuda.empty_cache()
                    if not args.enable_text_encoder_in_dataloader:
                        text_encoder.to(accelerator.device)

                if args.enable_text_encoder_in_dataloader:
                    prompt_embeds = [embedding.to(accelerator.device) for embedding in batch['encoder_hidden_states']]
                    neg_prompt_embeds = [embedding.to(accelerator.device) for embedding in batch['neg_encoder_hidden_states']]
                else:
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

                        neg_txt = [
                            "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走" for text in batch['text']
                        ]
                        neg_prompt_ids = tokenizer(
                            neg_txt, 
                            padding="max_length", 
                            max_length=args.tokenizer_max_length, 
                            truncation=True, 
                            add_special_tokens=True, 
                            return_tensors="pt"
                        )
                        neg_text_input_ids = neg_prompt_ids.input_ids
                        neg_prompt_attention_mask = neg_prompt_ids.attention_mask

                        neg_seq_lens = neg_prompt_attention_mask.gt(0).sum(dim=1).long()
                        neg_prompt_embeds = text_encoder(neg_text_input_ids.to(accelerator.device), attention_mask=neg_prompt_attention_mask.to(accelerator.device))[0]
                        neg_prompt_embeds = [u[:v] for u, v in zip(neg_prompt_embeds, neg_seq_lens)]

                if args.low_vram and not args.enable_text_encoder_in_dataloader:
                    text_encoder.to('cpu')
                    torch.cuda.empty_cache()

            # Generate noise for sampling.
            sample_indices = [int(idx) for idx in batch["idx"]]
            group_ids = [f"{idx}:{tuple(target_shape[1:])}" for idx in sample_indices]
            if args.same_latent:
                # Keep the starting latent fixed per group. Each rollout still draws its own SDE noise.
                shared_noise = torch.stack([
                    torch.randn(
                        target_shape[1:], device=accelerator.device, dtype=weight_dtype,
                        generator=torch.Generator(accelerator.device).manual_seed(
                            args.seed + epoch * len(train_dataset) + idx
                        ),
                    )
                    for idx in sample_indices
                ])
            else:
                shared_noise = torch.randn(
                    target_shape, device=accelerator.device, dtype=weight_dtype, generator=torch_rng
                )

            # Compute seq_len for transformer
            if isinstance(transformer3d, DualTransformerWrapper):
                _config = transformer3d.config
            else:
                _config = accelerator.unwrap_model(transformer3d).config
            seq_len = math.ceil(
                (target_shape[3] * target_shape[4]) /
                (_config.patch_size[1] * _config.patch_size[2]) *
                target_shape[2]
            )

            # When boundary_type != "full", restrict sde_window_range to only
            # collect timesteps on the training side of the boundary.
            # This avoids sampling data that will be entirely skipped during training.
            sde_window_range_for_sampling = tuple(args.sde_window_range)
            sde_window_size_for_sampling = args.sde_window_size
            if args.boundary_type != "full":
                _pre_timesteps, _ = retrieve_timesteps(
                    noise_scheduler, args.grpo_num_steps,
                    device=accelerator.device, mu=1,
                )
                _boundary_t = boundary * 1000
                # Scheduler timesteps are monotonically decreasing:
                #   index 0 → highest noise, last index → lowest noise
                # "high" (t_val >= boundary_t): keep early indices where t >= boundary_t
                # "low"  (t_val <  boundary_t): keep later indices where t < boundary_t
                if args.boundary_type == "high":
                    valid_indices = [i for i, t in enumerate(_pre_timesteps[:-1]) if t.item() >= _boundary_t]
                else:  # low
                    valid_indices = [i for i, t in enumerate(_pre_timesteps[:-1]) if t.item() < _boundary_t]

                if not valid_indices:
                    raise ValueError(f"No stochastic transitions for the {args.boundary_type} expert")
                if args.sde_window_size == 0:
                    sde_window_range_for_sampling = (valid_indices[0], valid_indices[-1] + 1)
                    sde_window_size_for_sampling = len(valid_indices)
                else:
                    # Restrict to intersection of user-specified range and boundary-valid indices
                    valid_lo = max(sde_window_range_for_sampling[0], valid_indices[0])
                    valid_hi = min(sde_window_range_for_sampling[1], valid_indices[-1] + 1)
                    if valid_hi > valid_lo:
                        sde_window_range_for_sampling = (valid_lo, valid_hi)
                    else:
                        logger.warning(
                            f"User sde_window_range {sde_window_range_for_sampling} does not overlap "
                            f"with boundary_type='{args.boundary_type}' valid indices "
                            f"[{valid_indices[0]}, {valid_indices[-1]}]. "
                            f"Using full valid range ({valid_indices[0]}, {valid_indices[-1] + 1})."
                        )
                        sde_window_range_for_sampling = (valid_indices[0], valid_indices[-1] + 1)

            # GRPO Sampling
            if reference_transformer3d is not None and args.low_vram and args.kl_reward > 0:
                reference_transformer3d.to(accelerator.device)
            with torch.no_grad():
                collected_data = sample_with_cfg(
                    model=sampling_model,
                    vae=vae,
                    noise=shared_noise.clone(),
                    prompt_embeds=prompt_embeds,
                    neg_prompt_embeds=neg_prompt_embeds,
                    num_steps=args.grpo_num_steps,
                    cfg_scale=args.grpo_cfg_scale,
                    noise_scheduler=noise_scheduler,
                    device=accelerator.device,
                    dtype=weight_dtype,
                    noise_level=args.noise_level,
                    sde_window_size=sde_window_size_for_sampling,
                    sde_window_range=sde_window_range_for_sampling,
                    sde_type=args.grpo_sde_type,
                    seq_len=seq_len,
                    train_mode=effective_train_mode,
                    inpaint_latents=inpaint_latents if effective_train_mode != "normal" else None,
                    clip_context=None,
                    mask=mask if effective_train_mode == "ti2v" else None,
                    ref_model=reference_model if args.kl_reward > 0 else None,
                    kl_reward=args.kl_reward,
                    noise_generator=sde_rng,
                    diffusion_clip=args.diffusion_clip,
                    diffusion_clip_value=args.diffusion_clip_value,
                )
            if reference_transformer3d is not None and args.low_vram and args.kl_reward > 0:
                reference_transformer3d.to("cpu")

            latents = torch.stack(collected_data["all_latents"], dim=1)
            log_probs = torch.stack(collected_data["all_log_probs"], dim=1)
            # The sampler may auto-saturate the SDE window (see sample_with_cfg) and
            # the boundary restriction may shrink it, so derive the training-side
            # timestep count from the actually-collected log_probs. This keeps the
            # sampling and training sides consistent and avoids indexing past the
            # collected window when args.sde_window_size exceeds the valid span.
            num_train_timesteps = log_probs.shape[1]
            timesteps_collected = torch.stack(collected_data["all_timesteps"]).unsqueeze(0).repeat(len(text), 1).to(accelerator.device)
            videos = collected_data["videos"]
            finite = torch.isfinite(log_probs).all() & torch.isfinite(videos).all()
            if not accelerator.gather(finite.reshape(1)).all():
                raise FloatingPointError("Non-finite GRPO rollout")

            # Compute rewards (supports multiple reward functions)
            if is_multi_reward:
                # Compute rewards from all reward functions
                rewards_dict_local = {}
                for fn_name, fn in loss_fns.items():
                    if args.low_vram:
                        torch.cuda.empty_cache()
                        fn.to(accelerator.device)
                    # For image rewards, select frames; for video rewards, use all frames
                    if getattr(fn, 'is_image_reward', False):
                        reward_input = _select_image_reward_frames(
                            videos, args.frame_sampling_strategy, args.frame_interval, args.num_reward_frames
                        )
                    else:
                        reward_input = videos
                    rewards_dict_local[fn_name] = fn.get_reward(reward_input, text)
                    if args.low_vram:
                        fn.to("cpu")
                        torch.cuda.empty_cache()

                individual_rewards = rewards_dict_local
                # Use first reward as placeholder for shape compatibility
                rewards = rewards_dict_local[reward_fn_names[0]]
            else:
                # Single reward function
                if args.low_vram:
                    torch.cuda.empty_cache()
                    loss_fn.to(accelerator.device)
                # For image rewards, select frames; for video rewards, use all frames
                if getattr(loss_fn, 'is_image_reward', False):
                    reward_input = _select_image_reward_frames(
                        videos, args.frame_sampling_strategy, args.frame_interval, args.num_reward_frames
                    )
                else:
                    reward_input = videos
                rewards = loss_fn.get_reward(reward_input, text)
                if args.low_vram:
                    loss_fn.to("cpu")
                    torch.cuda.empty_cache()
                individual_rewards = {reward_fn_names[0]: rewards}

            finite = torch.stack([torch.isfinite(reward).all() for reward in individual_rewards.values()]).all()
            if not accelerator.gather(finite.reshape(1)).all():
                raise FloatingPointError("Non-finite GRPO reward")

            # Save sample videos to output_dir for logging
            if args.checkpointing_steps > 0 and global_step % args.checkpointing_steps == 0:
                num_log_samples = min(4, videos.shape[0])
                sample_indices = random.sample(range(videos.shape[0]), num_log_samples)
                os.makedirs(os.path.join(args.output_dir, "sample"), exist_ok=True)
                for log_idx, vid_idx in enumerate(sample_indices):
                    save_videos_grid(
                        videos[vid_idx:vid_idx+1].float().cpu(),
                        os.path.join(args.output_dir, "sample", f"step{global_step}_rank{accelerator.process_index}_{log_idx}.mp4"),
                        rescale=False
                    )

            # Append this batch's samples
            all_samples.append({
                "prompt_embeds": collected_data["prompt_embeds"],
                "negative_prompt_embeds": collected_data["negative_prompt_embeds"],
                "timesteps": timesteps_collected,
                "latents": latents[:, :-1],
                "next_latents": latents[:, 1:],
                "log_probs": log_probs,
                "rewards": rewards,
                "individual_rewards": individual_rewards,
                "group_ids": group_ids,
                "seq_len": seq_len,
                "inpaint_latents": inpaint_latents if effective_train_mode != "normal" else None,
                "clip_context": None,
                "mask": mask if effective_train_mode == "ti2v" else None,
                "kl": torch.stack(collected_data["all_kls"]).transpose(0, 1) if collected_data["all_kls"] else torch.zeros(len(text), num_train_timesteps, device=accelerator.device),
            })

            # Only proceed to training when we've collected enough batches
            last_batch = accelerator.gradient_state.end_of_dataloader
            if len(all_samples) < args.num_batches_per_epoch and not last_batch:
                continue

            step_start_time = time.time()

            #################### COLLATE SAMPLES & COMPUTE ADVANTAGES ####################
            # Concatenate all sample batches into one large batch
            local_group_ids = [p for s in all_samples for p in s["group_ids"]]

            # Collect individual rewards
            all_individual_rewards = {}
            for fn_name in reward_fn_names:
                if fn_name in all_samples[0].get("individual_rewards", {}):
                    all_individual_rewards[fn_name] = torch.cat(
                        [s["individual_rewards"][fn_name] for s in all_samples], dim=0
                    )

            world_size = accelerator.num_processes

            # Gather individual rewards from all GPUs
            gathered_individual_rewards = {}
            for fn_name, rewards_tensor in all_individual_rewards.items():
                gathered_individual_rewards[fn_name] = accelerator.gather(rewards_tensor)

            # Gather GRPO groups in the same rank order as the rewards.
            gathered_group_ids_list = [None] * world_size
            import torch.distributed as dist
            if dist.is_initialized():
                dist.all_gather_object(gathered_group_ids_list, local_group_ids)
                gathered_group_ids = [p for sublist in gathered_group_ids_list for p in sublist]
            else:
                gathered_group_ids = local_group_ids

            if args.per_prompt_stat_tracking and max(Counter(gathered_group_ids).values(), default=0) < args.num_image_per_prompt:
                logger.warning("Skipping a collection round with no complete GRPO groups.")
                resume_epoch = epoch + int(last_batch)
                resume_batch = 0 if last_batch else step + 1
                resume_buckets = copy.deepcopy(getattr(batch_sampler, "bucket", None)) if last_batch else epoch_buckets
                all_samples.clear()
                continue

            if accelerator.is_main_process:
                for fn_name, ind_rewards in gathered_individual_rewards.items():
                    logger.info(f"Epoch {epoch} Step {step} - {fn_name}: mean={ind_rewards.mean():.4f}, std={ind_rewards.std():.4f}")

            # KL reward shaping: subtract per-step KL from rewards before advantage computation
            # Store original rewards for logging (calculate_zero_std_ratio etc.)
            original_gathered_individual_rewards = {
                fn_name: rewards.clone() for fn_name, rewards in gathered_individual_rewards.items()
            }
            if args.kl_reward > 0:
                all_kls_local = torch.cat([s["kl"] for s in all_samples], dim=0)  # (N, T)
                all_kls_gathered = accelerator.gather(all_kls_local)  # (N*W, T)
                if accelerator.is_main_process:
                    logger.info(f"KL reward shaping: kl_reward_coeff={args.kl_reward}, "
                                f"kl_mean={all_kls_gathered.mean():.4f}, kl_std={all_kls_gathered.std():.4f}")
                for fn_name in gathered_individual_rewards:
                    gathered_individual_rewards[fn_name] = (
                        gathered_individual_rewards[fn_name].unsqueeze(-1) - args.kl_reward * all_kls_gathered
                    )  # (N*W, 1) - (N*W, T) -> (N*W, T)

            # Compute advantages for each reward independently, then combine
            if is_multi_reward and stat_trackers is not None:
                # For multi-reward: compute advantage per reward using independent trackers, then weighted sum
                advantages_per_reward = {}
                first_tracker_stats = stat_trackers[reward_fn_names[0]].get_stats() if reward_fn_names else None
                for fn_name, gathered_rewards in gathered_individual_rewards.items():
                    gathered_rewards_np = gathered_rewards.cpu().float().numpy()
                    # Each reward has its own independent stat_tracker
                    adv = stat_trackers[fn_name].update(gathered_group_ids, gathered_rewards_np)
                    advantages_per_reward[fn_name] = adv
                # Save stats before clear (for logging)
                first_tracker_stats = stat_trackers[reward_fn_names[0]].get_stats()
                for fn_name in advantages_per_reward:
                    stat_trackers[fn_name].clear()
                
                # Weighted combination of advantages
                advantages_all = None
                for fn_name, adv in advantages_per_reward.items():
                    weight = multi_reward_weights.get(fn_name, 1.0 / len(reward_fn_names))
                    weighted_adv = adv * weight
                    if advantages_all is None:
                        advantages_all = weighted_adv
                    else:
                        advantages_all = advantages_all + weighted_adv

                # No re-normalization of the combined advantage: keep the weighted sum
                # so the configured per-reward weights are honored (aligns with GenRL
                # weight_advantages mode and z_image, neither of which re-normalizes).
                
                if accelerator.is_main_process:
                    group_size, trained_prompt_num = first_tracker_stats
                    # Use first reward for zero_std_ratio calculation (before KL shaping)
                    first_reward_np = list(original_gathered_individual_rewards.values())[0].cpu().float().numpy()
                    zero_std_ratio, reward_std_mean = calculate_zero_std_ratio(
                        gathered_group_ids,
                        {"ori_avg": first_reward_np}
                    )
                    logger.info(f"  Per-prompt stats: group_size={group_size:.2f}, trained_prompts={trained_prompt_num}")
                    logger.info(f"  Combined advantage (after re-norm): mean={advantages_all.mean():.4f}, std={advantages_all.std():.4f}")
                    
                    # Build log dict
                    log_dict = {
                        "group_size": group_size,
                        "trained_prompt_num": trained_prompt_num,
                        "zero_std_ratio": zero_std_ratio,
                        "reward_std_mean": reward_std_mean,
                        "combined_advantage_mean": float(advantages_all.mean()),
                        "combined_advantage_std": float(advantages_all.std()),
                    }
                    
                    # Add individual reward/advantage stats
                    for fn_name, ind_rewards in gathered_individual_rewards.items():
                        log_dict[f"{fn_name}_reward_mean"] = ind_rewards.mean().item()
                        log_dict[f"{fn_name}_reward_std"] = ind_rewards.std().item()
                        log_dict[f"{fn_name}_advantage_mean"] = float(advantages_per_reward[fn_name].mean())
                        log_dict[f"{fn_name}_advantage_std"] = float(advantages_per_reward[fn_name].std())
                        log_dict[f"{fn_name}_weight"] = multi_reward_weights.get(fn_name, 1.0 / len(reward_fn_names))
                    
                    accelerator.log(log_dict, step=global_step)

                advantages_all = torch.as_tensor(advantages_all, device=accelerator.device, dtype=weight_dtype)
                if world_size > 1:
                    local_total = len(local_group_ids)
                    if advantages_all.ndim == 2:  # per-step: (N, T)
                        advantages_local = advantages_all.reshape(world_size, local_total, -1)[accelerator.process_index]
                    else:  # scalar: (N,)
                        advantages_local = advantages_all.reshape(world_size, local_total)[accelerator.process_index]
                else:
                    advantages_local = advantages_all

            elif stat_tracker is not None:
                # Single reward path - use KL-shaped rewards from gathered_individual_rewards
                first_fn = reward_fn_names[0]
                gathered_rewards = gathered_individual_rewards[first_fn]  # (N,) or (N, T) if KL shaped
                gathered_rewards_np = gathered_rewards.cpu().float().numpy()

                advantages_all = stat_tracker.update(gathered_group_ids, gathered_rewards_np)

                if accelerator.is_main_process:
                    group_size, trained_prompt_num = stat_tracker.get_stats()
                    # Use original rewards (before KL shaping) for zero_std_ratio
                    original_rewards_np = original_gathered_individual_rewards[first_fn].cpu().float().numpy()
                    zero_std_ratio, reward_std_mean = calculate_zero_std_ratio(
                        gathered_group_ids,
                        {"ori_avg": original_rewards_np}
                    )
                    logger.info(f"  Per-prompt stats: group_size={group_size:.2f}, trained_prompts={trained_prompt_num}")

                    log_dict = {
                        "reward_mean": float(original_gathered_individual_rewards[first_fn].mean()),
                        "reward_std": float(original_gathered_individual_rewards[first_fn].std()),
                        "group_size": group_size,
                        "trained_prompt_num": trained_prompt_num,
                        "zero_std_ratio": zero_std_ratio,
                        "reward_std_mean": reward_std_mean,
                    }
                    accelerator.log(log_dict, step=global_step)

                stat_tracker.clear()

                advantages_all = torch.as_tensor(advantages_all, device=accelerator.device, dtype=weight_dtype)
                if world_size > 1:
                    local_total = len(local_group_ids)
                    if advantages_all.ndim == 2:  # per-step: (N, T)
                        advantages_local = advantages_all.reshape(world_size, local_total, -1)[accelerator.process_index]
                    else:  # scalar: (N,)
                        advantages_local = advantages_all.reshape(world_size, local_total)[accelerator.process_index]
                else:
                    advantages_local = advantages_all
            else:
                # Normalize over samples, retaining the timestep dimension for KL shaping.
                advantages_all_global = None
                for fn_name, rewards in gathered_individual_rewards.items():
                    rewards = rewards.float()
                    fn_adv = (rewards - rewards.mean(dim=0, keepdim=True)) / (
                        rewards.std(dim=0, unbiased=False, keepdim=True) + 1e-4
                    )
                    weight = multi_reward_weights.get(fn_name, 1.0 / len(reward_fn_names)) if is_multi_reward else 1.0
                    weighted_adv = fn_adv * weight
                    advantages_all_global = weighted_adv if advantages_all_global is None else advantages_all_global + weighted_adv
                local_total = len(local_group_ids)
                advantages_local = advantages_all_global.reshape(
                    world_size, local_total, *advantages_all_global.shape[1:]
                )[accelerator.process_index]

            # Expand advantages to timestep dimension (only if scalar)
            if advantages_local.ndim == 1:
                advantages_local = advantages_local.unsqueeze(1).repeat(1, num_train_timesteps)
            # else: already (N, T) from per-step reward shaping

            # Assign advantages back to each sample batch. We deliberately do NOT physically
            # drop zero-advantage samples here: under FSDP/DDP, backward / clip_grad_norm_ /
            # optimizer.step are collective ops, and each rank holds a different slice of
            # advantages, so per-rank physical filtering would make len(all_samples) (hence
            # total_active_steps and the sync count) diverge across ranks -> distributed hang.
            # Instead, zero-advantage samples are excluded at the LOSS level via an
            # advantage==0 valid_mask in the training loop below: this removes their gradient
            # dilution (equivalent to flow_grpo / z_image physical filtering) while keeping
            # every rank's batch count, per-batch size and backward/sync count identical.
            offset = 0
            for s in all_samples:
                bs = s["rewards"].shape[0]
                s["advantages"] = advantages_local[offset:offset + bs]
                offset += bs
                del s["rewards"]
                del s["group_ids"]
                if "individual_rewards" in s:
                    del s["individual_rewards"]

            sampling_elapsed = time.time() - step_start_time

            #################### TRAINING ####################
            # Pre-compute the total number of actually-executed gradient steps,
            # accounting for boundary_type timestep skipping. Every batch draws its
            # own SDE window, so the trainable step count can differ per sample and
            # must be counted over all of them rather than extrapolated from the
            # first one -- otherwise the sync boundary is never hit and gradients
            # leak across epochs without ever being zeroed.
            if args.boundary_type != "full":
                total_active_steps = sum(
                    1
                    for s in all_samples
                    for j in range(num_train_timesteps)
                    if not (
                        (args.boundary_type == "low" and s["timesteps"][0, j].item() >= boundary * 1000) or
                        (args.boundary_type == "high" and s["timesteps"][0, j].item() < boundary * 1000)
                    )
                )
            else:
                total_active_steps = num_train_timesteps * len(all_samples)
            # Two optimizer steps per epoch (mirrors the proven z_image recipe): split
            # the gathered group in half so each update consumes half the rollouts.
            # Advantages were normalised over the whole gathered group, so each half is
            # a valid PPO mini-batch; halving the sync period doubles the update count.
            gradient_accumulation_steps_total = max(
                1, min(total_active_steps, args.gradient_accumulation_steps * total_active_steps // 2)
            )
            if total_active_steps == 0:
                logger.warning(
                    f"No active gradient steps (total_active_steps={total_active_steps}, "
                    f"gradient_accumulation_steps={args.gradient_accumulation_steps}, "
                    f"num_batches_per_epoch={args.num_batches_per_epoch}). Skipping training for this epoch."
                )
                all_samples = []
                progress_bar.update(1)
                global_step += 1
                continue  # skip to next epoch

            # DDP averages rank gradients, so normalize by the mean valid count across ranks.
            valid_counts = torch.stack([sample["advantages"].ne(0).sum(dim=0).float() for sample in all_samples])
            valid_counts = accelerator.reduce(valid_counts, reduction="mean")
            counts = valid_counts.cpu().tolist()
            active_counts = [counts[batch_idx][j] for batch_idx, sample in enumerate(all_samples)
                             for j in range(num_train_timesteps)
                             if args.boundary_type == "full" or
                             (args.boundary_type == "low" and sample["timesteps"][0, j].item() < boundary * 1000) or
                             (args.boundary_type == "high" and sample["timesteps"][0, j].item() >= boundary * 1000)]
            if not any(active_counts):
                logger.warning("Skipping a collection round with zero advantages.")
                resume_epoch = epoch + int(last_batch)
                resume_batch = 0 if last_batch else step + 1
                resume_buckets = copy.deepcopy(getattr(batch_sampler, "bucket", None)) if last_batch else epoch_buckets
                all_samples.clear()
                continue
            valid_counts = valid_counts.clamp_min(1 / world_size)
            if reference_transformer3d is not None and args.low_vram and args.grpo_beta > 0:
                reference_transformer3d.to(accelerator.device)
            transformer3d.train()
            info = {"approx_kl": [], "clipfrac": [], "policy_loss": [], "kl_loss": [], "loss": []}
            finite_loss = torch.ones((), device=accelerator.device, dtype=torch.bool)
            actual_step = 0  # counts only actually-executed gradient steps
            for batch_idx, sample in enumerate(all_samples):
                # Get data directly from sample (supports variable shapes per batch)
                sub_prompt_embeds = sample["prompt_embeds"]
                sub_neg_prompt_embeds = sample["negative_prompt_embeds"]
                sub_seq_len = sample["seq_len"]
                if effective_train_mode != "normal":
                    sub_inpaint_latents = sample["inpaint_latents"]
                else:
                    sub_inpaint_latents = None
                sub_clip_context = None
                sub_mask = sample.get("mask") if effective_train_mode == "ti2v" else None

                for j in range(num_train_timesteps):
                    # Skip timesteps in the non-LoRA model's range.
                    # Only the LoRA model has trainable params; frozen model forward has no grad_fn.
                    if args.boundary_type != "full":
                        _t_val = sample["timesteps"][0, j].item()
                        _is_high = _t_val >= boundary * 1000
                        if (args.boundary_type == "low" and _is_high) or \
                           (args.boundary_type == "high" and not _is_high):
                            continue

                    # Use a running counter of actually-executed steps so that
                    # should_sync and loss normalisation match the real gradient count.
                    window_start = actual_step // gradient_accumulation_steps_total * gradient_accumulation_steps_total
                    accumulation_size = min(gradient_accumulation_steps_total, total_active_steps - window_start)
                    should_sync = actual_step + 1 == window_start + accumulation_size
                    if not any(active_counts[window_start:window_start + accumulation_size]):
                        actual_step += 1
                        continue

                    # Disable gradient sync for accumulation steps, enable for sync steps
                    context = contextlib.nullcontext if should_sync or args.use_deepspeed else accelerator.no_sync
                    with context(transformer3d) if not should_sync else contextlib.nullcontext():
                        log_prob, prev_sample_mean, std_dev_t, sqrt_dt, ref_prev_sample_mean, ref_sqrt_dt = compute_log_prob(
                            model=sampling_model,
                            vae=vae,
                            sample=sample,
                            step_idx=j,
                            noise_scheduler=noise_scheduler,
                            prompt_embeds=sub_prompt_embeds,
                            neg_prompt_embeds=sub_neg_prompt_embeds,
                            cfg_scale=args.grpo_cfg_scale,
                            noise_level=args.noise_level,
                            dtype=weight_dtype,
                            ref_model=reference_model if args.grpo_beta > 0 else None,
                            sde_type=args.grpo_sde_type,
                            seq_len=sub_seq_len,
                            train_mode=effective_train_mode,
                            inpaint_latents=sub_inpaint_latents,
                            clip_context=None,
                            mask=sub_mask,
                            diffusion_clip=args.diffusion_clip,
                            diffusion_clip_value=args.diffusion_clip_value,
                        )

                        # GRPO loss computation
                        adv = torch.clamp(
                            sample["advantages"][:, j],
                            -args.adv_clip_max,
                            args.adv_clip_max,
                        )

                        ratio = torch.exp(log_prob - sample["log_probs"][:, j])

                        unclipped_loss = -adv * ratio
                        clipped_loss = -adv * torch.clamp(
                            ratio,
                            1.0 - args.clip_range,
                            1.0 + args.clip_range,
                        )
                        per_sample_loss = torch.maximum(unclipped_loss, clipped_loss)
                        # advantage==0 mask (loss level): average the policy loss only over
                        # samples whose advantage is non-zero, so zero-advantage rollouts
                        # (reward std==0 within the prompt group) do not dilute the effective
                        # gradient. Equivalent to flow_grpo / z_image physical filtering, but
                        # keeps len(all_samples), per-batch size and total_active_steps
                        # unchanged so every rank runs an identical backward/sync count
                        # (no FSDP collective-count mismatch -> no distributed hang).
                        # valid_count is clamped to >=1 so an all-zero-advantage batch yields
                        # a clean zero loss (still backward-ed to keep ranks in lockstep).
                        valid_mask = (adv.abs() > 0).to(per_sample_loss.dtype)
                        valid_count = valid_counts[batch_idx, j]
                        policy_loss = (per_sample_loss * valid_mask).sum() / valid_count
                        policy_loss = policy_loss / accumulation_size

                        if args.grpo_beta > 0 and ref_prev_sample_mean is not None:
                            squared_error = (prev_sample_mean - ref_prev_sample_mean).square()
                            if args.grpo_sde_type != "cps":
                                squared_error = squared_error / (2 * (std_dev_t * sqrt_dt).square() + 1e-8)
                            kl_per_sample = mean_over_action(squared_error, sub_mask if effective_train_mode == "ti2v" else None)
                            kl_loss = (kl_per_sample * valid_mask).sum() / valid_count / accumulation_size
                            loss = policy_loss + args.grpo_beta * kl_loss
                        else:
                            kl_loss = torch.tensor(0.0, device=accelerator.device)
                            loss = policy_loss

                        approx_kl = 0.5 * torch.mean((log_prob - sample["log_probs"][:, j]) ** 2)
                        clipfrac = torch.mean((torch.abs(ratio - 1.0) > args.clip_range).float())
                        info["approx_kl"].append(approx_kl)
                        info["clipfrac"].append(clipfrac)
                        info["policy_loss"].append(policy_loss)
                        info["kl_loss"].append(kl_loss)
                        info["loss"].append(loss)

                        finite_loss.logical_and_(torch.isfinite(loss.detach()))
                        if should_sync:
                            if not accelerator.gather(finite_loss.reshape(1)).all():
                                raise FloatingPointError("Non-finite GRPO loss")
                            finite_loss.fill_(True)
                        if args.use_deepspeed:
                            transformer3d.set_gradient_accumulation_boundary(should_sync)
                            transformer3d.backward(loss, scale_wrt_gas=False)
                            transformer3d.step()
                        else:
                            accelerator.backward(loss)
                        train_loss += loss.detach().item() * accumulation_size

                    actual_step += 1
                    if should_sync:
                        if not args.use_deepspeed:
                            accelerator.clip_grad_norm_(transformer3d.parameters(), args.max_grad_norm)
                        optimizer.step()
                        optimizer.zero_grad()

                        info_log = {k: torch.mean(torch.stack([v.float() if isinstance(v, torch.Tensor) else torch.tensor(v) for v in vals])) for k, vals in info.items() if vals}

                        # For progress bar display
                        if is_multi_reward:
                            # Use first reward for display
                            first_reward = list(gathered_individual_rewards.values())[0]
                            reward_display = first_reward.mean().item()
                        else:
                            reward_display = list(gathered_individual_rewards.values())[0].mean().item()

                        logs = {
                            "step_loss": loss.detach().item(),
                            "lr": lr_scheduler.get_last_lr()[0],
                            "reward": reward_display,
                            "kl": info_log["approx_kl"].item() if "approx_kl" in info_log else 0.0,
                            "clip": info_log["clipfrac"].item() if "clipfrac" in info_log else 0.0,
                        }
                        progress_bar.set_postfix(**logs)

                        logger.info(
                            f"  Step {global_step} | loss: {loss.detach().item():.4f} | "
                            f"lr: {lr_scheduler.get_last_lr()[0]:.6e} | "
                            f"reward: {reward_display:.4f} | "
                            f"kl: {info_log['approx_kl'].item() if 'approx_kl' in info_log else 0.0:.4f} | "
                            f"clip: {info_log['clipfrac'].item() if 'clipfrac' in info_log else 0.0:.4f}"
                        )

                        # Build training log dict
                        train_log_dict = {
                            "train_loss": train_loss,
                            **{k: v.item() for k, v in info_log.items()},
                        }

                        # Add individual reward means to training log
                        for fn_name, ind_rewards in gathered_individual_rewards.items():
                            train_log_dict[f"train_{fn_name}_reward_mean"] = ind_rewards.mean().item()

                        accelerator.log(train_log_dict, step=global_step)
                        train_loss = 0.0
                        info = {"approx_kl": [], "clipfrac": [], "policy_loss": [], "kl_loss": [], "loss": []}

            lr_scheduler.step()
            transformer3d.eval()
            if reference_transformer3d is not None and args.low_vram and args.grpo_beta > 0:
                reference_transformer3d.to("cpu")
            training_elapsed = time.time() - step_start_time
            logger.info(
                f"Epoch {epoch} Step {global_step} completed | "
                f"sampling: {sampling_elapsed:.1f}s, training: {training_elapsed:.1f}s, "
                f"total: {sampling_elapsed + training_elapsed:.1f}s"
            )

            # Update progress and global_step
            progress_bar.update(1)
            global_step += 1
            resume_epoch = epoch + int(last_batch)
            resume_batch = 0 if last_batch else step + 1
            resume_buckets = copy.deepcopy(getattr(batch_sampler, "bucket", None)) if last_batch else epoch_buckets

            # Reset sample buffer for next collection round
            all_samples = []

            if args.checkpointing_steps > 0 and global_step % args.checkpointing_steps == 0:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()
                if args.save_state:
                    path = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                    if args.checkpoints_total_limit is not None and accelerator.is_main_process:
                        checkpoints = sorted(
                            (p for p in Path(args.output_dir).iterdir()
                             if p.is_dir() and re.fullmatch(r"checkpoint[-_]\d+", p.name) and p != Path(path)),
                            key=lambda p: int(re.split("[-_]", p.name)[-1]),
                        )
                        for checkpoint in checkpoints[:max(len(checkpoints) - args.checkpoints_total_limit + 1, 0)]:
                            accelerator.defer_checkpoint_removal(checkpoint)
                    accelerator.save_state(path)
                else:
                    filename = f"checkpoint-{global_step}.safetensors"
                    path = os.path.join(args.output_dir, filename)
                    state = accelerator.get_lora_state_dict(transformer3d)
                    if accelerator.is_main_process:
                        metadata = {"format": "pt"}
                        if args.use_peft_lora:
                            lora_model = accelerator.unwrap_model(transformer3d)
                            state = get_peft_model_state_dict(lora_model, state_dict=state)
                            alpha = lora_model.peft_config["default"].lora_alpha
                            metadata["peft_lora_alpha"] = str(alpha)
                            comfy_state = convert_peft_lora_to_kohya_lora(state, alpha=alpha)
                            comfy_name = filename.replace(".safetensors", "-compatible_with_comfyui.safetensors")
                            save_model(os.path.join(args.output_dir, comfy_name), comfy_state, metadata={"format": "pt"})
                        else:
                            state = {key.split("network.", 1)[1]: value for key, value in state.items() if "network." in key}
                        state = {key: value.detach().cpu().contiguous().clone() for key, value in state.items()}
                        save_model(path, state, metadata=metadata)
                        prune_lora_exports(args.output_dir, args.checkpoints_total_limit, path)
                logger.info(f"Saved checkpoint to {path}")

            if args.validation_prompts is not None and args.validation_steps > 0 and global_step % args.validation_steps == 0:
                log_validation(
                    vae,
                    text_encoder,
                    tokenizer,
                    low_transformer3d if args.boundary_type != "full" else transformer3d,
                    network,
                    args,
                    config,
                    accelerator,
                    weight_dtype,
                    global_step,
                    transformer3d_2=high_transformer3d if args.boundary_type != "full" else None,
                )

            if global_step >= args.max_train_steps:
                break

        if args.validation_prompts is not None and args.validation_epochs > 0 and epoch % args.validation_epochs == 0:
            log_validation(
                vae,
                text_encoder,
                tokenizer,
                low_transformer3d if args.boundary_type != "full" else transformer3d,
                network,
                args,
                config,
                accelerator,
                weight_dtype,
                global_step,
                transformer3d_2=high_transformer3d if args.boundary_type != "full" else None,
            )

        epoch_elapsed = time.time() - epoch_start_time
        logger.info(
            f"===== Epoch {epoch} finished | "
            f"elapsed: {epoch_elapsed:.1f}s ({epoch_elapsed / 60:.1f}min) ====="
        )

        if global_step >= args.max_train_steps:
            break

    # Create the pipeline using the trained modules and save it.
    accelerator.wait_for_everyone()
    logger.info("***** Training finished *****")
    logger.info(f"  Total steps = {global_step}")
    total_elapsed = time.time() - training_start_time
    logger.info(f"  Total elapsed time = {total_elapsed / 3600:.2f} hours")
    logger.info(f"  Final learning rate = {lr_scheduler.get_last_lr()[0]:.6e}")
    if ((args.checkpointing_steps <= 0 or global_step % args.checkpointing_steps or global_step == 0) and
            (global_step != 0 or not os.path.exists(os.path.join(
                args.output_dir, "checkpoint-0" if args.save_state else "checkpoint-0.safetensors"
            )))):
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        if args.save_state:
            path = os.path.join(args.output_dir, f"checkpoint-{global_step}")
            if args.checkpoints_total_limit is not None and accelerator.is_main_process:
                checkpoints = sorted(
                    (p for p in Path(args.output_dir).iterdir()
                     if p.is_dir() and re.fullmatch(r"checkpoint[-_]\d+", p.name) and p != Path(path)),
                    key=lambda p: int(re.split("[-_]", p.name)[-1]),
                )
                for checkpoint in checkpoints[:max(len(checkpoints) - args.checkpoints_total_limit + 1, 0)]:
                    accelerator.defer_checkpoint_removal(checkpoint)
            accelerator.save_state(path)
        else:
            filename = f"checkpoint-{global_step}.safetensors"
            path = os.path.join(args.output_dir, filename)
            state = accelerator.get_lora_state_dict(transformer3d)
            if accelerator.is_main_process:
                metadata = {"format": "pt"}
                if args.use_peft_lora:
                    lora_model = accelerator.unwrap_model(transformer3d)
                    state = get_peft_model_state_dict(lora_model, state_dict=state)
                    alpha = lora_model.peft_config["default"].lora_alpha
                    metadata["peft_lora_alpha"] = str(alpha)
                    comfy_state = convert_peft_lora_to_kohya_lora(state, alpha=alpha)
                    comfy_name = filename.replace(".safetensors", "-compatible_with_comfyui.safetensors")
                    save_model(os.path.join(args.output_dir, comfy_name), comfy_state, metadata={"format": "pt"})
                else:
                    state = {key.split("network.", 1)[1]: value for key, value in state.items() if "network." in key}
                state = {key: value.detach().cpu().contiguous().clone() for key, value in state.items()}
                save_model(path, state, metadata=metadata)
                prune_lora_exports(args.output_dir, args.checkpoints_total_limit, path)
        logger.info(f"Saved checkpoint to {path}")

    accelerator.end_training()


if __name__ == "__main__":
    main()
