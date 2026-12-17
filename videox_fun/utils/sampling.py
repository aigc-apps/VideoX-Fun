"""Shared timestep selection and stochastic flow sampling for video pipelines."""

import math

import numpy as np
import torch
import torch.distributed as dist
from diffusers.utils.torch_utils import randn_tensor

from .fm_solvers import retrieve_timesteps as retrieve_timesteps
from .losses import masked_mean


# Modified from https://github.com/THUDM/CogVideo/blob/3710a612d8760f5cdb1741befeebb65b9e0f2fe0/sat/sgm/modules/diffusionmodules/sigma_sampling.py
class DiscreteSampling:
    def __init__(self, num_idx, uniform_sampling=False, start_num_idx=0, sp_size=1):
        self.num_idx = num_idx
        self.start_num_idx = start_num_idx
        self.uniform_sampling = uniform_sampling
        self.is_distributed = dist.is_available() and dist.is_initialized()

        if self.is_distributed and self.uniform_sampling:
            world_size = dist.get_world_size()
            self.rank = dist.get_rank()

            # Each group samples a disjoint interval of the noise schedule.
            group_width = 1
            while world_size % group_width or num_idx % (world_size // group_width):
                group_width += 1
            self.group_num = max(1, world_size // max(group_width, sp_size))
            assert world_size % self.group_num == 0
            self.group_width = world_size // self.group_num
            self.sigma_interval = self.num_idx // self.group_num
            print(
                f"rank={self.rank} world_size={world_size} group_num={self.group_num} "
                f"group_width={self.group_width} sigma_interval={self.sigma_interval}"
            )

    def __call__(self, n_samples, generator=None, device=None):
        start = self.start_num_idx
        length = self.num_idx
        if self.is_distributed and self.uniform_sampling:
            group_index = self.rank // self.group_width
            length = self.sigma_interval
            start += group_index * length

        idx = torch.randint(start, start + length, (n_samples,), generator=generator, device=device)
        if self.is_distributed and self.uniform_sampling:
            print('proc[%d] idx=%s' % (self.rank, idx))
        return idx


# Copied from https://github.com/NVlabs/rcm/blob/main/rcm/utils/denoiser_scaling.py
class RectifiedFlow_TrigFlowWrapper:
    def __init__(self, sigma_data: float = 1.0, t_scaling_factor: float = 1.0):
        assert abs(sigma_data - 1.0) < 1e-6, "sigma_data must be 1.0 for RectifiedFlowScaling"
        self.t_scaling_factor = t_scaling_factor

    def __call__(self, trigflow_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        trigflow_t = trigflow_t.to(torch.float64)
        c_skip = 1 / (torch.cos(trigflow_t) + torch.sin(trigflow_t))
        c_out = -1 * torch.sin(trigflow_t) / (torch.cos(trigflow_t) + torch.sin(trigflow_t))
        c_in = 1 / (torch.cos(trigflow_t) + torch.sin(trigflow_t))
        c_noise = (torch.sin(trigflow_t) / (torch.cos(trigflow_t) + torch.sin(trigflow_t))) * self.t_scaling_factor
        return c_skip, c_out, c_in, c_noise


def sample_trigflow_timesteps(batch_size, device, P_mean=0.0, P_std=1.6):
    """Sample timesteps for training"""
    sigma = torch.randn(batch_size, device=device)
    sigma = (sigma * P_std + P_mean).exp()
    timesteps = torch.arctan(sigma)
    return timesteps


def generate_timestep_with_lognorm(low, high, shape, device="cpu", generator=None):
    """Sample int32 timesteps in [low, high) from a logit-normal distribution."""
    u = torch.normal(mean=0.0, std=1.0, size=shape, device=device, generator=generator)
    t = 1 / (1 + torch.exp(-u)) * (high - low) + low
    return torch.clip(t.to(torch.int32), low, high - 1)


def randomize_denoising_step_indices(
    step_indices, train_sampling_steps, *, device, jitter_ratio=0.3, tail_margin=1,
):
    """Jitter the denoising schedule on CPU and share rank 0's indices across workers."""
    indices = list(step_indices)
    result = [indices[0]]
    for i in range(1, len(indices)):
        # Keep the first step fixed and bound the jitter by the nearest original step.
        gap = indices[i - 1] - indices[i]
        if i + 1 < len(indices):
            gap = min(gap, indices[i] - indices[i + 1])
        limit = int(gap * jitter_ratio)
        jitter = torch.randint(-limit, limit + 1, (1,)).item() if limit > 0 else 0

        value = min(indices[i] + jitter, result[-1] - 1)
        if i == len(indices) - 1:
            value = max(value, int(tail_margin), 1)
        result.append(value)

    result = torch.tensor([max(1, min(train_sampling_steps, value)) for value in result])
    if dist.is_initialized():
        result = result.to(device)
        dist.broadcast(result, src=0)
        result = result.cpu()
    return result


def stochastic_sampling_timesteps(
    num_inference_steps, shift, device, num_timesteps=1000, timestep_list=None
):
    """Shift the training indices once and append the terminal zero for re-noising.

    The default two- and four-step grids use the same midpoint. Explicit
    training indices take precedence, including first-block overrides.
    """
    if timestep_list is not None:
        timesteps = list(timestep_list)
    elif num_inference_steps == 4:
        timesteps = [1000, 750, 500, 250]
    elif num_inference_steps == 2:
        timesteps = [1000, 500]
    else:
        timesteps = np.linspace(num_timesteps, 1, num_inference_steps, dtype=np.float32).tolist()
    timesteps = torch.tensor(timesteps + [0.0], dtype=torch.float32, device=device)
    t = timesteps / num_timesteps
    return shift * t / (1 + (shift - 1) * t) * num_timesteps


def stochastic_sampling_step(
    sample, flow, timesteps, index, generator, *, num_timesteps=1000, weight_dtype=None, noise_dtype=None
):
    """Return the clean prediction and the sample for the next model call.

    A trailing zero consumes a final noise draw, as in blockwise rollouts.
    A grid without that zero ends at the clean prediction (Wan TI2V).
    """
    dtype = weight_dtype or sample.dtype
    sigma = (timesteps[index] / num_timesteps).to(dtype)
    clean = sample - flow * sigma
    if index + 1 == len(timesteps):
        return clean, clean

    next_sigma = (timesteps[index + 1] / num_timesteps).to(dtype)
    noise = randn_tensor(clean.shape, generator=generator, device=sample.device, dtype=noise_dtype or clean.dtype)
    if noise_dtype is not None:
        noise = noise.to(sample.dtype)
    return clean, (1 - next_sigma) * clean + next_sigma * noise


# Adapted from ddpo-pytorch's ddim_with_logprob and Flow-GRPO.
def sde_step_with_logprob(
    self, model_output, timestep, sample, noise_level=0.7, prev_sample=None, generator=None,
    sde_type="sde", return_sqrt_dt=False, use_ref_std_dev=False,
    diffusion_clip=False, diffusion_clip_value=0.45, action_mask=None,
):
    """Sample a flow transition and return its log probability."""
    model_output, sample = model_output.float(), sample.float()
    ts = torch.as_tensor(timestep, device=self.timesteps.device).reshape(-1)
    indices = torch.stack([torch.as_tensor(self.index_for_timestep(t), device=ts.device) for t in ts])
    sigmas = self.sigmas.to(sample.device)
    indices = indices.to(sample.device)
    shape = (-1,) + (1,) * (sample.ndim - 1)
    sigma = sigmas[indices].view(shape)
    sigma_next = sigmas[indices + 1].view(shape)
    dt = sigma_next - sigma
    sqrt_dt = (-dt).clamp_min(0).sqrt()

    if sde_type == "sde":
        if use_ref_std_dev:
            diffusion = sigmas[-1] + (sigmas[1] - sigmas[-1]) * sigma
        else:
            denominator = 1 - torch.where(sigma == 1, sigmas[1], sigma)
            diffusion = noise_level * (sigma / denominator.clamp_min(1e-12)).sqrt()
        if diffusion_clip:
            diffusion = diffusion.minimum(diffusion_clip_value / sqrt_dt.clamp_min(1e-12))
        drift = 0.5 * diffusion.square() / sigma.clamp_min(1e-12)
        prev_sample_mean = sample + dt * (model_output + drift * (sample + (1 - sigma) * model_output))
        std = diffusion * sqrt_dt
    elif sde_type == "cps":
        std = sigma_next * math.sin(noise_level * math.pi / 2)
        clean = sample - sigma * model_output
        estimated_noise = sample + (1 - sigma) * model_output
        prev_sample_mean = (1 - sigma_next) * clean + (sigma_next.square() - std.square()).clamp_min(0).sqrt() * estimated_noise
        diffusion = std
    else:
        raise ValueError(f"Unknown flow sampler {sde_type!r}")

    if prev_sample is None:
        noise = randn_tensor(prev_sample_mean.shape, generator=generator, device=prev_sample_mean.device, dtype=prev_sample_mean.dtype)
        prev_sample = prev_sample_mean + std * noise
    else:
        prev_sample = prev_sample.float()

    if sde_type == "cps":
        log_prob = masked_mean(-(prev_sample.detach() - prev_sample_mean).square(), action_mask)
    else:
        active = std > 0
        scale = torch.where(active, std, 1.0)
        residual = (prev_sample.detach().float() - prev_sample_mean) / scale
        value = -0.5 * residual.square() - scale.log() - 0.5 * math.log(2 * math.pi)
        log_prob = masked_mean(torch.where(active, value, 0.0), action_mask)
    result = (prev_sample, log_prob, prev_sample_mean, diffusion)
    return (*result, sqrt_dt) if return_sqrt_dt else result
