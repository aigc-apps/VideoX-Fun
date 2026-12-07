# Adapted from ddpo-pytorch's ddim_with_logprob and Flow-GRPO.
import math

import torch
from diffusers.utils.torch_utils import randn_tensor


def mean_over_action(value, mask):
    if mask is None:
        return value.flatten(1).mean(1)
    active = (mask != 0).expand_as(value)
    return (value * active).flatten(1).sum(1) / active.flatten(1).sum(1).clamp_min(1)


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
        log_prob = mean_over_action(-(prev_sample.detach() - prev_sample_mean).square(), action_mask)
    else:
        active = std > 0
        scale = torch.where(active, std, 1.0)
        residual = (prev_sample.detach().float() - prev_sample_mean) / scale
        value = -0.5 * residual.square() - scale.log() - 0.5 * math.log(2 * math.pi)
        log_prob = mean_over_action(torch.where(active, value, 0.0), action_mask)
    result = (prev_sample, log_prob, prev_sample_mean, diffusion)
    return (*result, sqrt_dt) if return_sqrt_dt else result
