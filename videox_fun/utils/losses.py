"""Losses shared by the image, video and audio trainers."""

import torch
import torch.nn.functional as F


def masked_mean(value, mask=None):
    """Return one mean per sample, counting broadcast positions in the denominator."""
    if value.ndim == 1:
        return value if mask is None else value.masked_fill(~mask.bool(), 0)
    if mask is None:
        return value.flatten(1).mean(1)
    active = mask.bool()
    count = active.expand_as(value).sum(dim=tuple(range(1, value.ndim))).clamp_min(1)
    return value.masked_fill(~active, 0).flatten(1).sum(1) / count


def compute_mse_loss(prediction, target, weighting=None, *, generated_mask=None, per_sample=False):
    """FP32 squared error. Timestep weights scale the error, not the denominator."""
    prediction, target = prediction.float(), target.float()
    if generated_mask is not None:
        # Exclude observed values before squaring so their gradients are zero as well.
        prediction = prediction.masked_fill(~generated_mask, 0)
        target = target.masked_fill(~generated_mask, 0)
    if weighting is None and generated_mask is None and not per_sample:
        return F.mse_loss(prediction, target)

    error = F.mse_loss(prediction, target, reduction="none")
    if weighting is not None:
        error = error * weighting.float()
    if generated_mask is None and not per_sample:
        return error.mean()
    loss = masked_mean(error, generated_mask)
    return loss if per_sample else loss.mean()


def compute_motion_loss(prediction, target, *, time_dim=2, pair_mask=None, per_sample=False):
    """Compare adjacent frame differences, with an optional mask over frame pairs."""
    if prediction.size(time_dim) < 2:
        zero = prediction.narrow(time_dim, 0, 0).float().flatten(1).sum(1)
        return zero if per_sample else zero.mean()
    return compute_mse_loss(
        prediction.float().diff(dim=time_dim),
        target.float().diff(dim=time_dim),
        generated_mask=pair_mask,
        per_sample=per_sample,
    )


def compute_flow_matching_loss(
    prediction, target, weighting=None, *, condition_frames=0, generated_mask=None, motion_loss_ratio=0.0
):
    """Flow regression for any layout. Prefix and motion options use [B, C, T, H, W]."""
    if condition_frames and generated_mask is not None:
        raise ValueError("Specify either condition_frames or generated_mask.")
    use_motion = motion_loss_ratio != 0 and prediction.size(2) > 2
    if condition_frames:
        prediction = prediction[:, :, condition_frames:]
        target = target[:, :, condition_frames:]
        if prediction.size(2) == 0:
            return prediction.float().sum()

    if not use_motion or prediction.size(2) < 2:
        return compute_mse_loss(prediction, target, weighting, generated_mask=generated_mask)

    # Accumulate both gradients in FP32 before casting back to the model dtype.
    prediction, target = prediction.float(), target.float()
    if generated_mask is None:
        loss = compute_mse_loss(prediction, target, weighting)
        motion = compute_motion_loss(prediction, target)
        return loss * (1 - motion_loss_ratio) + motion * motion_loss_ratio

    # In mixed T2V/I2V batches, keep the full regression loss for samples with no valid pair.
    pairs = generated_mask[:, :, 1:] & generated_mask[:, :, :-1]
    loss = compute_mse_loss(prediction, target, weighting, generated_mask=generated_mask, per_sample=True)
    motion = compute_motion_loss(prediction, target, pair_mask=pairs, per_sample=True)
    combined = loss * (1 - motion_loss_ratio) + motion * motion_loss_ratio
    return torch.where(pairs.flatten(1).any(1), combined, loss).mean()


def compute_dmd_loss(
    prediction, fake_score, real_score, *, generated_mask=None, score_mask=None,
    normalizer_floor=None, dfd=False,
):
    """Match the critic/teacher direction through a detached regression target.

    TI2V excludes observed positions from both normalization and loss. Forcing
    normalizes the full clip and selects the supervised rows only afterwards.
    """
    if generated_mask is not None and (score_mask is not None or dfd):
        raise ValueError("TI2V normalization cannot be combined with score_mask or DFD.")
    direction = fake_score - real_score
    dims = tuple(range(1, prediction.ndim))
    if dfd:
        scale = 1.0 / ((prediction.float() - real_score.float()).abs().mean(dim=dims, keepdim=True) + 1e-6)
        direction = direction * scale.to(direction.dtype)
        return 0.5 * F.mse_loss(prediction, (prediction - direction).detach())

    distance = prediction - real_score
    if generated_mask is not None:
        scale = masked_mean(distance.float().abs(), generated_mask)
        scale = scale.view(-1, *([1] * (prediction.ndim - 1)))
        direction = torch.where(scale == 0, 0.0, direction / scale)
    else:
        scale = distance.abs().mean(dim=dims, keepdim=True)
        if normalizer_floor is not None:
            scale = scale.clamp_min(normalizer_floor)
        direction = torch.nan_to_num(direction / scale)

    prediction = prediction.double()
    target = (prediction - direction.double()).detach()
    if generated_mask is not None:
        error = F.mse_loss(prediction, target, reduction="none")
        return 0.5 * masked_mean(error, generated_mask).mean()
    if score_mask is not None:
        prediction, target = prediction[score_mask], target[score_mask]
    return 0.5 * F.mse_loss(prediction, target)


def compute_gan_generator_loss(fake_logits, real_logits=None):
    """Pass real logits for the relativistic objective."""
    logits = fake_logits if real_logits is None else fake_logits - real_logits
    return F.softplus(-logits).mean()


def compute_gan_discriminator_loss(*, real_logits=None, fake_logits=None, relativistic=False):
    """Allow separate real/fake backward passes for the standard discriminator."""
    if relativistic:
        if real_logits is None or fake_logits is None:
            raise ValueError("Relativistic loss requires both real and fake logits.")
        return F.softplus(-(real_logits - fake_logits)).mean()
    if real_logits is None and fake_logits is None:
        raise ValueError("Expected real or fake logits.")
    if real_logits is None:
        return F.softplus(fake_logits).mean()
    loss = F.softplus(-real_logits).mean()
    return loss if fake_logits is None else loss + F.softplus(fake_logits).mean()


def compute_grpo_loss(
    ratio, advantages, *, clip_range, valid_count, accumulation_size, kl_per_sample=None, beta=0.0
):
    """Return total, clipped policy and KL losses using the trainer's distributed counts."""
    unclipped = -advantages * ratio
    clipped = -advantages * ratio.clamp(1.0 - clip_range, 1.0 + clip_range)
    # Zero-advantage rollouts still take part in backward to keep ranks in sync.
    valid = advantages.abs() > 0
    policy_loss = (torch.maximum(unclipped, clipped) * valid).sum() / valid_count / accumulation_size
    if kl_per_sample is None:
        return policy_loss, policy_loss, policy_loss.new_zeros(())
    kl_loss = (kl_per_sample * valid).sum() / valid_count / accumulation_size
    return policy_loss + beta * kl_loss, policy_loss, kl_loss
