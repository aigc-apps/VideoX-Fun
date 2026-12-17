"""Shared resolution buckets, temporal alignment and pixel transforms for training."""

import numpy as np
import torch
from torchvision import transforms

from .bucket_sampler import (
    ASPECT_RATIO_512,
    ASPECT_RATIO_RANDOM_CROP_512,
    ASPECT_RATIO_RANDOM_CROP_PROB,
    get_closest_ratio,
)
from .utils import get_length_to_frame_num, get_random_downsample_ratio


def _bucket_size(hw, sample_size, ratio, multiple, fixed_size, random_crop, rng):
    """Choose the output height and width, then round both down to the model's stride."""
    if fixed_size is not None:
        size = fixed_size
    elif random_crop:
        if rng is None:
            rng = np.random

        key = rng.choice(list(ASPECT_RATIO_RANDOM_CROP_512), p=ASPECT_RATIO_RANDOM_CROP_PROB)
        size = [side / 512 * sample_size / ratio for side in ASPECT_RATIO_RANDOM_CROP_512[key]]
    else:
        # The aspect-ratio tables use 512 as their base resolution.
        aspect_ratios = {}
        for key, shape in ASPECT_RATIO_512.items():
            aspect_ratios[key] = [side / 512 * sample_size / ratio for side in shape]

        size, _ = get_closest_ratio(*hw, ratios=aspect_ratios)

    return [int(side / multiple) * multiple for side in size]


def get_image_sample_size(
    examples,
    image_size,
    *,
    random_hw_adapt=False,
    fixed_size=None,
    random_crop=False,
    rng=None,
    multiple=16,
    min_sample_size=None,
):
    """Return the shared [height, width] for a batch of images."""
    source_size = examples[0]["pixel_values"].shape[1:3]
    downsample_ratio = 1
    if random_hw_adapt:
        # Only the crop uses the caller's RNG. Image downsampling uses NumPy's global RNG.
        downsample_ratio = get_random_downsample_ratio(image_size, min_sample_size=min_sample_size)

    return _bucket_size(source_size, image_size, downsample_ratio, multiple, fixed_size, random_crop, rng)


def _sample_video_bucket(examples, buckets, rng, preferred_size):
    """Sample a resolution using the smallest clip's average side length as a guide."""
    if rng is None:
        rng = np.random

    min_size = min(np.mean(example["pixel_values"].shape[1:3]) for example in examples)
    sizes = [size for size in buckets if size < min_size * 1.25]
    if not sizes:
        sizes = list(buckets)

    if preferred_size is None:
        return rng.choice(sizes)

    # Give the nearest bucket half the probability and split the rest equally.
    if len(sizes) == 1:
        return rng.choice(sizes, p=[1.0])

    closest = min(sizes, key=lambda size: abs(size - preferred_size))
    other_probability = 0.5 / (len(sizes) - 1)
    probabilities = [0.5 if size == closest else other_probability for size in sizes]
    return rng.choice(sizes, p=probabilities)


def get_video_sample_size(
    examples,
    video_size,
    max_frames,
    frame_interval,
    *,
    image_size=None,
    token_size=None,
    random_hw_adapt=False,
    fixed_size=None,
    random_crop=False,
    multiple=16,
    rng=None,
    crop_rng=None,
    original_size_prob=0.9,
    preferred_size=None,
    frame_start=0,
    frame_offset=1,
):
    """Choose [height, width] and a frame budget. The shortest clip may further limit the frame count."""
    is_image = image_size is not None and examples[0]["data_type"] == "image"
    sample_size = image_size if is_image else video_size
    source_size = examples[0]["pixel_values"].shape[1:3]
    frame_budget = max_frames + frame_interval

    if not random_hw_adapt:
        downsample_ratio = 1
    elif is_image:
        # Mixed image/video datasets can also sample images at the video resolution.
        downsample_ratio = get_random_downsample_ratio(
            image_size,
            image_ratio=[image_size / video_size],
            rng=rng,
            original_size_prob=original_size_prob,
        )
    elif token_size is None:
        downsample_ratio = get_random_downsample_ratio(
            video_size, rng=rng, original_size_prob=original_size_prob
        )
    else:
        # A larger resolution leaves room for fewer frames at the same token budget.
        token_budget = max_frames * token_size**2

        if image_size is None:
            min_size, max_size = 256, video_size
        else:
            min_size, max_size = video_size, image_size

        frames_by_size = get_length_to_frame_num(
            token_budget, min_size, max_size, max_frames, frame_interval,
            frame_start=frame_start, frame_offset=frame_offset,
        )

        selected_size = _sample_video_bucket(examples, frames_by_size, rng, preferred_size)
        downsample_ratio = video_size / selected_size
        frame_budget = frames_by_size[selected_size]

    size = _bucket_size(source_size, sample_size, downsample_ratio, multiple, fixed_size, random_crop, crop_rng)
    return size, frame_budget


def get_video_sample_length(examples, frame_budget, frame_interval, *, frame_offset=1):
    """Fit whole temporal intervals after the initial frames, e.g. 4n + 1 or 17n + 5."""
    shortest_clip = min(len(example["pixel_values"]) for example in examples)
    available_frames = min(int(frame_budget), shortest_clip)
    num_intervals = (available_frames - frame_offset) // frame_interval
    return max(1, num_intervals * frame_interval + frame_offset)


def get_resize_size(size, source_hw, fixed, random_crop):
    """Resize to cover the target before center cropping, or use a fixed size directly."""
    if fixed:
        return size

    height, width = source_hw
    target_height, target_width = size

    if random_crop:
        # Keep the original order of operations: rounding can change the crop by one pixel.
        if target_height / target_width > height / width:
            return target_height, int(width / height * target_height)
        return int(height / width * target_width), target_width

    if target_height / height > target_width / width:
        return target_height, int(width * target_height / height)
    return int(height * target_width / width), target_width


def get_sample_transform(size, source_hw, *, fixed=False, random_crop=False, normalize=True):
    """Resize and center crop with the same geometry for pixels and their conditions."""
    resize = get_resize_size(size, source_hw, fixed, random_crop)
    ops = [
        transforms.Resize(resize, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.CenterCrop(size),
    ]
    if normalize:
        ops.append(transforms.Normalize(mean=[0.5] * 3, std=[0.5] * 3, inplace=True))

    return transforms.Compose(ops)


def to_pixel_values(frames):
    """Convert uint8 frames from (F, H, W, C) to (F, C, H, W) in [0, 1]."""
    return torch.from_numpy(frames).permute(0, 3, 1, 2).contiguous() / 255.0


def get_reference_frame_index(length, first_frame, first_probability=0.4):
    if first_frame:
        return 0

    if length <= 1:
        # Still draw once so that later samples see the same RNG state.
        return np.random.choice(length, p=[1.0])

    other_probability = (1 - first_probability) / (length - 1)
    probabilities = [first_probability] + [other_probability] * (length - 1)
    return np.random.choice(length, p=probabilities)
