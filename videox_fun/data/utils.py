import gc
import math
import os
import random
from contextlib import contextmanager

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from packaging import version as pver
from PIL import Image

try:
    from decord import VideoReader
    HAS_DECORD = True
except ImportError:
    HAS_DECORD = False
    print("Warning: decord is not installed. Falling back to PyAV for video reading. "
          "Install decord for better performance: pip install decord")

VIDEO_READER_TIMEOUT = 20


class AVVideoReader:
    """A VideoReader implementation using PyAV as a fallback when decord is unavailable.
    
    Provides the same interface as decord.VideoReader:
    - len(reader) returns total frame count
    - reader.get_batch(indices) returns a BatchFrames object with .asnumpy()
    - reader.get_avg_fps() returns the average FPS
    """
    def __init__(self, uri, num_threads=1, **kwargs):
        import av
        self._container = av.open(uri)
        self._stream = self._container.streams.video[0]
        self._stream.thread_type = 'AUTO'
        self._num_frames = self._stream.frames
        # Some videos may not report frame count; decode to count
        if self._num_frames == 0:
            for _ in self._container.decode(video=0):
                self._num_frames += 1
            self._container.seek(0)
        self._avg_fps = float(self._stream.average_rate) if self._stream.average_rate else 24.0

    def __len__(self):
        return self._num_frames

    def get_avg_fps(self):
        return self._avg_fps

    def get_batch(self, indices):
        """Read frames at specified indices. Returns an object with .asnumpy() method."""
        import av
        indices_set = set(indices)
        max_idx = max(indices)
        frames_dict = {}

        self._container.seek(0)
        frame_idx = 0
        for frame in self._container.decode(video=0):
            if frame_idx in indices_set:
                frames_dict[frame_idx] = frame.to_ndarray(format='rgb24')
            if frame_idx >= max_idx:
                break
            frame_idx += 1

        # Assemble frames in requested order
        frames = [frames_dict[i] for i in indices]
        return _AVBatchFrames(frames)

    def __del__(self):
        if hasattr(self, '_container') and self._container is not None:
            self._container.close()


class _AVBatchFrames:
    """Wrapper to mimic decord's batch result with .asnumpy() interface."""
    def __init__(self, frames):
        self._frames = frames

    def asnumpy(self):
        return np.stack(self._frames)


def get_video_sample_rng(seed, epoch, dataset_length, idx):
    """Return a video RNG keyed by seed, epoch and index, or None for the worker RNG."""
    if seed is None:
        return None
    epoch = int(epoch) if epoch is not None else 0
    return random.Random(int(seed) + epoch * dataset_length + int(idx))


def get_random_downsample_ratio(
    sample_size, image_ratio=(), all_choices=False, rng=None, *, original_size_prob=0.9, min_sample_size=None,
):
    """Sample a downsampling factor or return the candidate factors without drawing."""
    if min_sample_size is not None:
        # High-resolution image training uses finer steps and a minimum output size.
        ratios = [1.0, 1.1, 1.2, 1.25, 1.33, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0]
        max_ratio = sample_size / min_sample_size
        choices = sorted(r for r in set(ratios).union(image_ratio) if 1.0 <= r <= max_ratio) or [1.0]
    else:
        choices = [1]
        if sample_size >= 768:
            choices.extend([1.25, 1.5])
        if sample_size >= 1024:
            choices.append(2)
        if sample_size >= 1536:
            choices.extend([2.5, 3])
        if sample_size >= 512:
            # Preserve order and duplicate factors, which affect sampling probabilities.
            choices.extend(image_ratio)

    if all_choices:
        return choices

    probabilities = [1.0]
    if len(choices) > 1:
        remaining = len(choices) - 1
        probabilities = [original_size_prob] + [(1.0 - original_size_prob) / remaining] * remaining
    # Draw even for a single choice to keep the training RNG sequence unchanged.
    rng = np.random if rng is None else rng
    return rng.choice(choices, p=np.array(probabilities))


def get_length_to_frame_num(
    token_length, min_sample_size, max_sample_size, max_frames, frame_interval, *, frame_start=0, frame_offset=1,
):
    """Map resolution buckets to frame counts under a token budget.

    Subtract frame_start before rounding down to the temporal stride, then add
    frame_offset. The final resolution is included even between bucket sizes.
    """
    sample_sizes = list(range(min_sample_size, max_sample_size, 128))
    sample_sizes.append(max_sample_size)
    length_to_frame_num = {}
    for size in sample_sizes:
        frames = min(token_length / size / size, max_frames)
        length_to_frame_num[size] = (frames - frame_start) // frame_interval * frame_interval + frame_offset
    return length_to_frame_num


def limit_train_samples(dataset, max_train_samples):
    """Limit the records used by both the dataset and its bucket sampler."""
    if max_train_samples is None:
        return
    if max_train_samples < 1:
        raise ValueError("--max_train_samples must be positive.")
    dataset.dataset = dataset.dataset[:max_train_samples]
    dataset.length = len(dataset.dataset)


def tile_batch(batch, token_budget):
    """Repeat complete samples in place when a clip uses a fraction of the pixel budget."""
    batch_size, frames, _, height, width = batch["pixel_values"].shape
    tokens = frames * height * width
    repeats = 4 if tokens <= token_budget // 16 else 2 if tokens <= token_budget // 4 else 1
    if repeats == 1:
        return

    for key, value in batch.items():
        if torch.is_tensor(value) and value.ndim and value.size(0) == batch_size:
            batch[key] = value.repeat((repeats,) + (1,) * (value.ndim - 1))
        elif isinstance(value, (list, tuple)) and len(value) == batch_size:
            batch[key] = value * repeats


def crop_video_batch(
    batch, max_frames, frame_interval, *, random_frame_crop=False, token_sample_size=None,
    rng=None, index_rng=None, frame_offset=1, patch_size_t=None, token_length=None,
):
    """Crop aligned pixel frames in place and return the sampled token budget.

    Pass token_sample_size to sample a budget or token_length to reuse an existing one.
    Use the same index_rng seed on all ranks when sampling a shared budget.
    """
    if not random_frame_crop and token_sample_size is None and token_length is None:
        return None

    _, frames, _, height, width = batch["pixel_values"].shape
    frames = min(frames, max_frames)
    if random_frame_crop:
        choices = list(range(frame_interval + frame_offset, max_frames + 1, frame_interval))
        if choices:
            # Keep the longest clip 90% of the time. Split the rest evenly among shorter clips.
            probs = [1.0]
            if len(choices) > 1:
                shorter = len(choices) - 1
                probs = [(1.0 - 0.9) / shorter] * shorter + [0.9]
            rng = np.random if rng is None else rng
            frames = min(frames, rng.choice(choices, p=probs))

    if token_length is None and token_sample_size is not None:
        max_size = max(256, token_sample_size)
        sizes = list(range(256, max_size, 128)) + [max_size]
        index_rng = np.random if index_rng is None else index_rng
        token_length = index_rng.choice([size ** 2 * max_frames for size in sizes])
    if token_length is not None:
        frames = min(frames, token_length // (height * width))

    # Slice pixels, not latent steps. S2V prepends its own reference frame.
    steps = (int(frames) - frame_offset) // frame_interval
    if patch_size_t:
        steps -= (steps + 1) % patch_size_t
    min_frames = 1 if frame_offset else frame_interval
    frames = max(min_frames, steps * frame_interval + frame_offset)
    for key in (
        "pixel_values", "mask_pixel_values", "mask", "control_pixel_values",
        "control_camera_values", "face_pixel_values", "background_pixel_values",
    ):
        if torch.is_tensor(batch.get(key)) and batch[key].ndim >= 2:
            batch[key] = batch[key][:, :frames]
    return token_length


def sample_clip_start(video_length, clip_length, drop_start=0.0, random_start=True, rng=None):
    """Pick the first frame index of a contiguous clip.

    `video_length` is the usable tail boundary (already scaled by `video_length_drop_end`) and
    `clip_length` the span the clip covers, so `video_length - clip_length` is the last valid start.
    With `random_start` the start is drawn uniformly over every valid position, which is the temporal
    augmentation training sets want; with `random_start=False` it is pinned to the
    `video_length_drop_start` boundary, so validation/eval datasets rebuild the very same clip on
    every pass and their metrics stay comparable across steps. The head boundary is clamped to the
    last valid start, hence a clip that already fills the usable range can never run past the video.

    Note this only decides *where* a clip starts; how many frames it yields stays the caller's
    business, since the dataset classes differ in that formula.
    """
    last_valid_start = max(video_length - clip_length, 0)
    start_idx = min(int(drop_start * video_length), last_valid_start)
    if random_start and last_valid_start > start_idx:
        start_idx = (random if rng is None else rng).randint(start_idx, last_valid_start)
    return start_idx


def resize_mask(mask, latent, process_first_frame_only=True):
    """Resize a video mask to latent dimensions, optionally preserving the first frame separately."""
    frames, height, width = latent.shape[2:]
    if not process_first_frame_only:
        return F.interpolate(mask, size=(frames, height, width), mode="trilinear", align_corners=False)

    first = F.interpolate(mask[:, :, :1], size=(1, height, width), mode="trilinear", align_corners=False)
    if frames == 1:
        return first
    rest = F.interpolate(mask[:, :, 1:], size=(frames - 1, height, width), mode="trilinear", align_corners=False)
    return torch.cat([first, rest], dim=2)


def get_random_mask(shape, image_start_only=False):
    f, c, h, w = shape
    mask = torch.zeros((f, 1, h, w), dtype=torch.uint8)

    if not image_start_only:
        if f != 1:
            mask_index = np.random.choice([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], p=[0.20, 0.2, 0.15, 0.10, 0.05, 0.05, 0.05, 0.1, 0.05, 0.05]) 
        else:
            mask_index = np.random.choice([0, 1, 7, 8], p = [0.2, 0.7, 0.05, 0.05])
        if mask_index == 0:
            # Full-frame static rectangle, widened so large regions are reachable: side ratio in
            # [1/2, 9/10] gives an area span of ~[25%, 81%], covering the ~64% (0.8 x 0.8) inpaint
            # masks used at inference. The block is placed fully in-frame (start sampled within
            # [0, dim - block]) so the intended coverage materializes instead of being clipped by a
            # random center near the border.
            block_size_x = torch.randint(w // 2, w * 9 // 10, (1,)).item()  # Width range of the block
            block_size_y = torch.randint(h // 2, h * 9 // 10, (1,)).item()  # Height range of the block

            start_x = torch.randint(0, w - block_size_x + 1, (1,)).item()
            start_y = torch.randint(0, h - block_size_y + 1, (1,)).item()
            mask[:, :, start_y:start_y + block_size_y, start_x:start_x + block_size_x] = 1
        elif mask_index == 1:
            mask[:, :, :, :] = 1
        elif mask_index == 2:
            mask_frame_index = np.random.randint(1, 5)
            mask[mask_frame_index:, :, :, :] = 1
        elif mask_index == 3:
            mask_frame_index = np.random.randint(1, 5)
            mask[mask_frame_index:-mask_frame_index, :, :, :] = 1
        elif mask_index == 4:
            center_x = torch.randint(0, w, (1,)).item()
            center_y = torch.randint(0, h, (1,)).item()
            block_size_x = torch.randint(w // 4, w // 4 * 3, (1,)).item()  # Width range of the block
            block_size_y = torch.randint(h // 4, h // 4 * 3, (1,)).item()  # Height range of the block

            start_x = max(center_x - block_size_x // 2, 0)
            end_x = min(center_x + block_size_x // 2, w)
            start_y = max(center_y - block_size_y // 2, 0)
            end_y = min(center_y + block_size_y // 2, h)

            mask_frame_before = np.random.randint(0, f // 2)
            mask_frame_after = np.random.randint(f // 2, f)
            mask[mask_frame_before:mask_frame_after, :, start_y:end_y, start_x:end_x] = 1
        elif mask_index == 5:
            mask = torch.randint(0, 2, (f, 1, h, w), dtype=torch.uint8)
        elif mask_index == 6:
            num_frames_to_mask = random.randint(1, max(f // 2, 1))
            frames_to_mask = random.sample(range(f), num_frames_to_mask)

            for i in frames_to_mask:
                block_height = random.randint(1, h // 4)
                block_width = random.randint(1, w // 4)
                top_left_y = random.randint(0, h - block_height)
                top_left_x = random.randint(0, w - block_width)
                mask[i, 0, top_left_y:top_left_y + block_height, top_left_x:top_left_x + block_width] = 1
        elif mask_index == 7:
            center_x = torch.randint(0, w, (1,)).item()
            center_y = torch.randint(0, h, (1,)).item()
            a = torch.randint(min(w, h) // 8, min(w, h) // 4, (1,)).item()  # Semi-major axis
            b = torch.randint(min(h, w) // 8, min(h, w) // 4, (1,)).item()  # Semi-minor axis

            # Vectorized ellipse mask using meshgrid, applied to every frame of the clip
            y_grid, x_grid = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing='ij')
            mask[:, 0, :, :] = (((y_grid - center_y) ** 2) / (b ** 2) + ((x_grid - center_x) ** 2) / (a ** 2) < 1).to(torch.uint8)
        elif mask_index == 8:
            center_x = torch.randint(0, w, (1,)).item()
            center_y = torch.randint(0, h, (1,)).item()
            radius = torch.randint(min(h, w) // 8, min(h, w) // 4, (1,)).item()
            # Vectorized circle mask using meshgrid, applied to every frame of the clip
            y_grid, x_grid = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing='ij')
            mask[:, 0, :, :] = ((y_grid - center_y) ** 2 + (x_grid - center_x) ** 2 < radius ** 2).to(torch.uint8)
        elif mask_index == 9:
            for idx in range(f):
                if np.random.rand() > 0.5:
                    mask[idx, :, :, :] = 1
        else:
            raise ValueError(f"The mask_index {mask_index} is not defined")
    else:
        if f != 1:
            mask[1:, :, :, :] = 1
        else:
            mask[:, :, :, :] = 1
    return mask

@contextmanager
def VideoReader_contextmanager(*args, **kwargs):
    if HAS_DECORD:
        vr = VideoReader(*args, **kwargs)
    else:
        vr = AVVideoReader(*args, **kwargs)
    try:
        yield vr
    finally:
        del vr
        gc.collect()

def get_video_reader_batch(video_reader, batch_index):
    frames = video_reader.get_batch(batch_index).asnumpy()
    return frames

def resize_frame(frame, target_short_side):
    h, w, _ = frame.shape
    if h < w:
        if target_short_side > h:
            return frame
        new_h = target_short_side
        new_w = int(target_short_side * w / h)
    else:
        if target_short_side > w:
            return frame
        new_w = target_short_side
        new_h = int(target_short_side * h / w)
    
    resized_frame = cv2.resize(frame, (new_w, new_h))
    return resized_frame

def padding_image(images, new_width, new_height):
    new_image = Image.new('RGB', (new_width, new_height), (255, 255, 255))

    aspect_ratio = images.width / images.height
    if new_width / new_height > 1:
        if aspect_ratio > new_width / new_height:
            new_img_width = new_width
            new_img_height = int(new_img_width / aspect_ratio)
        else:
            new_img_height = new_height
            new_img_width = int(new_img_height * aspect_ratio)
    else:
        if aspect_ratio > new_width / new_height:
            new_img_width = new_width
            new_img_height = int(new_img_width / aspect_ratio)
        else:
            new_img_height = new_height
            new_img_width = int(new_img_height * aspect_ratio)

    resized_img = images.resize((new_img_width, new_img_height))

    paste_x = (new_width - new_img_width) // 2
    paste_y = (new_height - new_img_height) // 2

    new_image.paste(resized_img, (paste_x, paste_y))

    return new_image

def resize_image_with_target_area(img: Image.Image, target_area: int = 1024 * 1024) -> Image.Image:
    """
    Resize PIL image to approximately target_area pixels while maintaining original aspect ratio,
    and ensure new width and height are multiples of 32.

    Args:
        img (PIL.Image.Image): Input image
        target_area (int): Target pixel area, e.g., 1024*1024 = 1048576

    Returns:
        PIL.Image.Image: Resized image
    """
    orig_w, orig_h = img.size
    if orig_w == 0 or orig_h == 0:
        raise ValueError("Input image has zero width or height.")

    ratio = orig_w / orig_h
    ideal_width = math.sqrt(target_area * ratio)
    ideal_height = ideal_width / ratio

    new_width = round(ideal_width / 32) * 32
    new_height = round(ideal_height / 32) * 32

    new_width = max(32, new_width)
    new_height = max(32, new_height)

    new_width = int(new_width)
    new_height = int(new_height)

    resized_img = img.resize((new_width, new_height), Image.LANCZOS)
    return resized_img

class Camera(object):
    """Copied from https://github.com/hehao13/CameraCtrl/blob/main/inference.py
    """
    def __init__(self, entry):
        fx, fy, cx, cy = entry[1:5]
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        w2c_mat = np.array(entry[7:]).reshape(3, 4)
        w2c_mat_4x4 = np.eye(4)
        w2c_mat_4x4[:3, :] = w2c_mat
        self.w2c_mat = w2c_mat_4x4
        self.c2w_mat = np.linalg.inv(w2c_mat_4x4)

def custom_meshgrid(*args):
    """Copied from https://github.com/hehao13/CameraCtrl/blob/main/inference.py
    """
    # ref: https://pytorch.org/docs/stable/generated/torch.meshgrid.html?highlight=meshgrid#torch.meshgrid
    if pver.parse(torch.__version__) < pver.parse('1.10'):
        return torch.meshgrid(*args)
    else:
        return torch.meshgrid(*args, indexing='ij')

def get_relative_pose(cam_params):
    """Copied from https://github.com/hehao13/CameraCtrl/blob/main/inference.py
    """
    abs_w2cs = [cam_param.w2c_mat for cam_param in cam_params]
    abs_c2ws = [cam_param.c2w_mat for cam_param in cam_params]
    cam_to_origin = 0
    target_cam_c2w = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, -cam_to_origin],
        [0, 0, 1, 0],
        [0, 0, 0, 1]
    ])
    abs2rel = target_cam_c2w @ abs_w2cs[0]
    ret_poses = [target_cam_c2w, ] + [abs2rel @ abs_c2w for abs_c2w in abs_c2ws[1:]]
    ret_poses = np.array(ret_poses, dtype=np.float32)
    return ret_poses

def ray_condition(K, c2w, H, W, device):
    """Copied from https://github.com/hehao13/CameraCtrl/blob/main/inference.py
    """
    # c2w: B, V, 4, 4
    # K: B, V, 4

    B = K.shape[0]

    j, i = custom_meshgrid(
        torch.linspace(0, H - 1, H, device=device, dtype=c2w.dtype),
        torch.linspace(0, W - 1, W, device=device, dtype=c2w.dtype),
    )
    i = i.reshape([1, 1, H * W]).expand([B, 1, H * W]) + 0.5  # [B, HxW]
    j = j.reshape([1, 1, H * W]).expand([B, 1, H * W]) + 0.5  # [B, HxW]

    fx, fy, cx, cy = K.chunk(4, dim=-1)  # B,V, 1

    zs = torch.ones_like(i)  # [B, HxW]
    xs = (i - cx) / fx * zs
    ys = (j - cy) / fy * zs
    zs = zs.expand_as(ys)

    directions = torch.stack((xs, ys, zs), dim=-1)  # B, V, HW, 3
    directions = directions / directions.norm(dim=-1, keepdim=True)  # B, V, HW, 3

    rays_d = directions @ c2w[..., :3, :3].transpose(-1, -2)  # B, V, 3, HW
    rays_o = c2w[..., :3, 3]  # B, V, 3
    rays_o = rays_o[:, :, None].expand_as(rays_d)  # B, V, 3, HW
    # c2w @ dirctions
    rays_dxo = torch.cross(rays_o, rays_d)
    plucker = torch.cat([rays_dxo, rays_d], dim=-1)
    plucker = plucker.reshape(B, c2w.shape[1], H, W, 6)  # B, V, H, W, 6
    # plucker = plucker.permute(0, 1, 4, 2, 3)
    return plucker

def process_pose_file(pose_file_path, width=672, height=384, original_pose_width=1280, original_pose_height=720, device='cpu', return_poses=False):
    """Modified from https://github.com/hehao13/CameraCtrl/blob/main/inference.py
    """
    with open(pose_file_path, 'r') as f:
        poses = f.readlines()

    poses = [pose.strip().split(' ') for pose in poses[1:]]
    cam_params = [[float(x) for x in pose] for pose in poses]
    if return_poses:
        return cam_params
    else:
        cam_params = [Camera(cam_param) for cam_param in cam_params]

        sample_wh_ratio = width / height
        pose_wh_ratio = original_pose_width / original_pose_height  # Assuming placeholder ratios, change as needed

        if pose_wh_ratio > sample_wh_ratio:
            resized_ori_w = height * pose_wh_ratio
            for cam_param in cam_params:
                cam_param.fx = resized_ori_w * cam_param.fx / width
        else:
            resized_ori_h = width / pose_wh_ratio
            for cam_param in cam_params:
                cam_param.fy = resized_ori_h * cam_param.fy / height

        intrinsic = np.asarray([[cam_param.fx * width,
                                cam_param.fy * height,
                                cam_param.cx * width,
                                cam_param.cy * height]
                                for cam_param in cam_params], dtype=np.float32)

        K = torch.as_tensor(intrinsic)[None]  # [1, 1, 4]
        c2ws = get_relative_pose(cam_params)  # Assuming this function is defined elsewhere
        c2ws = torch.as_tensor(c2ws)[None]  # [1, n_frame, 4, 4]
        plucker_embedding = ray_condition(K, c2ws, height, width, device=device)[0].permute(0, 3, 1, 2).contiguous()  # V, 6, H, W
        plucker_embedding = plucker_embedding[None]
        plucker_embedding = rearrange(plucker_embedding, "b f c h w -> b f h w c")[0]
        return plucker_embedding

def process_pose_params(cam_params, width=672, height=384, original_pose_width=1280, original_pose_height=720, device='cpu'):
    """Modified from https://github.com/hehao13/CameraCtrl/blob/main/inference.py
    """
    cam_params = [Camera(cam_param) for cam_param in cam_params]

    sample_wh_ratio = width / height
    pose_wh_ratio = original_pose_width / original_pose_height  # Assuming placeholder ratios, change as needed

    if pose_wh_ratio > sample_wh_ratio:
        resized_ori_w = height * pose_wh_ratio
        for cam_param in cam_params:
            cam_param.fx = resized_ori_w * cam_param.fx / width
    else:
        resized_ori_h = width / pose_wh_ratio
        for cam_param in cam_params:
            cam_param.fy = resized_ori_h * cam_param.fy / height

    intrinsic = np.asarray([[cam_param.fx * width,
                            cam_param.fy * height,
                            cam_param.cx * width,
                            cam_param.cy * height]
                            for cam_param in cam_params], dtype=np.float32)

    K = torch.as_tensor(intrinsic)[None]  # [1, 1, 4]
    c2ws = get_relative_pose(cam_params)  # Assuming this function is defined elsewhere
    c2ws = torch.as_tensor(c2ws)[None]  # [1, n_frame, 4, 4]
    plucker_embedding = ray_condition(K, c2ws, height, width, device=device)[0].permute(0, 3, 1, 2).contiguous()  # V, 6, H, W
    plucker_embedding = plucker_embedding[None]
    plucker_embedding = rearrange(plucker_embedding, "b f c h w -> b f h w c")[0]
    return plucker_embedding

# ---------------------------------------------------------------------------
# LingBot-World camera / plücker-embedding utilities.
# Modified from https://github.com/Wan-Video/Wan2.1 (lingbot-world)
# Reference: repo/lingbot-world/wan/utils/cam_utils.py, wan/image2video.py
#
# Core functions are ported verbatim from the lingbot-world repo so the camera
# control integration stays self-contained; `prepare_lingbot_dit_cond_dict`
# reproduces the camera preparation of the reference image2video pipeline.
# ---------------------------------------------------------------------------
def interpolate_camera_poses(
    src_indices: np.ndarray,
    src_rot_mat: np.ndarray,
    src_trans_vec: np.ndarray,
    tgt_indices: np.ndarray,
) -> torch.Tensor:
    from scipy.interpolate import interp1d
    from scipy.spatial.transform import Rotation, Slerp

    # interpolate translation
    interp_func_trans = interp1d(
        src_indices,
        src_trans_vec,
        axis=0,
        kind='linear',
        bounds_error=False,
        fill_value="extrapolate",
    )
    interpolated_trans_vec = interp_func_trans(tgt_indices)

    # interpolate rotation
    src_quat_vec = Rotation.from_matrix(src_rot_mat)
    # ensure there is no sudden change in qw
    quats = src_quat_vec.as_quat().copy()  # [N, 4]
    for i in range(1, len(quats)):
        if np.dot(quats[i], quats[i - 1]) < 0:
            quats[i] = -quats[i]
    src_quat_vec = Rotation.from_quat(quats)
    slerp_func_rot = Slerp(src_indices, src_quat_vec)
    interpolated_rot_quat = slerp_func_rot(tgt_indices)
    interpolated_rot_mat = interpolated_rot_quat.as_matrix()

    poses = np.zeros((len(tgt_indices), 4, 4))
    poses[:, :3, :3] = interpolated_rot_mat
    poses[:, :3, 3] = interpolated_trans_vec
    poses[:, 3, 3] = 1.0
    return torch.from_numpy(poses).float()


def SE3_inverse(T: torch.Tensor) -> torch.Tensor:
    Rot = T[:, :3, :3]  # [B,3,3]
    trans = T[:, :3, 3:]  # [B,3,1]
    R_inv = Rot.transpose(-1, -2)
    t_inv = -torch.bmm(R_inv, trans)
    T_inv = torch.eye(4, device=T.device, dtype=T.dtype)[None, :, :].repeat(T.shape[0], 1, 1)
    T_inv[:, :3, :3] = R_inv
    T_inv[:, :3, 3:] = t_inv
    return T_inv


def compute_relative_poses(
    c2ws_mat: torch.Tensor,
    framewise: bool = False,
    normalize_trans: bool = True,
) -> torch.Tensor:
    ref_w2cs = SE3_inverse(c2ws_mat[0:1])
    relative_poses = torch.matmul(ref_w2cs, c2ws_mat)
    # ensure identity matrix for 1st frame
    relative_poses[0] = torch.eye(4, device=c2ws_mat.device, dtype=c2ws_mat.dtype)
    if framewise:
        # compute pose between i and i+1
        relative_poses_framewise = torch.bmm(SE3_inverse(relative_poses[:-1]), relative_poses[1:])
        relative_poses[1:] = relative_poses_framewise
    if normalize_trans:
        # note refer to camctrl2: "we scale the coordinate inputs to roughly 1
        # standard deviation to simplify model learning."
        translations = relative_poses[:, :3, 3]  # [f, 3]
        max_norm = torch.norm(translations, dim=-1).max()
        # only normalize when moving
        if max_norm > 0:
            relative_poses[:, :3, 3] = translations / max_norm
    return relative_poses


@torch.no_grad()
def create_meshgrid(n_frames: int, height: int, width: int, bias: float = 0.5, device='cuda', dtype=torch.float32) -> torch.Tensor:
    x_range = torch.arange(width, device=device, dtype=dtype)
    y_range = torch.arange(height, device=device, dtype=dtype)
    grid_y, grid_x = torch.meshgrid(y_range, x_range, indexing='ij')
    grid_xy = torch.stack([grid_x, grid_y], dim=-1).view([-1, 2]) + bias  # [h*w, 2]
    grid_xy = grid_xy[None, ...].repeat(n_frames, 1, 1)  # [f, h*w, 2]
    return grid_xy


def get_plucker_embeddings(
    c2ws_mat: torch.Tensor,
    Ks: torch.Tensor,
    height: int,
    width: int,
    only_rays_d: bool = False,
):
    n_frames = c2ws_mat.shape[0]
    grid_xy = create_meshgrid(n_frames, height, width, device=c2ws_mat.device, dtype=c2ws_mat.dtype)  # [f, h*w, 2]
    fx, fy, cx, cy = Ks.chunk(4, dim=-1)  # [f, 1]

    i = grid_xy[..., 0]  # [f, h*w]
    j = grid_xy[..., 1]  # [f, h*w]
    zs = torch.ones_like(i)  # [f, h*w]
    xs = (i - cx) / fx * zs
    ys = (j - cy) / fy * zs

    directions = torch.stack([xs, ys, zs], dim=-1)  # [f, h*w, 3]
    directions = directions / directions.norm(dim=-1, keepdim=True)  # [f, h*w, 3]

    rays_d = directions @ c2ws_mat[:, :3, :3].transpose(-1, -2)  # [f, h*w, 3]
    if only_rays_d:
        plucker_embeddings = rays_d  # [f, h*w, 3]
        plucker_embeddings = plucker_embeddings.view([n_frames, height, width, 3])
    else:
        rays_o = c2ws_mat[:, :3, 3]  # [f, 3]
        rays_o = rays_o[:, None, :].expand_as(rays_d)  # [f, h*w, 3]
        plucker_embeddings = torch.cat([rays_o, rays_d], dim=-1)  # [f, h*w, 6]
        plucker_embeddings = plucker_embeddings.view([n_frames, height, width, 6])
    return plucker_embeddings


def get_Ks_transformed(
    Ks: torch.Tensor,
    height_org: int,
    width_org: int,
    height_resize: int,
    width_resize: int,
    height_final: int,
    width_final: int,
):
    fx, fy, cx, cy = Ks.chunk(4, dim=-1)  # [f, 1]

    scale_x = width_resize / width_org
    scale_y = height_resize / height_org

    fx_resize = fx * scale_x
    fy_resize = fy * scale_y
    cx_resize = cx * scale_x
    cy_resize = cy * scale_y

    crop_offset_x = (width_resize - width_final) / 2
    crop_offset_y = (height_resize - height_final) / 2

    cx_final = cx_resize - crop_offset_x
    cy_final = cy_resize - crop_offset_y

    Ks_transformed = torch.zeros_like(Ks)
    Ks_transformed[:, 0:1] = fx_resize
    Ks_transformed[:, 1:2] = fy_resize
    Ks_transformed[:, 2:3] = cx_final
    Ks_transformed[:, 3:4] = cy_final

    return Ks_transformed


def prepare_lingbot_dit_cond_dict(
    action_path,
    frame_num,
    height,
    width,
    device,
    dtype=torch.bfloat16,
    control_type='cam',
    vae_stride=(4, 8, 8),
    patch_size=(1, 2, 2),
    intrinsics_org_height=480,
    intrinsics_org_width=832,
):
    """Build the camera condition dict used by WanTransformer3DModel_LingbotWorld.

    Mirrors the camera preparation in repo/lingbot-world/wan/image2video.py.

    Args:
        action_path (str): directory containing ``poses.npy`` and ``intrinsics.npy``.
        frame_num (int): desired number of frames (4n+1). It may be reduced to
            match the available camera trajectory length.
        height (int), width (int): target video resolution in pixels.
        device: torch device for the produced tensors.

    Returns:
        (dict, int): a dict ``{"c2ws_plucker_emb": (tensor[1, C, lat_f, lat_h, lat_w],)}``
        and the (possibly adjusted) ``frame_num`` which the caller MUST use so
        that the latent shapes stay aligned.
    """
    assert control_type == 'cam', "Only 'cam' control_type is currently supported."

    c2ws = np.load(os.path.join(action_path, "poses.npy"))  # opencv coordinate
    len_c2ws = ((len(c2ws) - 1) // 4) * 4 + 1
    frame_num = min(frame_num, len_c2ws)
    c2ws = c2ws[:frame_num]

    lat_h = height // vae_stride[1]
    lat_w = width // vae_stride[2]
    lat_f = (frame_num - 1) // vae_stride[0] + 1

    Ks = torch.from_numpy(np.load(os.path.join(action_path, "intrinsics.npy"))).float()
    # Intrinsics are provided for the original (480p) size; transform to (h, w).
    Ks = get_Ks_transformed(
        Ks,
        height_org=intrinsics_org_height,
        width_org=intrinsics_org_width,
        height_resize=height,
        width_resize=width,
        height_final=height,
        width_final=width,
    )
    Ks = Ks[0]

    len_c2ws = len(c2ws)
    c2ws_infer = interpolate_camera_poses(
        src_indices=np.linspace(0, len_c2ws - 1, len_c2ws),
        src_rot_mat=c2ws[:, :3, :3],
        src_trans_vec=c2ws[:, :3, 3],
        tgt_indices=np.linspace(0, len_c2ws - 1, int((len_c2ws - 1) // 4) + 1),
    )
    c2ws_infer = compute_relative_poses(c2ws_infer, framewise=True)
    Ks = Ks.repeat(len(c2ws_infer), 1)

    c2ws_infer = c2ws_infer.to(device)
    Ks = Ks.to(device)

    c2ws_plucker_emb = get_plucker_embeddings(c2ws_infer, Ks, height, width, only_rays_d=False)
    c2ws_plucker_emb = rearrange(
        c2ws_plucker_emb,
        'f (h c1) (w c2) c -> (f h w) (c c1 c2)',
        c1=int(height // lat_h),
        c2=int(width // lat_w),
    )
    c2ws_plucker_emb = c2ws_plucker_emb[None, ...]  # [b, f*h*w, c]
    c2ws_plucker_emb = rearrange(
        c2ws_plucker_emb, 'b (f h w) c -> b c f h w', f=lat_f, h=lat_h, w=lat_w
    ).to(dtype)

    dit_cond_dict = {"c2ws_plucker_emb": (c2ws_plucker_emb,)}
    return dit_cond_dict, frame_num


def prepare_lingbot_batch_dit_cond_dict(
    c2ws_batch, intrinsics_batch, intrinsics_org_hw_batch, *, batch_size,
    frame_num, height, width, device, dtype, control_type, vae_stride, patch_size,
):
    """Build a separate camera condition for each training sample."""
    if c2ws_batch is None:
        c2ws_batch = [None] * batch_size
        intrinsics_batch = [None] * batch_size
        intrinsics_org_hw_batch = [None] * batch_size
    if intrinsics_batch is None or intrinsics_org_hw_batch is None:
        raise ValueError("Camera trajectory, intrinsics and calibration sizes must have matching batches.")
    entries = list(zip(c2ws_batch, intrinsics_batch, intrinsics_org_hw_batch, strict=True))
    if not entries or batch_size % len(entries):
        raise ValueError("Camera condition count does not match the training batch size.")
    entries *= batch_size // len(entries)  # Match torch.tile of the video batch, if enabled.
    conditions = []
    valid = []
    for c2ws, intrinsics, org_hw in entries:
        present = c2ws is not None and intrinsics is not None and org_hw is not None
        valid.append(present)
        if not present:
            conditions.append(None)
            continue
        cond, actual_frames = prepare_lingbot_dit_cond_dict_from_c2ws(
            c2ws=c2ws, intrinsics=intrinsics, frame_num=frame_num, height=height, width=width,
            device=device, dtype=dtype, control_type=control_type, vae_stride=vae_stride,
            patch_size=patch_size, intrinsics_org_height=org_hw[0], intrinsics_org_width=org_hw[1],
        )
        if actual_frames != frame_num:
            raise ValueError("Camera trajectory is shorter than the sampled training video.")
        conditions.append(cond["c2ws_plucker_emb"][0])
    example = next((value for value in conditions if value is not None), None)
    if example is None:
        channels = 6 * vae_stride[1] * vae_stride[2]
        example = torch.zeros((1, channels, (frame_num - 1) // vae_stride[0] + 1,
                               height // vae_stride[1], width // vae_stride[2]), device=device, dtype=dtype)
    batch = torch.cat([value if value is not None else torch.zeros_like(example) for value in conditions], dim=0)
    return {"c2ws_plucker_emb": (batch,), "camera_valid_mask": torch.tensor(valid, device=device)}


def prepare_lingbot_dit_cond_dict_from_c2ws(
    c2ws,
    intrinsics,
    frame_num,
    height,
    width,
    device,
    dtype=torch.bfloat16,
    control_type='cam',
    vae_stride=(4, 8, 8),
    patch_size=(1, 2, 2),
    intrinsics_org_height=480,
    intrinsics_org_width=832,
):
    """Training-time variant of :func:`prepare_lingbot_dit_cond_dict`.

    Same as :func:`prepare_lingbot_dit_cond_dict` but takes already loaded /
    sampled ``c2ws`` (poses) and ``intrinsics`` tensors instead of a directory
    path. The camera trajectory is expected to correspond one-to-one with the
    ``frame_num`` sampled RGB frames used for training, so it can be fed to
    :class:`WanTransformer3DModel_LingbotWorld` alongside the noisy video
    latents.

    Args:
        c2ws (`np.ndarray` or `torch.Tensor`): shape ``[frame_num, 4, 4]``,
            per-frame camera-to-world matrices in the opencv convention.
        intrinsics (`np.ndarray` or `torch.Tensor`): shape ``[N, 4]`` or
            ``[4]``, ``(fx, fy, cx, cy)`` intrinsics matching the original
            capture resolution ``(intrinsics_org_height, intrinsics_org_width)``.
            Only the first row is used (same as inference).
        frame_num (`int`): number of sampled frames (must be ``4n+1``).
        height (`int`), width (`int`): target training resolution in pixels.
        device: torch device for the produced tensors.

    Returns:
        (dict, int): ``({"c2ws_plucker_emb": (tensor[1, C, lat_f, lat_h, lat_w],)}, frame_num)``.
    """
    assert control_type == 'cam', "Only 'cam' control_type is currently supported."

    if isinstance(c2ws, torch.Tensor):
        c2ws = c2ws.detach().cpu().numpy()
    c2ws = np.asarray(c2ws, dtype=np.float64)

    # Enforce the 4n+1 constraint expected by the VAE temporal compression.
    len_c2ws = ((len(c2ws) - 1) // vae_stride[0]) * vae_stride[0] + 1
    frame_num = min(frame_num, len_c2ws)
    c2ws = c2ws[:frame_num]

    lat_h = height // vae_stride[1]
    lat_w = width // vae_stride[2]
    lat_f = (frame_num - 1) // vae_stride[0] + 1

    if isinstance(intrinsics, torch.Tensor):
        Ks = intrinsics.detach().cpu().float()
    else:
        Ks = torch.from_numpy(np.asarray(intrinsics)).float()
    if Ks.dim() == 1:
        Ks = Ks[None, :]
    # Intrinsics are provided for the original capture size; transform to (h, w).
    Ks = get_Ks_transformed(
        Ks,
        height_org=intrinsics_org_height,
        width_org=intrinsics_org_width,
        height_resize=height,
        width_resize=width,
        height_final=height,
        width_final=width,
    )
    Ks = Ks[0]

    len_c2ws = len(c2ws)
    c2ws_infer = interpolate_camera_poses(
        src_indices=np.linspace(0, len_c2ws - 1, len_c2ws),
        src_rot_mat=c2ws[:, :3, :3],
        src_trans_vec=c2ws[:, :3, 3],
        tgt_indices=np.linspace(0, len_c2ws - 1, int((len_c2ws - 1) // vae_stride[0]) + 1),
    )
    c2ws_infer = compute_relative_poses(c2ws_infer, framewise=True)
    Ks = Ks.repeat(len(c2ws_infer), 1)

    c2ws_infer = c2ws_infer.to(device)
    Ks = Ks.to(device)

    c2ws_plucker_emb = get_plucker_embeddings(c2ws_infer, Ks, height, width, only_rays_d=False)
    c2ws_plucker_emb = rearrange(
        c2ws_plucker_emb,
        'f (h c1) (w c2) c -> (f h w) (c c1 c2)',
        c1=int(height // lat_h),
        c2=int(width // lat_w),
    )
    c2ws_plucker_emb = c2ws_plucker_emb[None, ...]  # [b, f*h*w, c]
    c2ws_plucker_emb = rearrange(
        c2ws_plucker_emb, 'b (f h w) c -> b c f h w', f=lat_f, h=lat_h, w=lat_w
    ).to(dtype)

    dit_cond_dict = {"c2ws_plucker_emb": (c2ws_plucker_emb,)}
    return dit_cond_dict, frame_num


def random_degradation(img, n_operations=None, resize_back=True):
    """
    Random combination of degradations
    n_operations: number of operations to apply, None for random 3-5
    resize_back: whether to resize result back to original size
    """
    # Save original dimensions
    original_h, original_w = img.shape[:2]
    
    # Basic degradation operations
    def downsample(img, scale=4):
        h, w = img.shape[:2]
        return cv2.resize(img, (w//scale, h//scale), interpolation=cv2.INTER_CUBIC)
    
    def gaussian_blur(img, kernel_size=5):
        if kernel_size % 2 == 0:
            kernel_size += 1
        return cv2.GaussianBlur(img, (kernel_size, kernel_size), 0)
    
    def add_gaussian_noise(img, sigma=25):
        img = img.astype(np.float32)
        noise = np.random.randn(*img.shape) * sigma
        noisy = np.clip(img + noise, 0, 255)
        return noisy.astype(np.uint8)
    
    def jpeg_compress(img, quality=30):
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
        _, encimg = cv2.imencode('.jpg', img, encode_param)
        return cv2.imdecode(encimg, 1)
    
    def motion_blur(img, size=15, angle=45):
        kernel = np.zeros((size, size))
        center = size // 2
        kernel[center, :] = 1.0
        M = cv2.getRotationMatrix2D((center, center), angle, 1.0)
        kernel = cv2.warpAffine(kernel, M, (size, size))
        kernel = kernel / kernel.sum()
        return cv2.filter2D(img, -1, kernel)
    
    def add_poisson_noise(img):
        img = img.astype(np.float32)
        vals = len(np.unique(img))
        vals = 2 ** np.ceil(np.log2(vals))
        noisy = np.random.poisson(img * vals / 255.0) * 255.0 / vals
        return np.clip(noisy, 0, 255).astype(np.uint8)
    
    def reduce_color_depth(img, n_colors=16):
        img = img.astype(np.float32)
        levels = n_colors
        img_quantized = np.round(img / 255.0 * (levels - 1)) * (255.0 / (levels - 1))
        return np.clip(img_quantized, 0, 255).astype(np.uint8)
    
    def color_quantization(img, n_colors=16, method='kmeans'):
        if method == 'kmeans':
            h, w, c = img.shape
            img_flat = img.reshape(-1, c).astype(np.float32)
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
            _, labels, centers = cv2.kmeans(
                img_flat, n_colors, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS
            )
            centers = np.uint8(centers)
            quantized = centers[labels.flatten()]
            return quantized.reshape(img.shape)
        elif method == 'median_cut':
            pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            quantized_pil = pil_img.quantize(colors=n_colors, method=2)
            quantized = np.array(quantized_pil.convert('RGB'))
            return cv2.cvtColor(quantized, cv2.COLOR_RGB2BGR)
        return img
    
    def color_dithering(img, n_colors=16, method='floyd_steinberg'):
        if method == 'floyd_steinberg':
            img_dithered = img.astype(np.float32).copy()
            h, w, c = img_dithered.shape
            palette_step = 255.0 / (n_colors - 1)
            for y in range(h):
                for x in range(w):
                    for channel in range(c):
                        old_pixel = img_dithered[y, x, channel]
                        new_pixel = np.round(old_pixel / palette_step) * palette_step
                        img_dithered[y, x, channel] = new_pixel
                        error = old_pixel - new_pixel
                        if x + 1 < w:
                            img_dithered[y, x + 1, channel] += error * 7/16
                        if y + 1 < h:
                            if x > 0:
                                img_dithered[y + 1, x - 1, channel] += error * 3/16
                            img_dithered[y + 1, x, channel] += error * 5/16
                            if x + 1 < w:
                                img_dithered[y + 1, x + 1, channel] += error * 1/16
            return np.clip(img_dithered, 0, 255).astype(np.uint8)
        elif method == 'ordered':
            bayer_matrix = np.array([
                [0, 8, 2, 10],
                [12, 4, 14, 6],
                [3, 11, 1, 9],
                [15, 7, 13, 5]
            ]) / 16.0
            h, w, c = img.shape
            img_dithered = img.astype(np.float32).copy()
            for y in range(h):
                for x in range(w):
                    threshold = bayer_matrix[y % 4, x % 4]
                    for channel in range(c):
                        palette_step = 255.0 / (n_colors - 1)
                        value = img_dithered[y, x, channel] / 255.0
                        value += threshold * (1.0 / n_colors) - (0.5 / n_colors)
                        img_dithered[y, x, channel] = np.round(value * (n_colors - 1)) * palette_step
            return np.clip(img_dithered, 0, 255).astype(np.uint8)
        elif method == 'random':
            img_dithered = img.astype(np.float32).copy()
            palette_step = 255.0 / (n_colors - 1)
            noise = np.random.uniform(-palette_step/2, palette_step/2, img.shape)
            img_dithered = np.round((img_dithered + noise) / palette_step) * palette_step
            return np.clip(img_dithered, 0, 255).astype(np.uint8)
        return img
    
    def color_shift(img, shift_r=0, shift_g=0, shift_b=0):
        img = img.astype(np.float32)
        img[:, :, 0] = np.clip(img[:, :, 0] + shift_b, 0, 255)
        img[:, :, 1] = np.clip(img[:, :, 1] + shift_g, 0, 255)
        img[:, :, 2] = np.clip(img[:, :, 2] + shift_r, 0, 255)
        return img.astype(np.uint8)
    
    def reduce_saturation(img, factor=0.5):
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = hsv[:, :, 1] * factor
        hsv = np.clip(hsv, 0, 255).astype(np.uint8)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    
    def reduce_contrast(img, factor=0.5):
        img = img.astype(np.float32)
        mean = img.mean()
        img_low_contrast = mean + (img - mean) * factor
        return np.clip(img_low_contrast, 0, 255).astype(np.uint8)
    
    def compression_artifacts(img, block_size=8, quality=20):
        img = jpeg_compress(img, quality)
        h, w = img.shape[:2]
        img_float = img.astype(np.float32)
        for i in range(0, h, block_size):
            if i > 0 and i < h:
                img_float[i, :] = img_float[i, :] * 0.7 + img_float[i-1, :] * 0.3
        for j in range(0, w, block_size):
            if j > 0 and j < w:
                img_float[:, j] = img_float[:, j] * 0.7 + img_float[:, j-1] * 0.3
        return np.clip(img_float, 0, 255).astype(np.uint8)
    
    def pixel_dropout(img, dropout_ratio=0.05):
        img = img.copy()
        h, w, c = img.shape
        mask = np.random.random((h, w)) > dropout_ratio
        mask = np.stack([mask] * c, axis=2)
        img_blurred = cv2.GaussianBlur(img, (5, 5), 0)
        img = np.where(mask, img, img_blurred)
        return img.astype(np.uint8)
    
    def scanline_effect(img, line_width=2, intensity=0.5):
        img = img.astype(np.float32)
        h, w = img.shape[:2]
        scanline_mask = np.ones((h, w), dtype=np.float32)
        for i in range(0, h, line_width * 2):
            scanline_mask[i:i+line_width, :] = 1.0 - intensity
        for c in range(img.shape[2]):
            img[:, :, c] = img[:, :, c] * scanline_mask
        return np.clip(img, 0, 255).astype(np.uint8)
    
    def interlace_artifacts(img, field='even'):
        img = img.copy()
        h, w = img.shape[:2]
        if field == 'even':
            for i in range(1, h, 2):
                if i < h - 1:
                    img[i, :] = (img[i-1, :].astype(np.float32) + img[i+1, :].astype(np.float32)) / 2
                else:
                    img[i, :] = img[i-1, :]
        else:
            for i in range(0, h, 2):
                if i > 0 and i < h - 1:
                    img[i, :] = (img[i-1, :].astype(np.float32) + img[i+1, :].astype(np.float32)) / 2
                elif i == 0 and h > 1:
                    img[i, :] = img[i+1, :]
        img_blurred = cv2.GaussianBlur(img, (1, 3), 0)
        img = cv2.addWeighted(img, 0.7, img_blurred, 0.3, 0)
        return img.astype(np.uint8)
    
    operations = [
        lambda x: gaussian_blur(x, kernel_size=random.choice([3, 5, 7, 9, 11, 13])),
        lambda x: add_gaussian_noise(x, sigma=random.randint(5, 30)),
        lambda x: jpeg_compress(x, quality=random.randint(20, 60)),
        lambda x: motion_blur(x, size=random.randint(5, 15), angle=random.randint(0, 360)),
        lambda x: reduce_color_depth(x, n_colors=random.choice([16, 32, 64, 128])),
        lambda x: color_quantization(x, n_colors=random.choice([8, 16, 32]), method='median_cut'),
        lambda x: color_dithering(x, n_colors=random.choice([8, 16, 32]), method='random'),
        lambda x: color_shift(x, shift_r=random.randint(-30, 30), shift_g=random.randint(-30, 30), shift_b=random.randint(-30, 30)),
        lambda x: reduce_saturation(x, factor=random.uniform(0.3, 0.8)),
        lambda x: reduce_contrast(x, factor=random.uniform(0.4, 0.8)),
        lambda x: compression_artifacts(x, block_size=random.choice([4, 8, 16]), quality=random.randint(15, 40)),
        lambda x: pixel_dropout(x, dropout_ratio=random.uniform(0.01, 0.1)),
        lambda x: scanline_effect(x, line_width=random.randint(1, 3), intensity=random.uniform(0.2, 0.6)),
        lambda x: interlace_artifacts(x, field=random.choice(['even', 'odd'])),
        lambda x: add_poisson_noise(x),
    ]
    
    # Randomly select number of operations
    if n_operations is None:
        n_operations = random.randint(3, 5)
    
    # Randomly select operations (without repetition)
    selected_ops = [lambda x: downsample(x, scale=random.randint(4, 32))] + random.sample(operations, min(n_operations, len(operations)))
    
    result = img.copy()
    for op in selected_ops:
        try:
            result = op(result)
        except Exception as e:
            print(f"Operation failed: {e}")
            continue
    
    # Resize back to original size
    if resize_back:
        current_h, current_w = result.shape[:2]
        if current_h != original_h or current_w != original_w:
            result = cv2.resize(result, (original_w, original_h), 
                            interpolation=cv2.INTER_CUBIC)
    
    return result


def random_degradation_video(frames, n_operations=None):
    """Apply the SAME configured degradation to every frame in a video clip.

    Operation selection and parameter sampling happen **once**; the configured
    pipeline is then applied to each frame.  Per-frame stochastic effects
    (e.g. noise realisation, dropout mask) still vary naturally because the
    underlying random generators are called per-frame with fixed *parameters*.

    Args:
        frames: iterable of ``np.ndarray`` with shape ``[H, W, 3]``, dtype uint8.
        n_operations: number of degradation operations. ``None`` → random 3-5.

    Returns:
        ``np.ndarray`` of shape ``[F, H, W, 3]``, dtype uint8.
    """
    original_h, original_w = frames[0].shape[:2]

    # --- helper primitives (same as random_degradation) ---
    def downsample(img, scale=4):
        h, w = img.shape[:2]
        return cv2.resize(img, (w // scale, h // scale), interpolation=cv2.INTER_CUBIC)

    def gaussian_blur(img, kernel_size=5):
        if kernel_size % 2 == 0:
            kernel_size += 1
        return cv2.GaussianBlur(img, (kernel_size, kernel_size), 0)

    def add_gaussian_noise(img, sigma=25):
        img = img.astype(np.float32)
        noise = np.random.randn(*img.shape) * sigma
        return np.clip(img + noise, 0, 255).astype(np.uint8)

    def jpeg_compress(img, quality=30):
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
        _, encimg = cv2.imencode('.jpg', img, encode_param)
        return cv2.imdecode(encimg, 1)

    def motion_blur(img, size=15, angle=45):
        kernel = np.zeros((size, size))
        center = size // 2
        kernel[center, :] = 1.0
        M = cv2.getRotationMatrix2D((center, center), angle, 1.0)
        kernel = cv2.warpAffine(kernel, M, (size, size))
        kernel = kernel / kernel.sum()
        return cv2.filter2D(img, -1, kernel)

    def add_poisson_noise(img):
        img = img.astype(np.float32)
        vals = 2 ** np.ceil(np.log2(len(np.unique(img))))
        noisy = np.random.poisson(img * vals / 255.0) * 255.0 / vals
        return np.clip(noisy, 0, 255).astype(np.uint8)

    def reduce_color_depth(img, n_colors=16):
        img = img.astype(np.float32)
        img_quantized = np.round(img / 255.0 * (n_colors - 1)) * (255.0 / (n_colors - 1))
        return np.clip(img_quantized, 0, 255).astype(np.uint8)

    def color_quantization(img, n_colors=16):
        pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        quantized = np.array(pil_img.quantize(colors=n_colors, method=2).convert('RGB'))
        return cv2.cvtColor(quantized, cv2.COLOR_RGB2BGR)

    def color_dithering(img, n_colors=32):
        palette_step = 255.0 / (n_colors - 1)
        noise = np.random.uniform(-palette_step / 2, palette_step / 2, img.shape)
        img_d = np.round((img.astype(np.float32) + noise) / palette_step) * palette_step
        return np.clip(img_d, 0, 255).astype(np.uint8)

    def color_shift(img, sr=0, sg=0, sb=0):
        img = img.astype(np.float32)
        img[:, :, 0] = np.clip(img[:, :, 0] + sb, 0, 255)
        img[:, :, 1] = np.clip(img[:, :, 1] + sg, 0, 255)
        img[:, :, 2] = np.clip(img[:, :, 2] + sr, 0, 255)
        return img.astype(np.uint8)

    def reduce_saturation(img, factor=0.5):
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] *= factor
        return cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)

    def reduce_contrast(img, factor=0.5):
        img = img.astype(np.float32)
        mean = img.mean()
        return np.clip(mean + (img - mean) * factor, 0, 255).astype(np.uint8)

    def compression_artifacts(img, block_size=8, quality=20):
        img = jpeg_compress(img, quality)
        h, w = img.shape[:2]
        img_f = img.astype(np.float32)
        for i in range(0, h, block_size):
            if 0 < i < h:
                img_f[i, :] = img_f[i, :] * 0.7 + img_f[i - 1, :] * 0.3
        for j in range(0, w, block_size):
            if 0 < j < w:
                img_f[:, j] = img_f[:, j] * 0.7 + img_f[:, j - 1] * 0.3
        return np.clip(img_f, 0, 255).astype(np.uint8)

    def pixel_dropout(img, dropout_ratio=0.05):
        mask = np.random.random(img.shape[:2]) > dropout_ratio
        mask = np.stack([mask] * img.shape[2], axis=2)
        blurred = cv2.GaussianBlur(img, (5, 5), 0)
        return np.where(mask, img, blurred).astype(np.uint8)

    def scanline_effect(img, line_width=2, intensity=0.5):
        img_f = img.astype(np.float32)
        h = img.shape[0]
        mask = np.ones((h, 1, 1), dtype=np.float32)
        for i in range(0, h, line_width * 2):
            mask[i:i + line_width, :, :] = 1.0 - intensity
        return np.clip(img_f * mask, 0, 255).astype(np.uint8)

    def interlace_artifacts(img, field='even'):
        img = img.copy()
        h = img.shape[0]
        indices = range(1, h, 2) if field == 'even' else range(0, h, 2)
        for i in indices:
            if 0 < i < h - 1:
                img[i, :] = ((img[i - 1, :].astype(np.float32) + img[i + 1, :].astype(np.float32)) / 2).astype(np.uint8)
        blurred = cv2.GaussianBlur(img, (1, 3), 0)
        return cv2.addWeighted(img, 0.7, blurred, 0.3, 0).astype(np.uint8)

    # ---- Sample parameters ONCE ----
    if n_operations is None:
        n_operations = random.randint(3, 5)

    downsample_scale = random.randint(2, 4)

    # Each entry is a fully-configured callable (params already frozen).
    # Parameters are tuned mild so the upsampler mainly learns
    # super-resolution + light restoration rather than heavy inpainting.
    pool = [
        lambda x, ks=random.choice([3, 5, 7]): gaussian_blur(x, kernel_size=ks),
        lambda x, s=random.randint(3, 12): add_gaussian_noise(x, sigma=s),
        lambda x, q=random.randint(50, 80): jpeg_compress(x, quality=q),
        lambda x, sz=random.choice([5, 7, 9]), a=random.randint(0, 360): motion_blur(x, size=sz, angle=a),
        lambda x, nc=random.choice([64, 128, 256]): reduce_color_depth(x, n_colors=nc),
        lambda x, nc=random.choice([32, 64, 128]): color_quantization(x, n_colors=nc),
        lambda x, nc=random.choice([32, 64, 128]): color_dithering(x, n_colors=nc),
        lambda x, sr=random.randint(-10, 10), sg=random.randint(-10, 10), sb=random.randint(-10, 10): color_shift(x, sr=sr, sg=sg, sb=sb),
        lambda x, f=random.uniform(0.6, 0.9): reduce_saturation(x, factor=f),
        lambda x, f=random.uniform(0.6, 0.9): reduce_contrast(x, factor=f),
        lambda x, bs=random.choice([4, 8]), q=random.randint(40, 70): compression_artifacts(x, block_size=bs, quality=q),
        lambda x, dr=random.uniform(0.01, 0.03): pixel_dropout(x, dropout_ratio=dr),
        lambda x, lw=1, it=random.uniform(0.1, 0.3): scanline_effect(x, line_width=lw, intensity=it),
        lambda x, fd=random.choice(['even', 'odd']): interlace_artifacts(x, field=fd),
        lambda x: add_poisson_noise(x),
    ]

    selected_ops = (
        [lambda x, sc=downsample_scale: downsample(x, scale=sc)]
        + random.sample(pool, min(n_operations, len(pool)))
    )

    # ---- Apply the SAME pipeline to every frame ----
    degraded = []
    for frame in frames:
        result = frame.copy()
        for op in selected_ops:
            try:
                result = op(result)
            except Exception as e:
                print(f"Operation failed: {e}")
                continue
        # Resize back to original spatial size
        rh, rw = result.shape[:2]
        if rh != original_h or rw != original_w:
            result = cv2.resize(result, (original_w, original_h), interpolation=cv2.INTER_CUBIC)
        degraded.append(result)

    return np.stack(degraded)
