"""MiniMax-H3 parallel decoding for the video and audio streams."""

import json
import os

import torch
from safetensors.torch import load_file

from ..utils import (PDDParallelHead, inject_lora, load_pdd_state_dict,
                     merge_lora_layers, pdd_num_inference_steps,
                     pdd_sampling_plan, pdd_time_grid, resolve_pdd_lora_path)

PDD_DEFAULT_CONFIG = {
    "pdd_num_steps": 32,
    "pdd_block_size": 4,
    "lora_rank": 64,
    "lora_alpha": 64.0,
    "lora_targets": "to_q,to_k,to_v,to_out.0,ff.net.0.proj,ff.net.2,adaln_proj.linear",
}


def load_pdd_config(weights_path, defaults=None):
    r"""Rank / alpha / targets / grid next to the weights file (`pdd_config.json`), over `defaults`."""
    config = dict(PDD_DEFAULT_CONFIG if defaults is None else defaults)
    config_path = os.path.join(os.path.dirname(weights_path), "pdd_config.json")
    if os.path.isfile(config_path):
        with open(config_path, encoding="utf-8") as handle:
            saved = json.load(handle)
        aliases = {"lora_rank": "rank", "lora_alpha": "network_alpha", "lora_targets": "target_name"}
        for key in config:
            if key in saved:
                config[key] = saved[key]
            elif aliases.get(key) in saved:
                config[key] = saved[aliases[key]]
    if not isinstance(config["lora_targets"], str):
        config["lora_targets"] = ",".join(config["lora_targets"])
    return config


def attach_parallel_decoder(transformer, num_steps: int) -> None:
    r"""
    Turn a `MiniMaxH3Transformer3DModel` into a PDD parallel decoder, in place.

    Both final heads are replaced by [`PDDParallelHead`]s of `num_steps` heads each, initialized from the weights they
    replace. Nothing else about the model changes: the two heads keep the names `proj_out` and `audio_proj_out`, so
    the float32 pinning of the mixed-precision checkpoint (`_keep_in_fp32_modules`) and the forward that reads
    `self.proj_out.weight.dtype` both still apply.

    Args:
        transformer (`MiniMaxH3Transformer3DModel`): The model to convert.
        num_steps (`int`): The PDD grid size `N`.
    """
    transformer.proj_out = PDDParallelHead(transformer.proj_out, num_steps)
    transformer.audio_proj_out = PDDParallelHead(transformer.audio_proj_out, num_steps)


def set_parallel_plan(transformer, video_plan: torch.Tensor, audio_plan: torch.Tensor) -> None:
    r"""Set the plans of both parallel heads for the next forward pass."""
    transformer.proj_out.set_plan(video_plan)
    transformer.audio_proj_out.set_plan(audio_plan)


def pdd_teacher_mean_velocity(teacher, forward_kwargs, video, audio, index, grids, solver: str):
    r"""
    A Runge-Kutta estimate of the teacher's mean velocity over interval `index` of the grid (eq. 5 / eq. 6).

    Video and audio ride the same block structure on two schedules, so both modalities take the stage together and
    each advances by its own step size. The caller must already have put the model in [`pdd_teacher_mode`].

    Args:
        teacher: The transformer, under [`pdd_teacher_mode`].
        forward_kwargs (`Callable[[float, float], dict]`):
            Builds everything but the two latent streams for a forward at a given `(video_time, audio_time)` — the
            conditioning, the row timesteps and the packed layout, all of which are the caller's business.
        video (`torch.Tensor`), audio (`torch.Tensor`): The state the mean velocity is estimated at.
        index (`int`): The grid interval.
        grids (`tuple`): `(video_grid, audio_grid, video_step_sizes, audio_step_sizes)`.
        solver (`str`): `"euler"` for one evaluation, `"midpoint"` for two.

    Returns:
        `tuple[torch.Tensor, torch.Tensor]`: the video and audio mean velocities, in float32.
    """
    video_grid, audio_grid, video_steps, audio_steps = grids
    video_time, audio_time = float(video_grid[index]), float(audio_grid[index])
    velocity = teacher(
        hidden_states=video[None], audio_hidden_states=audio[None], **forward_kwargs(video_time, audio_time)
    )
    if solver == "euler":
        return velocity[0][0].float(), velocity[1][0].float()

    half_video, half_audio = 0.5 * float(video_steps[index]), 0.5 * float(audio_steps[index])
    mid_video = video + half_video * velocity[0][0].float()
    mid_audio = audio + half_audio * velocity[1][0].float()
    velocity = teacher(
        hidden_states=mid_video[None],
        audio_hidden_states=mid_audio[None],
        **forward_kwargs(video_time + half_video, audio_time + half_audio),
    )
    return velocity[0][0].float(), velocity[1][0].float()


def prepare_pdd_model(transformer, target_names, rank, alpha, num_steps):
    """Keep the output projections separate from the backbone's LoRA targets."""
    if num_steps <= 0 or not all(isinstance(head, torch.nn.Linear) for head in (
        transformer.proj_out, transformer.audio_proj_out
    )):
        raise ValueError("PDD needs a positive grid size and the two original H3 projections")
    count = inject_lora(
        transformer, target_names, rank, alpha, exclude=("proj_out", "audio_proj_out")
    )
    attach_parallel_decoder(transformer, num_steps)
    return count


def load_pdd_lora(transformer, pdd_lora_path, *, merge=False):
    """Load a student. Only merge the backbone for inference, before quantization or sharding."""
    path = resolve_pdd_lora_path(pdd_lora_path)
    config = load_pdd_config(path)
    if path.endswith(".safetensors"):
        state = load_file(path)
    else:
        state = torch.load(path, map_location="cpu", weights_only=True)
        state = state.get("state_dict", state)

    prepare_pdd_model(
        transformer, config["lora_targets"], int(config["lora_rank"]),
        float(config["lora_alpha"]), int(config["pdd_num_steps"]),
    )
    load_pdd_state_dict(transformer, state)
    if merge:
        merge_lora_layers(transformer)
    return config


def prepare_pdd_inference(transformer, pdd_lora_path, lora_path, num_inference_steps, *, teacher_default, merge=False):
    """Resolve the requested inference grid before installing offload or quantization hooks."""
    if pdd_lora_path is None:
        return None, num_inference_steps
    if lora_path is not None:
        raise ValueError("lora_path and pdd_lora_path cannot be used together")
    config = load_pdd_lora(transformer, pdd_lora_path, merge=merge)
    return config, pdd_num_inference_steps(config, num_inference_steps, teacher_default)


def pdd_step_callback(transformer, scheduler, audio_scheduler, config, num_inference_steps):
    """Reset both heads at the start of each request, then advance them after every step."""
    if config is None:
        return None
    num_inference_steps = pdd_num_inference_steps(config, num_inference_steps)
    video_steps = pdd_time_grid(scheduler.shift, int(config["pdd_num_steps"])).diff()
    audio_steps = pdd_time_grid(audio_scheduler.shift, int(config["pdd_num_steps"])).diff()
    block_size = int(config["pdd_num_steps"]) // int(num_inference_steps)

    def arm(step_index):
        start = step_index * block_size
        set_parallel_plan(
            transformer,
            pdd_sampling_plan(video_steps, start, block_size).float(),
            pdd_sampling_plan(audio_steps, start, block_size).float(),
        )

    arm(0)

    def callback(pipe, step_index, timestep, callback_kwargs):
        if step_index + 1 < int(num_inference_steps):
            arm(step_index + 1)
        return {}

    return callback
