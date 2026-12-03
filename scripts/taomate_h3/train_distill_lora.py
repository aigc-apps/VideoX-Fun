# DMD (distribution-matching distillation) + anchor-preserving rollout training of the *streaming*
# TaoMate-H3 contract on video + audio rows together. This implementation follows the streaming
# inference geometry; reproducing the released adapter's full training recipe has not been established.
# Three components participate in the loop:
#
#   * the *generator* — a kohya LoRA on the frozen base, EMA-averaged (`--use_ema`, decay 0.99) like
#     the released rank-128 / alpha-128 adapter;
#   * the *fake score* (critic) — a second, independently trained kohya LoRA on another frozen copy
#     of the same base, updated by a denoising MSE on the generator's own samples;
#   * the *real score* — a third frozen copy (`--real_score_pretrained_model_name_or_path`), whose
#     x0 estimate is the generator's distillation target.
#
# The reference layout follows `scripts/wan2.1_causal_forcing/train_causal_dmd.py` (the DMD recipe of
# this repository): the DMD gradient is `fake_score_x0 - real_score_x0`, normalised by
# `|generator_pred - real_score_x0|`, and the generator is trained against
# `generator_pred - grad / normalizer` in float64. The streaming contract is the one
# `MiniMaxH3StreamingPipeline` runs at inference, and the kohya-LoRA plumbing is the repository's
# (`videox_fun/utils/lora_utils.py`), so the trained adapter interoperates with the official one.
#
# Every iteration plays one five-second request as the four future-free chunks of
# `taomate_h3_direct_5s_plan`, but nothing is teacher-forced on the training chunk:
#
#   * a random chunk `p` is drawn; every chunk `0..p-1` is replayed into *three* persistent KV
#     caches (generator / critic / real score) so all three models see the same history — 10% of the
#     non-sink chunks (`--prefix_student_prob`) are the generator's own detached samples, the rest are
#     ground truth optionally re-noised at `sigma ~ U(0, --history_renoise_max_sigma)` (the sink chunk
#     is the anchor and is never perturbed);
#   * the training chunk is rolled out from pure noise over its three distilled states (`0, 16, 33`
#     of the 50-state shifted grid), with gradients only through a randomly drawn exit step — the
#     Self-Forcing / Causal-Forcing rollout;
#   * the rolled-out `x0` is re-noised to a sigma drawn from the 50-state grid and scored by the
#     critic and the real score, whose outputs convert back to x0 with H3's data-ward velocity
#     (`x0 = x_t + sigma * v`, note the `+` — the opposite of Wan's convention);
#   * the critic is trained on the same detached rollout with a masked denoising MSE, target
#     `x0 - noise` (the data-ward velocity);
#   * an optional PCM-style consistency term (`--pcm_loss_weight`, from step `--pcm_start_step`) pulls
#     the exit step's x0 estimate onto the previous step's detached estimate.
#
# The deployed streaming adapter uses one conditional forward per step. This trainer likewise scores
# without an unconditional CFG branch (unlike the Wan recipe, which uses `--real_guidance_scale`).
#
# Usage:
#   accelerate launch scripts/taomate_h3/train_distill_lora.py \
#       --pretrained_model_name_or_path=models/Diffusion_Transformer/MiniMax-H3 \
#       --fix_sample_size 864 480 \
#       --use_ema --gradient_checkpointing --gradient_checkpointing_save_on_cpu

import argparse
import gc
import inspect
import json
import logging
import math
import os
import re
import sys
import warnings
from pathlib import Path

import accelerate
import diffusers
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch.utils.checkpoint
import transformers
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.state import AcceleratorState
from accelerate.utils import ProjectConfiguration, set_seed
from diffusers.optimization import get_scheduler
from packaging import version
from torchvision import transforms
from transformers.utils import ContextManagers

import datasets

current_file_path = os.path.abspath(__file__)
project_roots = [os.path.dirname(current_file_path), os.path.dirname(os.path.dirname(current_file_path)), os.path.dirname(os.path.dirname(os.path.dirname(current_file_path)))]
for project_root in project_roots:
    sys.path.insert(0, project_root) if project_root not in sys.path else None

from videox_fun.data import (ASPECT_RATIO_512, SeededDataLoader,
                             VideoSpeechDataset, get_closest_ratio)
from videox_fun.models import (AutoencoderKLMiniMaxH3,
                               AutoencoderKLMiniMaxH3Audio,
                               MiniMaxH3Transformer3DModel, Qwen2TokenizerFast,
                               Qwen3VLForConditionalGeneration,
                               Qwen3VLProcessor)
from videox_fun.models.minimax_h3_transformer3d import \
    install_minimax_h3_streaming_kv_cache
from videox_fun.pipeline import MiniMaxH3Pipeline
from videox_fun.pipeline.pipeline_minimax_h3 import (
    MINIMAX_H3_AUDIO_TAG, MINIMAX_H3_FPS, MINIMAX_H3_PIXEL_MEAN,
    MINIMAX_H3_PIXEL_STD, MINIMAX_H3_TEXT_ENCODER_LAYER, MINIMAX_H3_TEXT_TAG,
    MINIMAX_H3_VIDEO_TAG, _offload_scope, audio_latent_num_frames,
    build_row_timesteps, patchify_video_latents, video_latent_num_frames)
from videox_fun.pipeline.pipeline_taomate_h3 import (
    TAOMATE_H3_DISTILLED_STATE_INDICES, TAOMATE_H3_REQUEST_AUDIO_LATENTS,
    TAOMATE_H3_REQUEST_FRAMES, TAOMATE_H3_REQUEST_VIDEO_LATENTS,
    TAOMATE_H3_SUPPORTED_SHORT_EDGES, taomate_h3_direct_5s_plan,
    taomate_h3_phase_initial_rows, taomate_h3_phase_layout,
    taomate_h3_streaming_sigma_schedules, taomate_h3_time_shift_sigmas)
from videox_fun.utils import (MiniMaxH3Scheduler,
                              configure_gradient_checkpointing_save_on_cpu)
from videox_fun.utils.fsdp_ema import LORAFSDPEMA
from videox_fun.utils.lora_utils import (create_network,
                                         load_taomate_h3_adapter,
                                         official_to_kohya_lora_state_dict)
from videox_fun.utils.tqdm_bar import PauseAwareTqdm
from videox_fun.utils.training_utils import configure_training_precision
from videox_fun.utils.utils import save_videos_grid

# Silences diffusers' `randn_tensor` notice about CPU generators producing CUDA tensors (the tensor is created
# on CPU and moved to GPU; harmless, only a marginal speed note).
warnings.filterwarnings("ignore", message="The passed generator was created on")


def _mm_token_type_ids(tokenizer, token_ids):
    image_pad_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")
    video_pad_id = tokenizer.convert_tokens_to_ids("<|video_pad|>")
    return [1 if t == image_pad_id else 2 if t == video_pad_id else 0 for t in token_ids]


def encode_prompt(text_encoder, tokenizer, prompt, device=None, dtype=None):
    r"""Build MiniMax-H3's presentation of a text-only streaming request and encode it.

    Streaming requests carry no vision blocks: the presentation is the verbatim prompt, every row
    tagged as text, which is what the transformer's AdaLN modulation keys off. This is the same
    conditioning `MiniMaxH3StreamingPipeline.encode_prompt` produces for its requests.
    """
    num_layers = text_encoder.config.text_config.num_hidden_layers
    if num_layers <= MINIMAX_H3_TEXT_ENCODER_LAYER:
        raise ValueError(
            f"MiniMax-H3 conditions on `hidden_states[{MINIMAX_H3_TEXT_ENCODER_LAYER}]` of its Qwen3-VL "
            f"conditioner, which needs more than {MINIMAX_H3_TEXT_ENCODER_LAYER} decoder layers, but "
            f"`text_encoder` has {num_layers}. The last hidden state of a stack truncated to exactly "
            f"{MINIMAX_H3_TEXT_ENCODER_LAYER} layers is post-norm and is not the conditioning MiniMax-H3 expects."
        )

    token_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    token_tags = [MINIMAX_H3_TEXT_TAG] * len(token_ids)
    if not token_ids:
        # An empty prompt tokenizes to zero tokens, and Qwen3-VL's `get_rope_index` cannot reduce over a
        # zero-length sequence dimension; a single whitespace token stands in for the dropped text.
        token_ids = tokenizer(" ", add_special_tokens=False)["input_ids"]
        token_tags = [MINIMAX_H3_TEXT_TAG] * len(token_ids)

    input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
    encoder_kwargs = dict(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids),
        use_cache=False,
        output_hidden_states=True,
    )
    model_module = text_encoder.model
    inner_forward = getattr(getattr(model_module, "module", model_module), "forward", model_module.forward)
    if "mm_token_type_ids" in inspect.signature(inner_forward).parameters:
        encoder_kwargs["mm_token_type_ids"] = torch.tensor(
            [_mm_token_type_ids(tokenizer, token_ids)], dtype=torch.long, device=device
        )
    with _offload_scope(text_encoder):
        outputs = text_encoder.model(**encoder_kwargs)
        prompt_embeds = outputs.hidden_states[MINIMAX_H3_TEXT_ENCODER_LAYER].to(device=device, dtype=dtype)
    return prompt_embeds, torch.tensor(token_tags, dtype=torch.long)


def resample_waveform_to_span(waveform, target_length):
    r"""Rescale a waveform onto the 24 fps timeline of a `target_length`-frame clip.

    The dataset filters clips whose frame rate falls outside the 24 fps tolerance at the source and slices the
    waveform over a span that already matches the layout, so this rescale is normally a near-identity pass; it
    absorbs the remaining rounding slack between the sliced waveform and the layout's `target_length` instead of
    letting it surface as an audio-latent mismatch.
    """
    mono = waveform.ndim == 1
    wave = waveform[None] if mono else waveform
    resampled = F.interpolate(
        wave[None].float(), size=target_length, mode="linear", align_corners=False,
    )[0]
    resampled = resampled.to(dtype=waveform.dtype)
    return resampled[0] if mono else resampled


def linear_decay(initial_value, final_value, total_steps, current_step):
    if current_step >= total_steps:
        return final_value
    current_step = max(0, current_step)
    step_size = (final_value - initial_value) / total_steps
    current_value = initial_value + step_size * current_step
    return current_value


# ---------------------------------------------------------------------------- DMD utilities


def _sync_int(value, device):
    r"""Broadcast a *structural* draw from rank 0, so every rank takes the same branch.

    The training-chunk index, the rollout exit step and the student-prefix flags decide which
    tensors go through the graph, so all ranks must agree on them or the FSDP collectives
    deadlock. The random *content* (noise, sigma draws, re-noise levels) stays locally sampled,
    which is harmless.
    """
    if not dist.is_initialized():
        return int(value)
    tensor = torch.tensor([int(value)], dtype=torch.int64, device=device)
    dist.broadcast(tensor, src=0)
    return int(tensor.item())


def h3_add_noise(clean, noise, sigma):
    r"""MiniMax-H3's forward process, `x_t = (1 - sigma) * x0 + sigma * noise`.

    Identical to `MiniMaxH3Scheduler.scale_noise` (`t = 1 - sigma` there); kept as a free function
    so the rollout can noise the same clean rows at several levels without a scheduler object.
    """
    return (1.0 - sigma) * clean + sigma * noise


def h3_x0_from_velocity(xt, velocity, sigma):
    r"""MiniMax-H3's denoised estimate, `x0 = x_t + sigma * velocity`.

    The transformer predicts a data-ward velocity, so this is a `+` — the opposite of Wan's
    `x0 = x_t - sigma * v`. The same expression `MiniMaxH3Scheduler.step` evaluates, with the
    autocast velocity promoted to float32 before the sum so the estimate stays full precision
    under bf16 autocast.
    """
    compute_dtype = torch.float32 if velocity.dtype in (torch.float16, torch.bfloat16) else velocity.dtype
    return xt.to(dtype=compute_dtype) + sigma * velocity.to(dtype=compute_dtype)


def h3_euler_prev(xt, x0, sigma, sigma_next):
    r"""One eta = 0 Euler step, `x_next = r * x_t + (1 - r) * x0` with `r = sigma_next / sigma`.

    The blend is evaluated in float32 for half-precision samples, exactly like
    `MiniMaxH3Scheduler.step`.
    """
    ratio = float(sigma_next) / float(sigma)
    compute_dtype = torch.float32 if xt.dtype in (torch.float16, torch.bfloat16) else xt.dtype
    return ratio * xt.to(dtype=compute_dtype) + (1.0 - ratio) * x0.to(dtype=compute_dtype)


def custom_mse_loss(noise_pred, target, threshold=50.0):
    r"""Masked MSE over the critic's denoised prediction (`train_causal_dmd.py`'s critic loss).

    Elements whose error exceeds `threshold` are dropped before the mean: a handful of exploded
    rows otherwise dominate the critic's gradient and destabilize the scale the DMD weight
    relies on.
    """
    noise_pred = noise_pred.float()
    target = target.float()
    diff = noise_pred - target
    mse_loss = F.mse_loss(noise_pred, target, reduction="none")
    mask = (diff.abs() <= threshold).float()
    return (mse_loss * mask).mean()


def dmd_gradient_loss(generator_pred, fake_score_x0, real_score_x0):
    r"""The distribution-matching loss, verbatim from `train_causal_dmd.py`.

    The direction is `fake - real` (the critic's x0 estimate minus the teacher's), normalized by
    the generator's own distance to the teacher; the loss is a plain MSE against
    `generator_pred - direction`, so its gradient with respect to `generator_pred` is exactly the
    DMD direction. The normalizer reduces over every axis, which maps the denser latents of the
    reference implementation onto the packed rows used here.
    """
    fake_to_real_grad = fake_score_x0 - real_score_x0
    generator_to_real_norm = generator_pred - real_score_x0
    normalizer = torch.abs(generator_to_real_norm).mean(
        dim=tuple(range(generator_pred.ndim)), keepdim=True
    )
    fake_to_real_grad = torch.nan_to_num(fake_to_real_grad / normalizer)
    return 0.5 * F.mse_loss(
        generator_pred.double(),
        (generator_pred.double() - fake_to_real_grad.double()).detach(),
        reduction="mean",
    )


def lora_named_parameters(model):
    r"""The re-parented LoRA weights of `model` as `(parameter name, parameter)` pairs."""
    return [
        (name, param) for name, param in model.named_parameters()
        if ".lora_adapter." in name
    ]


def rebuild_kohya_state_dict(accelerate_state_dict, lora_save_keys):
    r"""Rebuild the kohya `lora_unet_*` key names from the re-parented parameter names.

    The LoRA modules were moved under their target layers, so the flat state dict names them
    `{module path}.lora_adapter.{lora_down|lora_up}.weight`; `lora_save_keys` maps those prefixes
    back onto the `lora_name` every kohya loader (and ComfyUI) expects.
    """
    network_state_dict = {}
    for new_prefix, lora_name in lora_save_keys:
        prefix = new_prefix + "."
        for key, value in accelerate_state_dict.items():
            if key.startswith(prefix):
                network_state_dict[f"{lora_name}.{key[len(prefix):]}"] = value.to(torch.float32)
    return network_state_dict


def kohya_to_parameter_names(state_dict, lora_save_keys):
    r"""Map a kohya state dict back onto the re-parented parameter names.

    The inverse of `rebuild_kohya_state_dict`, used by the single-process resume path to load a
    `lora_diffusion_pytorch_model.safetensors` straight into the re-parented `lora_adapter`
    modules (`LoRANetwork` itself no longer owns them).
    """
    by_lora_name = {lora_name: prefix for prefix, lora_name in lora_save_keys}
    parameter_names = {}
    for key, value in state_dict.items():
        for leaf in ("lora_down.weight", "lora_up.weight", "alpha"):
            suffix = "." + leaf
            if not key.endswith(suffix):
                continue
            prefix = by_lora_name.get(key[: -len(suffix)])
            if prefix is not None:
                parameter_names[f"{prefix}.{leaf}"] = value
            break
    return parameter_names


def collect_lora_state_dict(accelerator, wrapped_model, lora_save_keys):
    r"""All-gather a kohya-keyed LoRA state dict out of `wrapped_model`.

    Under FSDP2 every parameter is a `DTensor`, so each LoRA tensor (and the `alpha` buffer) is
    redistributed to its full shape individually — a few hundred MB rather than the full 33 B
    parameter set a `get_state_dict` call would gather. Everywhere else
    `accelerator.get_state_dict(..., unwrap=True)` is authoritative (FSDP1 flat parameters and
    single-process models alike) and the kohya names are rebuilt from the recorded prefixes.
    Called on every rank: the collectives need all of them.
    """
    unwrapped = accelerator.unwrap_model(wrapped_model)
    if getattr(accelerator, "is_fsdp2", False):
        tensors = dict(unwrapped.named_parameters())
        tensors.update(unwrapped.named_buffers())
        network_state_dict = {}
        for prefix, lora_name in lora_save_keys:
            for leaf in ("lora_down.weight", "lora_up.weight", "alpha"):
                tensor = tensors.get(f"{prefix}.{leaf}")
                if tensor is None:
                    continue
                if hasattr(tensor, "full_tensor"):
                    tensor = tensor.full_tensor()
                network_state_dict[f"{lora_name}.{leaf}"] = tensor.detach().cpu().to(torch.float32)
        if len(network_state_dict) != 3 * len(lora_save_keys):
            raise RuntimeError(
                f"LoRA gather found {len(network_state_dict)} tensors for {len(lora_save_keys)} targets; "
                "the FSDP2 parameter naming no longer matches the recorded prefixes."
            )
        return network_state_dict
    network_state_dict = rebuild_kohya_state_dict(
        accelerator.get_state_dict(wrapped_model, unwrap=True), lora_save_keys
    )
    if accelerator.is_main_process and len(network_state_dict) != 3 * len(lora_save_keys):
        raise RuntimeError(
            f"LoRA gather found {len(network_state_dict)} tensors for {len(lora_save_keys)} targets; "
            "the parameter names no longer match the recorded prefixes."
        )
    return network_state_dict


def attach_kohya_lora(transformer, args, label, warm_start_path=None):
    r"""Build the kohya LoRA for a frozen MiniMax-H3 transformer and re-parent it under its layers.

    The same machinery as `train_lora.py` in three steps:

    * `create_network` builds one `LoRAModule` per target projection, named in the kohya spelling
      (`lora_unet_transformer_blocks_0_attn_to_q`), which is exactly what
      `official_to_kohya_lora_state_dict` emits for the released adapter;
    * `apply_to` patches each target's forward with the LoRA branch, and an optional warm start
      loads either a kohya safetensors file or an official TaoMate-H3 adapter directory;
    * every LoRA module is re-parented under its target layer (`{module path}.lora_adapter`) so an
      FSDP wrap shards it together with the enclosing block; the duplicate registration under
      `network` is dropped so the same parameter does not live in two FSDP units. `lora_save_keys`
      records `(parameter prefix, kohya stem)` for the save hook and the EMA export.

    `transformer` is walked *before* `accelerator.prepare`, so the recorded names are the plain
    ones that `get_state_dict(..., unwrap=True)` reproduces after wrapping.
    """
    network = create_network(
        1.0,
        args.rank,
        args.network_alpha,
        None,
        transformer,
        neuron_dropout=None,
        target_name=args.target_name,
        skip_name=args.lora_skip_name,
    )
    if not network.unet_loras:
        raise ValueError(
            f"No LoRA targets were found for --target_name={args.target_name!r} "
            f"and --lora_skip_name={args.lora_skip_name!r}."
        )
    network.apply_to(None, transformer, False, True)

    if warm_start_path is not None:
        warm_start_path = os.path.expanduser(str(warm_start_path))
        if os.path.isdir(warm_start_path):
            loaded = load_taomate_h3_adapter(warm_start_path)
            if int(loaded.rank) != int(args.rank) or float(loaded.alpha) != float(args.network_alpha):
                raise ValueError(
                    f"'{warm_start_path}' is the official TaoMate-H3 adapter (rank={loaded.rank}, "
                    f"alpha={loaded.alpha}); --rank / --network_alpha must match it, got "
                    f"{args.rank} / {args.network_alpha}."
                )
            state_dict = official_to_kohya_lora_state_dict(loaded)
        else:
            from safetensors.torch import load_file
            state_dict = load_file(warm_start_path)
        missing_keys, unexpected_keys = network.load_state_dict(state_dict, strict=False)
        if missing_keys or unexpected_keys:
            raise ValueError(
                f"Warm-starting the {label} LoRA from '{warm_start_path}' does not fit "
                f"--target_name: {len(missing_keys)} missing / {len(unexpected_keys)} "
                "unexpected keys."
            )
        logger.info(f"Warm-started the {label} LoRA from {warm_start_path}.")

    path_by_id = {id(module): name for name, module in transformer.named_modules()}
    lora_save_keys = []
    for lora in network.unet_loras:
        org_module = lora.org_forward.__self__
        setattr(org_module, "lora_adapter", lora)
        network._modules.pop(lora.lora_name, None)
        lora_save_keys.append((f"{path_by_id[id(org_module)]}.lora_adapter", lora.lora_name))

    trainable_params = lora_named_parameters(transformer)
    num_trainable = sum(param.numel() for _, param in trainable_params)
    logger.info(
        f"{label} LoRA: {len(trainable_params)} tensors, {num_trainable / 1e6:.2f} M parameters "
        f"(rank {args.rank}, alpha {args.network_alpha})."
    )
    return network, lora_save_keys


logger = get_logger(__name__, log_level="INFO")



def _checkpoint_step(path):
    """Return the step encoded in a checkpoint directory name, or None."""
    match = re.fullmatch(r"checkpoint-([0-9]+)", Path(path).name)
    return int(match.group(1)) if match else None


def resolve_resume_checkpoint(requested, output_dir):
    """Resolve an explicit checkpoint or the numerically latest checkpoint."""
    if requested == "latest":
        root = Path(output_dir).expanduser()
        checkpoints = [
            path for path in root.iterdir()
            if path.is_dir() and _checkpoint_step(path) is not None
        ] if root.is_dir() else []
        if not checkpoints:
            raise FileNotFoundError(f"No checkpoint-N directory exists in {root}.")
        path = max(checkpoints, key=_checkpoint_step)
    else:
        path = Path(requested).expanduser()
        if not path.is_absolute() and path.parent == Path("."):
            path = Path(output_dir).expanduser() / path
    step = _checkpoint_step(path)
    if step is None or not path.is_dir():
        raise FileNotFoundError(f"Checkpoint must be an existing checkpoint-N directory: {path}")
    if not (path / "fake_score").is_dir():
        raise FileNotFoundError(
            f"Checkpoint {path} has no fake_score training state; choose a complete checkpoint "
            "or use --generator_lora_path to warm-start a new run."
        )
    return str(path), step


def save_training_checkpoint(accelerator, accelerator_critic, checkpoint_dir, *, total_limit=None):
    """Publish both Accelerate owners before pruning older TaoMate checkpoints."""
    destination = Path(checkpoint_dir)
    if total_limit is not None and accelerator.is_main_process:
        others = sorted(
            (path for path in destination.parent.iterdir()
             if path != destination and _checkpoint_step(path) is not None
             and path.is_dir() and not path.is_symlink() and (path / "fake_score").is_dir()),
            key=_checkpoint_step,
        )
        for path in others[:max(0, len(others) + 1 - total_limit)]:
            accelerator.defer_checkpoint_removal(path)

    accelerator.videox_checkpoint_grouped = True
    accelerator.save_state(checkpoint_dir)
    accelerator_critic.save_state(os.path.join(checkpoint_dir, "fake_score"))
    accelerator.finish_checkpoint_removals(checkpoint_dir)


def resume_data_position(checkpoint_dir, global_step, batches_per_epoch, accumulation_steps):
    """Restore the consumed batch count. Older checkpoints only have a prefetched cursor."""
    path = Path(checkpoint_dir) / "training_progress.json"
    if not path.is_file():
        updates_per_epoch = math.ceil(batches_per_epoch / accumulation_steps)
        epoch, updates = divmod(global_step, updates_per_epoch)
        logger.warning("Checkpoint has no consumed-batch counter. Inferring the position from step %s.", global_step)
        return epoch, updates * accumulation_steps

    state = json.loads(path.read_text(encoding="utf-8"))
    epoch, batches, saved_epoch_length = state["epoch"], state["batches"], state["batches_per_epoch"]
    if (any(type(value) is not int for value in (epoch, batches, saved_epoch_length))
            or epoch < 0 or not 0 <= batches <= saved_epoch_length or saved_epoch_length < 1):
        raise ValueError(f"Invalid training progress in {path}.")
    if batches == saved_epoch_length:
        return epoch + 1, 0
    if batches > batches_per_epoch:
        raise ValueError(f"Checkpoint consumed {batches} batches, but this epoch has only {batches_per_epoch}.")
    return epoch, batches


def clip_model_gradients(accelerator, model, trainable_params, max_norm):
    """Use FSDP's collective clipping for the entire model when using FSDP1."""
    if accelerator.distributed_type.name == "FSDP":
        if getattr(accelerator, "is_fsdp2", False):
            accelerator.unscale_gradients()
            return torch.nn.utils.clip_grad_norm_(trainable_params, max_norm)
        return accelerator.clip_grad_norm_(model.parameters(), max_norm)
    return accelerator.clip_grad_norm_(trainable_params, max_norm)


def load_training_checkpoint(accelerator, accelerator_critic, checkpoint_dir):
    """Restore both optimizers/models; restore the primary RNG state last."""
    critic_dir = os.path.join(checkpoint_dir, "fake_score")
    if not os.path.isdir(critic_dir):
        raise FileNotFoundError(f"Missing critic training state: {critic_dir}")
    accelerator_critic.load_state(critic_dir)
    accelerator.load_state(checkpoint_dir)


def save_local_training_rng(output_dir, rank, world_size, train_generator, rng, index_rng):
    """Persist generators that Accelerate does not own, once per rank."""
    state = {
        "world_size": int(world_size),
        "train_generator": train_generator.get_state(),
        "rng": None if rng is None else rng.bit_generator.state,
        "index_rng": index_rng.bit_generator.state,
    }
    torch.save(state, os.path.join(output_dir, f"training_rng.rank{rank}.pt"))


def load_local_training_rng(input_dir, rank, world_size, train_generator, rng, index_rng):
    path = os.path.join(input_dir, f"training_rng.rank{rank}.pt")
    if not os.path.isfile(path):
        logger.warning("Checkpoint has no rank-local training RNG file: %s; using fresh RNG state.", path)
        return False
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["world_size"] != int(world_size):
        raise ValueError(
            f"Checkpoint was saved with {state['world_size']} processes, but this run has {world_size}."
        )
    train_generator.set_state(state["train_generator"])
    if rng is not None and state["rng"] is not None:
        rng.bit_generator.state = state["rng"]
    index_rng.bit_generator.state = state["index_rng"]
    return True


def log_validation(
    vae, audio_vae, text_encoder, tokenizer, processor, transformer,
    scheduler, audio_scheduler, args, accelerator, weight_dtype, global_step, *, sharded_text_encoder,
):
    """Run the ordinary 50-step MiniMax-H3 visual check on every rank."""
    device = accelerator.device
    # FSDP forward must go through the wrapper, which gathers the root parameters.
    validation_model = (
        transformer if accelerator.distributed_type.name == "FSDP"
        else accelerator.unwrap_model(transformer)
    )
    parked_models = []
    if args.low_vram:
        parked_models.extend((vae, audio_vae))
        if not sharded_text_encoder:
            parked_models.append(text_encoder)
    was_training = transformer.training
    pipeline = None

    try:
        transformer.eval()
        # Leave the distributed transformer and conditioner in their training placements.
        # FSDP's CPU offload owns the sharded conditioner's parameter transfers.
        for model in parked_models:
            model.to(device)
        pipeline = MiniMaxH3Pipeline(
            vae=vae,
            audio_vae=audio_vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            processor=processor,
            transformer=validation_model,
            scheduler=scheduler,
            audio_scheduler=audio_scheduler,
        )

        generator = None
        if args.seed is not None:
            rank_seed = args.seed + accelerator.process_index
            generator = torch.Generator(device=device).manual_seed(rank_seed)
            logger.info(f"Rank {accelerator.process_index} using validation seed: {rank_seed}")
        height, width = args.fix_sample_size or (864, 480)
        sample_dir = Path(args.output_dir) / "sample"
        logger.info("Running validation...")
        with torch.no_grad(), torch.autocast(
            device_type=device.type, dtype=weight_dtype, enabled=weight_dtype in (torch.float16, torch.bfloat16),
        ):
            for index, prompt in enumerate(args.validation_prompts):
                output = pipeline(
                    prompt, height=height, width=width, num_frames=TAOMATE_H3_REQUEST_FRAMES,
                    num_inference_steps=50, generator=generator,
                )
                sample = output.videos.permute(0, 2, 1, 3, 4)  # B,T,C,H,W -> B,C,T,H,W
                path = sample_dir / f"sample-{global_step}-rank{accelerator.process_index}-image-{index}.mp4"
                try:
                    sample_dir.mkdir(parents=True, exist_ok=True)
                    save_videos_grid(sample, str(path), fps=MINIMAX_H3_FPS)
                except (OSError, RuntimeError) as exc:
                    logger.warning("Could not write validation video %s: %s", path, exc, main_process_only=False)
                del sample, output
    finally:
        del pipeline
        for model in parked_models:
            model.to("cpu")
        transformer.train(was_training)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "TaoMate-H3 streaming DMD distillation (a LoRA generator, a LoRA fake-score critic and a frozen "
            "real-score teacher over three persistent KV caches)."
        )
    )
    parser.add_argument(
        "--pretrained_model_name_or_path",
        type=str,
        default=None,
        required=True,
        help="Local path to a complete MiniMax-H3 model directory.",
    )
    parser.add_argument(
        "--revision",
        type=str,
        default=None,
        required=False,
        help="Not supported by this trainer; download the desired revision locally first.",
    )
    parser.add_argument(
        "--variant",
        type=str,
        default=None,
        help="Not supported by this trainer; download the desired variant locally first.",
    )
    parser.add_argument(
        "--train_data_dir",
        type=str,
        default=None,
        help="A folder containing the training data.",
    )
    parser.add_argument(
        "--train_data_meta",
        type=str,
        required=True,
        help="Path to the JSON training metadata.",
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
        "--enable_bucket", action="store_true", help="Whether enable bucket sample in datasets."
    )
    parser.add_argument(
        "--random_hw_adapt", action="store_true", help="Whether enable random adapt height and width in datasets."
    )
    parser.add_argument(
        "--training_with_video_token_length", action="store_true", help="The training stage of the model in training.",
    )
    parser.add_argument(
        "--token_sample_size",
        type=int,
        default=512,
        help="Sample size of the token.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="output_dir_taomate_h3_distill_lora",
        help="The output directory where the model predictions and checkpoints will be written.",
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        default=None,
        help="Not supported by this trainer; pass local model and dataset paths.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed for training (default: 42).")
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
        help="Offload the activations saved for backward of the transformer blocks to CPU memory.",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-5,
        help="Initial learning rate (after the potential warmup period) of the generator's LoRA.",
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
        "--lr_warmup_steps", type=int, default=0, help="Number of steps for the warmup in the lr scheduler."
    )
    parser.add_argument(
        "--use_8bit_adam", action="store_true", help="Whether or not to use 8-bit Adam from bitsandbytes."
    )
    parser.add_argument(
        "--allow_tf32",
        action="store_true",
        help=(
            "Whether or not to allow TF32 on Ampere GPUs. Can be used to speed up training."
        ),
    )
    parser.add_argument("--use_ema", action="store_true", help="Whether to keep a LoRA EMA of the generator.")
    parser.add_argument(
        "--dataloader_num_workers",
        type=int,
        default=4,
        help=(
            "Number of subprocesses to use for data loading. 0 means that the data will be loaded in the main process."
        ),
    )
    parser.add_argument("--adam_beta1", type=float, default=0.9, help="The beta1 parameter for the Adam optimizer.")
    parser.add_argument("--adam_beta2", type=float, default=0.999, help="The beta2 parameter for the Adam optimizer.")
    parser.add_argument("--adam_weight_decay", type=float, default=1e-2, help="Weight decay to use.")
    parser.add_argument("--adam_epsilon", type=float, default=1e-08, help="Epsilon value for the Adam optimizer")
    parser.add_argument("--max_grad_norm", default=1.0, type=float, help="Max gradient norm.")
    parser.add_argument(
        "--rank", type=int, default=128,
        help="LoRA rank; the official TaoMate-H3 adapter ships rank 128.",
    )
    parser.add_argument(
        "--network_alpha", type=float, default=128,
        help="LoRA alpha; the official 128 keeps the update scale (`alpha / rank`) at 1.0.",
    )
    parser.add_argument(
        "--target_name",
        type=str,
        default="attn.to_q,attn.to_k,attn.to_v,attn.to_out.0,ff.net.0.proj,ff.net.2",
        help=(
            "Comma-separated substrings matched against module names (`train_lora.py` convention). The default is "
            "exactly the official adapter's inventory: the four projections of the 52 blocks (50 main + 2 refiner)."
        ),
    )
    parser.add_argument(
        "--lora_skip_name", type=str, default=None,
        help="Comma-separated substrings whose matches are skipped when creating the LoRA.",
    )
    parser.add_argument(
        "--generator_lora_path", type=str, default=None,
        help=(
            "Warm start for the generator's LoRA: a kohya safetensors file, or an official TaoMate-H3 adapter "
            "directory (`adapter_model.safetensors` + `config.json`), e.g. the released step-3000 EMA adapter."
        ),
    )
    parser.add_argument(
        "--fake_score_lora_path", type=str, default=None,
        help="Optional warm start for the critic's LoRA, in the same formats as `--generator_lora_path`.",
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
        "--learning_rate_critic", type=float, default=2e-6,
        help="Learning rate of the fake-score critic's LoRA (the generator uses --learning_rate).",
    )
    parser.add_argument(
        "--real_score_pretrained_model_name_or_path", type=str, default=None,
        help="Teacher checkpoint for the real score; defaults to --pretrained_model_name_or_path.",
    )
    parser.add_argument(
        "--prefix_student_prob", type=float, default=0.1,
        help=(
            "Probability that a pre-training chunk of the history is committed from the student's own rollout "
            "instead of the ground truth, while keeping the anchor unmodified."
        ),
    )
    parser.add_argument(
        "--history_renoise_max_sigma", type=float, default=0.15,
        help=(
            "Upper bound of the uniform re-noise level applied to the non-anchor history rows the student "
            "committed; the anchor chunk (chunk 0) is never perturbed."
        ),
    )
    parser.add_argument(
        "--pcm_loss_weight", type=float, default=0.03,
        help="Weight of the video PCM regularizer (`0` turns it off).",
    )
    parser.add_argument(
        "--pcm_start_step", type=int, default=400,
        help="First optimizer step at which the PCM regularizer turns on.",
    )
    parser.add_argument(
        "--pcm_every_n_steps", type=int, default=2,
        help="Apply the PCM regularizer every N optimizer steps.",
    )
    parser.add_argument(
        "--ema_decay", type=float, default=0.99,
        help="Decay of the generator's LoRA EMA (the official release is the step-3000 EMA adapter).",
    )
    parser.add_argument(
        "--mixed_precision",
        type=str,
        default=None,
        choices=["no", "fp16", "bf16"],
        help=(
            "Whether to use mixed precision. Choose between fp16 and bf16 (bfloat16). Bf16 requires PyTorch >="
            " 1.10 and an Nvidia Ampere GPU. Default to the value of accelerate config of the current system or the"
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
        "--use_deepspeed", action="store_true", help="Whether or not to use deepspeed."
    )
    parser.add_argument(
        "--use_fsdp", action="store_true", help="Whether or not to use fsdp."
    )
    parser.add_argument("--local_rank", type=int, default=-1, help="For distributed training: local_rank")
    # TaoMate-H3 streaming + DMD specific
    parser.add_argument(
        "--video_loss_weight",
        type=float,
        default=0.5,
        help="Weight of the video term in the joint video + audio DMD / PCM loss.",
    )
    parser.add_argument(
        "--audio_loss_weight",
        type=float,
        default=0.5,
        help="Weight of the audio term in the joint video + audio DMD loss.",
    )
    parser.add_argument(
        "--video_sample_size",
        type=int,
        default=480,
        help="Sample size of the video (the streaming canvas' short edge).",
    )
    parser.add_argument(
        "--fix_sample_size",
        nargs=2, type=int, default=None,
        help="Fix Sample size [height, width] when using bucket and collate_fn; use e.g. `864 480` for the streaming canvas.",
    )
    parser.add_argument(
        "--video_sample_stride",
        type=int,
        default=1,
        help="Frame sampling stride (MiniMax-H3 is 24 fps).",
    )
    parser.add_argument(
        "--video_sample_n_frames",
        type=int,
        default=TAOMATE_H3_REQUEST_FRAMES,
        help="Number of frames (the streaming contract pins this to 124 = 17 * 7 + 5).",
    )
    parser.add_argument(
        "--video_repeat",
        type=int,
        default=1,
        help="Repeat video entries to balance ratio.",
    )
    parser.add_argument(
        "--low_vram",
        action="store_true",
        help="Keep VAE and conditioner on CPU, move to GPU only while encoding.",
    )
    parser.add_argument(
        "--tracker_project_name",
        type=str,
        default="taomate_h3_streaming",
        help=(
            "The `project_name` argument passed to Accelerator.init_trackers for"
            " more information see https://huggingface.co/docs/accelerate/v0.17.0/en/package_reference/accelerator#accelerate.Accelerator"
        ),
    )
    parser.add_argument(
        "--validation_prompts",
        type=str,
        default=None,
        nargs="+",
        help=("Prompts evaluated every `--validation_steps` / `--validation_epochs`; samples are written to output_dir/sample."),
    )
    parser.add_argument(
        "--validation_steps",
        type=int,
        default=2000,
        help="Run validation every X steps.",
    )
    parser.add_argument(
        "--validation_epochs",
        type=int,
        default=5,
        help="Run validation every X epochs.",
    )

    parser.add_argument(
        "--gradient_reduce_dtype", choices=("auto", "fp32"), default="fp32",
        help="Gradient communication dtype (default: fp32). Use auto for the backend default.",
    )
    args = parser.parse_args()
    configure_gradient_checkpointing_save_on_cpu(args.gradient_checkpointing_save_on_cpu)
    env_local_rank = int(os.environ.get("LOCAL_RANK", -1))
    if env_local_rank != -1 and env_local_rank != args.local_rank:
        args.local_rank = env_local_rank

    return args


def main():
    args = parse_args()

    if args.revision is not None or args.variant is not None or args.cache_dir is not None:
        raise ValueError(
            "--revision, --variant and --cache_dir are not used by this trainer. "
            "Download the desired model files first and pass their local directory."
        )
    if not os.path.isfile(args.train_data_meta):
        raise FileNotFoundError(f"Training metadata JSON does not exist: {args.train_data_meta}")
    if args.max_train_samples is not None and args.max_train_samples < 1:
        raise ValueError("--max_train_samples must be positive.")
    if args.video_repeat < 1 or args.num_train_epochs < 1:
        raise ValueError("--video_repeat and --num_train_epochs must be positive.")
    if args.max_train_steps is not None and args.max_train_steps < 1:
        raise ValueError("--max_train_steps must be positive.")
    if args.checkpoints_total_limit is not None and args.checkpoints_total_limit < 1:
        raise ValueError("--checkpoints_total_limit must be positive.")
    if args.gradient_accumulation_steps < 1 or args.checkpointing_steps < 1:
        raise ValueError("--gradient_accumulation_steps and --checkpointing_steps must be positive.")
    if args.video_sample_stride < 1 or args.vae_mini_batch < 1 or args.pcm_every_n_steps < 1:
        raise ValueError("--video_sample_stride, --vae_mini_batch and --pcm_every_n_steps must be positive.")
    if args.validation_prompts is not None and (args.validation_steps < 1 or args.validation_epochs < 1):
        raise ValueError("--validation_steps and --validation_epochs must be positive.")
    if not 0.0 <= args.prefix_student_prob <= 1.0 or not 0.0 <= args.history_renoise_max_sigma <= 1.0:
        raise ValueError("--prefix_student_prob and --history_renoise_max_sigma must be in [0, 1].")
    data_progress = {"epoch": 0, "batches": 0}
    configure_training_precision(args)

    # The streaming geometry is a contract, not a setting: the four-chunk plan, its latent boundaries and
    # the persistent-KV schedule all key off the 124-frame request.
    if int(args.video_sample_n_frames) != TAOMATE_H3_REQUEST_FRAMES:
        raise ValueError(
            f"`video_sample_n_frames` must stay at the streaming request length {TAOMATE_H3_REQUEST_FRAMES} "
            f"(17 * 7 + 5), got {args.video_sample_n_frames}: `taomate_h3_direct_5s_plan` splits exactly that "
            "geometry into its four chunks."
        )
    if args.train_batch_size != 1:
        raise ValueError("TaoMate-H3 streaming training packs one request per forward, so it requires --train_batch_size=1.")
    if args.fix_sample_size is not None and (
        min(args.fix_sample_size) not in TAOMATE_H3_SUPPORTED_SHORT_EDGES
        or args.fix_sample_size[0] % 32
        or args.fix_sample_size[1] % 32
    ):
        raise ValueError(
            f"`fix_sample_size` {args.fix_sample_size} must use a supported short edge "
            f"{TAOMATE_H3_SUPPORTED_SHORT_EDGES} and be 32-pixel aligned (e.g. `--fix_sample_size 864 480`)."
        )
    if args.enable_bucket and args.fix_sample_size is None:
        raise ValueError(
            "The bucket collate only produces the streaming request length under `--fix_sample_size`: every "
            "other bucket path pads `video_sample_n_frames` with a 17-frame slack, and the loop rejects any "
            "latent count other than the plan's own. Pass e.g. `--fix_sample_size 864 480`, or drop "
            "`--enable_bucket` to take the single-canvas collate."
        )
    if args.video_sample_size % 32:
        raise ValueError(
            f"`video_sample_size` {args.video_sample_size} must be a multiple of 32: the canvas is patched "
            "2x2 into the transformer and its RoPE grid keys off that."
        )

    logging_dir = os.path.join(args.output_dir, args.logging_dir)
    accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=logging_dir)
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=args.report_to,
        project_config=accelerator_project_config,
    )
    resolved_resume = None
    if args.resume_from_checkpoint:
        requested = args.resume_from_checkpoint
        requested_path = Path(requested).expanduser()
        resume_root = (
            Path(args.output_dir) if requested == "latest" or requested_path.parent == Path(".")
            else requested_path.parent
        )
        accelerator.recover_checkpoint_directories(resume_root)
        resolved_resume = resolve_resume_checkpoint(requested, args.output_dir)
        if args.max_train_steps is not None and resolved_resume[1] >= args.max_train_steps:
            accelerator.print(
                f"{resolved_resume[0]} is at step {resolved_resume[1]}, "
                f"which has reached --max_train_steps={args.max_train_steps}."
            )
            accelerator.end_training()
            return

    # A second `Accelerator` owns the critic, mirroring `train_causal_dmd.py`: the generator and the critic
    # take independent optimizer steps with independent gradient clipping, and one accelerator cannot prepare
    # two models that must not share an optimizer.
    accelerator_critic = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=args.report_to,
        project_config=accelerator_project_config,
    )

    deepspeed_plugin = accelerator.state.deepspeed_plugin if hasattr(accelerator.state, "deepspeed_plugin") else None
    fsdp_plugin = accelerator.state.fsdp_plugin if hasattr(accelerator.state, "fsdp_plugin") else None
    if deepspeed_plugin is not None:
        zero_stage = int(deepspeed_plugin.zero_stage)
        fsdp_stage = 0
        print(f"Using DeepSpeed Zero stage: {zero_stage}")
        args.use_deepspeed = True
    elif fsdp_plugin is not None:
        from torch.distributed.fsdp import ShardingStrategy
        zero_stage = 0
        if fsdp_plugin.sharding_strategy is ShardingStrategy.FULL_SHARD:
            fsdp_stage = 3
        elif fsdp_plugin.sharding_strategy is None:
            fsdp_stage = 3
        elif fsdp_plugin.sharding_strategy is ShardingStrategy.SHARD_GRAD_OP:
            fsdp_stage = 2
        else:
            fsdp_stage = 0
        print(f"Using FSDP stage: {fsdp_stage}")
        args.use_fsdp = True
    else:
        zero_stage = 0
        fsdp_stage = 0
        print("DeepSpeed/FSDP is not enabled.")

    logging.basicConfig(format="%(asctime)s - %(levelname)s - %(name)s - %(message)s", datefmt="%m/%d/%Y %H:%M:%S", level=logging.INFO)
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
    index_rng = np.random.default_rng(np.random.PCG64(43))
    if args.seed is not None:
        print(f"Init rng with seed {args.seed + accelerator.process_index}. Process_index is {accelerator.process_index}")
    else:
        print(f"Init rng without fixed seed. Process_index is {accelerator.process_index}")

    # Handle the repository creation
    if accelerator.is_main_process:
        if args.output_dir is not None:
            os.makedirs(args.output_dir, exist_ok=True)

    # For mixed precision training we cast non-trainable weights to half-precision.
    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
        args.mixed_precision = accelerator.mixed_precision
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16
        args.mixed_precision = accelerator.mixed_precision

    # ------------------------------------------------------------------ models
    # `pretrained_model_name_or_path` may point at a converted diffusers layout or at an *original* MiniMax-H3
    # partition; every component's `from_pretrained` auto-detects the layout and stream-converts the original
    # shards on the fly, so the caller never branches on the format itself.
    #
    # The trainable transformers are loaded in fp32 *on purpose* (`train_causal_dmd.py`'s lesson): accelerate's
    # `mixed_precision="bf16"` autocasts every forward while parameters, gradients and Adam moments stay fp32.
    # With bf16 parameters a LoRA update (lr * grad ~ 1e-5) falls below the bf16 mantissa and rounds to zero,
    # and the run silently learns nothing.
    #
    # Host-RAM technique reused from `scripts/minimax_h3_self_forcing/train_distill.py`: load each transformer
    # and immediately shard / prepare it, with `gc.collect()` between, so only ONE full fp32 replica is resident
    # at a time. Loading all three at once holds ~3 x 33B fp32 per rank and OOM-kills a 1.6 TB node before FSDP
    # ever shards them. The frozen teacher is sharded first; the generator is prepared before the critic loads.
    sharded_frozen_models = fsdp_stage != 0 or zero_stage != 0

    def load_fp32_transformer(path):
        model = MiniMaxH3Transformer3DModel.from_pretrained(
            path, subfolder="transformer", low_cpu_mem_usage=True, torch_dtype=torch.float32,
        )
        model.requires_grad_(False)
        if args.transformer_path is not None:
            print(f"From checkpoint: {args.transformer_path}")
            if args.transformer_path.endswith("safetensors"):
                from safetensors.torch import load_file
                state_dict = load_file(args.transformer_path)
            else:
                state_dict = torch.load(args.transformer_path, map_location="cpu")
            state_dict = state_dict["state_dict"] if "state_dict" in state_dict else state_dict
            m, u = model.load_state_dict(state_dict, strict=False)
            print(f"missing keys: {len(m)}, unexpected keys: {len(u)}")
            assert len(u) == 0
            del state_dict
        return model

    # The teacher defaults to the same checkpoint; `--real_score_pretrained_model_name_or_path` exists for the
    # runs where it does not. Frozen and LoRA-free, it is sharded right away and its full fp32 replica freed.
    real_score_base = args.real_score_pretrained_model_name_or_path or args.pretrained_model_name_or_path
    real_score_transformer = load_fp32_transformer(real_score_base)
    if sharded_frozen_models:
        from videox_fun.dist import shard_model
        real_score_transformer = shard_model(
            real_score_transformer,
            device_id=accelerator.device,
            param_dtype=weight_dtype,
            module_to_wrapper=list(real_score_transformer.transformer_blocks),
            # Frozen and only read for the real-score pass: keep its shard in CPU RAM so the GPU headroom
            # goes to the trainable generator/critic activations instead of a resident teacher replica.
            offload_to_cpu=True,
        )
    gc.collect()

    # The generator keeps its fp32 master weights; it is prepared below before the critic is loaded.
    transformer = load_fp32_transformer(args.pretrained_model_name_or_path)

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
    # For now the following workaround will partially support Deepspeed ZeRO-3, by excluding the
    # frozen models from being partitioned during `zero.Init` which gets called during
    # `from_pretrained`. So the two VAEs and the Qwen3-VL conditioner will not enjoy the parameter
    # sharding across multiple gpus and only the transformer will get ZeRO sharded.
    with ContextManagers(deepspeed_zero_init_disabled_context_manager()):
        # The two VAEs stay float32 as released (the encode/decode recipe is float16 autocast over float32
        # weights), so they are loaded without `torch_dtype`; the mixed-precision loader mixin restores the
        # pinned fp32 modules anyway.
        vae = AutoencoderKLMiniMaxH3.from_pretrained(
            args.pretrained_model_name_or_path, subfolder="vae", low_cpu_mem_usage=True,
        )
        # The audio VAE encodes the paired waveform to packed audio rows of the packed sequence.
        audio_vae = AutoencoderKLMiniMaxH3Audio.from_pretrained(
            args.pretrained_model_name_or_path, subfolder="audio_vae", low_cpu_mem_usage=True,
        )
        tokenizer = Qwen2TokenizerFast.from_pretrained(os.path.join(args.pretrained_model_name_or_path, "tokenizer"))
        processor = Qwen3VLProcessor.from_pretrained(os.path.join(args.pretrained_model_name_or_path, "processor"))
        text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
            os.path.join(args.pretrained_model_name_or_path, "text_encoder"), low_cpu_mem_usage=True, torch_dtype=weight_dtype,
        )
        text_encoder = text_encoder.eval()
    scheduler = MiniMaxH3Scheduler.from_pretrained(args.pretrained_model_name_or_path, subfolder="scheduler")
    audio_scheduler = MiniMaxH3Scheduler.from_pretrained(args.pretrained_model_name_or_path, subfolder="audio_scheduler")

    # Freeze the frozen components; the transformers were frozen in `load_fp32_transformer`, and the only
    # trainable parameters of the run are the two LoRA sets attached below.
    vae.requires_grad_(False)
    audio_vae.requires_grad_(False)
    text_encoder.requires_grad_(False)

    if args.vae_path is not None:
        print(f"From checkpoint: {args.vae_path}")
        if args.vae_path.endswith("safetensors"):
            from safetensors.torch import load_file
            state_dict = load_file(args.vae_path)
        else:
            state_dict = torch.load(args.vae_path, map_location="cpu")
        state_dict = state_dict["state_dict"] if "state_dict" in state_dict else state_dict

        m, u = vae.load_state_dict(state_dict, strict=False)
        print(f"missing keys: {len(m)}, unexpected keys: {len(u)}")
        assert len(u) == 0

    transformer.train()

    # The generator LoRA, same machinery as `train_lora.py`: the official adapter's 52 x 4 target inventory,
    # re-parented under the target layers so an FSDP wrap shards them together with the enclosing block. The
    # critic's LoRA is attached after the generator is prepared (below), so only one full fp32 replica is resident.
    network, lora_save_keys = attach_kohya_lora(transformer, args, "generator", args.generator_lora_path)
    trainable_params = [p for lora in network.unet_loras for p in lora.parameters() if p.requires_grad]

    # ------------------------------------------------------------------ save / load hooks
    # `accelerate` 0.16.0+ supports custom saving hooks. Every checkpoint carries the two LoRA sets in the
    # kohya layout — the naming `train_lora.py` exports, the official adapter converts to, and ComfyUI loads:
    #
    #   * `<checkpoint>/lora_diffusion_pytorch_model.safetensors` — the generator; with `--use_ema` the EMA
    #     copy rides along as `..._ema.safetensors`, matching the official release, whose artifact *is* the
    #     step-3000 EMA adapter over this same rank / alpha;
    #   * `<checkpoint>/fake_score/lora_diffusion_pytorch_model.safetensors` — the critic.
    #
    # The FSDP branches keep the sharded model state in the checkpoint (no `weights.pop()`), because
    # `accelerator.load_state` resumes the parameters from it. The single-process branch pops them and the
    # resume path reloads the LoRA file by hand, exactly like `train_lora.py`.
    if version.parse(accelerate.__version__) >= version.parse("0.16.0"):
        def _write_lora_files(state, output_dir, name, ema_state):
            from safetensors.torch import save_file
            save_file(state, os.path.join(output_dir, name), metadata={"format": "pt"})
            if ema_state is not None:
                ema_name = name.replace(".safetensors", "_ema.safetensors")
                save_file(ema_state, os.path.join(output_dir, ema_name), metadata={"format": "pt"})

        def _ema_state_dict(unwrapped, wrapped_model, save_keys):
            # Temporarily overwrite the live LoRA weights with the shadow and ride the same all-gather; the
            # training weights are restored before the function returns. Must run on every rank.
            lora_params = lora_named_parameters(unwrapped)
            backup = {name: param.detach().clone() for name, param in lora_params}
            lora_ema.copy_to(lora_params)
            ema_state = collect_lora_state_dict(accelerator, wrapped_model, save_keys)
            for name, param in lora_params:
                param.detach().copy_(backup[name])
            return ema_state

        if fsdp_stage != 0 or zero_stage == 3:
            def save_model_hook(models, weights, output_dir):
                unwrapped = accelerator.unwrap_model(models[-1])
                train_state = collect_lora_state_dict(accelerator, models[-1], lora_save_keys)
                ema_state = None
                if args.use_ema:
                    ema_state = _ema_state_dict(unwrapped, models[-1], lora_save_keys)
                    lora_ema.save_shards(output_dir, accelerator.process_index)
                save_local_training_rng(
                    output_dir, accelerator.process_index, accelerator.num_processes, train_generator, rng, index_rng
                )
                if accelerator.is_main_process:
                    _write_lora_files(
                        train_state, output_dir, "lora_diffusion_pytorch_model.safetensors", ema_state
                    )
                    (Path(output_dir) / "training_progress.json").write_text(
                        json.dumps(data_progress) + "\n", encoding="utf-8",
                    )

            def save_critic_hook(models, weights, output_dir):
                critic_state = collect_lora_state_dict(accelerator_critic, models[-1], critic_lora_save_keys)
                if accelerator.is_main_process:
                    _write_lora_files(
                        critic_state, output_dir, "lora_diffusion_pytorch_model.safetensors", None
                    )

            def load_model_hook(models, input_dir):
                if args.use_ema and not lora_ema.load_shards(input_dir, accelerator.process_index):
                    raise FileNotFoundError(
                        f"Missing generator EMA shard for rank {accelerator.process_index} in {input_dir}."
                    )
                load_local_training_rng(
                    input_dir, accelerator.process_index, accelerator.num_processes, train_generator, rng, index_rng
                )

            accelerator.register_save_state_pre_hook(save_model_hook)
            accelerator.register_load_state_pre_hook(load_model_hook)
            accelerator_critic.register_save_state_pre_hook(save_critic_hook)

        else:
            def save_model_hook(models, weights, output_dir):
                unwrapped = accelerator.unwrap_model(models[-1])
                train_state = collect_lora_state_dict(accelerator, models[-1], lora_save_keys)
                ema_state = None
                if args.use_ema:
                    ema_state = _ema_state_dict(unwrapped, models[-1], lora_save_keys)
                    lora_ema.save_shards(output_dir, accelerator.process_index)
                save_local_training_rng(
                    output_dir, accelerator.process_index, accelerator.num_processes, train_generator, rng, index_rng
                )
                if accelerator.is_main_process:
                    _write_lora_files(
                        train_state, output_dir, "lora_diffusion_pytorch_model.safetensors", ema_state
                    )
                    if not args.use_deepspeed:
                        for _ in range(len(weights)):
                            weights.pop()
                    (Path(output_dir) / "training_progress.json").write_text(
                        json.dumps(data_progress) + "\n", encoding="utf-8",
                    )

            def save_critic_hook(models, weights, output_dir):
                critic_state = collect_lora_state_dict(accelerator_critic, models[-1], critic_lora_save_keys)
                if accelerator.is_main_process:
                    _write_lora_files(
                        critic_state, output_dir, "lora_diffusion_pytorch_model.safetensors", None
                    )
                    if not args.use_deepspeed:
                        for _ in range(len(weights)):
                            weights.pop()

            def load_model_hook(models, input_dir):
                from safetensors.torch import load_file
                lora_path = os.path.join(input_dir, "lora_diffusion_pytorch_model.safetensors")
                if os.path.exists(lora_path):
                    state_dict = load_file(lora_path)
                    for i in range(len(models)):
                        # pop models so that they are not loaded again
                        model = models.pop()
                        m, u = model.load_state_dict(
                            kohya_to_parameter_names(state_dict, lora_save_keys), strict=False,
                        )
                        print(f"missing keys: {len(m)}, unexpected keys: {len(u)}")
                if args.use_ema and not lora_ema.load_shards(input_dir, accelerator.process_index):
                    raise FileNotFoundError(
                        f"Missing generator EMA shard for rank {accelerator.process_index} in {input_dir}."
                    )
                load_local_training_rng(
                    input_dir, accelerator.process_index, accelerator.num_processes, train_generator, rng, index_rng
                )

            def load_critic_hook(models, input_dir):
                from safetensors.torch import load_file
                lora_path = os.path.join(input_dir, "lora_diffusion_pytorch_model.safetensors")
                if os.path.exists(lora_path):
                    state_dict = load_file(lora_path)
                    for i in range(len(models)):
                        model = models.pop()
                        m, u = model.load_state_dict(
                            kohya_to_parameter_names(state_dict, critic_lora_save_keys), strict=False,
                        )
                        print(f"missing keys: {len(m)}, unexpected keys: {len(u)}")

            accelerator.register_save_state_pre_hook(save_model_hook)
            accelerator.register_load_state_pre_hook(load_model_hook)
            accelerator_critic.register_save_state_pre_hook(save_critic_hook)
            accelerator_critic.register_load_state_pre_hook(load_critic_hook)

    if args.gradient_checkpointing:
        transformer.enable_gradient_checkpointing()

    # Enable TF32 for faster training on Ampere GPUs,
    # see https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices
    if args.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True

    if args.scale_lr:
        args.learning_rate = args.learning_rate * args.gradient_accumulation_steps * args.train_batch_size * accelerator.num_processes

    trainable_params = [p for lora in network.unet_loras for p in lora.parameters() if p.requires_grad]

    # ------------------------------------------------------------------ optimizer
    if args.use_8bit_adam:
        try:
            import bitsandbytes as bnb
        except ImportError:
            raise ImportError("Please install bitsandbytes to use 8-bit Adam.")
        optimizer_cls = bnb.optim.AdamW8bit
    else:
        optimizer_cls = torch.optim.AdamW
    generator_optimizer = optimizer_cls(
        network.prepare_optimizer_params(None, args.learning_rate, None),
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.adam_weight_decay,
        eps=args.adam_epsilon,
    )

    # ------------------------------------------------------------------ data
    # Streaming training trains video *and* audio rows, so the dataset must carry the paired waveform;
    # `VideoSpeechDataset` reads the `audio_path` field of the training meta. The three audio flags put the
    # waveform on the inference route of `normalize_reference_audio`: sliced at the file's native rate and
    # resampled once with the pipeline's torchaudio pass onto the audio VAE's sample rate (32 kHz, 40
    # latents/s), stereo kept as released, over the `num_frames / fps` span the audio latent grid keys off.
    audio_sr = getattr(audio_vae.config, "sampling_rate", 32000)

    # A fixed canvas overrides the bucket's aspect-ratio search: pin every sample to `fix_sample_size`, so the
    # dataset's resize ceiling must cover it and the random-resolution paths turn off.
    if args.fix_sample_size is not None and args.enable_bucket:
        args.video_sample_size = max(max(args.fix_sample_size), args.video_sample_size)
        args.training_with_video_token_length = False
        args.random_hw_adapt = False

    train_dataset = VideoSpeechDataset(
        args.train_data_meta, args.train_data_dir,
        video_sample_size=args.video_sample_size, video_sample_stride=args.video_sample_stride,
        video_sample_n_frames=args.video_sample_n_frames, enable_bucket=args.enable_bucket, enable_inpaint=False,
        audio_sr=audio_sr,
        audio_native_sr_resample=True,
        audio_stereo=True,
        audio_span_includes_last_frame=True,
        # This streaming plan consumes the entire 124-frame request. Short clips are skipped by the dataset.
        min_video_sample_n_frames=TAOMATE_H3_REQUEST_FRAMES,
        # MiniMax-H3 reads its frames on a fixed 24 fps timeline, so a clip sampled at another rate would play at the
        # wrong speed against its own soundtrack; the dataset skips those too. The tolerance keeps 23.976 / 23.81 fps
        # (which is most of a webvid-style corpus) while rejecting 25 and 29.97 / 30 fps.
        target_video_sample_fps=MINIMAX_H3_FPS,
    )
    if not isinstance(train_dataset.dataset, list):
        raise ValueError("Training metadata must be a JSON array of video/audio records.")
    if args.max_train_samples is not None:
        train_dataset.dataset = train_dataset.dataset[:args.max_train_samples]
    if args.video_repeat != 1:
        train_dataset.dataset = train_dataset.dataset * args.video_repeat
    train_dataset.length = len(train_dataset.dataset)
    if not train_dataset.length:
        raise ValueError("Training metadata contains no usable entries.")

    # The MiniMax-H3 video VAE encodes 17n + 5 frames, so bucket frame counts bucket in steps of 17.
    sample_n_frames_bucket_interval = 17

    # Each batch uses a fixed canvas, so sample indices directly and let the dataset
    # handle media loading and retries.
    data_sampler = torch.utils.data.RandomSampler(train_dataset, generator=torch.Generator().manual_seed(args.seed))
    batch_sampler = torch.utils.data.BatchSampler(data_sampler, args.train_batch_size, drop_last=False)

    if args.enable_bucket:
        def collate_fn(examples):
            def get_length_to_frame_num(token_length):
                if args.video_sample_size > 256:
                    sample_sizes = list(range(256, args.video_sample_size + 1, 128))

                    if sample_sizes[-1] != args.video_sample_size:
                        sample_sizes.append(args.video_sample_size)
                else:
                    sample_sizes = [args.video_sample_size]

                length_to_frame_num = {
                    sample_size: (min(token_length / sample_size / sample_size, args.video_sample_n_frames) - 5) // sample_n_frames_bucket_interval * sample_n_frames_bucket_interval + 5 for sample_size in sample_sizes
                }

                return length_to_frame_num

            def get_random_downsample_ratio(sample_size, image_ratio=[],
                                            all_choices=False, rng=None):
                def _create_special_list(length):
                    if length == 1:
                        return [1.0]
                    if length >= 2:
                        first_element = 0.90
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
                    return np.random.choice(number_list, p=number_list_prob)
                else:
                    return rng.choice(number_list, p=number_list_prob)

            # Get token length
            target_token_length = args.video_sample_n_frames * args.token_sample_size * args.token_sample_size
            length_to_frame_num = get_length_to_frame_num(target_token_length)

            # Create new output
            new_examples                 = {}
            new_examples["pixel_values"] = []
            new_examples["text"]         = []
            new_examples["audio"]        = []
            new_examples["fps"]          = []

            # Get downsample ratio in image and videos
            pixel_value     = examples[0]["pixel_values"]
            f, h, w, c      = np.shape(pixel_value)

            if args.random_hw_adapt:
                if args.training_with_video_token_length:
                    local_min_size = np.min(np.array([np.mean(np.array([np.shape(example["pixel_values"])[1], np.shape(example["pixel_values"])[2]])) for example in examples]))
                    # The video will be resized to a lower resolution than its own.
                    choice_list = [length for length in list(length_to_frame_num.keys()) if length < local_min_size * 1.25]
                    if len(choice_list) == 0:
                        choice_list = list(length_to_frame_num.keys())
                    local_video_sample_size = np.random.choice(choice_list)
                    batch_video_length = length_to_frame_num[local_video_sample_size]
                    random_downsample_ratio = args.video_sample_size / local_video_sample_size
                else:
                    random_downsample_ratio = get_random_downsample_ratio(args.video_sample_size)
                    batch_video_length = args.video_sample_n_frames + sample_n_frames_bucket_interval
            else:
                random_downsample_ratio = 1
                # A fixed canvas pins the request length as well: the streaming plan splits exactly
                # `video_sample_n_frames` frames, so the bucket's +17 slack must not appear here (the loop
                # rejects any latent count other than the plan's own).
                batch_video_length = (
                    args.video_sample_n_frames
                    if args.fix_sample_size is not None
                    else args.video_sample_n_frames + sample_n_frames_bucket_interval
                )

            aspect_ratio_sample_size = {key : [x / 512 * args.video_sample_size / random_downsample_ratio for x in ASPECT_RATIO_512[key]] for key in ASPECT_RATIO_512.keys()}

            if args.fix_sample_size is not None:
                closest_size = [int(x / 32) * 32 for x in args.fix_sample_size]
            else:
                closest_size, closest_ratio = get_closest_ratio(h, w, ratios=aspect_ratio_sample_size)
                closest_size = [int(x / 32) * 32 for x in closest_size]

            min_example_length = min(
                [example["pixel_values"].shape[0] for example in examples]
            )
            # The 17n + 5 rounding below cannot invent frames: a sample shorter than the 5 the video VAE needs makes
            # it land on a negative count, the floor to 5 further down then hides that, and the slice still yields
            # only the few frames the sample holds — which surfaces much later as `video_latent_num_frames` rejecting
            # a frame count that is not 17n + 5. Fail here, where the cause is still legible.
            if min_example_length < 5:
                raise ValueError(
                    f"The shortest sample in this batch holds {min_example_length} frames; MiniMax-H3's video VAE "
                    "encodes 17 * n + 5 frames and so needs at least 5. Drop the clips that yield fewer than 5 "
                    "sampled frames from the training meta, or lower `--video_sample_stride`."
                )
            batch_video_length = int(min(batch_video_length, min_example_length))

            # The MiniMax-H3 video VAE encodes 17n + 5 frames.
            batch_video_length = (batch_video_length - 5) // sample_n_frames_bucket_interval * sample_n_frames_bucket_interval + 5

            if batch_video_length < 5:
                batch_video_length = 5

            for example in examples:
                # To 0~1
                pixel_values = torch.from_numpy(example["pixel_values"]).permute(0, 3, 1, 2).contiguous()
                pixel_values = pixel_values / 255.

                # Get adapt hw for resize
                if closest_size[0] / h > closest_size[1] / w:
                    resize_size = closest_size[0], int(w * closest_size[0] / h)
                else:
                    resize_size = int(h * closest_size[1] / w), closest_size[1]

                transform = transforms.Compose([
                    transforms.Resize(resize_size, interpolation=transforms.InterpolationMode.BILINEAR),  # Image.BICUBIC
                    transforms.CenterCrop(closest_size),
                ])

                new_examples["pixel_values"].append(transform(pixel_values)[:batch_video_length])
                new_examples["text"].append(example["text"])

                # The waveform is `(channels, num_samples)` on the stereo route, so the length is the last axis.
                audio_length = example["audio"].shape[-1]
                batch_audio_length = int(audio_length / pixel_values.size()[0] * batch_video_length)
                # The `num_frames / fps` span the audio latent grid keys off, as in the inference pipeline.
                target_audio_length = int(round(batch_video_length / MINIMAX_H3_FPS * audio_sr))
                new_examples["audio"].append(
                    resample_waveform_to_span(example["audio"][..., :batch_audio_length], target_audio_length)
                )
                new_examples["fps"].append(example.get("fps", 24))

            # Limit the number of frames to the same
            new_examples["pixel_values"] = torch.stack([example for example in new_examples["pixel_values"]])

            # Pad audio to same length and stack
            max_audio_length = max(audio.shape[-1] for audio in new_examples["audio"])
            new_examples["audio"] = torch.stack([
                F.pad(audio, (0, max_audio_length - audio.shape[-1]))
                for audio in new_examples["audio"]
            ])
            new_examples["fps"] = new_examples["fps"]
            return new_examples

    else:
        def collate_fn(examples):
            # `VideoSpeechDataset` returns `[-1, 1]` pixels; MiniMax-H3 wants `[0, 1]` and ImageNet-normalizes the
            # encoder input itself, so hand the loop `[0, 1]` and drop the rest. The audio waveform is sliced to the
            # video span and right-padded to a common length so the batch stacks.
            min_example_length = min(
                [example["pixel_values"].shape[0] for example in examples]
            )
            if min_example_length < 5:
                raise ValueError(f"The shortest sample holds {min_example_length} frames; MiniMax-H3 needs at least 5.")
            batch_video_length = int(min(args.video_sample_n_frames, min_example_length))

            # The MiniMax-H3 video VAE encodes 17n + 5 frames.
            batch_video_length = (batch_video_length - 5) // sample_n_frames_bucket_interval * sample_n_frames_bucket_interval + 5

            if batch_video_length < 5:
                batch_video_length = 5

            # Create new output
            new_examples                 = {}
            new_examples["pixel_values"] = []
            new_examples["text"]         = []
            new_examples["audio"]        = []
            new_examples["fps"]          = []

            for example in examples:
                # To 0~1
                pixel_values = example["pixel_values"][:batch_video_length]
                new_examples["pixel_values"].append(pixel_values * 0.5 + 0.5)
                new_examples["text"].append(example["text"])

                audio_length = example["audio"].shape[-1]
                batch_audio_length = int(audio_length / example["pixel_values"].shape[0] * batch_video_length)
                target_audio_length = int(round(batch_video_length / MINIMAX_H3_FPS * audio_sr))
                new_examples["audio"].append(
                    resample_waveform_to_span(example["audio"][..., :batch_audio_length], target_audio_length)
                )
                new_examples["fps"].append(example.get("fps", 24))

            # Limit the number of frames to the same
            new_examples["pixel_values"] = torch.stack([example for example in new_examples["pixel_values"]])

            # Pad audio to same length and stack
            max_audio_length = max(audio.shape[-1] for audio in new_examples["audio"])
            new_examples["audio"] = torch.stack([
                F.pad(audio, (0, max_audio_length - audio.shape[-1]))
                for audio in new_examples["audio"]
            ])
            new_examples["fps"] = new_examples["fps"]
            return new_examples

    seeded_loader = SeededDataLoader(
        train_dataset,
        seed=args.seed,
        process_index=accelerator.process_index,
        batch_sampler=batch_sampler,
        collate_fn=collate_fn,
        num_workers=args.dataloader_num_workers,
    )
    train_dataloader = seeded_loader

    # Scheduler and math around the number of training steps.
    overrode_max_train_steps = False
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
        overrode_max_train_steps = True

    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=generator_optimizer,
        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
        num_training_steps=args.max_train_steps * accelerator.num_processes,
    )
    # The generator keeps its fp32 master weights — deliberately no `.to(weight_dtype)` before prepare:
    # `mixed_precision="bf16"` autocasts every forward while parameters, gradients and Adam moments stay fp32
    # (the loading note above). It is prepared before the critic loads, so the host never holds two full fp32
    # replicas at once (the self-forcing load order).
    transformer, generator_optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        transformer, generator_optimizer, train_dataloader, lr_scheduler
    )
    gc.collect()

    # The critic loads only now, after the generator's full fp32 replica has been sharded and freed. Same fp32
    # master weights + LoRA machinery, accelerated under its own Accelerator like `train_causal_dmd.py`'s
    # two-model layout.
    fake_score_transformer = load_fp32_transformer(args.pretrained_model_name_or_path)
    fake_score_transformer.train()
    critic_network, critic_lora_save_keys = attach_kohya_lora(
        fake_score_transformer, args, "critic", args.fake_score_lora_path
    )
    critic_trainable_params = [p for lora in critic_network.unet_loras for p in lora.parameters() if p.requires_grad]
    if args.gradient_checkpointing:
        fake_score_transformer.enable_gradient_checkpointing()
    critic_optimizer = optimizer_cls(
        critic_network.prepare_optimizer_params(None, args.learning_rate_critic, None),
        lr=args.learning_rate_critic,
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.adam_weight_decay,
        eps=args.adam_epsilon,
    )
    critic_lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=critic_optimizer,
        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
        num_training_steps=args.max_train_steps * accelerator.num_processes,
    )
    fake_score_transformer, critic_optimizer, critic_lr_scheduler = accelerator_critic.prepare(
        fake_score_transformer, critic_optimizer, critic_lr_scheduler
    )
    gc.collect()

    # Shard the frozen text encoder *after* prepare (mirrors `scripts/ltx2.3/train_lora.py`): the Qwen3-VL
    # conditioner (~62 GB) is wrapped per decoder layer so the per-step unshard footprint stays small, and a
    # post-prepare shard keeps the text encoder out of the trainable FSDP unit.
    if sharded_frozen_models:
        text_encoder.model = shard_model(
            text_encoder.model,
            device_id=accelerator.device,
            param_dtype=weight_dtype,
            module_to_wrapper=list(text_encoder.model.language_model.layers),
            offload_to_cpu=True,
        )

    # Move the frozen models to the GPU (or CPU under `low_vram`) and cast to `weight_dtype`; the FSDP-sharded
    # teacher and conditioner are already on-device and dtype-pinned by `shard_model`, so they are left alone.
    # The two VAEs stay float32 (mirrors the pipeline: float32 weights, float16 autocast only at the
    # encode/decode call site), so they are moved without a dtype cast.
    device = accelerator.device
    vae.to(device if not args.low_vram else "cpu")
    audio_vae.to(device if not args.low_vram else "cpu")
    transformer.to(device)
    fake_score_transformer.to(device)
    if not sharded_frozen_models:
        real_score_transformer.to(device, dtype=weight_dtype)
        text_encoder.to(device if not args.low_vram else "cpu", dtype=weight_dtype)

    # The generator's LoRA parameters, resolved once after prepare: the EMA shadow, every export and the
    # validation swap all walk this list instead of re-traversing the 33 B module tree every step. The EMA
    # itself (`--use_ema`) shades LoRA weights only, so it lives in the same layout and on the same device as
    # the sharded parameters, one local shard per rank.
    lora_params = lora_named_parameters(accelerator.unwrap_model(transformer))
    if args.use_ema:
        lora_ema = LORAFSDPEMA(lora_params, args.ema_decay)

    # The master weights decide whether the run trains at all, so make the two facts that matter visible in the log:
    # the dtype must be float32 under mixed precision, and the per-rank parameter count must be the full count
    # divided by the world size (an unsharded count means the parameters were materialized on every rank).
    if accelerator.is_main_process:
        for label, model in (("generator", transformer), ("critic", fake_score_transformer)):
            master_dtypes = {parameter.dtype for parameter in model.parameters()}
            num_local_params = sum(parameter.numel() for parameter in model.parameters())
            logger.info(
                f"{label} master parameter dtype(s): {master_dtypes}, {num_local_params / 1e9:.2f} B "
                f"parameters per rank over {accelerator.num_processes} process(es)."
            )

    # Recalculate the step budget from the dataloader each rank actually iterates.
    batches_per_epoch = len(train_dataloader)
    if batches_per_epoch < 1:
        raise ValueError("No training batches are available after distributing the dataset.")
    data_progress["batches_per_epoch"] = batches_per_epoch
    num_update_steps_per_epoch = math.ceil(batches_per_epoch / args.gradient_accumulation_steps)
    if overrode_max_train_steps:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
    # Afterwards we recalculate our number of training epochs
    args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    if accelerator.is_main_process:
        tracker_config = dict(vars(args))
        tracker_config = {k: v for k, v in tracker_config.items() if not isinstance(v, list)}
        accelerator.init_trackers(args.tracker_project_name, tracker_config)

    # ------------------------------------------------------------------ constants
    # Read the transformer config through the unwrap so it works under FSDP (the prepared `transformer` is a
    # sharded wrapper) as well as single-process; the teacher unwraps its `shard_model` wrapper the same way.
    unwrapped_transformer = accelerator.unwrap_model(transformer)
    unwrapped_critic = accelerator.unwrap_model(fake_score_transformer)
    unwrapped_real_score = accelerator.unwrap_model(real_score_transformer)
    latents_mean = torch.tensor(vae.config.latents_mean, device=device).view(1, -1, 1, 1, 1)
    latents_std = torch.tensor(vae.config.latents_std, device=device).view(1, -1, 1, 1, 1)
    pixel_mean = torch.tensor(MINIMAX_H3_PIXEL_MEAN, device=device).view(1, -1, 1, 1, 1)
    pixel_std = torch.tensor(MINIMAX_H3_PIXEL_STD, device=device).view(1, -1, 1, 1, 1)
    patch_size = tuple(unwrapped_transformer.config.patch_size)
    audio_channels = unwrapped_transformer.config.audio_in_channels
    video_shift = float(scheduler.shift)
    audio_shift = float(audio_scheduler.shift)
    audio_latents_mean = torch.tensor(audio_vae.config.latents_mean, device=device).view(1, -1, 1)
    audio_latents_std = torch.tensor(audio_vae.config.latents_std, device=device).view(1, -1, 1)
    train_generator = torch.Generator(device="cpu")
    if args.seed is not None:
        train_generator.manual_seed(args.seed)

    # The streaming schedules: the three-step `(video, audio)` sigma grids of the distilled Stage3 contract.
    # Under `distilled` sampling the training chunk's noise level is one of exactly these states; under
    # `uniform` sampling the shifts themselves are re-used to place a density-drawn sigma on both clocks.
    sigmas_video, sigmas_audio = taomate_h3_streaming_sigma_schedules()
    # The schedules terminate at sigma = 0 — `MiniMaxH3Scheduler.set_timesteps` drops that terminal state
    # from `timesteps` because no model evaluation rides it — so the distilled sampler draws from the
    # three pre-terminal states alone.
    if len(sigmas_video) != len(TAOMATE_H3_DISTILLED_STATE_INDICES) or sigmas_video[-1] != 0.0:
        raise ValueError("the distilled sigma schedules must span the four Stage3 states and terminate at zero")
    active_sigmas_video = sigmas_video[:-1]
    active_sigmas_audio = sigmas_audio[:-1]
    # The DMD score is drawn from the *full* 50-state grids: the rollout walks the four retained states, while
    # the score re-noises the rollout's own x0 back onto any state of the shifted grid
    # (`train_causal_dmd.py`'s `noise_scheduler.timesteps[indices]`). The terminal sigma = 0 stays out of the
    # draw — a clean sample carries no denoising direction to score — and each modality rides its own clock.
    score_sigmas_video = taomate_h3_time_shift_sigmas(shift_scale=video_shift)
    score_sigmas_audio = taomate_h3_time_shift_sigmas(shift_scale=audio_shift)

    # Install the streaming KV-cache attention processors on all three unwrapped transformers: the generator
    # produces the on-policy history and the critic and the teacher then score against the *same* rows, so every
    # model keeps its own persistent K/V of that history and the three caches are replayed in lockstep. The
    # cache stores the committed clean K/V at the inference dtype (bf16, matching the released streaming
    # runtime); the live forward casts it back to the running attention dtype.
    cache = install_minimax_h3_streaming_kv_cache(unwrapped_transformer, dtype=torch.bfloat16)
    critic_cache = install_minimax_h3_streaming_kv_cache(unwrapped_critic, dtype=torch.bfloat16)
    real_cache = install_minimax_h3_streaming_kv_cache(unwrapped_real_score, dtype=torch.bfloat16)
    plan = taomate_h3_direct_5s_plan()
    phases = plan.phases

    # ------------------------------------------------------------------ train loop
    total_batch_size = args.train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps
    logger.info("***** Running training *****")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Num Epochs = {args.num_train_epochs}")
    logger.info(f"  Instantaneous batch size per device = {args.train_batch_size}")
    logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
    logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {args.max_train_steps}")
    logger.info(f"  Video / audio loss weights = {args.video_loss_weight} / {args.audio_loss_weight}")
    logger.info(
        f"  Rollout: {len(active_sigmas_video)}-step chunks on states {active_sigmas_video} / "
        f"{active_sigmas_audio}, student-prefix probability {args.prefix_student_prob}, history re-noise "
        f"sigma ~ U(0, {args.history_renoise_max_sigma})"
    )
    logger.info(
        f"  Score grids: {len(score_sigmas_video)} video / {len(score_sigmas_audio)} audio states; PCM weight "
        f"{args.pcm_loss_weight} from step {args.pcm_start_step} every {args.pcm_every_n_steps} step(s)"
    )

    global_step = 0
    first_epoch, resume_batches = 0, 0

    # Resume both generator and critic (including their optimizers and schedulers).
    if resolved_resume is not None:
        checkpoint_folder_path, global_step = resolved_resume
        if global_step >= args.max_train_steps:
            accelerator.print(f"{checkpoint_folder_path} has already reached the training step budget.")
            accelerator.end_training()
            return
        first_epoch, resume_batches = resume_data_position(
            checkpoint_folder_path, global_step, batches_per_epoch, args.gradient_accumulation_steps,
        )
        if resume_batches == batches_per_epoch:
            first_epoch += 1
            resume_batches = 0
        accelerator.print(
            f"Resuming generator and critic from {checkpoint_folder_path}: "
            f"epoch {first_epoch}, {resume_batches} batches already consumed per rank."
        )
        load_training_checkpoint(accelerator, accelerator_critic, checkpoint_folder_path)

    initial_global_step = global_step
    data_progress.update(epoch=first_epoch, batches=resume_batches)
    last_saved_step = initial_global_step
    progress_bar = PauseAwareTqdm(
        range(0, args.max_train_steps),
        initial=initial_global_step,
        desc="Steps",
        # Only show the progress bar once on each machine.
        disable=not accelerator.is_local_main_process,
    )

    def save_checkpoint():
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}")
        save_training_checkpoint(
            accelerator, accelerator_critic, save_path, total_limit=args.checkpoints_total_limit,
        )
        logger.info(f"Saved generator and critic state to {save_path}")

    def run_validation():
        with progress_bar.paused():
            for stream_cache in (cache, critic_cache, real_cache):
                stream_cache.clear()
            if args.use_ema:
                lora_ema.store(lora_params)
            try:
                if args.use_ema:
                    lora_ema.copy_to(lora_params)
                log_validation(
                    vae, audio_vae, text_encoder, tokenizer, processor, transformer,
                    scheduler, audio_scheduler, args, accelerator, weight_dtype, global_step,
                    sharded_text_encoder=sharded_frozen_models,
                )
            finally:
                if args.use_ema:
                    lora_ema.restore(lora_params)

    for epoch in range(first_epoch, args.num_train_epochs):
        train_loss = 0.0
        train_dmd_video_loss = 0.0
        train_dmd_audio_loss = 0.0
        train_critic_loss = 0.0
        train_pcm_loss = 0.0
        train_phase_share = 0.0
        train_student_share = 0.0
        seeded_loader.set_data_epoch(epoch)
        skipped = resume_batches if epoch == first_epoch else 0
        active_dataloader = accelerator.skip_first_batches(train_dataloader, skipped) if skipped else train_dataloader
        for step, batch in enumerate(active_dataloader, start=skipped):
            # Save one input preview without concurrent writes from other ranks.
            if accelerator.is_main_process and epoch == first_epoch and step == 0:
                pixel_values = batch["pixel_values"].cpu()
                os.makedirs(os.path.join(args.output_dir, "sanity_check"), exist_ok=True)
                for idx, pixel_value in enumerate(pixel_values):
                    pixel_value = pixel_value[None].permute(0, 2, 1, 3, 4)
                    preview = os.path.join(args.output_dir, "sanity_check", f"sample-{global_step}-{idx}.mp4")
                    save_videos_grid(pixel_value, preview, rescale=False)

            with accelerator.accumulate(transformer):
                # Batch-level training (bs=1): the four-chunk streaming plan is per-sample, so a batch larger
                # than one would need a sample loop. With bs=1 the batch *is* the sample.
                pixel_values = batch["pixel_values"][0]
                text = batch["text"][0]
                audio = batch["audio"][0]

                # The VAE and the conditioner yield the GPU between encodes under `low_vram`; the three
                # transformers do not move — a `.to()` on a prepared (or `shard_model`-wrapped) training model
                # breaks its optimizer / sharding state, and they are the run's actual residents anyway. The
                # encoded tensors are small (a few hundred MB at most) and stay on the GPU.

                # ---- encode (per-sample, bs=1 so batch-level) ----
                num_frames, _, height, width = pixel_values.shape
                video_latent_num_frames(num_frames)  # Validate the VAE frame geometry.
                latent_height = height // vae.spatial_compression_ratio
                latent_width = width // vae.spatial_compression_ratio

                # Video latents: MiniMax-H3's encoder input is `[0, 1]` pixels ImageNet-normalized; the VAE stays
                # float32 and the encode runs under float16 autocast, mirroring the decode recipe. The dataset
                # hands over `(F, C, H, W)` rows, the VAE wants `(B, C, F, H, W)`.
                pixels = pixel_values.to(device).permute(1, 0, 2, 3)[None]
                pixels = (pixels - pixel_mean) / pixel_std

                # Under `low_vram`, load both VAEs at once and keep them on GPU for the video and audio encodes
                # in one session.
                if args.low_vram:
                    vae.to(device)
                    audio_vae.to(device)

                # Encode in `vae_mini_batch` mini batches, mirroring `_batch_encode_vae` in ltx2.3.
                def _batch_encode_vae(pixels):
                    bs = args.vae_mini_batch
                    new_pixel_values = []
                    for i in range(0, pixels.shape[0], bs):
                        pixels_bs = pixels[i : i + bs]
                        posterior = vae.encode(pixels_bs.float()).latent_dist
                        latents_bs = posterior.sample()
                        new_pixel_values.append((latents_bs.float() - latents_mean) / latents_std)
                    return torch.cat(new_pixel_values, dim=0)

                with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
                    target_latents = _batch_encode_vae(pixels)

                # The conditioner reads `hidden_states[50]` of Qwen3-VL; the presentation of a streaming request
                # is the verbatim prompt. A CPU-offload-sharded conditioner is streamed on-device by FSDP itself
                # around the encode forward, so the manual low-VRAM onload only applies to the unsharded module.
                if args.low_vram and not sharded_frozen_models:
                    text_encoder.to(device)
                with torch.no_grad():
                    prompt_embeds, text_token_tags = encode_prompt(
                        text_encoder, tokenizer, text, device=device, dtype=weight_dtype,
                    )
                if args.low_vram and not sharded_frozen_models:
                    text_encoder.to("cpu")
                    torch.cuda.empty_cache()

                # Audio latents: the waveform autoencoder is mono, stereo carried as two batch items; the dataset
                # hands over the stereo waveform on the inference-aligned route (a mono clip arrives upmixed),
                # which is encoded to `[2, 32, T]`, normalized and packed to `[2*T, 32]` rows.
                # The audio VAE is still on GPU from the joint onload under `low_vram`.
                num_audio_latents = audio_latent_num_frames(num_frames)
                audio_wave = audio.to(device).float()
                if audio_wave.ndim == 1:
                    audio_wave = audio_wave.unsqueeze(0).expand(2, -1)
                audio_wave = audio_wave.unsqueeze(1)
                with torch.no_grad():
                    audio_posterior = audio_vae.encode(audio_wave).latent_dist
                    audio_latents = audio_posterior.mode()
                audio_latents = (audio_latents.float() - audio_latents_mean) / audio_latents_std
                # On the inference-aligned route the waveform covers the `num_frames / fps` span the layout keys
                # off, so the encode usually lands exactly on `num_audio_latents`; pad or truncate below covers only
                # the encoder's rounding at the 800-sample hop and the collate's rescale of a shorter batch. Keep
                # the one-frame window as the guard it always was: a count outside it means the waveform does not
                # cover the same span as the frames, which at these lengths is what a source fps other than 24
                # looks like; padding that away with zeros would teach the model to end every clip on silence and
                # desynchronize the soundtrack from the picture.
                audio_latent_low = audio_latent_num_frames(num_frames - 1) - 1
                audio_latent_high = audio_latent_num_frames(num_frames) + 1
                if not audio_latent_low <= audio_latents.shape[2] <= audio_latent_high:
                    raise ValueError(
                        f"The waveform encodes to {audio_latents.shape[2]} audio latents, outside the "
                        f"[{audio_latent_low}, {audio_latent_high}] that {num_frames} frames span at "
                        f"{MINIMAX_H3_FPS} fps, so the audio does not cover the same span as the frames. This is "
                        f"most often a source fps other than {MINIMAX_H3_FPS} (the dataset floors fps, so 23.976 "
                        "shows up as 23): re-encode the clip to 24 fps or drop it from the training meta."
                    )
                if audio_latents.shape[2] < num_audio_latents:
                    audio_latents = F.pad(
                        audio_latents, (0, num_audio_latents - audio_latents.shape[2]), value=0,
                    )
                elif audio_latents.shape[2] > num_audio_latents:
                    audio_latents = audio_latents[:, :, :num_audio_latents]
                if args.low_vram:
                    vae.to("cpu")
                    audio_vae.to("cpu")
                    torch.cuda.empty_cache()
                audio_rows = audio_latents.permute(0, 2, 1).reshape(-1, audio_channels)

                # ---- streaming rollout-aligned distillation ----
                # 1. Ground-truth rows: the request's clean `x0` on both clocks, split by the canonical plan.
                x0_video_rows = patchify_video_latents(target_latents, patch_size)
                frame_rows = (
                    (latent_height // patch_size[1]) * (latent_width // patch_size[2])
                )
                if list(x0_video_rows.shape) != [
                    TAOMATE_H3_REQUEST_VIDEO_LATENTS * frame_rows, x0_video_rows.shape[-1]
                ] or num_audio_latents != TAOMATE_H3_REQUEST_AUDIO_LATENTS:
                    raise ValueError(
                        f"The sample encodes to {x0_video_rows.shape[0] // max(frame_rows, 1)} video latents and "
                        f"{num_audio_latents} audio latents, but the streaming plan splits exactly "
                        f"{TAOMATE_H3_REQUEST_VIDEO_LATENTS} / {TAOMATE_H3_REQUEST_AUDIO_LATENTS}. The frame count "
                        f"is pinned to {TAOMATE_H3_REQUEST_FRAMES}, so this means the canvas or the waveform does "
                        "not match the streaming geometry."
                    )
                text_len = int(text_token_tags.shape[0])
                media_time_origin = text_len

                # Every pass below walks one packed chunk, so they share one forward: `token_tags`, the rotary
                # positions and the row indices are re-bound to the current chunk's layout just before each
                # call and the closure below picks them up.
                def stream_forward(model, video_rows, audio_rows, unique_timesteps, timestep_indices):
                    return model(
                        hidden_states=video_rows[None],
                        audio_hidden_states=audio_rows[None],
                        encoder_hidden_states=prompt_embeds,
                        timestep=unique_timesteps.to(device),
                        timestep_indices=timestep_indices.to(device),
                        token_tags=token_tags,
                        position_ids=position_ids,
                        video_indices=video_indices,
                        audio_indices=audio_indices,
                        text_indices=text_indices,
                        return_dict=False,
                    )

                # 2. One request-wide draw of initial noise per modality, exactly as the runtime draws it, and
                # one chunk index. The training chunk's rollout and every student prefix chunk slice their
                # rows out of this same noise, so the whole request shares one trajectory's draws.
                video_noise_rows = torch.randn(
                    x0_video_rows.shape, generator=train_generator, device="cpu", dtype=torch.float32
                )
                audio_noise_rows = torch.randn(
                    audio_rows.shape, generator=train_generator, device="cpu", dtype=torch.float32
                )
                for stream_cache in (cache, critic_cache, real_cache):
                    stream_cache.clear()
                phase_index = _sync_int(
                    torch.randint(0, len(phases), (), generator=train_generator).item(), device
                )

                # 3. Replay the chunks before the training one into the three caches in lockstep, so the
                # critic and the teacher score against the *same* history the generator sees. Chunk 0 is the
                # immutable visual anchor and always carries the ground truth untouched; a later chunk is
                # either the generator's own detached three-state sample (`--prefix_student_prob`) or the
                # ground truth re-noised at `sigma ~ U(0, --history_renoise_max_sigma)` — the two ways the
                # recipe manufactures the train-inference cache gap.
                student_prefix_count = 0
                for prefix_index, phase in enumerate(phases[:phase_index]):
                    layout = taomate_h3_phase_layout(
                        text_token_tags, phase, latent_height, latent_width, patch_size,
                        media_time_origin=media_time_origin, video_latent_offset=0, audio_latent_offset=0,
                    )
                    token_tags = layout.token_tags.to(device)
                    position_ids = layout.position_ids.to(device)
                    video_indices = layout.video_indices.to(device)
                    audio_indices = layout.audio_indices.to(device)
                    text_indices = layout.text_indices.to(device)

                    use_student = prefix_index > 0 and bool(_sync_int(
                        int(torch.rand((), generator=train_generator).item() < args.prefix_student_prob), device
                    ))
                    if use_student:
                        # A detached self-generating pass over the chunk: the same three states and the same
                        # Euler walk as inference, no gradient — the recipe detaches the student prefix.
                        student_prefix_count += 1
                        chunk_video, chunk_audio = taomate_h3_phase_initial_rows(
                            video_noise_rows, audio_noise_rows, phase,
                            frame_rows=frame_rows, total_audio_latents=num_audio_latents,
                        )
                        chunk_video = chunk_video.to(device)
                        chunk_audio = chunk_audio.to(device)
                        for state_index in range(len(active_sigmas_video)):
                            sigma_video = active_sigmas_video[state_index]
                            sigma_audio = active_sigmas_audio[state_index]
                            unique_timesteps, timestep_indices = build_row_timesteps(
                                layout, 1.0 - sigma_video, 1.0 - sigma_audio, 1.0 - sigma_video, 1.0 - sigma_audio,
                            )
                            cache.begin_live(token_tags)
                            with torch.no_grad():
                                chunk_video_velocity, chunk_audio_velocity = stream_forward(
                                    transformer, chunk_video, chunk_audio, unique_timesteps, timestep_indices,
                                )
                            cache.end_forward()
                            chunk_video_x0 = h3_x0_from_velocity(
                                chunk_video, chunk_video_velocity[0], sigma_video
                            )
                            chunk_audio_x0 = h3_x0_from_velocity(
                                chunk_audio, chunk_audio_velocity[0], sigma_audio
                            )
                            if state_index + 1 < len(active_sigmas_video):
                                chunk_video = h3_euler_prev(
                                    chunk_video, chunk_video_x0, sigma_video, active_sigmas_video[state_index + 1]
                                )
                                chunk_audio = h3_euler_prev(
                                    chunk_audio, chunk_audio_x0, sigma_audio, active_sigmas_audio[state_index + 1]
                                )
                            else:
                                chunk_video, chunk_audio = chunk_video_x0, chunk_audio_x0
                    else:
                        # Ground truth, optionally perturbed to imitate the residual noise of a reused
                        # generated chunk. The rows are committed at the clean state (`t = 1`) either way, so
                        # the perturbation rides into the persistent K/V instead of being denoised away.
                        chunk_video, chunk_audio = taomate_h3_phase_initial_rows(
                            x0_video_rows, audio_rows, phase,
                            frame_rows=frame_rows, total_audio_latents=num_audio_latents,
                        )
                        if prefix_index > 0 and args.history_renoise_max_sigma > 0.0:
                            renoise_video = (
                                float(torch.rand((), generator=train_generator).item())
                                * args.history_renoise_max_sigma
                            )
                            renoise_audio = (
                                float(torch.rand((), generator=train_generator).item())
                                * args.history_renoise_max_sigma
                            )
                            if renoise_video > 0.0:
                                video_renoise = torch.randn(
                                    chunk_video.shape, generator=train_generator, device="cpu", dtype=torch.float32
                                ).to(device)
                                chunk_video = h3_add_noise(chunk_video, video_renoise, renoise_video)
                            if renoise_audio > 0.0:
                                audio_renoise = torch.randn(
                                    chunk_audio.shape, generator=train_generator, device="cpu", dtype=torch.float32
                                ).to(device)
                                chunk_audio = h3_add_noise(chunk_audio, audio_renoise, renoise_audio)

                    commit_mask = (token_tags == MINIMAX_H3_VIDEO_TAG) | (token_tags == MINIMAX_H3_AUDIO_TAG)
                    unique_timesteps, timestep_indices = build_row_timesteps(layout, 1.0, 1.0, 1.0, 1.0)
                    for stream_cache, stream_model in (
                        (cache, transformer),
                        (critic_cache, fake_score_transformer),
                        (real_cache, real_score_transformer),
                    ):
                        stream_cache.begin_clean_commit(token_tags, commit_mask)
                        with torch.no_grad():
                            stream_forward(
                                stream_model, chunk_video, chunk_audio, unique_timesteps, timestep_indices
                            )
                        stream_cache.commit()
                        stream_cache.retain_sink_and_recent_commits()
                student_prefix_share = student_prefix_count / max(phase_index, 1)

                # 4. The training chunk's rollout: the distilled three-state walk, with the exit state drawn
                # from `{0, 1, 2}` (`final_step_index ~ U`). Only the exit state's x0 keeps a graph — every
                # earlier state is detached (it is about to be overwritten by the next Euler step anyway) and
                # releases its live attention mode immediately, while the exit state's forward stays live
                # until after the backward (see the commit pass above for the same reasoning). An exit of 0
                # skips the walk entirely and scores the chunk's own initial noise, the state a request's
                # first streaming pass starts from.
                phase = phases[phase_index]
                layout = taomate_h3_phase_layout(
                    text_token_tags, phase, latent_height, latent_width, patch_size,
                    media_time_origin=media_time_origin, video_latent_offset=0, audio_latent_offset=0,
                )
                token_tags = layout.token_tags.to(device)
                position_ids = layout.position_ids.to(device)
                video_indices = layout.video_indices.to(device)
                audio_indices = layout.audio_indices.to(device)
                text_indices = layout.text_indices.to(device)

                train_video, train_audio = taomate_h3_phase_initial_rows(
                    video_noise_rows, audio_noise_rows, phase,
                    frame_rows=frame_rows, total_audio_latents=num_audio_latents,
                )
                train_video = train_video.to(device)
                train_audio = train_audio.to(device)
                final_step_index = _sync_int(
                    torch.randint(0, len(active_sigmas_video), (), generator=train_generator).item(), device
                )
                previous_x0_video = None
                for state_index in range(final_step_index + 1):
                    sigma_video = active_sigmas_video[state_index]
                    sigma_audio = active_sigmas_audio[state_index]
                    unique_timesteps, timestep_indices = build_row_timesteps(
                        layout, 1.0 - sigma_video, 1.0 - sigma_audio, 1.0 - sigma_video, 1.0 - sigma_audio,
                    )
                    cache.begin_live(token_tags)
                    if state_index < final_step_index:
                        with torch.no_grad():
                            state_video_velocity, state_audio_velocity = stream_forward(
                                transformer, train_video, train_audio, unique_timesteps, timestep_indices,
                            )
                        cache.end_forward()
                    else:
                        state_video_velocity, state_audio_velocity = stream_forward(
                            transformer, train_video, train_audio, unique_timesteps, timestep_indices,
                        )
                    generator_x0_video = h3_x0_from_velocity(train_video, state_video_velocity[0], sigma_video)
                    generator_x0_audio = h3_x0_from_velocity(train_audio, state_audio_velocity[0], sigma_audio)
                    if state_index < final_step_index:
                        if state_index == final_step_index - 1:
                            # The PCM anchor: the x0 the exit step's Euler blend starts from (the last
                            # *previous* state), kept for the self-consistency term below.
                            previous_x0_video = generator_x0_video
                        train_video = h3_euler_prev(
                            train_video, generator_x0_video, sigma_video, active_sigmas_video[state_index + 1]
                        )
                        train_audio = h3_euler_prev(
                            train_audio, generator_x0_audio, sigma_audio, active_sigmas_audio[state_index + 1]
                        )

                # 5. DMD score: re-noise the exit state's x0 back onto a state drawn from the full 50-step
                # grid (each modality on its own clock; the terminal sigma stays out of the draw), then read
                # the critic and the frozen teacher at that state. The two score forwards share the cached
                # history and run under `no_grad`: both outputs are x0 estimates, so the DMD direction below
                # is built entirely from detached values and no gradient crosses either score model.
                score_video_index = _sync_int(
                    torch.randint(0, len(score_sigmas_video) - 1, (), generator=train_generator).item(), device
                )
                score_audio_index = _sync_int(
                    torch.randint(0, len(score_sigmas_audio) - 1, (), generator=train_generator).item(), device
                )
                score_sigma_video = score_sigmas_video[score_video_index]
                score_sigma_audio = score_sigmas_audio[score_audio_index]
                score_video_input = h3_add_noise(
                    generator_x0_video.detach(),
                    torch.randn(
                        generator_x0_video.shape, generator=train_generator, device="cpu", dtype=torch.float32
                    ).to(device),
                    score_sigma_video,
                )
                score_audio_input = h3_add_noise(
                    generator_x0_audio.detach(),
                    torch.randn(
                        generator_x0_audio.shape, generator=train_generator, device="cpu", dtype=torch.float32
                    ).to(device),
                    score_sigma_audio,
                )
                unique_timesteps, timestep_indices = build_row_timesteps(
                    layout, 1.0 - score_sigma_video, 1.0 - score_sigma_audio,
                    1.0 - score_sigma_video, 1.0 - score_sigma_audio,
                )
                with torch.no_grad():
                    critic_cache.begin_live(token_tags)
                    fake_video_output, fake_audio_output = stream_forward(
                        fake_score_transformer, score_video_input, score_audio_input,
                        unique_timesteps, timestep_indices,
                    )
                    critic_cache.end_forward()
                    real_cache.begin_live(token_tags)
                    real_video_output, real_audio_output = stream_forward(
                        real_score_transformer, score_video_input, score_audio_input,
                        unique_timesteps, timestep_indices,
                    )
                    real_cache.end_forward()
                fake_video_x0 = h3_x0_from_velocity(score_video_input, fake_video_output[0], score_sigma_video)
                fake_audio_x0 = h3_x0_from_velocity(score_audio_input, fake_audio_output[0], score_sigma_audio)
                real_video_x0 = h3_x0_from_velocity(score_video_input, real_video_output[0], score_sigma_video)
                real_audio_x0 = h3_x0_from_velocity(score_audio_input, real_audio_output[0], score_sigma_audio)

                dmd_video_loss = dmd_gradient_loss(generator_x0_video, fake_video_x0, real_video_x0)
                dmd_audio_loss = dmd_gradient_loss(generator_x0_audio, fake_audio_x0, real_audio_x0)
                generator_loss = args.video_loss_weight * dmd_video_loss + args.audio_loss_weight * dmd_audio_loss

                # 6. PCM-lite: with an early exit the previous state's x0 is unused by the score, so the exit
                # x0 is additionally asked to agree with it (`0.5 * MSE`, video only, on a cadence). The anchor
                # was computed under `no_grad`, so this is a one-way pull toward trajectory self-consistency;
                # the term only exists once the rollout actually had a previous state.
                pcm_loss_value = 0.0
                if (
                    args.pcm_loss_weight > 0.0
                    and final_step_index >= 1
                    and global_step >= args.pcm_start_step
                    and global_step % args.pcm_every_n_steps == 0
                ):
                    pcm_loss = 0.5 * F.mse_loss(generator_x0_video, previous_x0_video.detach())
                    generator_loss = generator_loss + args.pcm_loss_weight * pcm_loss
                    pcm_loss_value = pcm_loss.detach().item()

                # Gather the losses across all processes for logging (if we use distributed training).
                avg_loss = accelerator.gather(generator_loss.repeat(args.train_batch_size)).mean()
                train_loss += avg_loss.item() / args.gradient_accumulation_steps
                train_dmd_video_loss += (
                    accelerator.gather(dmd_video_loss.detach().repeat(args.train_batch_size)).mean().item()
                    / args.gradient_accumulation_steps
                )
                train_dmd_audio_loss += (
                    accelerator.gather(dmd_audio_loss.detach().repeat(args.train_batch_size)).mean().item()
                    / args.gradient_accumulation_steps
                )
                train_pcm_loss += pcm_loss_value / args.gradient_accumulation_steps
                # The realized share of chunk positions and student prefixes across all ranks, so the log shows
                # what the run actually mixed rather than what was requested.
                train_phase_share += (
                    accelerator.gather(
                        torch.full((args.train_batch_size,), float(phase_index), device=accelerator.device)
                    ).mean().item()
                    / args.gradient_accumulation_steps
                )
                train_student_share += student_prefix_share / args.gradient_accumulation_steps

                # Backpropagate the DMD (and PCM) direction through the exit state's x0; only afterwards
                # release the live attention mode (see the rollout above).
                accelerator.backward(generator_loss)
                cache.end_forward()
                if accelerator.sync_gradients:
                    if not args.use_deepspeed and not args.use_fsdp:
                        trainable_params_grads = [p.grad for p in trainable_params if p.grad is not None]
                        trainable_params_total_norm = torch.norm(torch.stack([torch.norm(g.detach(), 2) for g in trainable_params_grads]), 2)
                        max_grad_norm = linear_decay(args.max_grad_norm * args.initial_grad_norm_ratio, args.max_grad_norm, args.abnormal_norm_clip_start, global_step)
                        if trainable_params_total_norm / max_grad_norm > 5 and global_step > args.abnormal_norm_clip_start:
                            actual_max_grad_norm = max_grad_norm / min((trainable_params_total_norm / max_grad_norm), 10)
                        else:
                            actual_max_grad_norm = max_grad_norm
                    else:
                        actual_max_grad_norm = args.max_grad_norm

                    clip_model_gradients(accelerator, transformer, trainable_params, actual_max_grad_norm)
                generator_optimizer.step()
                lr_scheduler.step()
                generator_optimizer.zero_grad(set_to_none=True)

            # 7. The critic regresses on the exit state's x0 (detached) at a state drawn from the same score
            # grid the DMD evaluation reads: fresh noise, re-noise the sample at that state and fit the
            # flow-matching target there. `custom_mse_loss` drops exploded elements, and the step rides the
            # second accelerator's own accumulation window, side by side with the generator's.
            with accelerator_critic.accumulate(fake_score_transformer):
                critic_video_index = _sync_int(
                    torch.randint(0, len(score_sigmas_video) - 1, (), generator=train_generator).item(), device
                )
                critic_audio_index = _sync_int(
                    torch.randint(0, len(score_sigmas_audio) - 1, (), generator=train_generator).item(), device
                )
                critic_sigma_video = score_sigmas_video[critic_video_index]
                critic_sigma_audio = score_sigmas_audio[critic_audio_index]
                critic_video_target = generator_x0_video.detach()
                critic_audio_target = generator_x0_audio.detach()
                critic_video_noise = torch.randn(
                    generator_x0_video.shape, generator=train_generator, device="cpu", dtype=torch.float32
                ).to(device)
                critic_audio_noise = torch.randn(
                    generator_x0_audio.shape, generator=train_generator, device="cpu", dtype=torch.float32
                ).to(device)
                critic_video_input = h3_add_noise(critic_video_target, critic_video_noise, critic_sigma_video)
                critic_audio_input = h3_add_noise(critic_audio_target, critic_audio_noise, critic_sigma_audio)
                unique_timesteps, timestep_indices = build_row_timesteps(
                    layout, 1.0 - critic_sigma_video, 1.0 - critic_sigma_audio,
                    1.0 - critic_sigma_video, 1.0 - critic_sigma_audio,
                )
                critic_cache.begin_live(token_tags)
                critic_video_output, critic_audio_output = stream_forward(
                    fake_score_transformer, critic_video_input, critic_audio_input,
                    unique_timesteps, timestep_indices,
                )
                # H3's velocity target is `x0 - noise` (the data-ward direction) — the sign flip of the
                # `noise - x0` target the Wan-family scripts use.
                critic_video_loss = custom_mse_loss(critic_video_output[0], critic_video_target - critic_video_noise)
                critic_audio_loss = custom_mse_loss(critic_audio_output[0], critic_audio_target - critic_audio_noise)
                critic_loss = (
                    args.video_loss_weight * critic_video_loss + args.audio_loss_weight * critic_audio_loss
                )
                train_critic_loss += (
                    accelerator_critic.gather(critic_loss.detach().repeat(args.train_batch_size)).mean().item()
                    / args.gradient_accumulation_steps
                )
                accelerator_critic.backward(critic_loss)
                critic_cache.end_forward()
                if accelerator_critic.sync_gradients:
                    clip_model_gradients(
                        accelerator_critic, fake_score_transformer, critic_trainable_params, args.max_grad_norm,
                    )
                critic_optimizer.step()
                critic_lr_scheduler.step()
                critic_optimizer.zero_grad(set_to_none=True)

            del x0_video_rows, video_noise_rows, audio_noise_rows, audio_rows, target_latents
            del layout, train_video, train_audio, generator_x0_video, generator_x0_audio, previous_x0_video
            del score_video_input, score_audio_input, fake_video_x0, fake_audio_x0, real_video_x0, real_audio_x0
            del critic_video_input, critic_audio_input, critic_video_target, critic_audio_target
            del critic_video_noise, critic_audio_noise

            # Checks if the accelerator has performed an optimization step behind the scenes
            if accelerator.sync_gradients:
                if args.use_ema:
                    lora_ema.step(lora_params)
                progress_bar.update(1)
                global_step += 1
                data_progress.update(epoch=epoch, batches=step + 1)
                accelerator.log(
                    {
                        "train_loss": train_loss,
                        "dmd_video_loss": train_dmd_video_loss,
                        "dmd_audio_loss": train_dmd_audio_loss,
                        "critic_loss": train_critic_loss,
                        "pcm_loss": train_pcm_loss,
                        "phase_share": train_phase_share,
                        "student_prefix_share": train_student_share,
                    },
                    step=global_step,
                )
                train_loss = 0.0
                train_dmd_video_loss = 0.0
                train_dmd_audio_loss = 0.0
                train_critic_loss = 0.0
                train_pcm_loss = 0.0
                train_phase_share = 0.0
                train_student_share = 0.0

                if global_step % args.checkpointing_steps == 0:
                    if args.use_deepspeed or args.use_fsdp or accelerator.is_main_process:
                        with progress_bar.paused():
                            save_checkpoint()
                        last_saved_step = global_step

                if args.validation_prompts is not None and global_step % args.validation_steps == 0:
                    run_validation()

            logs = {"step_loss": generator_loss.detach().item(), "lr": lr_scheduler.get_last_lr()[0]}
            progress_bar.set_postfix(**logs)

            if global_step >= args.max_train_steps:
                break

        if args.validation_prompts is not None and epoch % args.validation_epochs == 0:
            run_validation()

        if global_step >= args.max_train_steps:
            break

    # Close the bar before the end-of-run checkpoint: tqdm keeps redrawing a live bar whenever
    # something else writes to the console. PauseAwareTqdm.close() rebases the closing line onto
    # the smoothed rate, so the worker warm-up and the first dataloader fetch do not dilute it.
    progress_bar.close()

    # Periodic and final saves share the same grouped publication and retention.
    accelerator.wait_for_everyone()
    if last_saved_step != global_step and (args.use_deepspeed or args.use_fsdp or accelerator.is_main_process):
        save_checkpoint()

    accelerator.end_training()


if __name__ == "__main__":
    main()
