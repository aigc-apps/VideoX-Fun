"""Parallel decoding plans, trainable output heads and fixed inference heads."""

import os
from contextlib import contextmanager
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .lora_utils import LoRALinear, disable_lora


def shifted_sigma(shift: float, sigma: torch.Tensor) -> torch.Tensor:
    r"""The exponential sigma shift of a rectified-flow schedule, `sigma' = s*sigma / (1 + (s-1)*sigma)`."""
    return shift * sigma / (1 + (shift - 1) * sigma)


def pdd_time_grid_from_sigmas(sigmas, *, dtype=torch.float64) -> torch.Tensor:
    r"""Convert a noise-to-clean sigma grid to PDD's ascending `t = 1 - sigma` grid."""
    return 1.0 - torch.as_tensor(sigmas, dtype=dtype)


def pdd_time_grid(shift: float, num_steps: int) -> torch.Tensor:
    r"""
    The PDD time discretization `0 = t_0 < ... < t_N = 1` of a rectified-flow schedule with an exponential sigma shift.

    The paper's shift reparameterization (eq. 16), `t_n = shift_s(n/N)` with `shift_s(t) = (t/s) / (1 + (1/s - 1) t)`,
    is algebraically the same grid as `t = 1 - sigma'` over a uniform sigma grid — the convention of MiniMax-H3's
    scheduler, where `t = 1` is clean. A consequence worth relying on when the model's scheduler is a plain Euler
    rectified-flow one: the block boundaries of this grid, taken every `L` indices, are exactly the grid
    `set_timesteps(N / L + 1)` builds, so PDD generation reuses such a released scheduler unchanged.

    Args:
        shift (`float`): The exponential shift of the schedule (`12.0` video / `3.0` audio for MiniMax-H3; `1.0` is
            a uniform grid).
        num_steps (`int`): The grid size `N`.

    Returns:
        `torch.Tensor` of shape `(num_steps + 1,)`, float64: the grid, ascending from `0` to `1`.
    """
    sigma = torch.linspace(1.0, 0.0, num_steps + 1, dtype=torch.float64)
    return pdd_time_grid_from_sigmas(shifted_sigma(shift, sigma))


def pdd_head_timestep_grid(num_heads: int, sigmas=None) -> torch.Tensor:
    r"""Return the timestep at each head's node, using a supplied sampler grid when available."""
    if sigmas is not None and num_heads == len(sigmas) - 1:
        return pdd_time_grid_from_sigmas(sigmas[:-1], dtype=torch.float32)
    return torch.linspace(0.0, 1.0, num_heads + 1, dtype=torch.float32)[:num_heads]


def pdd_head_index(head_grid: torch.Tensor, timestep: float) -> int:
    r"""Select the head whose training node is nearest to a continuous timestep."""
    return int(torch.argmin((head_grid - float(timestep)).abs()))


def pdd_training_plan(step_sizes: torch.Tensor, start: int, targets: Sequence[int], advance: int) -> torch.Tensor:
    r"""
    Every direction one PDD training step needs, from a single backbone evaluation.

    Args:
        step_sizes (`torch.Tensor` of shape `(N,)`): The grid step sizes `h_l = t_{l+1} - t_l`.
        start (`int`): The block start `n`, i.e. the index the state is currently at.
        targets (`Sequence[int]`): The intra-block indices `k` the loss is evaluated at, each `n <= k < N`.
        advance (`int`): How many intervals the carried state moves after the step, i.e. `L_min`.

    Returns:
        `torch.Tensor` of shape `(2 * len(targets) + 1, N)`: for every target, the displacement from `X_n` to `X_k`
        followed by the row that selects `u_k`; then, last, the displacement from `X_n` to `X_{n+L_min}`.
    """
    plan = torch.zeros(2 * len(targets) + 1, step_sizes.shape[0], dtype=step_sizes.dtype, device=step_sizes.device)
    for position, target in enumerate(targets):
        plan[2 * position, start:target] = step_sizes[start:target]
        plan[2 * position + 1, target] = 1.0
    plan[-1, start : start + advance] = step_sizes[start : start + advance]
    return plan


def pdd_sampling_plan(step_sizes: torch.Tensor, start: int, block_size: int) -> torch.Tensor:
    r"""
    The single direction a PDD generation step needs: the *mean* velocity of the whole block.

    Normalizing the fused displacement by the block span turns it into the block's average velocity, which is what an
    ordinary Euler step over the block boundaries consumes — so a plain rectified-flow scheduler drives PDD
    generation unchanged.

    Args:
        step_sizes (`torch.Tensor` of shape `(N,)`): The grid step sizes `h_l = t_{l+1} - t_l`.
        start (`int`): The block start `n`.
        block_size (`int`): The block size `L`.

    Returns:
        `torch.Tensor` of shape `(1, N)`: the plan.
    """
    plan = torch.zeros(1, step_sizes.shape[0], dtype=step_sizes.dtype, device=step_sizes.device)
    span = step_sizes[start : start + block_size].sum()
    plan[0, start : start + block_size] = step_sizes[start : start + block_size] / span
    return plan


class PDDParallelHead(nn.Module):
    r"""
    The `N` per-interval output heads of a PDD parallel decoder, in place of one final linear layer.

    The heads are held as a single `(num_steps, out_features, in_features)` parameter, every slice initialized from the
    pre-trained layer this replaces — so at initialization every interval predicts exactly the teacher's velocity and
    the parallel decoder starts as the teacher. That pre-trained layer is also kept as a frozen buffer pair, which is
    what [`pdd_teacher_mode`] switches to: the teacher's instantaneous velocity stays available from the same module after
    the heads have moved.

    `forward` does not evaluate the heads one by one: it fuses them into the `num_directions` linear maps of the
    current `plan` and applies those, which is the paper's layer fusion (§3.1) and keeps the head's cost independent of
    `num_steps`.

    Args:
        source (`nn.Linear`): The pre-trained final layer to repeat.
        num_steps (`int`): The grid size `N`, i.e. how many heads to hold.
    """

    def __init__(self, source: nn.Linear, num_steps: int):
        super().__init__()
        self.num_steps = num_steps
        self.in_features = source.in_features
        self.out_features = source.out_features
        self.weight = nn.Parameter(source.weight.detach()[None].repeat(num_steps, 1, 1).clone())
        self.bias = (
            None if source.bias is None else nn.Parameter(source.bias.detach()[None].repeat(num_steps, 1).clone())
        )
        self.register_buffer("teacher_weight", source.weight.detach().clone(), persistent=False)
        self.register_buffer(
            "teacher_bias", None if source.bias is None else source.bias.detach().clone(), persistent=False
        )
        self.teacher = False
        # `plan` is a plain attribute rather than a buffer: it is per-step control flow, not model state to
        # serialize or shard. The default reproduces the source layer, so an unplanned head is the teacher's head.
        self.plan = torch.zeros(1, num_steps)
        self.plan[0, 0] = 1.0

    def set_plan(self, plan: torch.Tensor) -> None:
        r"""
        Set the `(num_directions, num_steps)` coefficient matrix the next forward fuses the heads with.

        Args:
            plan (`torch.Tensor`): The plan. Row `p` weights the `N` heads into the `p`-th output direction.
        """
        if plan.ndim != 2 or plan.shape[1] != self.num_steps:
            raise ValueError(
                f"A PDD plan must be a `(num_directions, {self.num_steps})` matrix, got {list(plan.shape)}."
            )
        self.plan = plan

    @property
    def num_directions(self) -> int:
        return 1 if self.teacher else self.plan.shape[0]

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        r"""
        Args:
            hidden_states (`torch.Tensor` of shape `(..., in_features)`): The backbone's final hidden state.

        Returns:
            `torch.Tensor` of shape `(..., num_directions * out_features)`: the planned directions, stacked on the
            channel axis in plan-row order. Under [`pdd_teacher_mode`] this is the single pre-trained direction.
        """
        if self.teacher:
            return F.linear(hidden_states, self.teacher_weight, self.teacher_bias)
        plan = self.plan.to(device=self.weight.device, dtype=self.weight.dtype)
        weight = torch.einsum("pn,noi->poi", plan, self.weight).flatten(0, 1)
        bias = None if self.bias is None else torch.einsum("pn,no->po", plan, self.bias).flatten()
        return F.linear(hidden_states, weight, bias)


class PDDPreFusedHeads(nn.ModuleList):
    r"""Fixed PDD projections already fused for individual sampling steps.

    The released heads are evaluated directly, rather than fused a second time
    by a PDD plan. Being a `ModuleList` keeps existing per-head checkpoint keys
    and module hooks intact.
    """

    def forward(self, hidden_states: torch.Tensor, step_index: int) -> torch.Tensor:
        if not 0 <= step_index < len(self):
            raise ValueError(f"Invalid PDD head index {step_index} for {len(self)} heads")
        head = self[step_index]
        return head(hidden_states.to(head.weight.dtype))


@contextmanager
def pdd_teacher_mode(transformer):
    """Use the original projections and bypass the backbone adapters for the teacher."""
    if getattr(transformer, "_lora_merged", False):
        raise RuntimeError("A merged student no longer has a frozen teacher")
    heads = {layer: layer.teacher for layer in transformer.modules() if isinstance(layer, PDDParallelHead)}
    with disable_lora(transformer):
        try:
            for head in heads:
                head.teacher = True
            yield transformer
        finally:
            for head, teacher in heads.items():
                head.teacher = teacher


def _strip_fsdp_wrapper(name: str) -> str:
    r"""Drop the `_fsdp_wrapped_module` path segments FSDP injects around each separately-wrapped child unit."""
    return ".".join(part for part in name.split(".") if part != "_fsdp_wrapped_module")


def _pdd_keys(transformer):
    # FSDP's full state uses the original paths even when the module tree contains wrappers.
    keys = set()
    for name, layer in transformer.named_modules():
        prefix = _strip_fsdp_wrapper(name)
        if isinstance(layer, PDDParallelHead):
            keys.add(f"{prefix}.weight")
            if layer.bias is not None:
                keys.add(f"{prefix}.bias")
        elif isinstance(layer, LoRALinear):
            keys.update((f"{prefix}.lora_down", f"{prefix}.lora_up"))
    return keys


def pdd_state_dict(transformer, state_dict=None):
    """Extract only the adapter and output-head tensors from a full state dict."""
    if getattr(transformer, "_lora_merged", False):
        raise ValueError("Export PDD weights before merging the backbone adapters")
    if state_dict is None:
        state_dict = transformer.state_dict()
    keys = _pdd_keys(transformer)
    weights = {}
    for name, value in state_dict.items():
        name = _strip_fsdp_wrapper(name)
        if name in keys:
            weights[name] = value.detach().cpu()
    missing = keys - weights.keys()
    if not keys or missing:
        raise ValueError(f"Incomplete PDD export. Missing keys: {sorted(missing)[:5]}")
    return weights


def load_pdd_state_dict(transformer, state_dict):
    """Require every adapter and both projections, while omitting the frozen backbone."""
    expected = _pdd_keys(transformer)
    weights = {_strip_fsdp_wrapper(key): value for key, value in state_dict.items()}
    missing = expected - weights.keys()
    unexpected = weights.keys() - expected
    # Accept a full legacy model only when every backbone key is present.
    if expected and not missing and unexpected and weights.keys() == transformer.state_dict().keys():
        transformer.load_state_dict(weights, strict=True)
        return
    if not expected or missing or unexpected or len(weights) != len(state_dict):
        raise ValueError(
            f"Invalid PDD weights. Missing: {sorted(missing)[:5]}, unexpected: {sorted(unexpected)[:5]}. "
            "Check pdd_config.json and the base model."
        )
    transformer.load_state_dict(weights, strict=False)


PDD_WEIGHTS_NAME = "pdd.safetensors"
PDD_EMA_WEIGHTS_NAME = "pdd_ema.safetensors"
# Pre-rename checkpoints stored live weights here; resume still accepts it.
PDD_LEGACY_LIVE_WEIGHTS_NAME = "pdd_live.safetensors"


def resolve_pdd_lora_path(path):
    r"""
    A checkpoint directory or a weights file.

    A directory prefers `pdd_ema.safetensors` (the EMA inference export) and falls back to `pdd.safetensors`
    (live weights, or the EMA file on checkpoints written before the rename).
    """
    if path is None:
        return None
    path = os.path.abspath(os.path.expanduser(path))
    if os.path.isdir(path):
        ema = os.path.join(path, PDD_EMA_WEIGHTS_NAME)
        live = os.path.join(path, PDD_WEIGHTS_NAME)
        if os.path.isfile(ema):
            path = ema
        elif os.path.isfile(live):
            path = live
        else:
            raise FileNotFoundError(
                f"PDD checkpoint directory {path} has neither {PDD_EMA_WEIGHTS_NAME} nor {PDD_WEIGHTS_NAME}."
            )
    if not os.path.isfile(path):
        raise FileNotFoundError(f"PDD checkpoint does not exist: {path}")
    return path


def pdd_num_inference_steps(config, num_inference_steps, teacher_default=None):
    r"""Keep `num_inference_steps` when it divides `N`; otherwise snap a leftover teacher default to `N / L`."""
    grid = int(config["pdd_num_steps"])
    block = int(config["pdd_block_size"])
    if grid <= 0 or block <= 0 or grid % block:
        raise ValueError("PDD requires a positive grid size divisible by the block size")
    steps = grid // block if num_inference_steps is None else int(num_inference_steps)
    if steps <= 0:
        raise ValueError("PDD requires a positive number of inference steps")
    if grid % steps == 0:
        return steps
    if teacher_default is not None and steps == int(teacher_default):
        nfe = grid // block
        print(f"PDD checkpoint: using num_inference_steps {nfe} (grid {grid}, block {block})", flush=True)
        return nfe
    raise ValueError(f"num_inference_steps {steps} must divide PDD grid size {grid}.")
