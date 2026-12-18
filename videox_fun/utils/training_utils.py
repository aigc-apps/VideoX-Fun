"""Optimizer setup, gradient handling and training precision."""

import argparse
import functools
import math
import os
import threading
from contextlib import contextmanager
from weakref import WeakKeyDictionary

import torch
import torch.distributed as dist


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def finite_float(value):
    value = float(value)
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError("must be finite")
    return value


def positive_float(value):
    value = finite_float(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def get_process_group_handlers(timeout, *handlers):
    """Keep Accelerate defaults unless a distributed timeout is requested."""
    from datetime import timedelta

    from accelerate.utils import InitProcessGroupKwargs

    handlers = list(handlers)
    if timeout is not None:
        if timeout < 1:
            raise ValueError("--distributed_timeout must be positive.")
        handlers.append(InitProcessGroupKwargs(timeout=timedelta(seconds=timeout)))
    return handlers


@contextmanager
def preserve_validation_rng(device):
    """Keep validation draws from changing the subsequent training RNG state."""
    import random
    import numpy as np
    import torch

    python_state, numpy_state = random.getstate(), np.random.get_state()
    device = torch.device(device)
    cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    try:
        with torch.random.fork_rng(devices=cuda_devices):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def move_adamw_moments(optimizer, *, to_cpu):
    """Move AdamW moments without changing their dtype or scalar step.

    The scalar step remains where PyTorch placed it. The parameter device is
    used on restore because FSDP assigns each optimizer parameter to its rank.
    """
    import torch

    optimizer = getattr(optimizer, "optimizer", optimizer)
    if not isinstance(optimizer, torch.optim.AdamW):
        return
    for parameter, state in optimizer.state.items():
        target = torch.device("cpu") if to_cpu else parameter.device
        for name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            tensor = state.get(name)
            if isinstance(tensor, torch.Tensor) and tensor.device != target:
                state[name] = tensor.to(device=target)


_checkpoint_cpu_policy = {"enabled": False}


def configure_gradient_checkpointing_save_on_cpu(enabled):
    """Control CPU saved tensors for PyTorch and FSDP activation checkpoints.

    Training programs call this once after argument parsing. The policy is
    process-wide and applies only to checkpoint calls with autograd enabled.
    """
    import functools
    import importlib

    import torch.utils.checkpoint as checkpoint_module

    _checkpoint_cpu_policy["enabled"] = bool(enabled)
    if not enabled:
        return

    def wrap(checkpoint_fn):
        if getattr(checkpoint_fn, "videox_cpu_checkpoint_policy", None) is _checkpoint_cpu_policy:
            return checkpoint_fn

        @functools.wraps(checkpoint_fn)
        def checkpoint_with_cpu_offload(*args, **kwargs):
            if not _checkpoint_cpu_policy["enabled"] or not torch.is_grad_enabled():
                return checkpoint_fn(*args, **kwargs)
            with torch.autograd.graph.save_on_cpu():
                return checkpoint_fn(*args, **kwargs)

        checkpoint_with_cpu_offload.videox_cpu_checkpoint_policy = _checkpoint_cpu_policy
        return checkpoint_with_cpu_offload

    original_checkpoint = checkpoint_module.checkpoint
    checkpoint_module.checkpoint = wrap(original_checkpoint)

    # Training dependencies can import this function before arguments are
    # parsed. Update only cached aliases of that exact function; unrelated
    # checkpoint implementations retain their own behavior.
    import sys
    for name, module in list(sys.modules.items()):
        if not name.startswith(("paifuser.", "turbox.", "transformers.", "diffusers.")) or module is None:
            continue
        namespace = vars(module)
        for key, value in list(namespace.items()):
            if value is original_checkpoint:
                namespace[key] = checkpoint_module.checkpoint
    try:
        fsdp_checkpoint = importlib.import_module(
            "torch.distributed.algorithms._checkpoint.checkpoint_wrapper"
        )
    except ImportError:
        return
    if hasattr(fsdp_checkpoint, "torch_utils_checkpoint"):
        # PyTorch's wrapper captures this alias when its module is imported.
        fsdp_checkpoint.torch_utils_checkpoint = wrap(fsdp_checkpoint.torch_utils_checkpoint)


def initialize_training_seed(args, accelerator):
    """Choose one shared seed for model initialization and distributed sampling."""
    if args.seed is None:
        import secrets

        from accelerate.utils import broadcast_object_list

        seed = [secrets.randbelow(2**31) if accelerator.is_main_process else None]
        broadcast_object_list(seed, from_process=0)
        args.seed = seed[0]
        accelerator.print(f"No seed specified; using shared training seed {args.seed}.")
    return args.seed


# Optimizer and learning-rate configuration.
def parse_trainable_module_learning_rates(args, parser=None, *, preserve_unspecified_modules=False):
    """Validate the optional low learning rate and normalize module lists."""
    for name in ("low_learning_rate", "low_learning_rate_critic"):
        rate = getattr(args, name, None)
        if rate is not None and (not math.isfinite(rate) or rate < 0):
            message = f"--{name} must be finite and nonnegative."
            if parser is not None:
                parser.error(message)
            raise ValueError(message)
    if not preserve_unspecified_modules:
        args.trainable_modules = args.trainable_modules or []
    return args


def apply_trainable_module_learning_rates(groups, named_parameters, args, accelerator, *, base="learning_rate", include_legacy=False):
    """Apply the optional rate to selected modules, retaining original groups."""
    rate = args.low_learning_rate
    if base == "learning_rate_critic" and getattr(args, "low_learning_rate_critic", None) is not None:
        rate = args.low_learning_rate_critic
    patterns = args.trainable_modules_low_learning_rate or []
    if not patterns:
        return groups
    factor = 1
    if base == "learning_rate" and getattr(args, "scale_lr", False):
        factor = args.gradient_accumulation_steps * args.train_batch_size * accelerator.num_processes
    rate = getattr(args, base) / 2 if rate is None else rate * factor
    selected = set()
    for name, param in named_parameters:
        if param.requires_grad and any(
            pattern in name or (include_legacy and pattern.replace(".", "_") in name)
            for pattern in patterns
        ):
            selected.add(id(param))
    if not include_legacy:
        # Regular training scripts already use two groups. Reuse the low-LR
        # group so the optimizer and scheduler keep their normal group count.
        if len(groups) != 2:
            raise ValueError("Expected the standard two optimizer parameter groups")
        high = []
        moved = []
        for param in groups[0]["params"]:
            (moved if id(param) in selected else high).append(param)
        groups[0]["params"] = high
        groups[1]["params"].extend(moved)
        groups[1]["lr"] = rate
        count = sum(id(param) in selected for group in groups for param in group["params"])
    else:
        # PEFT and Kohya may provide multiple groups with distinct options.
        groups = list(groups)
        if groups and not isinstance(groups[0], dict):
            groups = [{"params": groups, "lr": getattr(args, base)}]
        result, extra = [], []
        count = 0
        for group in groups:
            normal, low = [], []
            for param in group["params"]:
                (low if id(param) in selected else normal).append(param)
            count += len(low)
            original = dict(group, params=normal)
            result.append(original)
            if low:
                extra.append(dict(group, params=low, lr=rate))
        groups = result + extra
    if accelerator.is_main_process:
        if count:
            accelerator.print(f"Low learning rate {rate:g} applied to {count} tensors matching {patterns}.")
        else:
            accelerator.print(f"Warning: low learning rate modules {patterns} matched no trainable optimizer parameters.")
    return groups


def build_trainable_optimizer_groups(named_parameters, args, accelerator, *, base="learning_rate", only_trainable=False):
    """Build standard main/low-LR groups from named model parameters.

    A parameter entry may contain a third, qualified name for selecting a
    component while retaining the original local-name matching behavior.
    """
    rate = getattr(args, base)
    groups = [{"params": [], "lr": rate}, {"params": [], "lr": rate / 2}]
    high_patterns = args.trainable_modules or []
    low_patterns = args.trainable_modules_low_learning_rate or []
    candidates = []
    seen = set()
    for entry in named_parameters:
        name, param = entry[:2]
        qualified_name = entry[2] if len(entry) == 3 else name
        if qualified_name in seen or (only_trainable and not param.requires_grad):
            continue
        seen.add(qualified_name)
        candidates.append((qualified_name, param))
        if any(pattern in name for pattern in high_patterns):
            groups[0]["params"].append(param)
        elif any(pattern in qualified_name for pattern in low_patterns):
            groups[1]["params"].append(param)
    groups = apply_trainable_module_learning_rates(groups, candidates, args, accelerator, base=base)
    # DeepSpeed drops empty param groups, desyncing the LR scheduler base_lrs; torch>=2.13 zips strictly.
    return [group for group in groups if group["params"]]


def linear_decay(initial_value, final_value, total_steps, current_step):
    """Interpolate from the initial value to the final value over the given steps."""
    if current_step >= total_steps:
        return final_value
    step_size = (final_value - initial_value) / total_steps
    return initial_value + step_size * max(0, current_step)


def clip_gradients(
    accelerator, parameters, max_grad_norm, global_step, *, initial_grad_norm_ratio,
    abnormal_norm_clip_start, model=None, writer=None,
):
    """Apply adaptive clipping to unsharded gradients and optionally log their norms."""
    parameters = list(parameters)
    limit = linear_decay(
        max_grad_norm * initial_grad_norm_ratio, max_grad_norm, abnormal_norm_clip_start, global_step,
    )
    if global_step > abnormal_norm_clip_start:
        norms = [param.grad.detach().norm() for param in parameters if param.grad is not None]
        if norms:
            total_norm = torch.stack(norms).norm()
            if limit > 0:
                ratio = total_norm / limit
                if ratio > 5:
                    limit = limit / min(ratio, 10)

            if writer is not None and model is not None and total_norm > 1:
                for name, param in model.named_parameters():
                    if param.requires_grad and param.grad is not None:
                        writer.add_scalar(f"gradients/before_clip_norm/{name}", param.grad.norm(), global_step=global_step)

    norm = accelerator.clip_grad_norm_(parameters, limit)
    if writer is not None:
        if norm is not None:
            writer.add_scalar("gradients/norm_sum", norm, global_step=global_step)
        writer.add_scalar("gradients/actual_max_grad_norm", limit, global_step=global_step)
    return norm


def create_optimizer(parameters, args, *, learning_rate=None):
    """Create the training optimizer while preserving the existing defaults."""
    use_8bit = getattr(args, "use_8bit_adam", False)
    use_came = getattr(args, "use_came", False)
    if use_8bit and use_came:
        raise ValueError("--use_8bit_adam and --use_came cannot be used together")
    lr = args.learning_rate if learning_rate is None else learning_rate
    if use_came:
        try:
            from came_pytorch import CAME
        except ImportError as exc:
            raise ImportError("Please install came_pytorch to use CAME.") from exc
        return CAME(parameters, lr=lr, betas=(0.9, 0.999, 0.9999), eps=(1e-30, 1e-16),
                   weight_decay=args.adam_weight_decay)
    if use_8bit:
        try:
            from bitsandbytes.optim import AdamW8bit
        except ImportError as exc:
            raise ImportError("Please install bitsandbytes to use 8-bit Adam.") from exc
        optimizer_cls = AdamW8bit
    else:
        from torch.optim import AdamW
        optimizer_cls = AdamW
    return optimizer_cls(parameters, lr=lr, betas=(args.adam_beta1, args.adam_beta2),
                         weight_decay=args.adam_weight_decay, eps=args.adam_epsilon)


# Training precision and trainable-state handling.

_full_bf16 = False
_gradient_reduce_dtype = "auto"
_fsdp2_precision_lock = threading.RLock()


def add_training_precision_args(parser):
    """Register the shared training and gradient communication precision options."""
    parser.add_argument(
        "--full_bf16", action="store_true",
        help="Train with BF16 model parameters and optimizer state where supported.",
    )
    parser.add_argument(
        "--gradient_reduce_dtype", choices=("auto", "fp32"), default="auto",
        help="Gradient communication dtype: backend default (auto) or FP32.",
    )


def configure_training_precision(args):
    """Apply precision choices before Accelerator and distributed model creation."""
    global _full_bf16, _gradient_reduce_dtype
    _full_bf16 = bool(getattr(args, "full_bf16", False))
    _gradient_reduce_dtype = getattr(args, "gradient_reduce_dtype", "auto")
    if _gradient_reduce_dtype not in ("auto", "fp32"):
        raise ValueError("--gradient_reduce_dtype must be auto or fp32.")
    if _full_bf16:
        args.mixed_precision = "bf16"


def warn_gradient_reduction(accelerator, message):
    """Report a fallback once per accelerator without interrupting training."""
    reported = accelerator.__dict__.setdefault("videox_gradient_reduce_warnings", set())
    if message not in reported:
        accelerator.print(f"Warning: {message} FP32 gradient communication is not guaranteed.")
        reported.add(message)


def configure_gradient_reduction(accelerator):
    """Configure FSDP or DeepSpeed before they wrap models and optimizers."""
    if _gradient_reduce_dtype == "auto":
        return
    mode = getattr(accelerator.distributed_type, "name", "")
    if mode == "FSDP":
        from dataclasses import is_dataclass, replace

        plugin = getattr(accelerator.state, "fsdp_plugin", None)
        if plugin is None or not hasattr(plugin, "mixed_precision_policy"):
            warn_gradient_reduction(accelerator, "Cannot configure the FSDP mixed-precision policy.")
            return
        policy = plugin.mixed_precision_policy
        if policy is None:
            try:
                if getattr(plugin, "fsdp_version", 1) == 2:
                    from torch.distributed.fsdp import MixedPrecisionPolicy
                    policy = MixedPrecisionPolicy(reduce_dtype=torch.float32)
                else:
                    from torch.distributed.fsdp import MixedPrecision
                    policy = MixedPrecision(reduce_dtype=torch.float32)
            except ImportError:
                warn_gradient_reduction(accelerator, "This PyTorch version cannot configure the FSDP gradient precision.")
                return
        elif isinstance(policy, dict):
            policy = dict(policy, reduce_dtype=torch.float32)
        elif is_dataclass(policy):
            try:
                policy = replace(policy, reduce_dtype=torch.float32)
            except (TypeError, ValueError):
                warn_gradient_reduction(accelerator, "Cannot update this FSDP mixed-precision policy.")
                return
        else:
            warn_gradient_reduction(accelerator, "Cannot update this FSDP mixed-precision policy.")
            return
        plugin.mixed_precision_policy = policy
    elif mode == "DEEPSPEED":
        plugin = getattr(accelerator.state, "deepspeed_plugin", None)
        config = getattr(plugin, "deepspeed_config", None)
        if not isinstance(config, dict):
            warn_gradient_reduction(accelerator, "Cannot update the DeepSpeed configuration.")
            return
        zero = config.get("zero_optimization", {})
        if isinstance(zero, dict) and zero.get("zero_quantized_gradients", False):
            warn_gradient_reduction(accelerator, "DeepSpeed quantized gradients retain their existing communication settings.")
            return
        autocast_config = config.get("torch_autocast", {})
        if isinstance(autocast_config, dict) and autocast_config.get("enabled", False):
            warn_gradient_reduction(accelerator, "DeepSpeed torch_autocast retains its existing communication settings.")
            return
        # DeepSpeed can replace communication_data_type with its sequence-parallel
        # setting during engine initialization. Override an explicit setting too.
        for key in ("communication_data_type", "seq_parallel_communication_data_type"):
            if key == "seq_parallel_communication_data_type" and key not in config:
                continue
            previous = config.get(key)
            if previous is not None and str(previous).lower() not in ("fp32", "torch.float32"):
                accelerator.print(f"Overriding DeepSpeed {key}={previous} with fp32.")
            config[key] = "fp32"
    elif mode != "NO" and not mode.startswith("MULTI_"):
        warn_gradient_reduction(accelerator, f"Cannot configure FP32 gradient communication for {mode or 'this backend'}.")
        return
    if mode != "NO" and not accelerator.__dict__.get("videox_gradient_reduce_reported", False):
        accelerator.print(f"Requested gradient communication dtype: fp32 ({mode}).")
        accelerator.__dict__["videox_gradient_reduce_reported"] = True


def validate_deepspeed_gradient_reduction(accelerator, result):
    """Report engine settings that differ from the requested reduction dtype."""
    if _gradient_reduce_dtype != "fp32" or getattr(accelerator.distributed_type, "name", "") != "DEEPSPEED":
        return
    from deepspeed import DeepSpeedEngine

    objects = result if isinstance(result, (tuple, list)) else (result,)
    for obj in objects:
        engine = getattr(obj, "_orig_mod", obj)
        if not isinstance(engine, DeepSpeedEngine):
            continue
        dtype = getattr(engine, "communication_data_type", None)
        optimizer_dtype = getattr(engine.optimizer, "communication_data_type", dtype)
        if dtype != torch.float32 or optimizer_dtype != torch.float32:
            warn_gradient_reduction(
                accelerator,
                f"DeepSpeed initialized with communication dtype engine={dtype}, optimizer={optimizer_dtype}."
            )


def validate_fsdp_gradient_reduction(accelerator, result):
    """Report FSDP1 child wrappers that override the requested reduce dtype."""
    if _gradient_reduce_dtype != "fp32" or getattr(accelerator.distributed_type, "name", "") != "FSDP":
        return
    plugin = getattr(accelerator.state, "fsdp_plugin", None)
    if getattr(plugin, "fsdp_version", 1) != 1:
        return
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    objects = result if isinstance(result, (tuple, list)) else (result,)
    for obj in objects:
        if not isinstance(obj, torch.nn.Module):
            continue
        for name, module in obj.named_modules():
            if not isinstance(module, FSDP):
                continue
            handle = getattr(module, "_handle", None)
            flat_param = getattr(handle, "flat_param", None)
            if flat_param is None or not flat_param.requires_grad:
                continue
            policy = module.mixed_precision
            reduce_dtype = policy.reduce_dtype or policy.param_dtype or flat_param.dtype
            if reduce_dtype != torch.float32:
                warn_gradient_reduction(
                    accelerator,
                    f"FSDP module {name or '<root>'} uses gradient communication dtype {reduce_dtype}."
                )


def configure_ddp_gradient_reduction(accelerator, result):
    """Use an FP32 all-reduce for low-precision DDP buckets without changing grads."""
    if _gradient_reduce_dtype != "fp32" or not getattr(accelerator.distributed_type, "name", "").startswith("MULTI_"):
        return
    from torch.nn.parallel import DistributedDataParallel

    objects = result if isinstance(result, (tuple, list)) else (result,)
    for obj in objects:
        model = getattr(obj, "_orig_mod", obj)
        if not isinstance(model, DistributedDataParallel):
            continue
        if getattr(model, "_videox_fp32_gradient_reduction", False):
            continue
        if getattr(model, "mixed_precision", None) is not None:
            warn_gradient_reduction(accelerator, "DDP native mixed_precision retains its existing communication settings.")
            continue
        hooks = getattr(model, "_comm_hooks", ())
        logging_data = model._get_ddp_logging_data() if hasattr(model, "_get_ddp_logging_data") else {}
        if hooks or logging_data.get("comm_hook"):
            warn_gradient_reduction(accelerator, "An existing DDP communication hook is preserved.")
            continue
        trainable = [p for p in model.parameters() if p.requires_grad]
        if any(p.dtype not in (torch.float16, torch.bfloat16, torch.float32) for p in trainable):
            warn_gradient_reduction(accelerator, "DDP parameters include dtypes unsupported by the FP32 communication hook.")
            continue
        if any(p.dtype in (torch.float16, torch.bfloat16) for p in trainable):
            group = model.process_group

            def fp32_allreduce(process_group, bucket):
                tensor = bucket.buffer()
                reduced = tensor if tensor.dtype == torch.float32 else tensor.float()
                reduced.div_(dist.get_world_size(process_group))
                future = dist.all_reduce(reduced, group=process_group, async_op=True).get_future()

                def finish(value):
                    averaged = value.value()[0]
                    return averaged if averaged.dtype == tensor.dtype else averaged.to(dtype=tensor.dtype)

                return future.then(finish)

            try:
                model.register_comm_hook(group, fp32_allreduce)
            except RuntimeError as exc:
                warn_gradient_reduction(accelerator, f"Cannot install the FP32 DDP communication hook: {exc}")
                continue
        model._videox_fp32_gradient_reduction = True


# ZeRO-3 backport of DeepSpeed frozen-parameter activation checkpoint support
# (upstream DeepSpeed PR 8148). Keep the state on the coordinator, not the model,
# so repeated prepare calls and different models do not share parameter state.
_zero3_recompute_install_lock = threading.RLock()
_zero3_recompute_states_lock = threading.RLock()
_zero3_recompute_states = WeakKeyDictionary()
_zero3_recompute_warned = False


class _Zero3RecomputeState:
    def __init__(self):
        self.lock = threading.RLock()
        self.active = {}
        self.parameters = {}
        self.leaf_events = {}


def _zero3_recompute_state(coordinator):
    with _zero3_recompute_states_lock:
        state = _zero3_recompute_states.get(coordinator)
        if state is None:
            state = _Zero3RecomputeState()
            _zero3_recompute_states[coordinator] = state
        return state


def configure_zero3_recompute(accelerator):
    """Install the frozen-parameter fix when the ZeRO-3 runtime supports it.

    A runtime with the upstream fix needs no patch. For other runtimes, check
    the methods and call signatures used by the backport before installing it.
    """
    if getattr(accelerator.distributed_type, "name", "") != "DEEPSPEED":
        return False
    plugin = getattr(accelerator.state, "deepspeed_plugin", None)
    if getattr(plugin, "zero_stage", None) != 3:
        return False

    try:
        import deepspeed
        from deepspeed.runtime.zero.parameter_offload import DeepSpeedZeRoOffload
        from deepspeed.runtime.zero.partitioned_param_coordinator import (
            PartitionedParameterCoordinator, iter_params)
        from deepspeed.runtime.zero.stage3 import DeepSpeedZeroOptimizer_Stage3
        from deepspeed.utils import z3_leaf_module
        from deepspeed.accelerator import get_accelerator
        from inspect import signature
    except (ImportError, AttributeError, ValueError):
        return False

    coordinator_type = PartitionedParameterCoordinator
    offload_type = DeepSpeedZeRoOffload
    optimizer_type = DeepSpeedZeroOptimizer_Stage3
    with _zero3_recompute_install_lock:
        # Detect the upstream implementation by capability, including vendors
        # that backported it without changing the DeepSpeed version.
        if callable(getattr(coordinator_type, "release_backward_leftovers", None)):
            return True
        required = ((coordinator_type, "fetch_sub_module"),
                    (coordinator_type, "_PartitionedParameterCoordinator__release_param"),
                    (offload_type, "post_sub_module_backward_function"),
                    (offload_type, "get_param_coordinator"))
        if not callable(getattr(torch._C, "_current_graph_task_id", None)) or not all(
                callable(getattr(owner, name, None)) for owner, name in required):
            return False
        def accepts(function, *args, **kwargs):
            try:
                signature(function).bind(*args, **kwargs)
            except (TypeError, ValueError):
                return False
            return True

        release_param = getattr(coordinator_type, "_PartitionedParameterCoordinator__release_param")
        calls = ((coordinator_type.fetch_sub_module, (None, None, True), {}),
                 (release_param, (None, None), {}),
                 (offload_type.post_sub_module_backward_function, (None, None), {}),
                 (offload_type.get_param_coordinator, (None,), {}),
                 (iter_params, (None,), {"recurse": False}),
                 (z3_leaf_module, (None,), {}))
        if not all(accepts(function, *args, **kwargs) for function, args, kwargs in calls):
            return False
        supports_fast_release = accepts(release_param, None, None, False)
        cleanup_name = "backward_epilogue" if "backward_epilogue" in optimizer_type.__dict__ else "backward"
        original_cleanup = getattr(optimizer_type, cleanup_name, None)
        if not callable(original_cleanup):
            return False
        if getattr(coordinator_type.fetch_sub_module, "videox_zero3_frozen_recompute", False):
            return True

        original_fetch = coordinator_type.fetch_sub_module
        original_post = offload_type.post_sub_module_backward_function

        @functools.wraps(original_fetch)
        def fetch(coordinator, module, forward):
            state = _zero3_recompute_state(coordinator)
            module_id = getattr(module, "ds_id", None)
            if module_id is None:
                module_id = module.id
            ticket = None
            is_fetcher = False
            if not forward and z3_leaf_module(module):
                with state.lock:
                    ticket = state.leaf_events.get(module_id)
                    if ticket is None:
                        ticket = {"event": threading.Event(), "error": None}
                        state.leaf_events[module_id] = ticket
                        is_fetcher = True
                if not is_fetcher:
                    ticket["event"].wait()
                    if ticket["error"] is not None:
                        raise RuntimeError("ZeRO-3 leaf parameter fetch failed") from ticket["error"]
                    return
            try:
                with state.lock:
                    if not forward:
                        state.active[module_id] = module
                    elif torch._C._current_graph_task_id() != -1 and state.active:
                        owner = next(reversed(state.active.values()))
                        owner_id = getattr(owner, "ds_id", None)
                        if owner_id is None:
                            owner_id = owner.id
                        params = state.parameters.setdefault(owner_id, set())
                        for param in iter_params(module, recurse=z3_leaf_module(module)):
                            if not param.requires_grad:
                                params.add(param)
                                param.ds_active_sub_modules.add(owner_id)
                return original_fetch(coordinator, module, forward)
            except BaseException as exc:
                if is_fetcher:
                    ticket["error"] = exc
                raise
            finally:
                if is_fetcher:
                    with state.lock:
                        state.leaf_events.pop(module_id, None)
                        ticket["event"].set()

        @torch.no_grad()
        def release_frozen(coordinator, state, module, include_module=False):
            module_id = getattr(module, "ds_id", None)
            if module_id is None:
                module_id = module.id
            params = state.parameters.pop(module_id, set())
            if include_module:
                params.update(iter_params(module, recurse=z3_leaf_module(module)))
            fast_leaf = (supports_fast_release and not include_module and z3_leaf_module(module)
                         and getattr(coordinator, "fast_sharding_for_leaf_module", False))
            empty = (torch.empty(1, device=get_accelerator().current_device_name())
                     if fast_leaf else None)
            for param in params:
                param.ds_active_sub_modules.discard(module_id)
                if not param.ds_persist and not param.is_external_param:
                    if fast_leaf:
                        coordinator._PartitionedParameterCoordinator__release_param(param, False)
                        param.data = empty
                    else:
                        coordinator._PartitionedParameterCoordinator__release_param(param)

        @functools.wraps(original_post)
        def post(offload, module):
            result = original_post(offload, module)
            coordinator = offload.get_param_coordinator()
            state = _zero3_recompute_state(coordinator)
            with state.lock:
                release_frozen(coordinator, state, module)
                module_id = getattr(module, "ds_id", None)
                state.active.pop(module.id if module_id is None else module_id, None)
            return result

        @functools.wraps(original_cleanup)
        def cleanup(optimizer, *args, **kwargs):
            result = original_cleanup(optimizer, *args, **kwargs)
            coordinator = optimizer.parameter_offload.get_param_coordinator()
            state = _zero3_recompute_state(coordinator)
            with state.lock:
                while state.active:
                    _, module = state.active.popitem()
                    release_frozen(coordinator, state, module, include_module=True)
            return result

        fetch.videox_zero3_frozen_recompute = True
        coordinator_type.fetch_sub_module = fetch
        offload_type.post_sub_module_backward_function = post
        setattr(optimizer_type, cleanup_name, cleanup)
        return True


def warn_unsupported_zero3_recompute(accelerator, args):
    """Make an unsupported frozen-model checkpoint runtime visible once."""
    global _zero3_recompute_warned
    if _zero3_recompute_warned or getattr(accelerator.distributed_type, "name", "") != "DEEPSPEED":
        return
    plugin = getattr(accelerator.state, "deepspeed_plugin", None)
    if getattr(plugin, "zero_stage", None) != 3:
        return
    for model in args:
        if (isinstance(model, torch.nn.Module)
                and any(getattr(module, "gradient_checkpointing", False) for module in model.modules())
                and any(not parameter.requires_grad for parameter in model.parameters())):
            _zero3_recompute_warned = True
            if accelerator.is_main_process:
                from .. import _checkpoint_warning
                _checkpoint_warning("DeepSpeed ZeRO-3 frozen-parameter recomputation is not validated "
                                    "for this runtime; the existing model-specific fallback remains active.")
            return


def configure_zero3_checkpoint_hooks(accelerator, result):
    """Balance ZeRO-3 module stacks when PyTorch stops recomputation early."""
    if getattr(accelerator.distributed_type, "name", "") != "DEEPSPEED":
        return
    plugin = getattr(accelerator.state, "deepspeed_plugin", None)
    if getattr(plugin, "zero_stage", None) != 3:
        return
    import sys
    import torch.utils.checkpoint as checkpoint
    from deepspeed.runtime.engine import DeepSpeedEngine
    from deepspeed.runtime.zero import parameter_offload

    stop_error = getattr(checkpoint, "_StopRecomputationError", None)
    if not isinstance(stop_error, type):
        return

    def is_zero_post_hook(hook):
        candidates = [hook]
        for cell in getattr(hook, "__closure__", None) or ():
            try:
                candidates.append(cell.cell_contents)
            except ValueError:
                pass
        return any(getattr(value, "__name__", "") == "_post_forward_module_hook"
                   and getattr(value, "__module__", "") == parameter_offload.__name__
                   for value in candidates)

    def wrap(hook):
        @functools.wraps(hook)
        def post_forward(module, inputs, output):
            if isinstance(sys.exc_info()[1], stop_error):
                stack = parameter_offload.FWD_MODULE_STACK
                if stack and stack[-1] is module:
                    stack.pop()
                return output
            return hook(module, inputs, output)
        post_forward.videox_zero3_checkpoint_hook = True
        return post_forward

    objects = result if isinstance(result, (tuple, list)) else (result,)
    for engine in objects:
        engine = getattr(engine, "_orig_mod", engine)
        if not isinstance(engine, DeepSpeedEngine):
            continue
        for module in engine.module.modules():
            always_called = getattr(module, "_forward_hooks_always_called", None)
            if not isinstance(always_called, dict):
                continue
            for key, hook in list(module._forward_hooks.items()):
                if not getattr(hook, "videox_zero3_checkpoint_hook", False) and is_zero_post_hook(hook):
                    module._forward_hooks[key] = wrap(hook)
                    always_called[key] = True


def configure_minimax_zero3_lora_checkpointing(accelerator, args):
    """Keep ZeRO-3 parameter lifetimes valid during MiniMax LoRA recomputation."""
    if getattr(accelerator.distributed_type, "name", "") != "DEEPSPEED":
        return
    plugin = getattr(accelerator.state, "deepspeed_plugin", None)
    if getattr(plugin, "zero_stage", None) != 3:
        return
    for model in args:
        if not isinstance(model, torch.nn.Module) or not getattr(model, "gradient_checkpointing", False):
            continue
        if getattr(model, "_videox_zero3_lora_checkpointing", False):
            continue
        if not any(p.requires_grad and ("lora_" in name or ".lora_adapter." in name)
                   for name, p in model.named_parameters()):
            continue
        # Detect the actual MiniMax block types, including subclasses, without
        # importing the model package for unrelated DeepSpeed training.
        blocks = {type(module) for module in model.modules()
                  if any(cls.__name__ in ("MiniMaxH3TransformerBlock", "MiniMaxH3TokenRefinerBlock")
                         and cls.__module__.endswith("minimax_h3_transformer3d")
                         for cls in type(module).__mro__)}
        if not blocks:
            continue
        try:
            from deepspeed.utils import set_z3_leaf_modules
        except ImportError:
            import warnings
            warnings.warn("This DeepSpeed version lacks ZeRO-3 leaf modules; MiniMax LoRA gradient checkpointing may fail.")
            continue
        set_z3_leaf_modules(model, list(blocks))

        def require_checkpoint_input_grad(module, inputs, output):
            if (torch.is_grad_enabled() and isinstance(output, torch.Tensor)
                    and output.is_floating_point() and not output.requires_grad):
                output.requires_grad_(True)
            return output

        for name in ("proj_in", "context_embedder"):
            module = getattr(model, name, None)
            if isinstance(module, torch.nn.Module):
                module.register_forward_hook(require_checkpoint_input_grad)
        model._videox_zero3_lora_checkpointing = True


def prepare_full_bf16(accelerator, args):
    """Convert training models before distributed wrapping and optimizer state creation."""
    import torch

    models = [arg for arg in args if isinstance(arg, torch.nn.Module)]
    optimizers = [arg for arg in args if isinstance(arg, torch.optim.Optimizer)]
    if not models:
        return
    mode = getattr(accelerator.distributed_type, "name", "")
    if mode in ("DEEPSPEED", "MEGATRON_LM"):
        raise RuntimeError("--full_bf16 is not supported with DeepSpeed or Megatron: their optimizers may maintain FP32 master state.")
    if not optimizers:
        return
    if accelerator.mixed_precision != "bf16":
        raise RuntimeError("--full_bf16 requires BF16 mixed precision.")
    supported = (torch.optim.Adam, torch.optim.AdamW, torch.optim.SGD)
    for optimizer in optimizers:
        if type(optimizer) not in supported:
            raise RuntimeError("--full_bf16 currently supports torch Adam, AdamW and SGD optimizers only.")
        if optimizer.state:
            raise RuntimeError("--full_bf16 must be configured before optimizer state is created.")
    parameters = [p for model in models for p in model.parameters()]
    owned = {id(p) for p in parameters}
    if any(id(p) not in owned for optimizer in optimizers for group in optimizer.param_groups for p in group["params"]):
        raise RuntimeError("--full_bf16 requires every optimizer parameter to belong to a model passed to prepare.")
    if any(p.grad is not None for p in parameters):
        raise RuntimeError("--full_bf16 must be configured before gradients are created.")
    tensors = parameters + [b for model in models for b in model.buffers()]
    storages = {}
    for tensor in tensors:
        if tensor.device.type != "meta" and tensor.numel() and tensor.is_floating_point():
            key = (tensor.device, tensor.untyped_storage().data_ptr())
            storages.setdefault(key, {})[id(tensor)] = tensor
    if any(len(group) > 1 and any(p.dtype != torch.bfloat16 for p in group.values())
           for group in storages.values()):
        raise RuntimeError("--full_bf16 cannot safely convert distinct tensors sharing storage.")
    for model in models:
        # Complex buffers (for example rotary frequencies) must stay complex.
        model._apply(lambda tensor: tensor.to(dtype=torch.bfloat16) if tensor.is_floating_point() else tensor)
    converted = {id(p) for model in models for p in model.parameters()}
    if any(id(p) not in converted for optimizer in optimizers for group in optimizer.param_groups for p in group["params"]):
        raise RuntimeError("Model conversion changed optimizer parameter identities; cannot train safely.")


def promote_optimizer_parameters(accelerator, args):
    """Promote optimizer-owned parameters before ordinary DDP/FSDP2 wrapping."""
    import torch

    mode = getattr(accelerator.distributed_type, "name", "")
    plugin = getattr(accelerator.state, "fsdp_plugin", None)
    fsdp2 = mode == "FSDP" and getattr(plugin, "fsdp_version", 1) == 2
    if accelerator.mixed_precision not in ("fp16", "bf16"):
        return
    if mode in ("DEEPSPEED", "MEGATRON_LM") or (mode == "FSDP" and not fsdp2):
        return

    models = [arg for arg in args if isinstance(arg, torch.nn.Module)]
    optimizers = [arg for arg in args if isinstance(arg, torch.optim.Optimizer)]
    if not models or not optimizers:
        return

    parameters = [parameter for model in models for parameter in model.parameters()]
    owned = {id(parameter) for parameter in parameters}
    seen, to_promote = set(), []
    for optimizer in optimizers:
        for group in optimizer.param_groups:
            for parameter in group["params"]:
                if id(parameter) not in owned or id(parameter) in seen:
                    continue
                seen.add(id(parameter))
                if not parameter.requires_grad or parameter.dtype not in (torch.float16, torch.bfloat16):
                    continue
                if parameter.grad is not None or optimizer.state.get(parameter):
                    raise RuntimeError(
                        "FP32 master weights must be prepared before gradients or optimizer state are created."
                    )
                if hasattr(parameter, "to_local"):
                    raise RuntimeError("Cannot promote an already sharded low-precision parameter safely.")
                to_promote.append(parameter)

    if not to_promote:
        return
    aliases = {}
    for parameter in parameters:
        if parameter.device.type == "meta" or parameter.numel() == 0:
            continue
        # Prepared FSDP2 models expose DTensors. There is no need to examine
        # their storage when all optimizer-owned parameters are already FP32.
        if hasattr(parameter, "to_local"):
            continue
        key = (parameter.device, parameter.untyped_storage().data_ptr())
        aliases.setdefault(key, set()).add(id(parameter))
    for parameter in to_promote:
        if parameter.device.type != "meta" and parameter.numel():
            key = (parameter.device, parameter.untyped_storage().data_ptr())
            if len(aliases.get(key, ())) > 1:
                raise RuntimeError(
                    "Cannot safely promote distinct trainable parameters sharing storage; "
                    "preserve the tie explicitly before Accelerator.prepare."
                )
    # Validate every candidate before mutating any parameter. Preserve identity,
    # since the optimizer already owns these objects and DDP is not wrapped yet.
    for parameter in to_promote:
        parameter.data = parameter.data.to(torch.float32)


def install_training_precision():
    """Configure mixed precision and gradient handling during Accelerator.prepare."""
    from accelerate import Accelerator

    current_prepare = Accelerator.prepare
    if getattr(current_prepare, "videox_training_precision", False):
        return

    @functools.wraps(current_prepare)
    def prepare(accelerator, *args, **kwargs):
        from .fsdp_utils import (cast_fsdp1_flat_parameters_to_bf16,
                                 configure_declared_fsdp_precision,
                                 configure_fsdp1_optimizer_identity,
                                 preserve_fsdp2_lora_alpha,
                                 preserve_fsdp2_module_precision,
                                 promote_fsdp1_flat_parameters)

        enabled = os.environ.get("VIDEOX_FP32_MASTER_WEIGHTS", "1").strip().lower() not in ("0", "false", "no", "off")
        if _full_bf16:
            prepare_full_bf16(accelerator, args)
        elif enabled:
            promote_optimizer_parameters(accelerator, args)
        if not configure_zero3_recompute(accelerator):
            configure_minimax_zero3_lora_checkpointing(accelerator, args)
            warn_unsupported_zero3_recompute(accelerator, args)
        configure_fsdp1_optimizer_identity(accelerator, args)
        if not _full_bf16:
            configure_declared_fsdp_precision(accelerator, args)
        configure_gradient_reduction(accelerator)
        plugin = getattr(accelerator.state, "fsdp_plugin", None)
        fsdp2 = getattr(accelerator.distributed_type, "name", "") == "FSDP" and getattr(plugin, "fsdp_version", 1) == 2
        with preserve_fsdp2_lora_alpha(accelerator, args), preserve_fsdp2_module_precision(accelerator, args):
            if _full_bf16 and fsdp2:
                # Accelerate's FSDP2 wrapper otherwise upcasts trainable parameters
                # before sharding. The already configured FSDP BF16 policy remains
                # active; restore the state even when prepare raises.
                with _fsdp2_precision_lock:
                    state = accelerator.state
                    if not hasattr(state, "_mixed_precision"):
                        raise RuntimeError("Unsupported Accelerate FSDP2 precision runtime.")
                    previous_precision = state._mixed_precision
                    state._mixed_precision = "no"
                    try:
                        result = current_prepare(accelerator, *args, **kwargs)
                    finally:
                        state._mixed_precision = previous_precision
            else:
                result = current_prepare(accelerator, *args, **kwargs)
        configure_zero3_checkpoint_hooks(accelerator, result)
        if _full_bf16:
            cast_fsdp1_flat_parameters_to_bf16(accelerator, result)
            import torch
            objects = result if isinstance(result, (tuple, list)) else (result,)
            if any(p.is_floating_point() and p.dtype != torch.bfloat16
                   for obj in objects if isinstance(obj, torch.nn.Module) for p in obj.parameters()):
                raise RuntimeError("--full_bf16 could not preserve BF16 model parameters on this runtime.")
        elif enabled:
            promote_fsdp1_flat_parameters(accelerator, result)
        validate_deepspeed_gradient_reduction(accelerator, result)
        validate_fsdp_gradient_reduction(accelerator, result)
        configure_ddp_gradient_reduction(accelerator, result)
        return result

    prepare.videox_training_precision = True
    Accelerator.prepare = prepare
