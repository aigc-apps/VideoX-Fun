"""FSDP mixed precision, blockwise replay and CPU-offload helpers."""

import gc
from contextlib import contextmanager, nullcontext

import torch

__all__ = [
    'checkpoint_fsdp_forward',
    'clip_fsdp1_trainable_grad_norm',
    'release_frozen_fsdp_gradients',
    'release_completed_fsdp_gradients',
    'release_offloaded_fsdp_gradients',
    'release_fsdp_gradients_during_validation',
    'release_fsdp_gradients_during_replay',
    'configure_fsdp_pageable_cpu_parameters',
    'configure_fsdp_precision',
]


def _require_cpu_offload_runtime(*requirements):
    """Check only the FSDP1 private interfaces needed by the selected helpers."""
    import inspect

    if not requirements:
        # The optimizer checkpoint adapter only invokes completed-gradient cleanup.
        requirements = ("host_cache",)
    known = {"initializer", "host_cache", "post_reduce"}
    unknown = set(requirements) - known
    if unknown:
        raise ValueError(f"Unknown FSDP CPU-offload runtime requirements: {sorted(unknown)}")

    def accepts(function, *args):
        if not callable(function):
            return False
        try:
            signature = inspect.signature(function)
        except (TypeError, ValueError):
            # Some builds expose callables without an inspectable signature.
            return True
        try:
            signature.bind(*args)
            return True
        except TypeError:
            return False

    missing = []
    if "initializer" in requirements:
        try:
            from torch.distributed.fsdp._flat_param import FlatParamHandle
            initialize = getattr(FlatParamHandle, "init_flat_param_attributes", None)
        except ImportError:
            initialize = None
        if not callable(initialize):
            missing.append("FlatParamHandle.init_flat_param_attributes")
    if "host_cache" in requirements and not callable(getattr(torch._C, "_host_emptyCache", None)):
        missing.append("torch._C._host_emptyCache")
    if "post_reduce" in requirements:
        try:
            import torch.distributed.fsdp._runtime_utils as runtime
            callback = getattr(runtime, "_post_reduce_grad_callback", None)
        except ImportError:
            callback = None
        if not accepts(callback, None, None, None):
            missing.append("FSDP _post_reduce_grad_callback(state, handle, gradient)")
    if missing:
        raise RuntimeError("FSDP CPU-offload memory helpers require unavailable runtime interfaces: "
                           + ", ".join(missing))


def checkpoint_fsdp_forward(model, accumulated, *, context_fn=None, **kwargs):
    """Replay independent model forwards and accumulate parameter gradients.

    Share a fresh ``accumulated`` dictionary across all blocks of one rollout.
    Call ``loss.backward()`` once, then clip gradients and update the optimizer.
    Existing model gradients are cleared during replay; do not mix this helper
    with other gradient accumulation or direct parameter paths in the same loss.

    Distributed use requires FSDP1 FULL_SHARD with CPUOffload,
    ``use_orig_params=True``, and gradient synchronization enabled. FSDP2,
    ``no_sync``, higher-order gradients, and repeated backward are unsupported.
    CPU modules can use the same replay semantics without distributed wrapping.

    Inputs are keyword arguments containing tensors or immutable metadata.
    Tensors must be passed directly, not inside containers. Outputs must be a
    tensor or a tuple of tensors. All CUDA inputs must use one device.
    ``context_fn`` optionally snapshots mutable forward state and returns
    ``(forward_context, recompute_context)``, as in non-reentrant checkpointing.
    The model must not mutate parameters or buffers during replay.
    """
    keys = tuple(kwargs)
    values = tuple(kwargs.values())
    tensors = [value for value in values if isinstance(value, torch.Tensor)]
    if not tensors:
        raise ValueError("FSDP replay requires at least one tensor input.")
    device = next((value.device for value in tensors if value.is_cuda), tensors[0].device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError(f"FSDP replay supports CPU and CUDA inputs, got {device}.")
    if any(value.is_cuda and value.device != device for value in tensors):
        raise ValueError("FSDP replay requires all CUDA inputs on one device.")
    cuda_devices = [device.index] if device.type == "cuda" else []

    class Replay(torch.autograd.Function):
        @staticmethod
        def forward(ctx, anchor, *args):
            ctx.tensor_indices = [index for index, value in enumerate(args) if isinstance(value, torch.Tensor)]
            ctx.other_args = {index: value for index, value in enumerate(args) if not isinstance(value, torch.Tensor)}
            tensors = [args[index] for index in ctx.tensor_indices]
            ctx.input_requires_grad = [value.requires_grad for value in tensors]
            ctx.save_for_backward(*tensors)
            forward_context, ctx.replay_context = context_fn() if context_fn is not None else (nullcontext(), nullcontext())
            ctx.cpu_rng = torch.get_rng_state()
            ctx.cuda_rng = torch.cuda.get_rng_state(device) if cuda_devices else None
            ctx.autocast = torch.is_autocast_enabled(device.type)
            ctx.autocast_dtype = torch.get_autocast_dtype(device.type)
            ctx.set_materialize_grads(False)
            with forward_context:
                outputs = model(**dict(zip(keys, args)))
            if not isinstance(outputs, torch.Tensor) and not (
                isinstance(outputs, tuple) and all(isinstance(output, torch.Tensor) for output in outputs)
            ):
                raise TypeError("FSDP replay requires a tensor or a tuple of tensors as output.")
            return outputs

        @staticmethod
        def backward(ctx, *output_grads):
            parameters = list(model.parameters())
            # Clear gradient slots; the separate accumulator preserves earlier block gradients.
            previous_grads = [accumulated.get(parameter) for parameter in parameters]
            model.zero_grad(set_to_none=True)
            tensors = [value.detach().requires_grad_(requires_grad)
                       for value, requires_grad in zip(ctx.saved_tensors, ctx.input_requires_grad)]
            args = dict(ctx.other_args)
            args.update(zip(ctx.tensor_indices, tensors))
            with torch.random.fork_rng(devices=cuda_devices), torch.enable_grad(), \
                    torch.autocast(device.type, enabled=ctx.autocast, dtype=ctx.autocast_dtype):
                torch.set_rng_state(ctx.cpu_rng)
                if cuda_devices:
                    torch.cuda.set_rng_state(ctx.cuda_rng, device)
                with ctx.replay_context:
                    outputs = model(**{key: args[index] for index, key in enumerate(keys)})
                outputs = (outputs,) if isinstance(outputs, torch.Tensor) else outputs
                active = [(output, grad) for output, grad in zip(outputs, output_grads)
                          if grad is not None and output.requires_grad]
                if active:
                    torch.autograd.backward([output for output, _ in active], [grad for _, grad in active])
            # FSDP completes reduce-scatter and offload before accumulating local shards.
            for parameter, previous in zip(parameters, previous_grads):
                if previous is not None:
                    if parameter.grad is None:
                        parameter.grad = previous
                    else:
                        parameter.grad.add_(previous)
                if parameter.grad is not None:
                    if previous is None:
                        accumulated[parameter] = parameter.grad.detach().clone()
                    else:
                        # Keep one independent accumulator per shard across blocks.
                        # Replacing it with a clone retains both full copies until
                        # previous_grads leaves this backward call.
                        previous.copy_(parameter.grad)
            result = [None] * len(keys)
            for index, tensor in zip(ctx.tensor_indices, tensors):
                result[index] = tensor.grad
            return (None, *result)

    with torch.autograd.graph.save_on_cpu():
        return Replay.apply(torch.empty(0, device=device, requires_grad=True), *values)


def release_frozen_fsdp_gradients(model):
    """Release unused CPU gradient buffers after permanently frozen forwards.

    FSDP1 allocates CPU-offloaded gradients even for frozen parameters. Clearing
    each unit after forward bounds their lifetime; FSDP supports None and will
    allocate the buffer again on its next forward. Teacher/EMA/text weights and
    saved activations remain live. This must not be used on trainable models.
    """
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    _require_cpu_offload_runtime("initializer", "host_cache")

    if any(parameter.requires_grad for parameter in model.parameters()):
        raise ValueError('Frozen FSDP gradient release requires all parameters to be frozen')
    if getattr(model, '_videox_frozen_gradient_hooks', None) is not None:
        return model
    hooks = []

    def release(module, inputs, output):
        handle = module._handle
        if handle is not None and handle._offload_params:
            if handle.flat_param.requires_grad:
                raise RuntimeError('A permanently frozen FSDP model was made trainable')
            handle.flat_param._cpu_grad = None

    def release_after_init(handle, initialize):
        # Root lazy initialization visits every handle before the first forward.
        # Drop each frozen unit's unused buffer immediately so those allocations
        # do not accumulate into another whole model during lazy initialization.
        def initialize_frozen(*args, **kwargs):
            if handle.flat_param.requires_grad:
                raise RuntimeError('A permanently frozen FSDP model was made trainable')
            result = initialize(*args, **kwargs)
            handle.flat_param._cpu_grad = None
            return result
        return initialize_frozen

    for module in model.modules():
        if isinstance(module, FSDP):
            handle = module._handle
            if handle is not None and handle._offload_params:
                handle.init_flat_param_attributes = release_after_init(handle, handle.init_flat_param_attributes)
            hooks.append(module.register_forward_hook(release))

    def trim(module, inputs, output):
        torch._C._host_emptyCache()

    hooks.append(model.register_forward_hook(trim))
    model._videox_frozen_gradient_hooks = hooks
    return model


def clip_fsdp1_trainable_grad_norm(accelerator, model, trainable_parameters, max_norm):
    """Clip only optimizer-owned gradients using FSDP's global norm.

    FSDP1 exposes the original parameters when ``use_orig_params`` is enabled.
    The trainer deliberately leaves frozen parameters requiring gradients for
    resharding, so discard those unused gradients before asking Accelerate to
    clip the entire FSDP model. This preserves FSDP's handling of sharded and
    replicated parameters without counting frozen gradients.
    """
    trainable = list(trainable_parameters)
    all_parameters = list(model.parameters())
    wanted = {id(parameter) for parameter in trainable}
    available = {id(parameter) for parameter in all_parameters}
    if not wanted or not wanted.issubset(available):
        raise RuntimeError("FSDP optimizer parameters do not match the wrapped model")
    if not any(registered is model for registered in accelerator._models):
        raise RuntimeError("FSDP model is not registered with this Accelerator")
    for parameter in all_parameters:
        if id(parameter) not in wanted:
            parameter.grad = None
    return accelerator.clip_grad_norm_(all_parameters, max_norm)


def release_completed_fsdp_gradients(*models):
    """Free unused CPU gradient storage after zero_grad or before resume.

    FSDP recreates these buffers on the next forward. This bounds the save
    peak when saving multiple optimizers without discarding accumulated gradients.
    """
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    _require_cpu_offload_runtime("host_cache")

    for model in models:
        if any(parameter.grad is not None for parameter in model.parameters()):
            raise RuntimeError('Cannot release gradients before optimizer zero_grad(set_to_none=True)')
    released = 0
    for model in models:
        for module in model.modules():
            if not isinstance(module, FSDP):
                continue
            handle = module._handle
            if handle is None or not handle._offload_params:
                continue
            parameter = handle.flat_param
            gradient = getattr(parameter, '_cpu_grad', None)
            if gradient is not None:
                released += gradient.numel() * gradient.element_size()
            parameter.grad = None
            parameter._cpu_grad = None
            del gradient
    # Per-forward autograd Function classes can keep completed replay accumulators
    # alive through Python cycles even after their loss/output variables are gone.
    gc.collect()
    torch._C._host_emptyCache()
    return released


def release_offloaded_fsdp_gradients(model):
    """Drop redundant CUDA grad shards after FSDP1 has offloaded them to CPU.

    PyTorch 2.7 retains ``_saved_grad_shard`` until the end of backward even
    with CPUOffload. The optimizer consumes ``_cpu_grad`` on this path.
    FSDP records the D2H copy's stream before this callback returns, so the
    allocator keeps the CUDA storage alive until the asynchronous copy ends.
    Only explicitly marked modules use this compatibility workaround.
    """
    import functools
    import torch.distributed.fsdp._runtime_utils as runtime

    _require_cpu_offload_runtime("post_reduce")

    for module in model.modules():
        module._videox_release_cpu_grad = True
    original = runtime._post_reduce_grad_callback
    if getattr(original, "_videox_cpu_grad_release", False):
        return

    @functools.wraps(original)
    def post_reduce(state, handle, grad_to_offload):
        original(state, handle, grad_to_offload)
        if not (getattr(state, "_videox_release_cpu_grad", False)
                and handle._offload_params and not handle._has_optim_in_backward):
            return
        parameter = handle.flat_param
        cpu_grad = getattr(parameter, "_cpu_grad", None)
        saved = getattr(parameter, "_saved_grad_shard", None)
        if isinstance(cpu_grad, torch.Tensor) and cpu_grad.device.type == "cpu" \
                and isinstance(saved, torch.Tensor) and saved.is_cuda:
            del parameter._saved_grad_shard

    post_reduce._videox_cpu_grad_release = True
    runtime._post_reduce_grad_callback = post_reduce


@contextmanager
def release_fsdp_gradients_during_validation(model):
    """Bound unused offloaded gradient buffers during a no-grad validation pass.

    Enter only between completed training steps, with gradients cleared. FSDP1
    allocates CPU gradient buffers even under no_grad; release them after each
    unit instead of retaining a full model's buffers until validation ends.
    Hooks are temporary and do not affect subsequent training/backward.
    """
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    units = [unit for unit in model.modules() if isinstance(unit, FSDP)
             and unit._handle is not None and unit._handle._offload_params]
    if not units:
        yield
        return
    if torch.is_grad_enabled():
        raise RuntimeError('Validation gradient release requires torch.no_grad()')
    release_completed_fsdp_gradients(model)
    hooks = []

    def release(unit, inputs, output):
        if torch.is_grad_enabled():
            raise RuntimeError('Validation gradient release cannot run with autograd enabled')
        unit.zero_grad(set_to_none=True)
        unit._handle.flat_param.grad = None
        unit._handle.flat_param._cpu_grad = None

    try:
        for unit in units:
            hooks.append(unit.register_forward_hook(release))
        yield
    finally:
        for hook in hooks:
            hook.remove()
        model.zero_grad(set_to_none=True)
        release_completed_fsdp_gradients(model)


@contextmanager
def release_fsdp_gradients_during_replay(model):
    """Bound idle CPU gradients during checkpoint_fsdp_forward rollouts.

    The caller may have autograd enabled to record the custom replay outputs,
    but every actual model forward must run under no_grad. Exit this context
    before backward; the replay then recreates the native gradient buffers.
    Pending gradients are rejected, and both hooks and initializers are restored.
    """
    from contextlib import ExitStack
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    def without_idle_gradients(unit, initialize):
        def wrapped(*args, **kwargs):
            if torch.is_grad_enabled():
                raise RuntimeError('FSDP replay buffer release requires no-grad model forwards')
            result = initialize(*args, **kwargs)
            unit.zero_grad(set_to_none=True)
            unit._handle.flat_param.grad = None
            unit._handle.flat_param._cpu_grad = None
            return result
        return wrapped

    def restore_initializer(handle, had_override, previous):
        if had_override:
            handle.init_flat_param_attributes = previous
        else:
            del handle.init_flat_param_attributes

    with ExitStack() as stack:
        # Only context entry bypasses the no-grad check. The installed per-unit
        # hooks still reject autograd-enabled forwards before clearing buffers.
        with torch.no_grad():
            stack.enter_context(release_fsdp_gradients_during_validation(model))
        for unit in FSDP.fsdp_modules(model):
            handle = unit._handle
            if handle is None or not handle._offload_params:
                continue
            previous = handle.init_flat_param_attributes
            had_override = 'init_flat_param_attributes' in handle.__dict__
            stack.callback(restore_initializer, handle, had_override, previous)
            handle.init_flat_param_attributes = without_idle_gradients(unit, previous)
        yield


def configure_fsdp_pageable_cpu_parameters(model):
    """Keep original CPU parameter shards in low-memory FSDP1 training.

    Install before lazy initialization. Native FSDP still creates pinned gradient
    buffers for asynchronous backward copies; only the parameter shard retains
    its existing pageable storage. H2D parameter transfers may be slower.
    """
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    _require_cpu_offload_runtime("initializer")

    def initialize_pageable(handle, initialize):
        def wrapped(*args, **kwargs):
            original = handle.flat_param.data
            result = initialize(*args, **kwargs)
            parameter = handle.flat_param
            if original.device.type == 'cpu' and not original.is_pinned():
                if (parameter.data_ptr() != original.data_ptr()
                        or parameter.shape != original.shape
                        or parameter.dtype != original.dtype):
                    raise RuntimeError('FSDP initialization unexpectedly replaced the CPU parameter shard')
                parameter._local_shard = original
            return result
        return wrapped

    handles = [unit._handle for unit in FSDP.fsdp_modules(model)
               if unit._handle is not None and unit._handle._offload_params
               and not getattr(unit._handle, '_videox_pageable_cpu_parameters', False)]
    if any(hasattr(handle.flat_param, '_local_shard') for handle in handles):
        raise RuntimeError('Configure pageable FSDP parameters before lazy initialization')
    for handle in handles:
        handle.init_flat_param_attributes = initialize_pageable(handle, handle.init_flat_param_attributes)
        handle._videox_pageable_cpu_parameters = True
    return model


def configure_fsdp_precision(model, accelerator, *, keep_in_fp32_modules=(), buffer_dtype=torch.float32):
    """Preserve optimizer identities and apply explicit per-module precision.

    Call before prepare. ``keep_in_fp32_modules`` contains exact module paths;
    an empty sequence works for models without special precision requirements.
    Reuse the original auto-wrap policy when configuring multiple models.
    """
    from dataclasses import replace
    from torch.distributed.fsdp import MixedPrecision
    from torch.distributed.fsdp.wrap import CustomPolicy

    plugin = accelerator.state.fsdp_plugin
    if getattr(plugin, "fsdp_version", 1) == 2:
        model._videox_fsdp2_fp32_modules = tuple(
            module for name, module in model.named_modules()
            if name in keep_in_fp32_modules and any(True for _ in module.parameters())
        )
        if not hasattr(plugin, "_videox_fsdp2_base_wrap_policy"):
            plugin._videox_fsdp2_base_wrap_policy = plugin.auto_wrap_policy
        return
    if getattr(plugin, "fsdp_version", 1) != 1:
        raise ValueError("Unsupported FSDP version for per-module precision")
    if getattr(plugin.cpu_offload, "offload_params", False):
        release_offloaded_fsdp_gradients(model)
    plugin.use_orig_params = True
    if not hasattr(plugin, "_videox_base_wrap_policy"):
        plugin.set_auto_wrap_policy(model)
        plugin._videox_base_wrap_policy = plugin.auto_wrap_policy
    base_policy = plugin._videox_base_wrap_policy
    pinned = {module for name, module in model.named_modules() if name in keep_in_fp32_modules}
    precision = plugin.mixed_precision_policy or MixedPrecision()
    plugin.mixed_precision_policy = replace(precision, buffer_dtype=buffer_dtype)

    def policy(module):
        if module in pinned and any(True for _ in module.parameters()):
            return {"mixed_precision": MixedPrecision(
                param_dtype=torch.float32, reduce_dtype=torch.float32,
                buffer_dtype=torch.float32, cast_forward_inputs=True,
            )}
        return bool(callable(base_policy) and base_policy(
            module=module, recurse=False, nonwrapped_numel=sum(p.numel() for p in module.parameters())
        ))

    if base_policy is not None and not callable(base_policy):
        # CustomPolicy / ModuleWrapPolicy expose the policy protocol in FSDP1.
        class PrecisionPolicy(CustomPolicy):
            def _run_policy(self, root_module, ignored_modules, root_kwargs):
                result = base_policy._run_policy(root_module, ignored_modules, root_kwargs)
                for module, kwargs in super()._run_policy(root_module, ignored_modules, root_kwargs).items():
                    # Preserve other overrides from the existing policy.
                    result.setdefault(module, dict(root_kwargs))["mixed_precision"] = kwargs["mixed_precision"]
                return result
        plugin.auto_wrap_policy = PrecisionPolicy(policy)
    else:
        plugin.auto_wrap_policy = CustomPolicy(policy)


@contextmanager
def preserve_fsdp2_module_precision(accelerator, models):
    """Wrap declared FP32 modules with their own FSDP2 mixed-precision policy.

    Accelerate 1.7 exposes only one global policy. Scope the two substitutions
    to its wrapping call so parameter remapping, loading and checkpointing stay
    under Accelerate's control. Module identities survive meta initialization.
    """
    plugin = getattr(accelerator.state, "fsdp_plugin", None)
    if getattr(plugin, "fsdp_version", 1) != 2:
        yield
        return
    configured = [model for model in models if isinstance(model, torch.nn.Module)
                  and hasattr(model, "_videox_fsdp2_fp32_modules")]
    if not configured:
        yield
        return
    selected = {module for model in configured for module in model._videox_fsdp2_fp32_modules}
    from torch.distributed import fsdp as fsdp_api
    from accelerate.utils import fsdp_utils as accelerate_fsdp

    # RLock permits nested calls while serializing the temporary module patches.
    with _fsdp2_module_precision_lock:
        original_policy = accelerate_fsdp.fsdp2_prepare_auto_wrap_policy
        original_shard = fsdp_api.fully_shard
        previous_wrap = plugin.auto_wrap_policy
        plugin.auto_wrap_policy = getattr(plugin, "_videox_fsdp2_base_wrap_policy", previous_wrap)

        def choose_policy(current_plugin, policy_type, model):
            base = original_policy(current_plugin, policy_type, model)
            pinned = set(getattr(model, "_videox_fsdp2_fp32_modules", ()))
            return lambda module: module in pinned or (base is not None and base(module))

        def shard(module, *args, **kwargs):
            if module in selected:
                kwargs["mp_policy"] = fsdp_api.MixedPrecisionPolicy(
                    param_dtype=torch.float32, reduce_dtype=torch.float32, cast_forward_inputs=True)
            return original_shard(module, *args, **kwargs)

        try:
            accelerate_fsdp.fsdp2_prepare_auto_wrap_policy = choose_policy
            fsdp_api.fully_shard = shard
            yield
        finally:
            accelerate_fsdp.fsdp2_prepare_auto_wrap_policy = original_policy
            fsdp_api.fully_shard = original_shard
            plugin.auto_wrap_policy = previous_wrap


import threading as _threading
_fsdp2_module_precision_lock = _threading.RLock()


def prepare_fsdp2_shadow(model, accelerator):
    """Shard a frozen shadow with the same FSDP2 policy as the trainable model."""
    from accelerate.utils.fsdp_utils import fsdp2_prepare_model

    configure_fsdp_precision(model, accelerator,
                             keep_in_fp32_modules=getattr(model, "_keep_in_fp32_modules", ()))
    with preserve_fsdp2_module_precision(accelerator, (model,)):
        return fsdp2_prepare_model(accelerator, model)


@contextmanager
def preserve_fsdp2_lora_alpha(accelerator, args):
    """Keep Kohya alpha buffers through Accelerate's meta-device FSDP2 load."""
    plugin = getattr(accelerator.state, "fsdp_plugin", None)
    use_meta_load = (
        getattr(accelerator.distributed_type, "name", "") == "FSDP"
        and getattr(plugin, "fsdp_version", 1) == 2
        and getattr(plugin, "cpu_ram_efficient_loading", False)
    )
    changed = []
    if use_meta_load:
        import sys

        # A model containing this class must already have loaded its module;
        # do not import optional LoRA dependencies for unrelated FSDP models.
        lora_module = sys.modules.get(f"{__package__}.lora_utils")
        lora_type = getattr(lora_module, "LoRAModule", None)
        seen = set()
        for model in args if lora_type is not None else ():
            if not isinstance(model, torch.nn.Module):
                continue
            for module in model.modules():
                if (isinstance(module, lora_type) and id(module) not in seen
                        and module._buffers.get("alpha") is not None
                        and "alpha" not in module._non_persistent_buffers_set):
                    seen.add(id(module))
                    module._non_persistent_buffers_set.add("alpha")
                    changed.append(module)
    try:
        yield
    finally:
        # Accelerate rematerializes non-persistent buffers after meta loading.
        # Alpha is part of the Kohya checkpoint format, so restore persistence.
        for module in changed:
            module._non_persistent_buffers_set.discard("alpha")


def cast_fsdp1_flat_parameters_to_bf16(accelerator, result):
    """Undo Accelerate FSDP1 master upcasting before FSDP lazy initialization."""
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    if getattr(accelerator.distributed_type, "name", "") != "FSDP":
        return
    plugin = getattr(accelerator.state, "fsdp_plugin", None)
    if getattr(plugin, "fsdp_version", 1) != 1:
        return
    objects = result if isinstance(result, (tuple, list)) else (result,)
    seen = set()
    for obj in objects:
        if not isinstance(obj, torch.nn.Module):
            continue
        for unit in FSDP.fsdp_modules(obj):
            if id(unit) in seen:
                continue
            seen.add(id(unit))
            param = getattr(unit, "_flat_param", None)
            if param is None or not param.requires_grad or param.dtype == torch.bfloat16:
                continue
            handle = getattr(unit, "_handle", None)
            if param.device.type == "meta" or handle is None or not hasattr(handle, "_orig_param_dtype") or getattr(unit, "_is_root", None) is not None:
                raise RuntimeError("Cannot safely set BF16 FSDP1 parameters before lazy initialization.")
            param.data = param.data.to(torch.bfloat16)
            handle._orig_param_dtype = torch.bfloat16


def promote_fsdp1_flat_parameters(accelerator, result):
    # Complete FP32 master promotion on Accelerate versions that lack it.
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    if getattr(accelerator.distributed_type, "name", "") != "FSDP":
        return
    plugin = getattr(accelerator.state, "fsdp_plugin", None)
    if getattr(plugin, "fsdp_version", 1) != 1 or accelerator.mixed_precision not in ("fp16", "bf16"):
        return
    objects = result if isinstance(result, (tuple, list)) else (result,)
    units, seen = [], set()
    for obj in objects:
        if not isinstance(obj, torch.nn.Module):
            continue
        for unit in FSDP.fsdp_modules(obj):
            if id(unit) in seen:
                continue
            seen.add(id(unit))
            param = getattr(unit, "_flat_param", None)
            if param is None or not param.requires_grad or param.dtype not in (torch.float16, torch.bfloat16):
                continue
            handle = getattr(unit, "_handle", None)
            if param.device.type == "meta" or handle is None or not hasattr(handle, "_orig_param_dtype"):
                raise RuntimeError("Cannot safely promote this FSDP1 flat parameter to FP32.")
            if getattr(unit, "_is_root", None) is not None:
                raise RuntimeError("FSDP1 FP32 promotion must occur before lazy initialization.")
            units.append((param, handle))
    for param, handle in units:
        # This matches Accelerate FSDP1 promotion and runs before lazy init.
        param.data = param.data.to(torch.float32)
        handle._orig_param_dtype = torch.float32


def configure_fsdp1_optimizer_identity(accelerator, args):
    # Optimizers in repository trainers are built before FSDP wrapping. Flat
    # parameters cannot preserve their references or per-parameter groups.
    import logging

    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    if getattr(accelerator.distributed_type, "name", "") != "FSDP":
        return
    plugin = getattr(accelerator.state, "fsdp_plugin", None)
    if getattr(plugin, "fsdp_version", 1) != 1 or getattr(plugin, "use_orig_params", False):
        return
    models = [obj for obj in args if isinstance(obj, torch.nn.Module) and not isinstance(obj, FSDP)]
    optimizers = [obj for obj in args if isinstance(obj, torch.optim.Optimizer)]
    parameters = {id(p) for model in models for p in model.parameters() if p.requires_grad}
    if any(id(p) in parameters for optimizer in optimizers for group in optimizer.param_groups for p in group["params"]):
        plugin.use_orig_params = True
        if accelerator.is_main_process:
            logging.getLogger(__name__).warning(
                "FSDP use_orig_params enabled to preserve optimizer parameters and parameter groups created before prepare."
            )


def configure_declared_fsdp_precision(accelerator, args):
    # Keep declared FP32 modules separate when FSDP1 flattens mixed weights.

    if getattr(accelerator.distributed_type, "name", "") != "FSDP":
        return
    plugin = getattr(accelerator.state, "fsdp_plugin", None)
    if getattr(plugin, "fsdp_version", 1) != 1:
        return
    models = [arg for arg in args if isinstance(arg, torch.nn.Module)
              and getattr(arg, "_keep_in_fp32_modules", None)
              and not getattr(arg, "_videox_fsdp_precision_configured", False)]
    mixed = []
    for model in models:
        dtypes = {p.dtype for p in model.parameters() if p.is_floating_point()}
        if torch.float32 in dtypes and dtypes.intersection((torch.float16, torch.bfloat16)):
            mixed.append(model)
    if not mixed:
        return
    if getattr(getattr(plugin, "cpu_offload", None), "offload_params", False):
        # Keep the legacy uniform dtype for the separate CPU-offload path.
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(
            accelerator.mixed_precision, torch.float32
        )
        for model in mixed:
            model.to(dtype=dtype)
        return
    if len(mixed) != 1:
        raise RuntimeError("Mixed-dtype FSDP1 models must be prepared separately.")
    model = mixed[0]
    pinned = tuple(name for name, module in model.named_modules() if name and
                   any(p.dtype == torch.float32 for p in module.parameters(recurse=False)))
    if not pinned:
        raise RuntimeError("Cannot safely separate model FP32 parameters for FSDP1.")
    configure_fsdp_precision(model, accelerator, keep_in_fp32_modules=pinned)
