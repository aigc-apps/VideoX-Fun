"""Model weights, distributed checkpoint transactions and Accelerate save/load hooks."""

import contextvars
import errno
import functools
import gc
import hashlib
import json
import math
import os
import pickle
import re
import shutil
import tempfile
import threading
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from weakref import WeakKeyDictionary, ref

try:
    import fcntl
except ImportError:  # Lock recovery is unavailable on platforms without flock.
    fcntl = None

import accelerate
import torch
import torch.distributed as dist
from accelerate import init_empty_weights
from packaging import version
from safetensors import safe_open
from safetensors.torch import load_file


# Model weights and LoRA exports.
def _remove_prefix(text, prefix):
    """str.removeprefix backport for Python < 3.9."""
    return text[len(prefix):] if prefix and text.startswith(prefix) else text


def save_diffusers_state_dict(state_dict, model, output_dir, max_shard_size=5 * 1024**3, *, dtype=None):
    """Save standard Diffusers shards, targeting the requested maximum size.

    An individual tensor larger than the target occupies its own shard.
    Consume the gathered dictionary as shards are written, avoiding a second
    full-model serialization buffer. Floating dtypes are preserved unless
    ``dtype`` is supplied; integer and boolean buffers are never cast.
    This consumes ``state_dict``. All ranks must gather before rank zero calls it.
    """
    from safetensors.torch import save_file
    if not state_dict:
        raise ValueError('Cannot save an empty full transformer checkpoint')
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    groups, group_bytes, total_bytes = [[]], 0, 0
    for key, value in state_dict.items():
        size = value.numel() * (torch.empty((), dtype=dtype).element_size() if dtype is not None and value.is_floating_point() else value.element_size())
        if groups[-1] and group_bytes + size > max_shard_size:
            groups.append([])
            group_bytes = 0
        groups[-1].append(key)
        group_bytes += size
        total_bytes += size
    weight_map = {}
    for index, keys in enumerate(groups, 1):
        filename = f"diffusion_pytorch_model-{index:05d}-of-{len(groups):05d}.safetensors"
        tensors = {}
        for key in keys:
            value = state_dict.pop(key)
            tensors[key] = value.detach().to(device='cpu', dtype=dtype if dtype is not None and value.is_floating_point() else value.dtype).contiguous()
            weight_map[key] = filename
        save_file(tensors, output_dir / filename, metadata={'format': 'pt'})
        del tensors, value
    (output_dir / 'diffusion_pytorch_model.safetensors.index.json').write_text(json.dumps(
        {'metadata': {'total_size': total_bytes}, 'weight_map': weight_map}, indent=2))
    model.save_config(output_dir)
    for path in output_dir.glob('diffusion_pytorch_model*.safetensors'):
        if path.name not in set(weight_map.values()):
            path.unlink()


def read_diffusers_state_dict(directory):
    """Read a standard single-file or sharded safetensors checkpoint on CPU."""
    directory = Path(directory)
    index = directory / 'diffusion_pytorch_model.safetensors.index.json'
    weight_map = json.loads(index.read_text())['weight_map'] if index.exists() else None
    names = sorted(set(weight_map.values())) if weight_map is not None else ['diffusion_pytorch_model.safetensors']
    state = {}
    for name in names:
        shard = load_file(directory / name)
        if state.keys() & shard.keys():
            raise ValueError(f'Duplicate tensors in checkpoint shard {name}')
        if weight_map is not None and any(weight_map.get(key) != name for key in shard):
            raise ValueError(f'Checkpoint index does not match shard {name}')
        state.update(shard)
    if not state or (weight_map is not None and set(state) != set(weight_map)):
        raise ValueError(f'Incomplete checkpoint index: {directory}')
    return state


def load_diffusers_checkpoint(model_cls, model_name, checkpoint, torch_dtype, *, subfolder=None):
    """Validate required tensors before loading a full model; extra tensors are allowed."""
    if checkpoint is None:
        raise ValueError("A full model checkpoint is required")
    checkpoint = Path(checkpoint)
    config = model_cls.load_config(model_name, subfolder=subfolder)
    with init_empty_weights(include_buffers=True):
        expected_model = model_cls.from_config(config)
    expected = {key: tuple(value.shape) for key, value in expected_model.state_dict().items()}
    del expected_model
    weight_map = None
    if checkpoint.is_dir():
        if not (checkpoint / "config.json").is_file():
            raise ValueError(f"Missing transformer config: {checkpoint}")
        index = checkpoint / "diffusion_pytorch_model.safetensors.index.json"
        if index.is_file():
            weight_map = json.loads(index.read_text())["weight_map"]
            files = [checkpoint / name for name in sorted(set(weight_map.values()))]
        else:
            files = [checkpoint / "diffusion_pytorch_model.safetensors"]
    else:
        files = [checkpoint]
    found = {}
    state = None
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(f"Missing checkpoint weights: {path}")
        if path.suffix == ".safetensors":
            with safe_open(path, framework="pt", device="cpu") as reader:
                shapes = {key: tuple(reader.get_slice(key).get_shape()) for key in reader.keys()}
        else:
            state = torch.load(path, map_location="cpu", weights_only=True)
            state = state.get("state_dict", state)
            shapes = {key: tuple(value.shape) for key, value in state.items() if isinstance(value, torch.Tensor)}
        for key, shape in shapes.items():
            if key in found:
                raise ValueError(f"Duplicate checkpoint tensor: {key}")
            if weight_map is not None and weight_map.get(key) != path.name:
                raise ValueError(f"Checkpoint index does not match shard for {key}")
            found[key] = shape
    missing = sorted(expected.keys() - found.keys())
    unexpected = sorted(found.keys() - expected.keys())
    mismatched = [key for key in expected.keys() & found.keys() if expected[key] != found[key]]
    if missing or mismatched or (weight_map is not None and set(weight_map) != set(found)):
        raise ValueError(
            f"Incomplete or incompatible full checkpoint {checkpoint}: "
            f"missing={missing[:5]}, unexpected={unexpected[:5]}, shape_mismatch={mismatched[:5]}"
        )
    if checkpoint.is_dir():
        model, info = model_cls.from_pretrained(
            checkpoint, low_cpu_mem_usage=True, torch_dtype=torch_dtype, output_loading_info=True,
        )
        if any(info.get(key) for key in ("missing_keys", "mismatched_keys", "error_msgs")):
            raise ValueError(f"Checkpoint could not be loaded completely: {info}")
        return model
    # A standalone file needs the base config/precision contract. Only this path
    # loads base weights; directory checkpoints never instantiate a base model.
    model = model_cls.from_pretrained(
        model_name, subfolder=subfolder, low_cpu_mem_usage=True, torch_dtype=torch_dtype,
    )
    if state is None:
        state = load_file(str(checkpoint))
    model.load_state_dict(state, strict=False)
    return model


def safetensor_checkpoint_files(path):
    path = os.fspath(path)
    if not os.path.isdir(path):
        return [path] if path.endswith(".safetensors") else None
    index_path = os.path.join(path, "diffusion_pytorch_model.safetensors.index.json")
    if os.path.isfile(index_path):
        with open(index_path) as reader:
            filenames = sorted(set(json.load(reader)["weight_map"].values()))
        return [os.path.join(path, filename) for filename in filenames]
    single_file = os.path.join(path, "diffusion_pytorch_model.safetensors")
    if os.path.isfile(single_file):
        return [single_file]
    files = sorted(os.path.join(path, name) for name in os.listdir(path) if name.endswith(".safetensors"))
    return files or None


def is_complete_diffusers_checkpoint(model_cls, path, base_config):
    from accelerate import init_empty_weights
    from safetensors import safe_open

    if not os.path.isdir(path) or not os.path.isfile(os.path.join(path, "config.json")):
        return False
    files = safetensor_checkpoint_files(path)
    if files is None:
        return False
    with init_empty_weights():
        expected_model = model_cls.from_config(base_config)
        candidate_model = model_cls.from_config(model_cls.load_config(path))
    expected = {key: tuple(value.shape) for key, value in expected_model.state_dict().items()}
    candidate = {key: tuple(value.shape) for key, value in candidate_model.state_dict().items()}
    # Ignore configuration metadata differences, but require the candidate to
    # retain the base architecture and supply its own additional parameters.
    if any(candidate.get(key) != shape for key, shape in expected.items()):
        return False
    found = {}
    for filename in files:
        with safe_open(filename, framework="pt", device="cpu") as reader:
            for key in reader.keys():
                if key in found:
                    return False
                found[key] = tuple(reader.get_slice(key).get_shape())
    return all(found.get(key) == shape for key, shape in candidate.items())


def copy_diffusers_checkpoint(model, path, weight_dtype, *, strip_prefix=None, state_dict_key=None):
    from safetensors import safe_open

    files = safetensor_checkpoint_files(path)
    if files is None:
        if os.path.isdir(path):
            candidate = type(model).from_pretrained(path, low_cpu_mem_usage=True, torch_dtype=weight_dtype)
            state_dict = candidate.state_dict()
            del candidate
        else:
            state_dict = torch.load(path, map_location="cpu", weights_only=True)
            state_dict = state_dict.get("state_dict", state_dict)
            if state_dict_key is not None:
                state_dict = state_dict.get(state_dict_key, state_dict)
        if strip_prefix:
            state_dict = {_remove_prefix(key, strip_prefix): value for key, value in state_dict.items()}
        expected_shapes = {key: tuple(value.shape) for key, value in model.state_dict().items()}
        found_shapes = {key: tuple(value.shape) for key, value in state_dict.items() if isinstance(value, torch.Tensor)}
        if any(found_shapes.get(key) != shape for key, shape in expected_shapes.items()):
            raise ValueError(f"Incomplete or incompatible full transformer checkpoint: {path}")
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        del state_dict
        if missing:
            raise ValueError(f"Incomplete transformer checkpoint {path}: missing={missing[:3]}")
    else:
        destination = model.state_dict()
        found_shapes = {}
        for filename in files:
            with safe_open(filename, framework="pt", device="cpu") as reader:
                for source_key in reader.keys():
                    key = _remove_prefix(source_key, strip_prefix) if strip_prefix else source_key
                    if key in found_shapes:
                        raise ValueError(f"Duplicate transformer key: {key}")
                    found_shapes[key] = tuple(reader.get_slice(source_key).get_shape())
        expected_shapes = {key: tuple(value.shape) for key, value in destination.items()}
        if any(found_shapes.get(key) != shape for key, shape in expected_shapes.items()):
            raise ValueError(f"Incomplete or incompatible full transformer checkpoint: {path}")
        seen, unexpected = set(), []
        with torch.no_grad():
            for filename in files:
                with safe_open(filename, framework="pt", device="cpu") as reader:
                    for source_key in reader.keys():
                        key = _remove_prefix(source_key, strip_prefix) if strip_prefix else source_key
                        if key in seen:
                            raise ValueError(f"Duplicate transformer key: {key}")
                        seen.add(key)
                        if key not in destination:
                            unexpected.append(key)
                            continue
                        value = reader.get_tensor(source_key)
                        if value.shape != destination[key].shape:
                            raise ValueError(f"{key}: checkpoint shape {value.shape} != model shape {destination[key].shape}")
                        destination[key].copy_(value)
                        del value
        missing = sorted(set(destination) - seen)
    gc.collect()


def load_model_checkpoint(model, checkpoint):
    """Load a full local checkpoint into an existing model, one shard at a time.

    Validate required keys, shapes and index entries before modifying parameters.
    Supports standalone PyTorch/safetensors files and Diffusers directories.
    Uses model.load_state_dict to preserve model-specific loading hooks and
    returns (missing_keys, unexpected_keys), as expected by training callers.
    """
    checkpoint = Path(checkpoint)
    weight_map = None
    if checkpoint.is_dir():
        index = checkpoint / "diffusion_pytorch_model.safetensors.index.json"
        if index.is_file():
            weight_map = json.loads(index.read_text())["weight_map"]
            if not weight_map:
                raise ValueError(f"Empty checkpoint weight map: {index}")
            files = [checkpoint / name for name in sorted(set(weight_map.values()))]
        else:
            files = [checkpoint / "diffusion_pytorch_model.safetensors"]
    else:
        files = [checkpoint]
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(f"Missing transformer checkpoint shard: {path}")
    expected_shapes = {key: tuple(value.shape) for key, value in model.state_dict().items()}
    found_shapes = {}
    for path in files:
        if path.suffix == ".safetensors":
            from safetensors import safe_open
            with safe_open(str(path), framework="pt", device="cpu") as reader:
                shapes = {key: tuple(reader.get_slice(key).get_shape()) for key in reader.keys()}
        else:
            state = torch.load(path, map_location="cpu", weights_only=True)
            state = state.get("state_dict", state)
            shapes = {key: tuple(value.shape) for key, value in state.items() if isinstance(value, torch.Tensor)}
            del state
        for key, shape in shapes.items():
            if key in found_shapes:
                raise ValueError(f"Duplicate checkpoint tensor: {key}")
            if weight_map is not None and weight_map.get(key) != path.name:
                raise ValueError(f"Checkpoint index does not match shard for {key}")
            found_shapes[key] = shape
    if (any(found_shapes.get(key) != shape for key, shape in expected_shapes.items())
            or (weight_map is not None and set(weight_map) != set(found_shapes))):
        raise ValueError(f"Incomplete or incompatible full transformer checkpoint: {checkpoint}")
    expected = set(expected_shapes)
    loaded = set()
    unexpected = set()
    for path in files:
        if path.suffix == ".safetensors":
            from safetensors.torch import load_file
            state = load_file(str(path))
        else:
            state = torch.load(path, map_location="cpu", weights_only=True)
        state = state.get("state_dict", state)
        if weight_map is not None:
            shard_keys = {key for key, name in weight_map.items() if name == path.name}
            if not shard_keys.issubset(state):
                raise ValueError(f"Checkpoint index references missing tensors in {path}")
        _, extra = model.load_state_dict(state, strict=False)
        loaded.update(state)
        unexpected.update(extra)
        del state
    return sorted(expected - loaded), sorted(unexpected)


def save_lora_weights(path, state_dict, *, metadata=None):
    """Atomically publish a standalone safetensors LoRA export."""
    from safetensors.torch import save_file

    path = os.fspath(path)
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{os.path.basename(path)}.", suffix=".tmp", dir=directory)
    os.close(fd)
    try:
        save_file(state_dict, temporary, metadata=metadata)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def prune_lora_exports(output_dir, limit, current_path):
    """Remove older standalone exports after the current export was published."""
    if limit is None:
        return
    checkpoints = []
    for name in os.listdir(output_dir):
        match = re.fullmatch(r"checkpoint-([0-9]+)[.]safetensors", name)
        path = os.path.join(output_dir, name)
        if match and os.path.isfile(path):
            checkpoints.append((int(match.group(1)), path))
    checkpoints.sort()
    keep = max(1, int(limit))
    current = os.path.abspath(os.fspath(current_path))
    for step, path in checkpoints[:-keep]:
        if os.path.abspath(path) == current:
            continue
        os.unlink(path)
        for suffix in ("-compatible_with_comfyui", "-ema", "-ema-compatible_with_comfyui"):
            companion = os.path.join(output_dir, f"checkpoint-{step}{suffix}.safetensors")
            if os.path.isfile(companion):
                os.unlink(companion)


# Checkpoint configuration and distributed coordination.
MANIFEST = "checkpoint_manifest.json"
PROTOCOL = 1
_CONFIGS = WeakKeyDictionary()
_CHECKPOINT_NAME = re.compile(r"checkpoint[-_](\d+)\Z")


@dataclass
class CheckpointConfig:
    model_ids: WeakKeyDictionary = field(default_factory=WeakKeyDictionary)
    allow_legacy: bool = True
    check_finite: bool = False
    checksum: str = "metadata"
    private_states: dict = field(default_factory=dict)
    private_load_hook_ids: set = field(default_factory=set)
    validators: dict = field(default_factory=dict)
    run_id: str = None
    metadata: dict = field(default_factory=dict)
    legacy_metadata_keys: tuple = ()
    legacy_metadata_groups: tuple = ()
    step_guards: list = field(default_factory=list)


def checkpoint_config(owner):
    if owner not in _CONFIGS:
        _CONFIGS[owner] = CheckpointConfig(
            check_finite=os.environ.get("VIDEOX_CHECKPOINT_FINITE", "0") == "1",
        )
    return _CONFIGS[owner]


def configure_checkpointing(owner, *, model_ids=None, allow_legacy=None, check_finite=None, checksum=None, metadata=None,
                            legacy_metadata_keys=(), legacy_metadata_groups=(), _validate=True):
    """Configure stable model roles and explicit compatibility/integrity options.

    ``model_ids`` maps role names to prepared models. When omitted, stable
    default roles are assigned, including for multiple models of the same class.
    Restore uses native Accelerate loading; manifest and configuration checks
    do not block it.
    ``allow_legacy`` and the legacy metadata arguments remain accepted for
    compatibility with existing training scripts.
    Legacy integrity settings remain accepted for API compatibility; native
    save and load use Accelerate's format without a separate manifest.
    The legacy metadata arguments only describe the saved configuration; they
    do not impose extra restrictions on loading an older checkpoint.
    """
    config = checkpoint_config(owner)
    if _validate and getattr(owner, "_models", None):
        validate_checkpoint_owner(owner)
    if model_ids is not None:
        if not all(isinstance(name, str) and name for name in model_ids):
            raise ValueError("Checkpoint model IDs must be nonempty strings")
        if len(set(map(id, model_ids.values()))) != len(model_ids):
            raise ValueError("Each checkpoint model must have exactly one ID")
        config.model_ids = WeakKeyDictionary((model, name) for name, model in model_ids.items())
    if metadata is not None:
        try:
            config.metadata = _manifest_value(metadata)
        except Exception:
            config.metadata = {"type": _class_name(metadata), "omitted": True}
    config.legacy_metadata_keys = tuple(legacy_metadata_keys)
    config.legacy_metadata_groups = tuple(tuple(group) for group in legacy_metadata_groups)
    if allow_legacy is not None:
        config.allow_legacy = bool(allow_legacy)
    if check_finite is not None:
        config.check_finite = bool(check_finite)
    if checksum is not None:
        # Kept for callers using the older API; native checkpoints do not
        # require or validate an extra checksum.
        config.checksum = checksum
    return owner


# Optional CPU coordination keeps slow rank-local checkpoint I/O out of NCCL
# collectives while preserving the transaction's all-rank error propagation.
_checkpoint_control_context = contextvars.ContextVar("videox_checkpoint_control_group", default=None)
_checkpoint_control_group_cache = None
_checkpoint_control_default_group = None
_checkpoint_control_timeout = None


def checkpoint_control_group(function):
    """Use a long-lived Gloo group for native checkpoint transaction coordination.

    Enable consistently on all ranks with VIDEOX_CHECKPOINT_CONTROL_TIMEOUT_SECONDS.
    The normal NCCL process-group timeout still applies to training and FSDP/DCP
    operations. All ranks must enter checkpoint saves in the same order.
    """
    @functools.wraps(function)
    def wrapped(*args, **kwargs):
        global _checkpoint_control_group_cache, _checkpoint_control_default_group, _checkpoint_control_timeout
        if not dist.is_initialized():
            return function(*args, **kwargs)
        raw = os.environ.get("VIDEOX_CHECKPOINT_CONTROL_TIMEOUT_SECONDS", "")
        # Check settings on the default group before any rank creates a new group.
        settings = [None] * dist.get_world_size()
        dist.all_gather_object(settings, raw)
        if any(value != settings[0] for value in settings[1:]):
            raise RuntimeError("Checkpoint control timeout differs between ranks")
        if not raw or dist.get_backend() != "nccl":
            return function(*args, **kwargs)
        try:
            seconds = int(raw)
            if seconds <= 0:
                raise ValueError
        except ValueError as exc:
            raise ValueError("VIDEOX_CHECKPOINT_CONTROL_TIMEOUT_SECONDS must be a positive integer") from exc
        if not dist.is_gloo_available():
            raise RuntimeError("Gloo is required for CPU checkpoint coordination")
        default = dist.distributed_c10d._get_default_group()
        if _checkpoint_control_group_cache is None or _checkpoint_control_default_group is not default:
            _checkpoint_control_group_cache = dist.new_group(
                backend="gloo", timeout=timedelta(seconds=seconds))
            _checkpoint_control_default_group = default
            _checkpoint_control_timeout = seconds
        elif _checkpoint_control_timeout != seconds:
            raise RuntimeError("Checkpoint control timeout cannot change after the group is created")
        token = _checkpoint_control_context.set(_checkpoint_control_group_cache)
        try:
            return function(*args, **kwargs)
        finally:
            _checkpoint_control_context.reset(token)
    return wrapped


def checkpoint_phase(function):
    """Synchronize errors from a local phase, including native DCP exceptions."""
    result, failure = None, None
    try:
        result = function()
    except BaseException as exc:
        # DCP CheckpointException derives directly from BaseException.
        failure = f"{type(exc).__name__}: {exc}"
    failures = [failure]
    if dist.is_initialized():
        group = _checkpoint_control_context.get()
        failures = [None] * dist.get_world_size(group)
        dist.all_gather_object(failures, failure, group=group)
    if any(failures):
        detail = "; ".join(f"rank {rank}: {error}" for rank, error in enumerate(failures) if error)
        raise RuntimeError("Training checkpoint failed: " + detail)
    return result


def _agree(value):
    if dist.is_initialized():
        group = _checkpoint_control_context.get()
        values = [None] * dist.get_world_size(group)
        dist.all_gather_object(values, value, group=group)
        if any(other != values[0] for other in values[1:]):
            raise RuntimeError("Checkpoint configuration differs between ranks")


def _main_value(function):
    value = checkpoint_phase(lambda: function() if not dist.is_initialized() or dist.get_rank() == 0 else None)
    if dist.is_initialized():
        values = [value]
        dist.broadcast_object_list(values, src=0, group=_checkpoint_control_context.get())
        value = values[0]
    return value


def _class_name(value):
    return type(value).__module__ + "." + type(value).__qualname__


def _manifest_value(value, seen=None):
    """Describe optional metadata deterministically without blocking native save."""
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, (torch.dtype, torch.device, os.PathLike)):
        return str(value)
    if isinstance(value, torch.Tensor) and value.numel() == 1:
        try:
            return _manifest_value(value.item(), seen)
        except (RuntimeError, ValueError, TypeError):
            pass
    if isinstance(value, (tuple, list, dict)):
        seen = set() if seen is None else seen
        if id(value) in seen:
            return {"type": _class_name(value), "omitted": "recursive"}
        seen.add(id(value))
        try:
            if isinstance(value, dict):
                items = ((key if isinstance(key, str) else str(key), item) for key, item in value.items()
                         if key is None or isinstance(key, (str, int, float, bool)))
                return {key: _manifest_value(item, seen) for key, item in sorted(items, key=lambda pair: pair[0])}
            return [_manifest_value(item, seen) for item in value]
        finally:
            seen.remove(id(value))
    return {"type": _class_name(value), "omitted": True}


def _save_hook_counts(owners):
    # Only save hooks run during saving, and each wrapper invokes a collective.
    return {name: len(owner._save_model_state_pre_hook) for name, owner in owners.items()}


def _raw_optimizer(optimizer):
    return getattr(optimizer, "optimizer", optimizer)


def validate_checkpoint_owner(owner):
    """Check only the public capabilities needed by native checkpointing."""
    if not callable(getattr(owner, "save_state", None)) or not callable(getattr(owner, "load_state", None)):
        raise TypeError("Checkpoint owner must provide save_state and load_state")


def _relative(name):
    path = Path(name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("Checkpoint paths must be relative and remain inside the checkpoint")
    return path


def _participants(owners):
    owners = owners if isinstance(owners, dict) else {"": owners}
    result = {}
    for name, owner in sorted(owners.items()):
        path = _relative(name)
        key = "" if str(path) == "." else path.as_posix()
        if key in result or owner in result.values():
            raise ValueError("Checkpoint components and Accelerators must be unique")
        if any(other and (path.is_relative_to(other) or Path(other).is_relative_to(path)) for other in result):
            raise ValueError("Non-root checkpoint components must not overlap")
        result[key] = owner
    if not result:
        raise ValueError("At least one checkpoint participant is required")
    return result


# Resume paths, sampler seeds and random generators.
def latest_training_checkpoint(output_dir, owners=None, *, native_names=False):
    """Select the latest named checkpoint without imposing a file format.

    Like Accelerator.load_state, actual compatibility is decided by the
    loaders. Atomic saves never publish the staging directory under this name.
    ``owners`` remains accepted for compatibility with existing callers.
    """
    root = Path(output_dir)
    if not root.is_dir():
        return None
    candidates = []
    for path in root.iterdir():
        if path.name.startswith(".") or not path.is_dir():
            continue
        match = (_CHECKPOINT_NAME.fullmatch(path.name) or
                 (re.search(r"(\d+)", path.name) if native_names else None))
        if match:
            candidates.append((int(match.group(1)), path))
    return str(max(candidates)[1]) if candidates else None


def _numbered_training_directories(root):
    """Yield checkpoint-N directories written by the training scripts."""
    if not root.is_dir():
        return
    for path in root.iterdir():
        match = re.fullmatch(r"checkpoint-(\d+)", path.name)
        if match and path.is_dir() and not path.is_symlink():
            yield int(match.group(1)), path


def resolve_resume_checkpoint(value, output_dir, *, save_state, require_fake_score=False):
    """Resolve a training-state directory or a LoRA safetensors checkpoint.

    Bare names are relative to ``output_dir``; paths with a directory component
    use normal command-line path semantics. ``latest`` ignores staging paths.
    With ``require_fake_score``, only checkpoint-N directories are eligible,
    and the selected directory must include the critic state.
    """
    def match_name(name):
        suffix = ".safetensors"
        is_safetensors = name.endswith(suffix)
        stem = name[:-len(suffix)] if is_safetensors else name
        return _CHECKPOINT_NAME.fullmatch(stem), is_safetensors

    if value == "latest" and require_fake_score:
        # Never silently resume an older run if the latest critic state is missing.
        _, latest = max(_numbered_training_directories(Path(output_dir)), default=(None, None))
        if latest is None:
            return None, None
        value = latest.absolute()

    if value == "latest":
        if save_state:
            path = latest_training_checkpoint(output_dir)
            return (int(match_name(os.path.basename(path))[0].group(1)), path) if path else (None, None)
        candidates = []
        if os.path.isdir(output_dir):
            for name in os.listdir(output_dir):
                match, is_safetensors = match_name(name)
                path = os.path.join(output_dir, name)
                if match and is_safetensors and os.path.isfile(path):
                    candidates.append((int(match.group(1)), path))
        return max(candidates, default=(None, None))

    expanded = os.path.expanduser(os.fspath(value))
    parts = expanded.split(os.sep)
    path = os.path.normpath(expanded)
    # Ignore trailing slashes and dots without losing an explicit "./" prefix.
    if parts[0] not in ("", os.curdir) and all(part in ("", os.curdir) for part in parts[1:]):
        path = os.path.join(output_dir, path)
    match, is_safetensors = match_name(os.path.basename(path))
    if not match or (require_fake_score and not os.path.basename(path).startswith("checkpoint-")):
        raise ValueError(f"Invalid checkpoint name: {path}")
    exists = (not is_safetensors and os.path.isdir(path)) if save_state else (os.path.isfile(path) or os.path.isdir(path))
    if not exists:
        raise FileNotFoundError(f"Checkpoint does not exist or has the wrong type: {path}")
    if require_fake_score and not (Path(path) / "fake_score").is_dir():
        raise FileNotFoundError(f"Missing fake_score training state in {path}. Choose a complete checkpoint.")
    return int(match.group(1)), path


def save_training_generator_state(path, generator, sampler_seed):
    """Save the independent noise generator and the seed used to shuffle data."""
    import torch

    torch.save({"noise_rng_state": generator.get_state(), "sampler_seed": int(sampler_seed)}, path)


def load_training_generator_state(path):
    """Read current state files and tensor-only checkpoints from older runs."""
    import torch

    state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, torch.Tensor):
        return {"noise_rng_state": state, "sampler_seed": None}
    if not isinstance(state, dict) or not isinstance(state.get("noise_rng_state"), torch.Tensor):
        raise ValueError(f"Invalid training RNG state: {path}")
    seed = state.get("sampler_seed")
    if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool)):
        raise ValueError(f"Invalid sampler seed: {path}")
    return {"noise_rng_state": state["noise_rng_state"], "sampler_seed": seed}


def restore_checkpoint_sampler_seed(args, accelerator, *, save_state, filename="train_generator_state_{rank}.pt"):
    """Restore an implicit seed before creating the sampler on any rank."""
    if args.seed is not None or not args.resume_from_checkpoint or not save_state:
        return

    from accelerate.utils import broadcast_object_list

    result = [None]
    if accelerator.is_main_process:
        try:
            _, folder = resolve_resume_checkpoint(args.resume_from_checkpoint, args.output_dir, save_state=True)
            if folder is None:
                result[0] = {"seed": None, "legacy": False}
            else:
                path = os.path.join(folder, filename.format(rank=0))
                seed = load_training_generator_state(path)["sampler_seed"] if os.path.isfile(path) else None
                result[0] = {"seed": seed, "legacy": seed is None}
        except Exception as exc:
            result[0] = {"error": f"{type(exc).__name__}: {exc}"}
    broadcast_object_list(result, from_process=0)
    if "error" in result[0]:
        raise RuntimeError(f"Could not restore the sampler seed: {result[0]['error']}")
    args.seed = result[0]["seed"]
    if result[0]["legacy"]:
        accelerator.print("Warning: this checkpoint has no sampler seed; provide the original --seed to reproduce its data order.")
    elif args.seed is not None:
        accelerator.print(f"Restored training sampler seed {args.seed} from the checkpoint.")


def _coordinated_latest_training_checkpoint(output_dir, *, native_names=False):
    """Choose one checkpoint name on rank zero and rebase it on each rank."""
    def choose_name():
        selected = latest_training_checkpoint(output_dir, native_names=native_names)
        return None if selected is None else Path(selected).name

    name = _main_value(choose_name)
    if name is None:
        def require_absent():
            if latest_training_checkpoint(output_dir, native_names=native_names) is not None:
                raise RuntimeError("Rank 0 found no checkpoint, but a rank found one")

        checkpoint_phase(require_absent)
        return None
    return checkpoint_phase(lambda: str(Path(output_dir) / name))


# Native Accelerate transactions and checkpoint groups.
def _tensor_values(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _tensor_values(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _tensor_values(item)


def check_finite_state(value):
    """Bound temporary validation buffers while checking local tensor state."""
    from torch.distributed._shard.sharded_tensor import ShardedTensor

    for tensor in _tensor_values(value):
        if hasattr(tensor, "to_local") and callable(tensor.to_local):
            tensor = tensor.to_local()
        tensors = [shard.tensor for shard in tensor.local_shards()] if isinstance(tensor, ShardedTensor) else [tensor]
        for local in tensors:
            if not local.is_floating_point() and not local.is_complex():
                continue
            for chunk in local.detach().reshape(-1).split(1024 * 1024):
                if not torch.isfinite(chunk).all().item():
                    raise ValueError("Checkpoint contains NaN or Inf")


def _set_failed(owners, failed):
    from .. import _failed_checkpoint_owners

    for owner in owners:
        config = checkpoint_config(owner)
        if failed:
            _failed_checkpoint_owners.add(owner)
            if not config.step_guards:
                owner_ref = ref(owner)
                def guard(optimizer, args, kwargs, owner_ref=owner_ref):
                    if owner_ref() in _failed_checkpoint_owners:
                        raise RuntimeError("Checkpoint restore failed; reload successfully before updating parameters")
                for optimizer in owner._optimizers:
                    register = getattr(_raw_optimizer(optimizer), "register_step_pre_hook", None)
                    if callable(register):
                        config.step_guards.append(register(guard))
        else:
            _failed_checkpoint_owners.discard(owner)
            for handle in config.step_guards:
                handle.remove()
            config.step_guards.clear()


def _native(owner, method, *args, **kwargs):
    function = getattr(type(owner), method)
    function = getattr(function, "_videox_native_checkpoint", function)
    return function(owner, *args, **kwargs)


@contextmanager
def _synchronized_hooks(owner, *, load_only=False):
    """Make local hook failures visible before the next native phase."""
    changes = []
    hook_sets = ((owner._load_model_state_pre_hook,) if load_only else
                 (owner._save_model_state_pre_hook,))
    for hooks in hook_sets:
        for key, function in list(hooks.items()):
            def synchronized(*args, function=function):
                return checkpoint_phase(lambda: function(*args))
            changes.append((hooks, key, function, synchronized))
            hooks[key] = synchronized
    try:
        yield
    finally:
        for hooks, key, function, synchronized in changes:
            # Preserve hook removal or replacement performed by user code.
            if hooks.get(key) is synchronized:
                hooks[key] = function


def _synchronize_load_hooks(owner):
    """Use synchronized load hooks only when their structure matches on all ranks."""
    config = checkpoint_config(owner)
    if not dist.is_initialized() or not config.private_states:
        return False
    signature = [key in config.private_load_hook_ids for key in owner._load_model_state_pre_hook]
    signatures = [None] * dist.get_world_size()
    dist.all_gather_object(signatures, signature)
    return any(signature) and all(other == signature for other in signatures)


def _load_native(owner, path, kwargs):
    if _synchronize_load_hooks(owner):
        with _synchronized_hooks(owner, load_only=True):
            return _native(owner, "load_state", str(path), **kwargs)
    return _native(owner, "load_state", str(path), **kwargs)


def _save_native(owner, path, safe_serialization, kwargs):
    project = owner.project_configuration
    automatic = project.automatic_checkpoint_naming
    project.automatic_checkpoint_naming = False
    try:
        with _synchronized_hooks(owner):
            return _native(owner, "save_state", str(path), safe_serialization=safe_serialization, **kwargs)
    finally:
        project.automatic_checkpoint_naming = automatic


def _cleanup_save_stage(stage, guard):
    """Release the lock even if removing the staging directory fails."""
    errors = []
    try:
        if stage and Path(stage).exists():
            shutil.rmtree(stage)
    except Exception as exc:
        errors.append(f"could not remove staging directory {stage}: {type(exc).__name__}: {exc}")
    finally:
        if guard is not None:
            try:
                guard.release()
            except Exception as exc:
                errors.append(f"could not release checkpoint lock {guard.path}: {type(exc).__name__}: {exc}")
    return errors


def _prune_checkpoints(parent, current, limit, run_id, *, marker, components=None):
    """Prune matching old checkpoints without changing the published save result."""
    errors, candidates = [], []
    try:
        for candidate in parent.iterdir():
            match = _CHECKPOINT_NAME.fullmatch(candidate.name)
            file = candidate / marker
            if not match or candidate.is_symlink() or not candidate.is_dir() or not file.is_file():
                continue
            try:
                value = json.loads(file.read_text())
            except (OSError, ValueError):
                continue
            if (isinstance(value, dict) and value.get("run_id") == run_id
                    and (components is None or value.get("components") == components)):
                candidates.append((int(match.group(1)), candidate))
        excess = max(0, len(candidates) - limit)
        removable = [candidate for _, candidate in sorted(candidates) if candidate != current]
        for candidate in removable[:excess]:
            try:
                shutil.rmtree(candidate)
            except Exception as exc:
                errors.append(f"could not remove {candidate}: {type(exc).__name__}: {exc}")
    except Exception as exc:
        errors.append(f"could not scan {parent}: {type(exc).__name__}: {exc}")
    return errors


def _report_checkpoint_maintenance(context, errors):
    if errors and (not dist.is_initialized() or dist.get_rank() == 0):
        from .. import _checkpoint_warning
        _checkpoint_warning(f"{context}: " + "; ".join(errors))


def _stage_was_committed(path, identity, committed):
    """Distinguish our published directory from an unrelated destination."""
    if committed:
        return True
    if identity is None:
        return False
    try:
        st = os.stat(path, follow_symlinks=False)
        return (st.st_dev, st.st_ino) == identity
    except OSError:
        return False


def _process_start_time(pid):
    """Return a Linux process start token, None if absent, or False if unknown."""
    try:
        text = (Path("/proc") / str(pid) / "stat").read_text()
        return text.rsplit(")", 1)[1].split()[19]
    except FileNotFoundError:
        # hidepid may conceal a live process; only ESRCH proves absence.
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return None
        except OSError:
            return False
        return False
    except (OSError, ValueError, IndexError):
        return False


def _local_lock_identity():
    try:
        return {"host": os.uname().nodename,
                "boot": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                "pid_namespace": os.readlink("/proc/self/ns/pid")}
    except (OSError, AttributeError):
        return None


class _CheckpointLock:
    """NFS-compatible exclusive lock with conservative same-host stale recovery.

    O_EXCL-compatible hard-link publication also excludes older writers. Only
    locks from this process namespace with a provably dead owner are recovered;
    unknown/legacy/remote locks require manual verification.
    """
    def __init__(self, directory, name=".training-checkpoints.lock"):
        self.directory = Path(directory)
        self.path = self.directory / name
        self.inode = None

    def _stale_local_owner(self):
        try:
            owner = json.loads(self.path.read_text())
        except (OSError, ValueError):
            return False
        identity = _local_lock_identity()
        if (not isinstance(owner, dict) or owner.get("format") != "videox-checkpoint-lock-v1"
                or identity is None or any(owner.get(key) != value for key, value in identity.items())
                or not isinstance(owner.get("pid"), int) or owner["pid"] <= 0
                or not isinstance(owner.get("start"), str)):
            return False
        current = _process_start_time(owner["pid"])
        return current is None or (current is not False and current != owner["start"])

    def _publish_owner(self, source):
        source_stat = os.stat(source)
        try:
            os.link(source, self.path)
            return source_stat.st_dev, source_stat.st_ino
        except OSError as exc:
            if exc.errno not in (errno.EPERM, errno.EOPNOTSUPP, errno.ENOSYS, errno.EXDEV):
                raise
            # Some filesystems do not support hard links. Preserve the original
            # O_EXCL behavior; a crash during this short write may leave an
            # unverifiable lock that requires manual inspection.
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            created = os.fstat(fd)
            try:
                with os.fdopen(fd, "wb") as stream:
                    stream.write(Path(source).read_bytes())
                    stream.flush()
                    os.fsync(stream.fileno())
            except BaseException:
                try:
                    current = self.path.stat()
                    if (current.st_dev, current.st_ino) == (created.st_dev, created.st_ino):
                        self.path.unlink()
                except OSError:
                    pass
                raise
            return created.st_dev, created.st_ino

    def acquire(self):
        identity = _local_lock_identity() or {}
        owner = {"format": "videox-checkpoint-lock-v1", **identity, "pid": os.getpid(),
                 "start": _process_start_time(os.getpid()), "token": uuid.uuid4().hex}
        fd, name = tempfile.mkstemp(prefix=".training-checkpoint-owner-", dir=self.directory)
        try:
            with os.fdopen(fd, "w") as stream:
                json.dump(owner, stream)
                stream.flush()
                os.fsync(stream.fileno())
            try:
                self.inode = self._publish_owner(name)
            except FileExistsError:
                # On NFS mounts with local-only flock, this guards only recovery
                # for processes proven to be in this same PID namespace.
                if fcntl is None:
                    raise FileExistsError(f"Checkpoint lock cannot be safely recovered: {self.path}")
                parent_fd = os.open(self.directory, os.O_RDONLY)
                try:
                    fcntl.flock(parent_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    if not self._stale_local_owner():
                        raise FileExistsError(f"Checkpoint lock is active or cannot be safely recovered: {self.path}")
                    self.path.unlink()
                    self.inode = self._publish_owner(name)
                finally:
                    os.close(parent_fd)
        finally:
            try:
                os.unlink(name)
            except FileNotFoundError:
                pass
            except OSError as exc:
                from .. import _checkpoint_warning
                _checkpoint_warning(f"Could not remove temporary checkpoint lock owner file {name}: {exc}")

    def release(self):
        if self.inode is None:
            return
        try:
            st = self.path.stat()
            if (st.st_dev, st.st_ino) == self.inode:
                self.path.unlink()
        except FileNotFoundError:
            pass
        self.inode = None


def _check_checkpoint_finite(owner):
    if checkpoint_config(owner).check_finite:
        check_finite_state([list(model.parameters()) for model in owner._models])
        check_finite_state([_raw_optimizer(optimizer).state for optimizer in owner._optimizers])


def _verify_native_dcp_payloads(directory):
    """Check recognizable DCP shards without imposing a load-time format."""
    try:
        from torch.distributed.checkpoint import FileSystemReader
    except ImportError:
        return
    for child in directory.iterdir():
        if not child.is_dir() or not re.fullmatch(r"(?:pytorch_model_fsdp|optimizer)_\d+", child.name):
            continue
        metadata_path = child / ".metadata"
        if not metadata_path.is_file():
            raise ValueError(f"Missing native DCP metadata: {metadata_path}")
        metadata = FileSystemReader(child).read_metadata()
        storage_data = getattr(metadata, "storage_data", None)
        if not isinstance(storage_data, dict):
            continue
        sizes = {}
        for item in storage_data.values():
            if not all(hasattr(item, name) for name in ("relative_path", "offset", "length")):
                break  # Unknown runtime metadata layout: leave validation to Accelerate.
            payload = child / _relative(item.relative_path)
            if payload not in sizes:
                try:
                    sizes[payload] = payload.stat().st_size
                except OSError as exc:
                    raise ValueError(f"Missing native DCP payload: {payload}") from exc
            if sizes[payload] < item.offset + item.length:
                raise ValueError(f"Missing or truncated native DCP payload: {payload}")


def _sync_checkpoint_parent(path):
    """Request directory durability when the backing filesystem supports it."""
    fd = None
    try:
        fd = os.open(path.parent, os.O_RDONLY)
        os.fsync(fd)
    except OSError as exc:
        from .. import _checkpoint_warning
        _checkpoint_warning(f"Could not synchronize checkpoint directory metadata: {exc}")
    finally:
        if fd is not None:
            os.close(fd)


def _checkpoint_target_lock(path):
    name = hashlib.sha256(os.fsencode(path.name)).hexdigest()[:24]
    return _CheckpointLock(path.parent, f".videox-checkpoint-{name}.lock")


def _transaction_paths(path):
    return (path.parent / f".{path.name}.videox-backup",
            path.parent / f".{path.name}.videox-transaction.json")


def _recover_native_transaction(path):
    """Recover an interrupted overwrite while the parent checkpoint lock is held."""
    backup, journal = _transaction_paths(path)
    if not journal.exists():
        if os.path.lexists(backup):
            raise FileExistsError(f"Checkpoint backup exists without a transaction journal: {backup}")
        return
    entry = json.loads(journal.read_text())
    if entry.get("version") != 1 or entry.get("target") != path.name or entry.get("backup") != backup.name:
        raise ValueError(f"Invalid checkpoint transaction journal: {journal}")
    if os.path.lexists(backup):
        if not os.path.lexists(path):
            os.rename(backup, path)
        else:
            info = os.stat(path, follow_symlinks=False)
            if [info.st_dev, info.st_ino] != entry.get("new_identity"):
                raise RuntimeError(f"Cannot safely reconcile checkpoint and backup: {path}")
            shutil.rmtree(backup)
    elif not os.path.lexists(path):
        raise RuntimeError(f"Checkpoint and transaction backup are both missing: {path}")
    journal.unlink()


def recover_native_checkpoint(owner, input_dir):
    """Restore an interrupted overwrite before native Accelerate loading."""
    if input_dir is None:
        return
    path = Path(input_dir).expanduser().absolute()
    backup, journal = _transaction_paths(path)
    # All ranks must agree before any of them enters a collective.
    needs_recovery = _main_value(lambda: journal.exists() or os.path.lexists(backup))
    if not needs_recovery:
        return
    def recover():
        guard = _checkpoint_target_lock(path)
        guard.acquire()
        try:
            _recover_native_transaction(path)
        finally:
            guard.release()
    _main_value(recover)


def recover_checkpoint_directories(accelerator, output_dir):
    """Recover interrupted overwrites before selecting the latest checkpoint.

    This only visits VideoX transaction journals; native and older checkpoints
    are otherwise left to Accelerate's normal loading behavior. All ranks in
    a distributed training job must call this method.
    """
    from .. import (_accelerate_patch_disabled_owners,
                    _accelerate_patch_requested)

    if (not _accelerate_patch_requested()
            or accelerator in _accelerate_patch_disabled_owners
            or getattr(accelerator.project_configuration, "save_on_each_node", False)):
        return
    root = Path(output_dir).expanduser().absolute()

    def recover():
        if not root.is_dir():
            return
        suffix = ".videox-transaction.json"
        for journal in root.glob(".checkpoint*" + suffix):
            name = journal.name[1:-len(suffix)]
            if not _CHECKPOINT_NAME.fullmatch(name):
                continue
            path = root / name
            guard = _checkpoint_target_lock(path)
            guard.acquire()
            try:
                _recover_native_transaction(path)
            finally:
                guard.release()

    _main_value(recover)


def _publish_native_stage(path, directory, published):
    backup, journal = _transaction_paths(path)
    if os.path.lexists(path):
        info = os.stat(directory, follow_symlinks=False)
        entry = {"version": 1, "target": path.name, "backup": backup.name,
                 "new_identity": [info.st_dev, info.st_ino]}
        fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.transaction-", dir=path.parent)
        try:
            with os.fdopen(fd, "w") as stream:
                json.dump(entry, stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, journal)
            _sync_checkpoint_parent(path)
        finally:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
        os.rename(path, backup)
        _sync_checkpoint_parent(path)
        try:
            os.rename(directory, path)
        except BaseException:
            _recover_native_transaction(path)
            raise
        published[0] = True
        _sync_checkpoint_parent(path)
        try:
            _recover_native_transaction(path)
            _sync_checkpoint_parent(path)
        except OSError as exc:
            from .. import _checkpoint_warning
            _checkpoint_warning(f"Checkpoint published but backup cleanup failed: {exc}")
    else:
        os.rename(directory, path)
        published[0] = True
        _sync_checkpoint_parent(path)


@checkpoint_control_group
def save_native_transaction(owner, original, output_dir, *, safe_serialization=True, **kwargs):
    """Stage native Accelerate output and publish only after all save calls succeed."""
    from .. import _failed_checkpoint_owners

    project = owner.project_configuration
    automatic = project.automatic_checkpoint_naming
    if automatic:
        output_dir = Path(owner.project_dir) / "checkpoints" / f"checkpoint_{owner.save_iteration}"
    path = checkpoint_phase(lambda: Path(output_dir).expanduser().absolute())
    _agree([str(path), automatic, project.total_limit, len(getattr(owner, "_save_model_state_pre_hook", {}))])
    def require_restored():
        if owner in _failed_checkpoint_owners:
            raise RuntimeError("Cannot save after a failed restore; reload successfully first")
    checkpoint_phase(require_restored)
    checkpoint_phase(lambda: _check_checkpoint_finite(owner))
    held, stage = [None], [None]
    previous_iteration = owner.project_configuration.iteration

    def reserve():
        path.parent.mkdir(parents=True, exist_ok=True)
        guard = _checkpoint_target_lock(path)
        guard.acquire()
        held[0] = guard
        try:
            _recover_native_transaction(path)
            if automatic and os.path.lexists(path):
                raise ValueError(f"Automatic checkpoint destination already exists: {path}")
            if os.path.lexists(path) and (path.is_symlink() or not path.is_dir()):
                raise ValueError(f"Checkpoint destination must be a real directory: {path}")
            stage[0] = tempfile.mkdtemp(prefix=f".{path.name}.staging-", dir=path.parent)
            return stage[0]
        except BaseException:
            guard.release()
            held[0] = None
            raise

    directory = _main_value(reserve)
    published = [False]
    try:
        def save():
            project.automatic_checkpoint_naming = False
            try:
                with _synchronized_hooks(owner):
                    return original(owner, directory, safe_serialization=safe_serialization, **kwargs)
            finally:
                project.automatic_checkpoint_naming = automatic
        checkpoint_phase(save)
        _main_value(lambda: _verify_native_dcp_payloads(Path(directory)))

        _main_value(lambda: _publish_native_stage(path, directory, published))
        if automatic and project.total_limit is not None:
            def prune():
                candidates = []
                for item in path.parent.iterdir():
                    match = re.fullmatch(r"checkpoint_(\d+)", item.name)
                    if match and item.is_dir() and not item.is_symlink():
                        candidates.append((int(match.group(1)), item))
                excess = max(0, len(candidates) - max(1, project.total_limit))
                for _, item in sorted(candidates):
                    if not excess:
                        break
                    if item != path:
                        try:
                            shutil.rmtree(item)
                            excess -= 1
                        except OSError as exc:
                            from .. import _checkpoint_warning
                            _checkpoint_warning(f"Checkpoint saved but old checkpoint cleanup failed: {exc}")
            _main_value(prune)
    except BaseException:
        if not _main_value(lambda: published[0]):
            owner.project_configuration.iteration = previous_iteration
        raise
    finally:
        errors = _main_value(lambda: _cleanup_save_stage(directory, held[0]))
        _report_checkpoint_maintenance("Checkpoint staging cleanup failed", errors)
    return str(path)


_native_checkpoint_groups = {}


def _native_group_for(path):
    if path is None:
        return None
    path = Path(path).expanduser().absolute()
    for root, group in _native_checkpoint_groups.items():
        if path == root or root in path.parents:
            return group
    return None


def checkpoint_staging_path(accelerator, path):
    """Resolve a path inside an active multi-component checkpoint."""
    group = _native_group_for(path)
    if group is None:
        return os.fspath(path)
    relative = Path(path).expanduser().absolute().relative_to(group["path"])
    return str(Path(group["stage"]) / relative)


def _abort_native_group(group):
    for owner, iteration in group["iterations"].items():
        owner.project_configuration.iteration = iteration
        owner.__dict__.pop("videox_checkpoint_grouped", None)
    errors = _main_value(lambda: _cleanup_save_stage(group["stage"], group["lock"][0]))
    _report_checkpoint_maintenance("Checkpoint staging cleanup failed", errors)
    _native_checkpoint_groups.pop(group["path"], None)


def _begin_native_group(path):
    _agree([str(path), True])
    held = [None]
    def reserve():
        path.parent.mkdir(parents=True, exist_ok=True)
        guard = _checkpoint_target_lock(path)
        guard.acquire()
        held[0] = guard
        try:
            _recover_native_transaction(path)
            if os.path.lexists(path) and (path.is_symlink() or not path.is_dir()):
                raise ValueError(f"Checkpoint destination must be a real directory: {path}")
            return tempfile.mkdtemp(prefix=f".{path.name}.staging-", dir=path.parent)
        except BaseException:
            guard.release()
            held[0] = None
            raise
    stage = _main_value(reserve)
    group = {"path": path, "stage": stage, "lock": held, "iterations": {}, "published": [False]}
    _native_checkpoint_groups[path] = group
    return group


def _register_group_owner(group, owner):
    if owner in group["iterations"]:
        return
    project = owner.project_configuration
    # Different Accelerator instances can share the same ProjectConfiguration.
    # Keep its value from before the first component, not from after a save.
    initial = next((iteration for participant, iteration in group["iterations"].items()
                    if participant.project_configuration is project), project.iteration)
    group["iterations"][owner] = initial


def begin_checkpoint_group(accelerator, output_dir):
    """Start a transaction for custom checkpoint files on all participating ranks."""
    from .. import (_accelerate_patch_disabled_owners,
                    _accelerate_patch_requested)

    if (not _accelerate_patch_requested()
            or accelerator in _accelerate_patch_disabled_owners
            or getattr(accelerator.project_configuration, "save_on_each_node", False)):
        return os.fspath(output_dir)
    path = Path(output_dir).expanduser().absolute()
    group = _native_group_for(path)
    if group is None:
        try:
            group = _begin_native_group(path)
        except BaseException:
            accelerator.__dict__.pop("videox_checkpoint_grouped", None)
            raise
    elif group["path"] != path:
        raise ValueError("Checkpoint group must be started at its root directory")
    _register_group_owner(group, accelerator)
    return checkpoint_staging_path(accelerator, path)


def abort_checkpoint_group(accelerator, output_dir):
    """Discard an unfinished group after a synchronized failure."""
    group = _native_group_for(output_dir)
    if group is not None:
        _abort_native_group(group)


@checkpoint_control_group
def save_native_group_component(owner, original, output_dir, *, safe_serialization=True, **kwargs):
    """Stage one native save; publish the group only when its caller finishes."""
    path = Path(output_dir).expanduser().absolute()
    group = _native_group_for(path)
    if group is None:
        try:
            group = _begin_native_group(path)
        except BaseException:
            owner.__dict__.pop("videox_checkpoint_grouped", None)
            raise
    _register_group_owner(group, owner)
    destination = str(Path(group["stage"]) / path.relative_to(group["path"]))
    try:
        _agree([str(path), len(getattr(owner, "_save_model_state_pre_hook", {}))])
        from .. import _failed_checkpoint_owners
        def require_restored():
            if owner in _failed_checkpoint_owners:
                raise RuntimeError("Cannot save after a failed restore; reload successfully first")
        checkpoint_phase(require_restored)
        checkpoint_phase(lambda: _check_checkpoint_finite(owner))
        def save():
            automatic = owner.project_configuration.automatic_checkpoint_naming
            owner.project_configuration.automatic_checkpoint_naming = False
            try:
                with _synchronized_hooks(owner):
                    return original(owner, destination, safe_serialization=safe_serialization, **kwargs)
            finally:
                owner.project_configuration.automatic_checkpoint_naming = automatic
        checkpoint_phase(save)
        _main_value(lambda: _verify_native_dcp_payloads(Path(destination)))
    except BaseException:
        _abort_native_group(group)
        raise
    return str(path)


def finish_native_group(accelerator, output_dir):
    """Publish all staged components before checkpoint retention runs."""
    group = _native_group_for(output_dir)
    if group is None:
        return
    path = Path(output_dir).expanduser().absolute()
    if path != group["path"]:
        raise ValueError("Checkpoint group must be finished at its root directory")
    try:
        _main_value(lambda: _publish_native_stage(path, group["stage"], group["published"]))
    except BaseException:
        if not _main_value(lambda: group["published"][0]):
            for owner, iteration in group["iterations"].items():
                owner.project_configuration.iteration = iteration
        raise
    finally:
        errors = _main_value(lambda: _cleanup_save_stage(group["stage"], group["lock"][0]))
        _report_checkpoint_maintenance("Checkpoint staging cleanup failed", errors)
        _native_checkpoint_groups.pop(path, None)
        for owner in group["iterations"]:
            owner.__dict__.pop("videox_checkpoint_grouped", None)


def save_training_checkpoint(owners, output_dir=None, *, checkpoint_limit=None, safe_serialization=True, **kwargs):
    """Save registered participants using native Accelerate checkpoint formats."""
    participants = checkpoint_phase(lambda: _participants(owners))
    primary = next(iter(participants.values()))
    if (len(participants) == 1 and "" in participants and output_dir is not None
            and checkpoint_limit is None and not primary.project_configuration.automatic_checkpoint_naming):
        return save_native_transaction(primary, lambda owner, *a, **k: _native(owner, "save_state", *a, **k),
                                       output_dir, safe_serialization=safe_serialization, **kwargs)
    manager = AcceleratorCheckpoint(primary)
    manager.owners = participants
    manager.checkpoint_limit = checkpoint_limit
    return manager._save_native_group(output_dir, safe_serialization, kwargs)


def _checkpoint_run_id(path):
    """Read optional save metadata without making it a restore requirement."""
    def identity(directory):
        for name in (MANIFEST, ".videox_native_checkpoint.json"):
            try:
                value = json.loads((directory / name).read_text())
                run_id = value.get("run_id") if isinstance(value, dict) else None
                if isinstance(run_id, str) and run_id:
                    return run_id
            except (OSError, ValueError, TypeError):
                continue
        return None

    run_id = identity(path)
    if run_id:
        return run_id
    # A sibling's identity does not prove the legacy checkpoint belongs to the
    # same run. Starting a new identity keeps retention from deleting another
    # run's checkpoints while leaving native restore semantics unchanged.
    return uuid.uuid4().hex


def load_training_checkpoint(owners, input_dir=None, **kwargs):
    """Load each registered participant using Accelerate's native semantics."""
    owners = checkpoint_phase(lambda: _participants(owners))
    primary = next(iter(owners.values()))
    # These values control which collectives each rank enters below (including
    # private RNG hooks). They do not constrain the checkpoint's file format.
    _agree([list(owners), input_dir is None,
            input_dir is None and primary.project_configuration.automatic_checkpoint_naming,
            [(owner.distributed_type.name, checkpoint_config(owner).check_finite,
              len(checkpoint_config(owner).private_states)) for owner in owners.values()]])
    if input_dir is None and primary.project_configuration.automatic_checkpoint_naming:
        input_dir = _coordinated_latest_training_checkpoint(
            Path(primary.project_dir) / "checkpoints", native_names=True)
    if input_dir is None:
        raise ValueError("No checkpoint directory was provided or found")
    path = checkpoint_phase(lambda: Path(input_dir).expanduser().absolute())
    if not getattr(primary.project_configuration, "save_on_each_node", False):
        recover_native_checkpoint(primary, path)
    try:
        def require_directories():
            for name in owners:
                directory = path / name
                if not directory.is_dir():
                    raise ValueError(f"Tried to find {directory} but folder does not exist")

        # Accelerate requires these directories too; check all ranks before
        # any model enters native distributed loading collectives.
        checkpoint_phase(require_directories)
        for name, owner in owners.items():
            checkpoint_phase(lambda owner=owner, name=name:
                             _load_native(owner, path / name, kwargs))
            if checkpoint_config(owner).check_finite:
                checkpoint_phase(lambda: check_finite_state([list(model.parameters()) for model in owner._models]))
                if owner.distributed_type.name != "FSDP":
                    checkpoint_phase(lambda: check_finite_state([_raw_optimizer(optimizer).state for optimizer in owner._optimizers]))
    except BaseException:
        _set_failed(owners.values(), True)
        raise
    _set_failed(owners.values(), False)
    run_id = _main_value(lambda: _checkpoint_run_id(path))
    for owner in owners.values():
        checkpoint_config(owner).run_id = run_id
        if owner.project_configuration.automatic_checkpoint_naming:
            match = _CHECKPOINT_NAME.fullmatch(path.name)
            if match:
                owner.project_configuration.iteration = max(owner.save_iteration, int(match.group(1)) + 1)


def dispatch_checkpoint(owner, method, original, *args, **kwargs):
    """Preserve native recovery semantics and clear prior failed-restore guards."""
    from .. import _failed_checkpoint_owners
    if owner in _failed_checkpoint_owners:
        if method == "save_state":
            raise RuntimeError("Cannot save after a failed restore; reload successfully first")
        result = checkpoint_phase(lambda: original(owner, *args, **kwargs))
        _set_failed([owner], False)
        return result
    return original(owner, *args, **kwargs)


def patch_accelerate_fsdp(accelerator):
    """Explicitly enable FSDP1 sharded restore for an instance.

    Repository imports enable automatic dispatch by default. This opt-in API
    also works with VIDEOX_ACCELERATE_PATCHES=0 and checks supported versions.
    """
    from .. import enable_accelerate_patch

    return enable_accelerate_patch(accelerator)


def unpatch_accelerate_fsdp(accelerator):
    """Disable automatic and explicit patch dispatch for this instance."""
    from .. import disable_accelerate_patch

    disable_accelerate_patch(accelerator)


# Sharded FSDP optimizer restore.
def _checkpoint_phase(function, process_group):
    """Propagate local preflight failures before entering FSDP collectives."""
    import torch.distributed as dist

    result, error = None, None
    try:
        result = function()
    except BaseException as exc:
        error = f"{type(exc).__name__}: {exc}"
    errors = [None] * dist.get_world_size(process_group)
    dist.all_gather_object(errors, error, group=process_group)
    failures = [f"rank {rank}: {error}" for rank, error in enumerate(errors) if error]
    if failures:
        raise ValueError("FSDP optimizer restore failed: " + "; ".join(failures))
    return result


def _optimizer_layout(model, optimizer):
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp._common_utils import _get_param_to_fqns

    names = _get_param_to_fqns(model)
    groups = [[name for parameter in group["params"] for name in names[parameter]]
              for group in optimizer.param_groups]
    shapes = {name: parameter.shape for parameter, fqns in names.items() for name in fqns}
    for unit in FSDP.fsdp_modules(model):
        if unit._handle is None:
            continue
        flat = unit._handle.flat_param
        if unit._use_orig_params:
            for parameter, shape in zip(flat._params, flat._shapes):
                for name in names[parameter]:
                    shapes[name] = shape
        else:
            shapes.update(zip(names[flat], flat._shapes))
    return groups, shapes


def _optimizer_load_destination(metadata, shapes, process_group):
    """Allocate only this rank's CPU chunks, directly from saved metadata.

    Do not derive the schema from live optimizer state: it may be empty, partial,
    or use different options. PyTorch's optimizer-specific DCP loader allocates
    full CUDA tensors before sharding on NCCL, which is too large for CPU offload.
    These native ShardedTensors use the same dim-0 layout without that allocation.
    """
    import math

    import torch.distributed as dist
    from torch.distributed._shard.metadata import ShardMetadata
    from torch.distributed._shard.sharded_tensor import Shard, ShardedTensor
    from torch.distributed._shard.sharded_tensor.metadata import (
        ShardedTensorMetadata, TensorProperties)
    from torch.distributed.checkpoint import TensorStorageMetadata
    from torch.distributed.checkpoint._nested_dict import unflatten_state_dict

    rank, world_size = dist.get_rank(process_group), dist.get_world_size(process_group)
    flat = {}
    for key, stored in metadata.state_dict_metadata.items():
        path = metadata.planner_data[key]
        if not path or path[0] != "optimizer":
            raise ValueError(f"Unexpected optimizer checkpoint entry: {key}")
        if not isinstance(stored, TensorStorageMetadata):
            flat[key] = None
            continue
        size = stored.size
        if len(path) >= 3 and path[1] == "state":
            if path[2] not in shapes:
                raise ValueError(f"Unknown optimizer parameter: {path[2]}")
            is_moment = path[-1] in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq")
            if (len(size) or is_moment) and tuple(size) != tuple(shapes[path[2]]):
                raise ValueError(f"Optimizer checkpoint tensor shape mismatch: {key}")
        if not len(size) or path[1] != "state":
            flat[key] = torch.empty(size, dtype=stored.properties.dtype, device="cpu")
            continue
        chunk = max(1, math.ceil(size[0] / world_size))
        shards, local = [], []
        for shard_rank, offset in enumerate(range(0, size[0], chunk)):
            offsets = [offset] + [0] * (len(size) - 1)
            lengths = [min(chunk, size[0] - offset)] + list(size[1:])
            shard = ShardMetadata(offsets, lengths,
                                  f"rank:{dist.get_global_rank(process_group, shard_rank)}/cpu")
            shards.append(shard)
            if shard_rank == rank:
                local.append(Shard(torch.empty(lengths, dtype=stored.properties.dtype, device="cpu"), shard))
        properties = TensorProperties(dtype=stored.properties.dtype, requires_grad=False)
        flat[key] = ShardedTensor._init_from_local_shards_and_global_metadata(
            local, ShardedTensorMetadata(shards, size, properties), process_group=process_group,
        )
    return unflatten_state_dict(flat, metadata.planner_data)


def _align_optimizer_groups(state, expected_groups, optimizer, *, allow_reorder=True):
    """Match groups by parameter names, including reordered and empty groups."""
    # DCP omits empty dictionaries (e.g. a checkpoint before the first step).
    state.setdefault("state", {})
    saved = state["param_groups"]
    if len(saved) != len(expected_groups):
        raise ValueError("Optimizer checkpoint parameter group count differs")
    if not allow_reorder and [group["params"] for group in saved] != expected_groups:
        raise ValueError("Parameter group reordering with a scheduler is not supported")
    remaining, aligned = list(saved), []
    for expected in expected_groups:
        matches = [index for index, group in enumerate(remaining)
                   if len(group["params"]) == len(expected) and set(group["params"]) == set(expected)]
        if not matches:
            raise ValueError("Optimizer checkpoint parameter groups differ from the prepared optimizer")
        group = dict(remaining.pop(matches[0]), params=list(expected))
        # Let the optimizer restore defaults for optional fields absent from
        # checkpoints saved by older PyTorch versions.
        current = optimizer.param_groups[len(aligned)]
        # Tensor learning rates may live on CUDA (notably capturable Adam).
        # DCP loads on CPU; retain the runtime device when restoring options.
        for key, value in group.items():
            if isinstance(value, torch.Tensor):
                if isinstance(current.get(key), torch.Tensor):
                    group[key] = value.to(current[key].device)
                elif key == "lr" and group.get("capturable", False) and current["params"]:
                    group[key] = value.to(current["params"][0].device)
        aligned.append(group)
    expected_names = {name for group in expected_groups for name in group}
    if set(state["state"]) - expected_names:
        raise ValueError("Optimizer checkpoint contains state outside its parameter groups")
    # A parameter may legitimately have no state before its first update. Once
    # initialized, Adam needs all its moments, including the saved AMSGrad option.
    if type(optimizer) in (torch.optim.Adam, torch.optim.AdamW):
        for group in aligned:
            required = {"step", "exp_avg", "exp_avg_sq"}
            if group.get("amsgrad", False):
                required.add("max_exp_avg_sq")
            for name in group["params"]:
                if name not in state["state"]:
                    continue
                values = state["state"][name]
                if required - values.keys():
                    raise ValueError(f"Incomplete Adam optimizer state for {name}")
                if any(not isinstance(values[key], torch.Tensor) for key in required):
                    raise ValueError(f"Invalid Adam optimizer tensor state for {name}")
                if values["step"].ndim != 0:
                    raise ValueError(f"Invalid Adam optimizer step for {name}")
    state["param_groups"] = aligned


class _OptimizerAdapterFallback(Exception):
    """The adapter failed before changing optimizer state; native load may proceed."""


def _load_generic_fsdp_optimizer(accelerator, optimizer, model, input_dir, optimizer_index):
    """Restore an unknown optimizer from checkpoint metadata, including fresh state."""
    plugin = accelerator.state.fsdp_plugin
    path = Path(input_dir) / f"optimizer_{optimizer_index}"
    try:
        from torch.distributed.checkpoint import FileSystemReader
        from torch.distributed.checkpoint.optimizer import \
            load_sharded_optimizer_state_dict
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

        reader = FileSystemReader(path)
        _checkpoint_phase(reader.read_metadata, model.process_group)
        with FSDP.state_dict_type(model, plugin.state_dict_type,
                                  plugin.state_dict_config, plugin.optim_state_dict_config):
            model_state = model.state_dict()
            state = _checkpoint_phase(lambda: load_sharded_optimizer_state_dict(
                model_state, "optimizer", reader)["optimizer"], model.process_group)
            local = _checkpoint_phase(lambda: FSDP.optim_state_dict_to_load(model, optimizer, state),
                                      model.process_group)
    except Exception as exc:
        raise _OptimizerAdapterFallback(str(exc)) from exc
    # This may mutate local optimizer state, so propagate any rank-local
    # failure to every rank without falling back to another loader.
    _checkpoint_phase(lambda: optimizer.load_state_dict(local), model.process_group)


def _load_sharded_fsdp_optimizer(accelerator, optimizer, model, input_dir, optimizer_index):
    from torch.distributed.checkpoint import FileSystemReader, load
    from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp import ShardingStrategy

    from .fsdp_utils import release_completed_fsdp_gradients

    optimizer = getattr(optimizer, "optimizer", optimizer)
    process_group = model.process_group
    checkpoint_dir = Path(input_dir) / f"optimizer_{optimizer_index}"

    def prepare():
        if len(accelerator._optimizers) != len(accelerator._models):
            raise ValueError("FSDP checkpoint restore requires one optimizer per prepared model")
        for unit in FSDP.fsdp_modules(model):
            if (unit.process_group is not process_group or unit._device_mesh is not None
                    or dist.get_world_size(unit.process_group) != accelerator.num_processes
                    or unit.sharding_strategy not in (ShardingStrategy.FULL_SHARD, ShardingStrategy.SHARD_GRAD_OP)):
                raise ValueError("FSDP layout is outside the low-memory optimizer adapter")
        groups, shapes = _optimizer_layout(model, optimizer)
        metadata = FileSystemReader(checkpoint_dir).read_metadata()
        if getattr(accelerator.state.fsdp_plugin.cpu_offload, "offload_params", False):
            # Model restore creates idle pinned gradients. Free these before
            # allocating moments, selecting each model independently: a single
            # Accelerator can contain both original and flat parameter layouts.
            original_param_models = [prepared for prepared in accelerator._models
                                     if all(unit._use_orig_params for unit in FSDP.fsdp_modules(prepared))]
            release_completed_fsdp_gradients(*original_param_models)
        return groups, shapes, metadata

    try:
        expected_groups, shapes, metadata = _checkpoint_phase(prepare, process_group)
        state = _checkpoint_phase(
            lambda: _optimizer_load_destination(metadata, shapes, process_group), process_group,
        )
        # No optimizer state has been mutated before the native-fallback boundary.
        _checkpoint_phase(lambda: load(state, checkpoint_id=checkpoint_dir, process_group=process_group,
                                       planner=DefaultLoadPlanner(flatten_sharded_tensors=False)), process_group)
        saved_groups = _checkpoint_phase(lambda: [group["params"] for group in
                                                   state["optimizer"]["param_groups"]], process_group)
        def warn_reordered_groups():
            if accelerator._schedulers and saved_groups != expected_groups and accelerator.is_main_process:
                from .. import _checkpoint_warning
                _checkpoint_warning("Optimizer parameter groups changed order; their state is matched by name, "
                                    "but scheduler-specific group state may need adjustment")
        _checkpoint_phase(warn_reordered_groups, process_group)
        _checkpoint_phase(lambda: _align_optimizer_groups(state["optimizer"], expected_groups, optimizer),
                          process_group)
    except Exception as exc:
        raise _OptimizerAdapterFallback(str(exc)) from exc
    if checkpoint_config(accelerator).check_finite:
        _checkpoint_phase(lambda: check_finite_state(state["optimizer"]), process_group)
    _restore_fsdp_optimizer_state(model, optimizer, state["optimizer"])


@torch.no_grad()
def _restore_fsdp_optimizer_state(model, optimizer, state):
    """Release superseded moments before native FSDP conversion.

    All saved leaves and parameter groups have already been read and validated.
    Custom optimizers and load pre-hooks retain access to the original state.
    No dummy optimizer step is needed, even when restoring an empty optimizer.
    """
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp import (ShardedOptimStateDictConfig,
                                        ShardedStateDictConfig, StateDictType)

    if (type(optimizer) in (torch.optim.Adam, torch.optim.AdamW, torch.optim.SGD)
            and not optimizer._optimizer_load_state_dict_pre_hooks):
        optimizer.state.clear()
    with FSDP.state_dict_type(
        model, StateDictType.SHARDED_STATE_DICT,
        ShardedStateDictConfig(offload_to_cpu=True),
        ShardedOptimStateDictConfig(offload_to_cpu=True),
    ):
        local = _checkpoint_phase(lambda: FSDP.optim_state_dict_to_load(model, optimizer, state), model.process_group)
    _checkpoint_phase(lambda: optimizer.load_state_dict(local), model.process_group)


# Per-rank progress and the Accelerator checkpoint interface.
def register_checkpoint_state(
    accelerator, generators, progress, *, filename="training_state_{rank}.pt", progress_keys=None,
    read_legacy_state=None, validate_progress=None,
):
    """Save private generators and consumed batches separately for each rank.

    The optional legacy reader takes a checkpoint directory and rank and returns
    the same generators/progress mapping as the current format. The optional
    progress validator returns the position that must agree across ranks.
    """
    import numpy as np

    template = filename
    filename = template.format(rank=accelerator.process_index)
    progress_keys = tuple(progress) if progress_keys is None else tuple(progress_keys)
    config = checkpoint_config(accelerator)
    config.private_states[template] = {
        "schema_version": 1,
        "generators": {
            name: f"numpy:{type(generator.bit_generator).__name__}"
            if isinstance(generator, np.random.Generator) else generator.device.type
            for name, generator in generators.items()
        },
        "progress_keys": list(progress_keys),
    }

    def get_generator_state(generator):
        if isinstance(generator, np.random.Generator):
            # Some bit generators store NumPy arrays. Lists keep weights-only loading safe.
            return json.loads(json.dumps(generator.bit_generator.state, default=lambda value: value.tolist()))
        return generator.get_state()

    def set_generator_state(generator, state):
        if isinstance(generator, np.random.Generator):
            generator.bit_generator.state = state
        else:
            generator.set_state(state)

    def read_state(directory, *, rank=None, allow_legacy=False):
        rank = accelerator.process_index if rank is None else rank
        path = Path(directory) / template.format(rank=rank)
        try:
            state = torch.load(path, map_location="cpu", weights_only=True)
        except FileNotFoundError:
            if not allow_legacy or read_legacy_state is None:
                raise
            state = read_legacy_state(directory, rank)
        if set(state["generators"]) != set(generators) or set(progress_keys) - state["progress"].keys():
            raise ValueError("Checkpoint private RNG/progress schema differs")
        for name, generator in generators.items():
            previous = get_generator_state(generator)
            try:
                set_generator_state(generator, state["generators"][name])
            finally:
                set_generator_state(generator, previous)
        return state

    config.validators[template] = read_state

    def save_state(models, weights, output_dir):
        path = Path(output_dir) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "generators": {name: get_generator_state(generator) for name, generator in generators.items()},
            "progress": {key: progress[key] for key in progress_keys},
        }
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            with temporary.open("xb") as stream:
                torch.save(state, stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    def load_state(models, input_dir):
        state, error, position = None, None, None
        try:
            state = read_state(input_dir, allow_legacy=True)
            if validate_progress is not None:
                position = validate_progress(state["progress"])
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        results = [(error, position)]
        if dist.is_initialized():
            group = _checkpoint_control_context.get()
            results = [None] * dist.get_world_size(group)
            dist.all_gather_object(results, (error, position), group=group)
        errors = [f"rank {rank}: {failure}" for rank, (failure, _) in enumerate(results) if failure]
        if not errors and any(value != results[0][1] for _, value in results[1:]):
            errors.append("Saved progress disagrees across ranks.")
        if errors:
            progress["restored"] = False

            def warn_private_fallback():
                if accelerator.is_main_process:
                    from .. import _checkpoint_warning
                    _checkpoint_warning("Checkpoint private RNG/data progress is missing or incompatible. "
                                        "Continuing with initialized RNGs and fallback training progress. "
                                        "Continuation will not be exact. " + " ".join(errors))
            checkpoint_phase(warn_private_fallback)
            return
        for name, generator in generators.items():
            set_generator_state(generator, state["generators"][name])
        progress.update(state["progress"], restored=True)

    save_handle = accelerator.register_save_state_pre_hook(save_state)
    load_handle = accelerator.register_load_state_pre_hook(load_state)
    config.private_load_hook_ids.add(load_handle.id)
    return save_handle, load_handle


def check_finite_training_value(value, name):
    if value is not None and not torch.isfinite(torch.as_tensor(value)).all():
        raise FloatingPointError(f"Non-finite {name}; refusing to update/save corrupted training weights")


class AcceleratorCheckpoint:
    """Checkpoint registration and standard Accelerator save/load dispatch.

    Registered participants use native Accelerate checkpoint formats and are
    published together after the save succeeds.
    """

    def __init__(self, accelerator):
        self.accelerator = accelerator
        self.owners = {"": accelerator}
        self.checkpoint_limit = None
        self.configured = False
        self._warned_fallback = False
        self._native_run_id = None

    def configure(self, *, model_ids=None, companions=None, generators=None, progress=None,
                  filename="training_state_{rank}.pt", progress_keys=None, checkpoint_limit=None, **options):
        if self.configured:
            raise RuntimeError("Checkpoint registration must only happen once per Accelerator")
        owners = {"": self.accelerator}
        roles = {"": model_ids}
        for name, (owner, owner_roles) in (companions or {}).items():
            owners[name] = owner
            roles[name] = owner_roles
        self.owners = _participants(owners)
        local_world = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
        if (len(self.owners) > 1 and any(owner.project_configuration.save_on_each_node
                                        and owner.num_processes > local_world for owner in self.owners.values())):
            raise ValueError("Multi-node grouped checkpoints with save_on_each_node require shared storage")
        if checkpoint_limit is not None and checkpoint_limit < 1:
            raise ValueError("checkpoint_limit must be at least 1")
        self.checkpoint_limit = checkpoint_limit
        for name, owner in self.owners.items():
            configure_checkpointing(owner, model_ids=roles[name], _validate=False, **options)
        if generators is not None:
            if progress is None:
                raise ValueError("Checkpoint progress is required with private generators")
            register_checkpoint_state(self.accelerator, generators, progress, filename=filename,
                                      progress_keys=progress_keys)
        self.configured = True
        return self

    def save_state(self, output_dir=None, *, safe_serialization=True, **kwargs):
        automatic = self.accelerator.project_configuration.automatic_checkpoint_naming
        native_per_node = self.accelerator.project_configuration.save_on_each_node and len(self.owners) == 1
        projects = {id(owner.project_configuration): (owner.project_configuration, owner.project_configuration.iteration)
                    for owner in self.owners.values()}
        if automatic:
            output_dir = None
        if native_per_node:
            from .. import _failed_checkpoint_owners

            def require_restored():
                if self.accelerator in _failed_checkpoint_owners:
                    raise RuntimeError("Cannot save after a failed restore; reload successfully first")

            checkpoint_phase(require_restored)
            result = _native(self.accelerator, "save_state", output_dir, safe_serialization=safe_serialization, **kwargs)
        elif len(self.owners) == 1 and not automatic and self.checkpoint_limit is None:
            result = save_native_transaction(self.accelerator,
                lambda owner, *a, **k: _native(owner, "save_state", *a, **k),
                output_dir, safe_serialization=safe_serialization, **kwargs)
        else:
            result = self._save_native_group(output_dir, safe_serialization, kwargs)
        if automatic:
            for project, iteration in projects.values():
                project.iteration = iteration + 1
        return result

    def load_state(self, input_dir=None, **kwargs):
        result = load_training_checkpoint(self.owners, input_dir, **kwargs)
        self._native_run_id = checkpoint_config(self.accelerator).run_id
        return result

    def _save_native_group(self, output_dir, safe_serialization, kwargs):
        if output_dir is None:
            if not self.accelerator.project_configuration.automatic_checkpoint_naming:
                raise ValueError("output_dir is required for a checkpoint group")
            output_dir = Path(self.accelerator.project_dir) / "checkpoints" / f"checkpoint_{self.accelerator.save_iteration}"
        path = checkpoint_phase(lambda: Path(output_dir).expanduser().absolute())
        _agree([str(path), _save_hook_counts(self.owners)])
        run_id = _main_value(lambda: self._native_run_id or uuid.uuid4().hex)
        group = _begin_native_group(path)
        try:
            for name, owner in self.owners.items():
                save_native_group_component(owner,
                    lambda participant, *a, **k: _native(participant, "save_state", *a, **k),
                    path / name, safe_serialization=safe_serialization, **kwargs)
            def marker():
                (Path(group["stage"]) / ".videox_native_checkpoint.json").write_text(json.dumps(
                    {"run_id": run_id, "components": list(self.owners)}, sort_keys=True))
            _main_value(marker)
            finish_native_group(self.accelerator, path)
        except BaseException:
            if _native_checkpoint_groups.get(path) is group:
                _abort_native_group(group)
            raise
        self._native_run_id = run_id
        limit = self.checkpoint_limit
        if limit is None and self.accelerator.project_configuration.automatic_checkpoint_naming:
            limit = self.accelerator.project_configuration.total_limit
        if limit is not None:
            def prune():
                guard = _CheckpointLock(path.parent)
                try:
                    guard.acquire()
                    return _prune_checkpoints(path.parent, path, limit, run_id,
                                              marker=".videox_native_checkpoint.json",
                                              components=list(self.owners))
                except OSError as exc:
                    return [f"could not acquire checkpoint cleanup lock: {exc}"]
                finally:
                    guard.release()
            errors = _main_value(prune)
            _report_checkpoint_maintenance("Checkpoint saved, but retention cleanup failed", errors)
        return path

    def latest(self, output_dir):
        return _coordinated_latest_training_checkpoint(output_dir)

    @staticmethod
    def phase(function): return checkpoint_phase(function)
    @staticmethod
    def load_model(*args, **kwargs): return load_model_checkpoint(*args, **kwargs)
    @staticmethod
    def copy_model(*args, **kwargs): return copy_diffusers_checkpoint(*args, **kwargs)
    @staticmethod
    def complete_model(*args, **kwargs): return is_complete_diffusers_checkpoint(*args, **kwargs)
    @staticmethod
    def save_model(*args, **kwargs): return save_diffusers_state_dict(*args, **kwargs)
    @staticmethod
    def read_model(*args, **kwargs): return read_diffusers_state_dict(*args, **kwargs)
    @staticmethod
    def check_finite(value, name): return check_finite_training_value(value, name)


# Gradient checkpointing and distributed training setup.


# Trainable LoRA state and FSDP2 optimizer compatibility.
def get_lora_state_dict(accelerator, model):
    """Gather LoRA weights, using ZeRO optimizer FP32 masters when available.

    ZeRO's normal model export can require a full-model gather and may contain
    rounded BF16 parameters. All ranks must participate in this method.
    """
    mode = getattr(accelerator.distributed_type, "name", "")
    plugin = getattr(accelerator.state, "deepspeed_plugin", None)
    if mode == "DEEPSPEED" and getattr(plugin, "zero_stage", None) in (2, 3):
        try:
            from deepspeed.utils import safe_get_full_fp32_param
        except ImportError:
            # Preserve native behavior on older DeepSpeed, but do not imply
            # that its model export retains the optimizer's FP32 precision.
            import warnings
            warnings.warn("DeepSpeed cannot expose FP32 master weights; the LoRA export uses native model weights and may have reduced precision.")
            return accelerator.get_state_dict(model, unwrap=True)
        import sys
        unwrapped = accelerator.unwrap_model(model)
        state = {}
        for name, param in unwrapped.named_parameters():
            if not param.requires_grad:
                continue
            full = safe_get_full_fp32_param(param)
            def capture():
                if full is None:
                    raise RuntimeError(f"No FP32 optimizer master parameter for {name}")
                if accelerator.is_main_process:
                    state[name] = full.detach().cpu().clone()
            checkpoint_phase(capture)
            del full
        lora_module = sys.modules.get(f"{__package__}.lora_utils")
        lora_type = getattr(lora_module, "LoRAModule", None)
        if lora_type is not None and accelerator.is_main_process:
            for prefix, module in unwrapped.named_modules():
                if isinstance(module, lora_type):
                    for key, value in module.named_buffers(recurse=False):
                        if key not in module._non_persistent_buffers_set:
                            state[f"{prefix}.{key}" if prefix else key] = value.detach().cpu().clone()
        return state
    if mode == "FSDP" and getattr(accelerator, "is_fsdp2", False):
        from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
        return get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    return accelerator.get_state_dict(model, unwrap=True)


_fsdp2_optimizer_restore_lock = threading.RLock()


@contextmanager
def allow_missing_fsdp2_optimizer_states(accelerator):
    """Use native FSDP2 restore when some parameters have never had a state."""
    plugin = getattr(accelerator.state, "fsdp_plugin", None)
    if (getattr(accelerator.distributed_type, "name", "") != "FSDP"
            or getattr(plugin, "fsdp_version", 1) != 2):
        yield
        return
    try:
        import dataclasses
        import torch.distributed.checkpoint as dcp
        import torch.distributed.checkpoint.state_dict as state_dict_api
        state_dict_api.set_optimizer_state_dict
        dcp.load
    except (ImportError, AttributeError):
        yield
        return

    # Accelerate imports these PyTorch APIs inside its native restore function.
    # Scope the changes to this thread and restore both APIs on every exit.
    with _fsdp2_optimizer_restore_lock:
        original_set = state_dict_api.set_optimizer_state_dict
        original_load = dcp.load
        owner_thread = threading.get_ident()

        @functools.wraps(original_load)
        def load(*args, **kwargs):
            state = args[0] if args else kwargs.get("state_dict")
            optimizer_state = state.get("optimizer") if isinstance(state, dict) else None
            targets = optimizer_state.get("state") if isinstance(optimizer_state, dict) else None
            reader = kwargs.get("storage_reader")
            if (threading.get_ident() == owner_thread and isinstance(targets, dict)
                    and reader is not None and hasattr(reader, "read_metadata")):
                try:
                    metadata = checkpoint_phase(reader.read_metadata)
                except Exception:
                    # Keep the native loader's error handling for unreadable metadata.
                    return original_load(*args, **kwargs)
                paths = getattr(metadata, "planner_data", None)
                if isinstance(paths, dict) and any(
                    len(path) >= 2 and path[:2] == ("optimizer", "param_groups")
                    for path in paths.values() if isinstance(path, tuple)
                ):
                    present = {path[2] for path in paths.values()
                               if isinstance(path, tuple) and len(path) >= 4
                               and path[:2] == ("optimizer", "state")}
                    # Skip only whole states that do not exist. Missing fields of
                    # an existing state still go through the native strict planner.
                    for name in list(targets):
                        if name not in present:
                            del targets[name]
            return original_load(*args, **kwargs)

        @functools.wraps(original_set)
        def set_optimizer_state_dict(*args, **kwargs):
            options = kwargs.get("options")
            if (threading.get_ident() != owner_thread or options is None
                    or not dataclasses.is_dataclass(options) or not hasattr(options, "strict")):
                return original_set(*args, **kwargs)
            kwargs = dict(kwargs, options=dataclasses.replace(options, strict=False))
            model = args[0] if len(args) > 0 else kwargs.get("model")
            optimizers = args[1] if len(args) > 1 else kwargs.get("optimizers")
            saved = args[2] if len(args) > 2 else kwargs.get("optim_state_dict")
            states = saved.get("state") if isinstance(saved, dict) else None
            names = set(states) if isinstance(states, dict) and all(isinstance(k, str) for k in states) else None
            if getattr(options, "broadcast_from_rank0", False) and dist.is_initialized():
                payload = [names if dist.get_rank() == 0 else None]
                dist.broadcast_object_list(payload, src=0)
                names = payload[0]
            result = original_set(*args, **kwargs)
            if model is None or optimizers is None or names is None:
                return result

            # PyTorch may create dummy Adam states on a fresh optimizer before
            # loading. Remove only states for parameters absent from the saved
            # state so their first future update starts at the correct step.
            try:
                parameters = list(model.named_parameters(remove_duplicate=False))
            except TypeError:
                parameters = list(model.named_parameters())
            by_param = {}
            for name, param in parameters:
                by_param.setdefault(id(param), set()).add(name)
            if not names.issubset({name for name, _ in parameters}):
                return result
            optimizers = optimizers if isinstance(optimizers, (tuple, list)) else (optimizers,)
            for optimizer in optimizers:
                optimizer = getattr(optimizer, "optimizer", optimizer)
                for group in optimizer.param_groups:
                    for param in group["params"]:
                        aliases = by_param.get(id(param))
                        if aliases and aliases.isdisjoint(names):
                            optimizer.state.pop(param, None)
            return result

        dcp.load = load
        state_dict_api.set_optimizer_state_dict = set_optimizer_state_dict
        try:
            yield
        finally:
            if state_dict_api.set_optimizer_state_dict is set_optimizer_state_dict:
                state_dict_api.set_optimizer_state_dict = original_set
            if dcp.load is load:
                dcp.load = original_load


def save_trainable_lora_state(accelerator, models, weights, output_dir):
    """Save exact trainable state if a custom hook removed the native model."""
    if not accelerator.is_main_process or weights:
        return
    path = Path(output_dir)
    adapter_export = any(
        "lora" in item.name.lower() or item.name.lower().startswith("pdd")
        for item in path.rglob("*.safetensors")
    )
    if not adapter_export:
        return

    import torch
    from safetensors.torch import save_file

    for index, model in enumerate(models):
        model = accelerator.unwrap_model(model)
        parameters = {
            name: parameter.detach().cpu().contiguous().clone()
            for name, parameter in model.named_parameters(remove_duplicate=False)
            if parameter.requires_grad
        }
        state_keys = set(model.state_dict())
        buffers = {
            name: buffer.detach().cpu().contiguous().clone()
            for name, buffer in model.named_buffers(remove_duplicate=False)
            if name in state_keys
        }
        state = {**parameters, **buffers}
        # Reuse the exported adapter only when it losslessly represents every
        # trainable parameter and persistent buffer. Otherwise keep the exact
        # training sidecar, including for unsupported adapter variants.
        if state and len(models) == 1:
            try:
                exported = legacy_trainable_lora_state(model, path)
                if exported is not None and state.keys() <= exported.keys() and all(
                    value.dtype == exported[name].dtype and torch.equal(value, exported[name])
                    for name, value in state.items()
                ):
                    continue
            except (OSError, ValueError, RuntimeError, KeyError):
                pass
        if state:
            save_file(
                state,
                str(path / f"training_trainable_model_{index}.safetensors"),
                metadata={"format": "pt"},
            )


def legacy_trainable_lora_state(model, path):
    # Older custom hooks only exported inference-format LoRA weights. Recover
    # them when all trainable parameters can be matched without ambiguity.
    from safetensors.torch import load_file

    export = next((path / name for name in ("lora_diffusion_pytorch_model.safetensors",
                   "pdd_live.safetensors", "pdd.safetensors") if (path / name).is_file()), None)
    if export is None:
        return None
    source = load_file(str(export), device="cpu")
    parameters = dict(model.named_parameters(remove_duplicate=False))
    expected = {name: value for name, value in parameters.items() if value.requires_grad}
    if not expected:
        return None
    result, used = {}, set()

    def matches(name, value):
        names = {name, name.replace("network.", ""), name.replace(".default.", ".")}
        if ".lora_adapter." in name:
            prefix, suffix = name.split(".lora_adapter.", 1)
            suffix = prefix.replace(".", "_") + "." + suffix
            names.update(("lora_unet_" + suffix, "lora_unet__" + suffix))
        return [key for key in names if key in source and source[key].shape == value.shape]

    for name, value in expected.items():
        keys = matches(name, value)
        if len(keys) != 1 or keys[0] in used:
            return None
        used.add(keys[0])
        result[name] = source[keys[0]]
    # Restore matching persistent adapter buffers, such as the LoRA alpha.
    state_keys = set(model.state_dict())
    for name, value in model.named_buffers(remove_duplicate=False):
        if name not in state_keys:
            continue
        keys = matches(name, value)
        if len(keys) == 1 and keys[0] not in used:
            result[name] = source[keys[0]]
            used.add(keys[0])
    return result


def load_trainable_lora_state(accelerator, models, input_dir):
    """Restore compact training state when no native model state was saved."""
    from safetensors.torch import load_file

    path = Path(input_dir)
    for index in range(len(models) - 1, -1, -1):
        suffix = "" if index == 0 else f"_{index}"
        native_exists = any(
            (path / filename).is_file()
            for filename in (f"model{suffix}.safetensors", f"pytorch_model{suffix}.bin")
        )
        original_index = next(
            (position for position, model in enumerate(accelerator._models) if model is models[index]),
            index,
        )
        state_file = path / f"training_trainable_model_{original_index}.safetensors"
        if native_exists:
            continue
        model = accelerator.unwrap_model(models[index])
        if state_file.is_file():
            state = load_file(str(state_file), device="cpu")
        elif len(models) == 1:
            state = legacy_trainable_lora_state(model, path)
            if state is None:
                continue
        else:
            continue
        expected = {
            name for name, parameter in model.named_parameters(remove_duplicate=False)
            if parameter.requires_grad
        }
        if not expected.issubset(state):
            raise RuntimeError("Training checkpoint is missing trainable model parameters.")
        result = model.load_state_dict(state, strict=False)
        if result.unexpected_keys:
            raise RuntimeError(f"Unexpected trainable model keys: {result.unexpected_keys}")
        models.pop(index)


def defer_checkpoint_removal(accelerator, path):
    # All ranks may discover the same old checkpoint. Only the main rank owns
    # its deletion; it is not removed until a later save succeeds everywhere.
    save_on_each_node = getattr(accelerator.project_configuration, "save_on_each_node", False)
    writer = accelerator.is_local_main_process if save_on_each_node else accelerator.is_main_process
    if not writer:
        return
    path = Path(path)
    try:
        info = path.lstat()
    except FileNotFoundError:
        return
    pending = accelerator.__dict__.setdefault("videox_checkpoint_removals", {})
    pending[str(path)] = (info.st_dev, info.st_ino)


def finish_checkpoint_removals(accelerator, saved_path=None):
    import logging
    import shutil

    if saved_path is not None:
        finish_native_group(accelerator, saved_path)
    if getattr(accelerator.distributed_type, "name", "") in ("FSDP", "DEEPSPEED"):
        # Native distributed saves require all ranks. Wait for rank-local RNG
        # and other files too, before deleting a previously usable checkpoint.
        accelerator.wait_for_everyone()
    accelerator.__dict__.pop("videox_checkpoint_grouped", None)
    pending = accelerator.__dict__.get("videox_checkpoint_removals", {})
    destination = os.path.abspath(os.fspath(saved_path)) if saved_path is not None else None
    save_on_each_node = getattr(accelerator.project_configuration, "save_on_each_node", False)
    for name, identity in list(pending.items()):
        lock_fd = None
        try:
            if destination and os.path.commonpath((os.path.abspath(name), destination)) == os.path.abspath(name):
                pending.pop(name, None)
                continue
            if save_on_each_node:
                # Local main ranks on different nodes may share this parent.
                # Lock the existing directory, so no persistent lock file is needed.
                import fcntl
                lock_fd = os.open(os.path.dirname(os.path.abspath(name)), os.O_RDONLY)
                fcntl.flock(lock_fd, fcntl.LOCK_EX)
            info = os.lstat(name)
            if (info.st_dev, info.st_ino) != identity:
                logging.getLogger(__name__).warning("Checkpoint changed before cleanup; keeping %s", name)
                pending.pop(name, None)
                continue
            shutil.rmtree(name)
            pending.pop(name, None)
        except FileNotFoundError:
            pending.pop(name, None)
        except OSError as exc:
            logging.getLogger(__name__).warning("Checkpoint cleanup failed for %s: %s", name, exc)
        finally:
            if lock_fd is not None:
                os.close(lock_fd)


def register_ema_checkpoint(accelerator, ema, prefix="training_ema"):
    # FSDP/ZeRO EMA tensors are rank-local; each participating rank saves its
    # own state. DDP saves on the main rank and other ranks load that copy.
    import torch

    status = {"loaded": False}

    def save_ema(models, weights, output_dir):
        path = Path(output_dir) / f"{prefix}_{accelerator.process_index}.pt"
        torch.save(ema.state_dict(), path)

    def load_ema(models, input_dir):
        status["loaded"] = False
        path = Path(input_dir) / f"{prefix}_{accelerator.process_index}.pt"
        mode = getattr(accelerator.distributed_type, "name", "")
        if not path.is_file() and mode in ("NO", "MULTI_GPU", "MULTI_CPU"):
            if getattr(accelerator.project_configuration, "save_on_each_node", False):
                rank = accelerator.process_index - accelerator.local_process_index
            else:
                rank = 0
            path = Path(input_dir) / f"{prefix}_{rank}.pt"
        if path.is_file():
            # Distributed CPU workers can report cpu:0, which torch.load cannot restore.
            device = accelerator.device
            map_location = "cpu" if isinstance(device, torch.device) and device.type == "cpu" else device
            ema.load_state_dict(torch.load(path, map_location=map_location, weights_only=False))
            status["loaded"] = True

    accelerator.register_save_state_pre_hook(save_ema)
    accelerator.register_load_state_pre_hook(load_ema)
    return status


# Trainer hooks for models, adapters, EMA and sampler progress.
def _save_peft(path, compatible_path, state, alpha, *, compatible_metadata=None):
    from .lora_utils import convert_peft_lora_to_kohya_lora

    metadata = {"format": "pt", "peft_lora_alpha": str(alpha)}
    save_lora_weights(path, state, metadata=metadata)
    compatible = convert_peft_lora_to_kohya_lora(state, alpha=alpha)
    save_lora_weights(compatible_path, compatible, metadata=compatible_metadata or metadata)


def _export_lora(accelerator, args, model, path, weight_dtype):
    model = accelerator.unwrap_model(model)
    if getattr(args, "use_peft_lora", False):
        from peft import get_peft_model_state_dict

        _save_peft(f"{path}.safetensors", f"{path}-compatible_with_comfyui.safetensors",
                   get_peft_model_state_dict(model), args.network_alpha)
    else:
        model.save_weights(f"{path}.safetensors", weight_dtype, None)


def save_peft_adapter(directory, state, alpha, *, ema=False):
    """Write a PEFT adapter and its ComfyUI counterpart with the legacy filenames."""
    name = "lora_diffusion_pytorch_model_ema" if ema else "lora_diffusion_pytorch_model"
    path = Path(directory) / name
    _save_peft(f"{path}.safetensors", f"{path}_compatible_with_comfyui.safetensors",
               state, alpha, compatible_metadata={"format": "pt"})


def _save_adapter_state(accelerator, args, model, state, directory, *, ema=False):
    name = "lora_diffusion_pytorch_model_ema" if ema else "lora_diffusion_pytorch_model"
    path = directory / f"{name}.safetensors"
    if getattr(args, "use_peft_lora", False):
        from peft import get_peft_model_state_dict

        adapter = get_peft_model_state_dict(accelerator.unwrap_model(model), state)
        compatible_path = directory / f"{name}_compatible_with_comfyui.safetensors"
    else:
        adapter = {k.replace("network.", ""): v for k, v in state.items() if "network" in k}
    adapter = {k: v.float() if v.is_floating_point() else v for k, v in adapter.items()}
    if getattr(args, "use_peft_lora", False):
        _save_peft(path, compatible_path, adapter, args.network_alpha)
    else:
        save_lora_weights(path, adapter, metadata={"format": "pt"})


def load_ema_checkpoint(ema_model, model_cls, directory, *, subfolder="transformer_ema", **kwargs):
    """Restore Diffusers EMA tensors and decay schedule from the same export."""
    # save_pretrained stores optimization_step and decay settings in config.json.
    # load_config's unused kwargs do not include these saved fields.
    config = model_cls.load_config(os.path.join(directory, subfolder))
    state = {k: config[k] for k in ema_model.state_dict() if k != "shadow_params" and k in config}
    loaded = model_cls.from_pretrained(directory, subfolder=subfolder, **kwargs)
    state["shadow_params"] = [parameter.detach() for parameter in loaded.parameters()]
    ema_model.load_state_dict(state)


def _save_sharded_model(owner, model, directory, weight_dtype, *, save_config):
    from safetensors.torch import save_file

    if save_config and getattr(owner, "is_fsdp2", False):
        from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict

        state = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    else:
        state = owner.get_state_dict(model, unwrap=True)
    if not owner.is_main_process:
        return

    model = owner.unwrap_model(model)
    keep_fp32 = (getattr(model, "_keep_in_fp32_modules", None) or ()) if save_config else ()
    for name, tensor in state.items():
        fp32 = name.startswith("gan_head.") or any(pattern in name for pattern in keep_fp32)
        state[name] = tensor.to(dtype=torch.float32 if fp32 else weight_dtype)
    directory.mkdir(parents=True, exist_ok=True)
    save_file(state, directory / "diffusion_pytorch_model.safetensors", metadata={"format": "pt"})
    if save_config:
        model.save_config(directory)


def _save_model(owner, model, directory):
    model = owner.unwrap_model(model)
    if hasattr(model, "gan_head"):
        # The extra discriminator head is not part of the base model config.
        from safetensors.torch import save_file

        model.save_config(directory)
        save_file(model.state_dict(), directory / "diffusion_pytorch_model.safetensors", metadata={"format": "pt"})
    else:
        model.save_pretrained(directory)


def _load_model(owner, models, directory, model_cls, subfolder, load_kwargs):
    while models:
        model = owner.unwrap_model(models.pop())
        if hasattr(model, "gan_head"):
            from safetensors.torch import load_file

            model.load_state_dict(load_file(os.path.join(directory, subfolder, "diffusion_pytorch_model.safetensors")))
            continue
        kwargs = {"low_cpu_mem_usage": True} if load_kwargs is None else load_kwargs
        if callable(kwargs):
            kwargs = kwargs(model)
        loaded = model_cls.from_pretrained(directory, subfolder=subfolder, **kwargs)
        model.register_to_config(**loaded.config)
        model.load_state_dict(loaded.state_dict())
        del loaded


def register_ema_hooks(
    accelerator, ema_model, *, model_cls=None, subfolder="transformer_ema", load_kwargs=None, optional=False,
):
    """Checkpoint the generator EMA on its own accelerator, never on the critic."""
    if ema_model is None or version.parse(accelerate.__version__) < version.parse("0.16.0"):
        return
    from .fsdp_ema import FSDPEMA, LORAFSDPEMA

    def save_ema(models, weights, output_dir):
        if isinstance(ema_model, LORAFSDPEMA):
            ema_model.save_shards(output_dir, accelerator.process_index)
        elif isinstance(ema_model, FSDPEMA) or accelerator.is_main_process:
            ema_model.save_pretrained(os.path.join(output_dir, subfolder))

    def load_ema(models, input_dir):
        path = os.path.join(input_dir, subfolder)
        if isinstance(ema_model, LORAFSDPEMA):
            rank = accelerator.process_index
            ema_model.reset_after_resume = False
            if not ema_model.load_shards(input_dir, rank):
                if optional and not any(Path(input_dir).glob("lora_ema_shadow.rank*.pt")):
                    # Legacy adapter checkpoints have no shadow. Reset after Accelerate restores the model.
                    ema_model.reset_after_resume = True
                    return
                raise FileNotFoundError(f"Missing LoRA EMA shard for rank {rank} in {input_dir}.")
        elif isinstance(ema_model, FSDPEMA):
            ema_model.load_pretrained(path)
        elif not optional or os.path.isdir(path):
            kwargs = {"low_cpu_mem_usage": True} if load_kwargs is None else load_kwargs
            load_ema_checkpoint(ema_model, model_cls, input_dir, subfolder=subfolder, **kwargs)
            ema_model.to(accelerator.device)

    accelerator.register_save_state_pre_hook(save_ema)
    accelerator.register_load_state_pre_hook(load_ema)


def _read_sampler_progress(directory, extra=None):
    path = Path(directory) / "sampler_pos_start.pkl"
    if path.is_file():
        with path.open("rb") as f:
            progress = pickle.load(f)
            if extra is not None:
                try:
                    extra.update(pickle.load(f))
                except EOFError:
                    pass  # Legacy sampler files only contain the first record.
            return progress
    path = path.with_suffix(".json")
    if path.is_file():
        with path.open(encoding="utf-8") as f:
            return json.load(f)


def register_checkpoint_hooks(
    accelerator, args, *, sampler=None, get_epoch=None, sharded=False, weight_dtype=None,
    model_cls=None, ema_model=None, ema_kwargs=None, is_lora=False, fake_score=None,
    subfolder="transformer", save_config=False, load_kwargs=None, get_progress=None,
    save_model_fn=None, load_model_fn=None, get_train_generator=None,
    get_state_dict_fn=None, save_adapter_fn=None,
):
    """Share model export and sampler progress across Accelerate trainers.

    A custom callback has the Accelerate pre-hook signature. It owns only the
    model format and the corresponding models/weights entries. For trainers
    that construct their sampler later, sampler can be a zero-argument getter.
    """
    if version.parse(accelerate.__version__) < version.parse("0.16.0"):
        return
    if not is_lora and model_cls is None and save_model_fn is None:
        raise ValueError("Full-model checkpoints require model_cls or save_model_fn")

    def save_model_hook(owner, models, weights, output_dir):
        directory = Path(output_dir)
        if get_train_generator is not None:
            checkpoint_phase(lambda: save_training_generator_state(
                directory / f"train_generator_state_{owner.process_index}.pt", get_train_generator(), args.seed,
            ))
        if save_model_fn is not None:
            save_model_fn(models, weights, output_dir)
        elif is_lora:
            model = models[-1]
            state = get_state_dict_fn(model) if get_state_dict_fn else owner.get_state_dict(model, unwrap=True)
            if owner.is_main_process:
                if save_adapter_fn is not None:
                    save_adapter_fn(model, state, directory)
                else:
                    _save_adapter_state(owner, args, model, state, directory)
                if not sharded and not args.use_deepspeed:
                    weights.clear()
            if ema_model is not None and owner is accelerator:
                # Gather on every rank, then restore the live parameters before saving optimizer state.
                with ema_model.average_parameters():
                    ema_state = owner.get_state_dict(model, unwrap=True)
                    if owner.is_main_process:
                        _save_adapter_state(owner, args, model, ema_state, directory, ema=True)
        elif sharded:
            _save_sharded_model(owner, models[-1], directory / subfolder if save_config else directory,
                                weight_dtype, save_config=save_config)
        elif owner.is_main_process:
            _save_model(owner, models[0], directory / subfolder)
            if not args.use_deepspeed and weights:
                weights.pop()

        if owner.is_main_process and (get_progress is not None or get_epoch is not None):
            if get_progress is None:
                current = sampler() if callable(sampler) else sampler
                position, epoch, extra = current._pos_start, get_epoch(), None
            else:
                position, epoch, extra = get_progress()
            with (directory / "sampler_pos_start.pkl").open("wb") as f:
                pickle.dump([position, epoch], f)
                if extra is not None:
                    pickle.dump(extra, f)

    def load_model_hook(owner, models, input_dir):
        if load_model_fn is not None:
            load_model_fn(models, input_dir)
        elif not sharded and not is_lora and model_cls is not None:
            _load_model(owner, models, input_dir, model_cls, subfolder, load_kwargs)

        if sampler is not None:
            progress = _read_sampler_progress(input_dir)
            if progress is not None:
                current = sampler() if callable(sampler) else sampler
                prefetch = args.dataloader_num_workers * owner.num_processes * 2
                current._pos_start = max(progress[0] - prefetch, 0)

    for owner in (accelerator, fake_score):
        if owner is not None:
            owner.register_save_state_pre_hook(functools.partial(save_model_hook, owner))
            owner.register_load_state_pre_hook(functools.partial(load_model_hook, owner))

    if ema_model is not None:
        register_ema_hooks(
            accelerator, ema_model, model_cls=model_cls, subfolder=f"{subfolder}_ema",
            load_kwargs={"low_cpu_mem_usage": True, **(ema_kwargs or {})}, optional=is_lora,
        )


def register_reward_lora_hooks(accelerator, args, *, get_network, save_weights_only=False):
    """Reward trainers persist a native LoRA alongside the Accelerate state."""
    def save_adapter(models, weights, output_dir):
        if accelerator.is_main_process:
            path = os.path.join(output_dir, "lora_diffusion_pytorch_model.safetensors")
            accelerator.unwrap_model(models[-1]).save_weights(path, torch.float32, None)
            if save_weights_only and not args.use_deepspeed:
                weights.clear()

    def load_adapter(models, input_dir):
        from safetensors.torch import load_file

        state = load_file(os.path.join(input_dir, "lora_diffusion_pytorch_model.safetensors"))
        accelerator.unwrap_model(get_network()).load_state_dict(state, strict=False)

    register_checkpoint_hooks(accelerator, args, save_model_fn=save_adapter, load_model_fn=load_adapter)


def defer_checkpoint_cleanup(accelerator, args, *, exclude=None, require_fake_score=False):
    """Queue only numbered training directories. Publish the new state before removal."""
    limit = args.checkpoints_total_limit
    if limit is None:
        return
    if limit < 1:
        raise ValueError("checkpoints_total_limit must be at least 1")
    exclude = Path(exclude) if exclude is not None else None
    checkpoints = []
    for step, path in _numbered_training_directories(Path(args.output_dir)):
        if path == exclude:
            continue
        if require_fake_score and not (path / "fake_score").is_dir():
            continue
        checkpoints.append((step, path))
    for _, path in sorted(checkpoints)[:max(0, len(checkpoints) - limit + 1)]:
        accelerator.defer_checkpoint_removal(path)


def save_checkpoint(
    accelerator, args, global_step, *, fake_score=None, lora_model=None,
    fake_lora_model=None, weight_dtype=None, lora_ema=None,
):
    """Save a standalone adapter or a resumable training state, including the DMD critic."""
    path = os.path.join(args.output_dir, f"checkpoint-{global_step}")
    if lora_model is not None and not args.save_state:
        os.makedirs(args.output_dir, exist_ok=True)
        _export_lora(accelerator, args, lora_model, path, weight_dtype)
        if lora_ema is not None:
            with lora_ema.average_parameters():
                _export_lora(accelerator, args, lora_model, f"{path}-ema", weight_dtype)
        if fake_score is not None:
            _export_lora(fake_score, args, fake_lora_model, f"{path}-fake_score", weight_dtype)
        return f"{path}.safetensors"

    if fake_score is None:
        accelerator.save_state(path)
    else:
        # Use the existing transactional save path and its LoRA/optimizer hooks.
        accelerator.videox_checkpoint_grouped = True
        try:
            accelerator.save_state(path)
            fake_score.save_state(os.path.join(path, "fake_score"))
            accelerator.finish_checkpoint_removals(path)
        except BaseException:
            accelerator.abort_checkpoint_group(path)
            accelerator.__dict__.pop("videox_checkpoint_grouped", None)
            raise
    return path


def resume_from_checkpoint(
    accelerator, args, num_update_steps_per_epoch, *, fake_score=None, sampler_progress=None, load_state_fn=None,
):
    """Restore a state directory and return (global_step, first_epoch)."""
    value = args.resume_from_checkpoint
    if not value:
        return 0, 0
    if value == "latest":
        accelerator.recover_checkpoint_directories(args.output_dir)
    step, path = resolve_resume_checkpoint(value, args.output_dir, save_state=True)
    if path is None:
        accelerator.print(f"No training checkpoint in {args.output_dir}. Starting a new training run.")
        args.resume_from_checkpoint = None
        return 0, 0

    critic_path = os.path.join(path, "fake_score")
    if fake_score is not None and not os.path.isdir(critic_path):
        raise FileNotFoundError(f"Missing DMD critic checkpoint: {critic_path}")
    progress = _read_sampler_progress(path, sampler_progress)
    first_epoch = progress[1] if progress is not None else step // num_update_steps_per_epoch
    accelerator.print(f"Resuming from checkpoint {path}")
    if load_state_fn is None:
        accelerator.load_state(path)
    else:
        load_state_fn(path)
    if fake_score is not None:
        fake_score.load_state(critic_path)
    return step, first_epoch


def resume_with_generator(accelerator, args, dataloader, sampler, generator, num_update_steps_per_epoch):
    """Resume a deterministic image dataloader and its independent training-noise generator."""
    if not args.resume_from_checkpoint:
        return 0, 0, 0
    if args.resume_from_checkpoint == "latest":
        accelerator.recover_checkpoint_directories(args.output_dir)
    step, path = resolve_resume_checkpoint(args.resume_from_checkpoint, args.output_dir, save_state=True)
    if path is None:
        accelerator.print("No training checkpoint found. Starting a new run.")
        args.resume_from_checkpoint = None
        return 0, 0, 0
    epoch, updates = divmod(step, num_update_steps_per_epoch)
    batches = updates * args.gradient_accumulation_steps
    if batches >= len(dataloader):
        raise ValueError("Resume batch offset is inconsistent with the current dataloader.")
    accelerator.print(f"Resuming from {path} at epoch {epoch}, skipping {batches} batches.")
    accelerator.load_state(path)
    sampler._pos_start = 0
    generator_path = Path(path) / f"train_generator_state_{accelerator.process_index}.pt"
    if generator_path.is_file():
        generator.set_state(load_training_generator_state(generator_path)["noise_rng_state"])
    else:
        seed = int(args.seed if args.seed is not None else generator.initial_seed())
        generator.manual_seed((seed + 10_000_019 * step + accelerator.process_index) % (2**63))
        accelerator.print("Checkpoint lacks the training-noise RNG. Using a fresh rank-specific stream.")
    return step, epoch, batches


def install_checkpoint_hooks():
    """Attach the shared checkpoint lifecycle once per Accelerator class."""
    from accelerate import Accelerator

    if getattr(Accelerator.save_state, "videox_checkpoint_hooks", False):
        return

    current_save, current_load = Accelerator.save_state, Accelerator.load_state

    @functools.wraps(current_save)
    def save_state(accelerator, *args, **kwargs):
        from .. import _accelerate_patch_requested
        mode = getattr(accelerator.distributed_type, "name", "")
        handle = None
        if _accelerate_patch_requested() and mode in ("NO", "MULTI_GPU", "MULTI_CPU"):
            handle = accelerator.register_save_state_pre_hook(
                functools.partial(save_trainable_lora_state, accelerator)
            )
        try:
            result = current_save(accelerator, *args, **kwargs)
        finally:
            if handle is not None:
                handle.remove()
        destination = result if isinstance(result, (str, os.PathLike)) else kwargs.get("output_dir", args[0] if args else None)
        if not accelerator.__dict__.get("videox_checkpoint_grouped", False) and _native_group_for(destination) is None:
            finish_checkpoint_removals(accelerator, destination)
        return result

    @functools.wraps(current_load)
    def load_state(accelerator, *args, **kwargs):
        from .. import _accelerate_patch_requested
        if not _accelerate_patch_requested():
            return current_load(accelerator, *args, **kwargs)
        if getattr(accelerator.distributed_type, "name", "") == "FSDP":
            from .. import _accelerate_patch_disabled_owners
            if accelerator not in _accelerate_patch_disabled_owners:
                with allow_missing_fsdp2_optimizer_states(accelerator):
                    return current_load(accelerator, *args, **kwargs)
            return current_load(accelerator, *args, **kwargs)
        if getattr(accelerator.distributed_type, "name", "") not in ("NO", "MULTI_GPU", "MULTI_CPU"):
            return current_load(accelerator, *args, **kwargs)
        handle = accelerator.register_load_state_pre_hook(
            functools.partial(load_trainable_lora_state, accelerator)
        )
        try:
            return current_load(accelerator, *args, **kwargs)
        finally:
            handle.remove()

    save_state.videox_checkpoint_hooks = True
    Accelerator.get_lora_state_dict = get_lora_state_dict
    Accelerator.checkpoint_staging_path = checkpoint_staging_path
    Accelerator.begin_checkpoint_group = begin_checkpoint_group
    Accelerator.abort_checkpoint_group = abort_checkpoint_group
    Accelerator.recover_checkpoint_directories = recover_checkpoint_directories
    Accelerator.defer_checkpoint_removal = defer_checkpoint_removal
    Accelerator.finish_checkpoint_removals = finish_checkpoint_removals
    Accelerator.register_ema_checkpoint = register_ema_checkpoint
    Accelerator.save_state = save_state
    Accelerator.load_state = load_state
