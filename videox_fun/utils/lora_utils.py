# LoRA network module
# reference:
# https://github.com/microsoft/LoRA/blob/main/loralib/layers.py
# https://github.com/cloneofsimo/lora/blob/master/lora_diffusion/lora.py
# https://github.com/bmaltais/kohya_ss

import hashlib
import json
import math
import os
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from io import BytesIO
from typing import Any, Dict, List, Mapping, Optional, Tuple, Type, Union

import safetensors.torch
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from diffusers.models.lora import LoRACompatibleConv, LoRACompatibleLinear
from safetensors.torch import load_file
from transformers import T5EncoderModel

from videox_fun.utils.fp4_optimization import (float4_dequantize_linear,
                                               float4_quantize_linear)
from videox_fun.utils.fp8_optimization import (float8_dequantize_linear,
                                               float8_quantize_linear)
from videox_fun.utils.group_offload import (_get_top_level_group_offload_hook,
                                            _is_group_offload_enabled,
                                            register_auto_device_hook,
                                            safe_enable_group_offload,
                                            safe_remove_group_offloading)


class LoRALinear(nn.Module):
    """A frozen linear layer with an in-tree adapter and FP32 master weights."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        if rank <= 0:
            raise ValueError("LoRA rank must be positive")
        self.base = base.requires_grad_(False)
        self.scaling = alpha / rank
        self.enabled = True
        self.lora_down = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device, dtype=torch.float32))
        self.lora_up = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_down, a=math.sqrt(5))

    # Models may read `linear.weight.dtype` off their projections to align activations with a mixed-precision
    # checkpoint (MiniMax-H3 does), so the wrapper has to present the wrapped layer's own tensors under the usual
    # names.
    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight

    @property
    def bias(self) -> Optional[torch.Tensor]:
        return self.base.bias

    @property
    def in_features(self) -> int:
        return self.base.in_features

    @property
    def out_features(self) -> int:
        return self.base.out_features

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        out = self.base(hidden_states)
        if not self.enabled:
            return out
        update = F.linear(
            F.linear(hidden_states, self.lora_down.to(hidden_states.dtype)),
            self.lora_up.to(hidden_states.dtype),
        )
        return out + self.scaling * update.to(out.dtype)


def inject_lora(module, target_names, rank, alpha, *, exclude=()):
    """Attach linear adapters by qualified name suffix, before sharding or quantization."""
    if isinstance(target_names, str):
        target_names = target_names.split(",")
    targets = tuple(name.strip() for name in target_names if name.strip())
    if not targets:
        raise ValueError("LoRA needs at least one target name")

    layers = []
    for name, layer in module.named_modules():
        if isinstance(layer, LoRALinear):
            raise ValueError(f"LoRA already attached to {name}")
        if name and isinstance(layer, nn.Linear) and name not in exclude and name.endswith(targets):
            layers.append((name, layer))
    if not layers:
        raise ValueError(f"No linear layer matches {targets}")

    for name, layer in layers:
        parent, _, key = name.rpartition(".")
        setattr(module.get_submodule(parent), key, LoRALinear(layer, rank, alpha))
    return len(layers)


@torch.no_grad()
def merge_lora_layers(module):
    """Fold in-tree adapters into the frozen model for student-only inference."""
    adapters = [(name, layer) for name, layer in module.named_modules() if isinstance(layer, LoRALinear)]
    for name, layer in adapters:
        if not layer.enabled or layer.base.weight.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError(f"Merge {name} before disabling adapters or quantizing the base")

    for name, layer in adapters:
        weight = layer.base.weight
        delta = layer.lora_up.float() @ layer.lora_down.float()
        weight.copy_(weight.float() + layer.scaling * delta.to(weight.device))
        parent, _, key = name.rpartition(".")
        setattr(module.get_submodule(parent), key, layer.base)
    if adapters:
        module._lora_merged = True
    return len(adapters)


@contextmanager
def disable_lora(model):
    """Temporarily bypass native linear and Kohya adapters, preserving their previous state."""
    adapters = {}
    for module in model.modules():
        # apply_to can keep a Kohya adapter outside the transformer's module tree.
        adapter = getattr(module.forward, "__self__", None)
        if isinstance(module, (LoRALinear, LoRAModule)):
            adapter = module
        if isinstance(adapter, (LoRALinear, LoRAModule)):
            adapters[adapter] = getattr(adapter, "enabled", True)

    try:
        for adapter in adapters:
            adapter.enabled = False
        yield model
    finally:
        for adapter, enabled in adapters.items():
            adapter.enabled = enabled


class LoRAModule(torch.nn.Module):
    """
    replaces forward method of the original Linear, instead of replacing the original Linear module.
    """

    def __init__(
        self,
        lora_name,
        org_module: torch.nn.Module,
        multiplier=1.0,
        lora_dim=4,
        alpha=1,
        dropout=None,
        rank_dropout=None,
        module_dropout=None,
    ):
        """if alpha == 0 or None, alpha is rank (no scaling)."""
        super().__init__()
        self.lora_name = lora_name

        if org_module.__class__.__name__ == "Conv2d":
            in_dim = org_module.in_channels
            out_dim = org_module.out_channels
        elif org_module.__class__.__name__ == "Conv3d":
            in_dim = org_module.in_channels
            out_dim = org_module.out_channels
        else:
            in_dim = org_module.in_features
            out_dim = org_module.out_features

        self.lora_dim = lora_dim
        if org_module.__class__.__name__ == "Conv2d":
            kernel_size = org_module.kernel_size
            stride = org_module.stride
            padding = org_module.padding
            self.lora_down = torch.nn.Conv2d(in_dim, self.lora_dim, kernel_size, stride, padding, bias=False)
            self.lora_up = torch.nn.Conv2d(self.lora_dim, out_dim, (1, 1), (1, 1), bias=False)
        elif org_module.__class__.__name__ == "Conv3d":
            kernel_size = org_module.kernel_size
            stride = org_module.stride
            padding = org_module.padding
            self.lora_down = torch.nn.Conv3d(in_dim, self.lora_dim, kernel_size, stride, padding, bias=False)
            self.lora_up = torch.nn.Conv3d(self.lora_dim, out_dim, (1, 1, 1), (1, 1, 1), bias=False)
        else:
            self.lora_down = torch.nn.Linear(in_dim, self.lora_dim, bias=False)
            self.lora_up = torch.nn.Linear(self.lora_dim, out_dim, bias=False)

        if type(alpha) == torch.Tensor:
            alpha = alpha.detach().float().numpy()  # without casting, bf16 causes error
        alpha = self.lora_dim if alpha is None or alpha == 0 else alpha
        self.scale = alpha / self.lora_dim
        self.register_buffer("alpha", torch.tensor(alpha))

        # same as microsoft's
        torch.nn.init.kaiming_uniform_(self.lora_down.weight, a=math.sqrt(5))
        torch.nn.init.zeros_(self.lora_up.weight)

        self.multiplier = multiplier
        self.enabled = True
        self.org_module = org_module  # remove in applying
        self.dropout = dropout
        self.rank_dropout = rank_dropout
        self.module_dropout = module_dropout

    def apply_to(self):
        self.org_forward = self.org_module.forward
        self.org_module.forward = self.forward
        del self.org_module

    def forward(self, x, *args, **kwargs):
        weight_dtype = x.dtype
        org_forwarded = self.org_forward(x)
        if not getattr(self, "enabled", True):
            return org_forwarded

        # module dropout
        if self.module_dropout is not None and self.training:
            if torch.rand(1) < self.module_dropout:
                return org_forwarded

        lx = self.lora_down(x.to(self.lora_down.weight.dtype))

        # normal dropout
        if self.dropout is not None and self.training:
            lx = torch.nn.functional.dropout(lx, p=self.dropout)

        # rank dropout
        if self.rank_dropout is not None and self.training:
            mask = torch.rand((lx.size(0), self.lora_dim), device=lx.device) > self.rank_dropout
            if len(lx.size()) == 3:
                mask = mask.unsqueeze(1)  # for Text Encoder
            elif len(lx.size()) == 4:
                mask = mask.unsqueeze(-1).unsqueeze(-1)  # for Conv2d
            elif len(lx.size()) == 5:
                mask = mask.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)  # for Conv3d
            lx = lx * mask

            # scaling for rank dropout: treat as if the rank is changed
            scale = self.scale * (1.0 / (1.0 - self.rank_dropout))  # redundant for readability
        else:
            scale = self.scale

        lx = self.lora_up(lx)

        # Fused `out = org + alpha * lx`: the unfused `org + lx * multiplier * scale` materializes one extra
        # full-size transient (`lx * multiplier * scale`) on top of the result. When dtypes already match we go one
        # step further and add in place (mirroring peft's `result += ...`), keeping only two full-size tensors
        # alive per LoRA'ed layer — the wide feed-forward projections are the activation peak of LoRA training.
        # `org_forwarded` is the base layer's freshly produced output with no other consumer, so the in-place add
        # is autograd-safe. The `.to(weight_dtype)` fallback keeps mixed-dtype setups (fp32 LoRA weights over bf16
        # activations) correct.
        alpha = self.multiplier * scale
        if org_forwarded.dtype != weight_dtype or lx.dtype != weight_dtype:
            return org_forwarded.to(weight_dtype) + lx.to(weight_dtype) * alpha
        return org_forwarded.add_(lx, alpha=alpha)

def addnet_hash_legacy(b):
    """Old model hash used by sd-webui-additional-networks for .safetensors format files"""
    m = hashlib.sha256()

    b.seek(0x100000)
    m.update(b.read(0x10000))
    return m.hexdigest()[0:8]

def addnet_hash_safetensors(b):
    """New model hash used by sd-webui-additional-networks for .safetensors format files"""
    hash_sha256 = hashlib.sha256()
    blksize = 1024 * 1024

    b.seek(0)
    header = b.read(8)
    n = int.from_bytes(header, "little")

    offset = n + 8
    b.seek(offset)
    for chunk in iter(lambda: b.read(blksize), b""):
        hash_sha256.update(chunk)

    return hash_sha256.hexdigest()

def precalculate_safetensors_hashes(tensors, metadata):
    """Precalculate the model hashes needed by sd-webui-additional-networks to
    save time on indexing the model later."""

    # Because writing user metadata to the file can change the result of
    # sd_models.model_hash(), only retain the training metadata for purposes of
    # calculating the hash, as they are meant to be immutable
    metadata = {k: v for k, v in metadata.items() if k.startswith("ss_")}

    bytes = safetensors.torch.save(tensors, metadata)
    b = BytesIO(bytes)

    model_hash = addnet_hash_safetensors(b)
    legacy_hash = addnet_hash_legacy(b)
    return model_hash, legacy_hash

class LoRANetwork(torch.nn.Module):
    TRANSFORMER_TARGET_REPLACE_MODULE = [
        "CogVideoXTransformer3DModel", "WanTransformer3DModel", \
        "Wan2_2Transformer3DModel", "FluxTransformer2DModel", "QwenImageTransformer2DModel", \
        "Wan2_2Transformer3DModel_Animate", "Wan2_2Transformer3DModel_S2V", "FantasyTalkingTransformer3DModel", \
        "HunyuanVideoTransformer3DModel", "Flux2Transformer2DModel", "ZImageTransformer2DModel", \
        "LongCatVideoTransformer3DModel", "LongCatVideoAvatarTransformer3DModel", "TurboWanTransformer3DModel", \
        "LTX2VideoTransformer3DModel", "InfiniteTalkTransformer3DModel", "WanAudioTransformer3DModel", \
        "MOVADualTowerConditionalBridge",  "FlashHeadTransformer3DModel", "LensTransformer2DModel", \
        "MiniMaxH3Transformer3DModel", "MiniMaxH3ImageTransformer2DModel"
    ]
    TEXT_ENCODER_TARGET_REPLACE_MODULE = ["T5LayerSelfAttention", "T5LayerFF", "BertEncoder", "T5SelfAttention", "T5CrossAttention"]
    LORA_PREFIX_TRANSFORMER = "lora_unet"
    LORA_PREFIX_TEXT_ENCODER = "lora_te"
    def __init__(
        self,
        text_encoder: Union[List[T5EncoderModel], T5EncoderModel],
        unet,
        multiplier: float = 1.0,
        lora_dim: int = 4,
        alpha: float = 1,
        dropout: Optional[float] = None,
        module_class: Type[object] = LoRAModule,
        skip_name: str = None,
        target_name: str = None,
        varbose: Optional[bool] = False,
    ) -> None:
        super().__init__()
        self.multiplier = multiplier

        self.lora_dim = lora_dim
        self.alpha = alpha
        self.dropout = dropout

        print(f"create LoRA network. base dim (rank): {lora_dim}, alpha: {alpha}")
        print(f"neuron dropout: p={self.dropout}")

        # create module instances
        def create_modules(
            is_unet: bool,
            root_module: torch.nn.Module,
            target_replace_modules: List[torch.nn.Module],
        ) -> List[LoRAModule]:
            prefix = (
                self.LORA_PREFIX_TRANSFORMER
                if is_unet
                else self.LORA_PREFIX_TEXT_ENCODER
            )
            loras = []
            skipped = []
            for name, module in root_module.named_modules():
                if module.__class__.__name__ in target_replace_modules:
                    for child_name, child_module in module.named_modules():
                        is_linear = child_module.__class__.__name__ == "Linear" or child_module.__class__.__name__ == "LoRACompatibleLinear"
                        is_conv2d = child_module.__class__.__name__ == "Conv2d" or child_module.__class__.__name__ == "LoRACompatibleConv"
                        is_conv2d_1x1 = is_conv2d and child_module.kernel_size == (1, 1)
                        is_conv3d = child_module.__class__.__name__ == "Conv3d"
                        is_conv3d_1x1x1 = is_conv3d and child_module.kernel_size == (1, 1, 1)
                        
                        skip_names = skip_name.split(',') if skip_name is not None else []
                        target_names = target_name.split(',') if target_name is not None else []
                        
                        skip_names = [name.strip() for name in skip_names if name.strip()]
                        target_names = [name.strip() for name in target_names if name.strip()]
                        
                        if skip_names and any(skip_n in child_name for skip_n in skip_names):
                            continue
                        
                        if target_names and not any(target_n in child_name for target_n in target_names):
                            continue
                            
                        if is_linear or is_conv2d or is_conv3d:
                            lora_name = prefix + "." + name + "." + child_name
                            lora_name = lora_name.replace(".", "_")

                            dim = None
                            alpha = None

                            if is_linear or is_conv2d_1x1 or is_conv3d:
                                dim = self.lora_dim
                                alpha = self.alpha

                            if dim is None or dim == 0:
                                if is_linear or is_conv2d_1x1 or is_conv3d:
                                    skipped.append(lora_name)
                                continue

                            lora = module_class(
                                lora_name,
                                child_module,
                                self.multiplier,
                                dim,
                                alpha,
                                dropout=dropout,
                            )
                            loras.append(lora)
            return loras, skipped

        text_encoders = text_encoder if type(text_encoder) == list else [text_encoder]

        self.text_encoder_loras = []
        skipped_te = []
        for i, text_encoder in enumerate(text_encoders):
            if text_encoder is not None:
                text_encoder_loras, skipped = create_modules(False, text_encoder, LoRANetwork.TEXT_ENCODER_TARGET_REPLACE_MODULE)
                self.text_encoder_loras.extend(text_encoder_loras)
                skipped_te += skipped
        print(f"create LoRA for Text Encoder: {len(self.text_encoder_loras)} modules.")

        self.unet_loras, skipped_un = create_modules(True, unet, LoRANetwork.TRANSFORMER_TARGET_REPLACE_MODULE)
        print(f"create LoRA for U-Net: {len(self.unet_loras)} modules.")

        # assertion
        names = set()
        for lora in self.text_encoder_loras + self.unet_loras:
            assert lora.lora_name not in names, f"duplicated lora name: {lora.lora_name}"
            names.add(lora.lora_name)

    def apply_to(self, text_encoder, unet, apply_text_encoder=True, apply_unet=True):
        if apply_text_encoder:
            print("enable LoRA for text encoder")
        else:
            self.text_encoder_loras = []

        if apply_unet:
            print("enable LoRA for U-Net")
        else:
            self.unet_loras = []

        for lora in self.text_encoder_loras + self.unet_loras:
            lora.apply_to()
            self.add_module(lora.lora_name, lora)

    def register_unet_adapters(self, unet):
        """Register the patched layers under their owning blocks for FSDP."""
        paths = {id(module): name for name, module in unet.named_modules()}
        self.unet_adapter_names = {}
        for adapter in self.unet_loras:
            layer = adapter.org_forward.__self__
            prefix = paths[id(layer)] + ".lora_adapter"
            layer.add_module("lora_adapter", adapter)
            # A parameter must belong to exactly one shard.
            delattr(self, adapter.lora_name)
            self.unet_adapter_names[prefix] = adapter.lora_name

    def unet_adapter_state_dict(self, state_dict):
        """Export the original Kohya names after register_unet_adapters."""
        weights = {}
        for key, value in state_dict.items():
            prefix, sep, suffix = key.partition(".lora_adapter.")
            if sep:
                name = self.unet_adapter_names.get(prefix + ".lora_adapter")
                if name is not None:
                    weights[f"{name}.{suffix}"] = value
        if self.unet_loras and not weights:
            raise ValueError("No registered LoRA weights in the gathered transformer state")
        return weights

    def load_unet_adapters(self, state_dict):
        """Restore a standalone Kohya file without touching the frozen transformer."""
        for adapter in self.unet_loras:
            prefix = adapter.lora_name + "."
            if prefix + "lora_down.weight" not in state_dict:
                prefix = prefix.replace("lora_unet__", "lora_unet_", 1)
            weights = {key: state_dict[prefix + key] for key in adapter.state_dict() if prefix + key in state_dict}
            # The configured alpha is the fallback for older files without the buffer.
            if "alpha" not in weights and hasattr(adapter, "alpha"):
                weights["alpha"] = adapter.alpha
            adapter.load_state_dict(weights)
            adapter.scale = float(adapter.alpha) / adapter.lora_dim

    def set_multiplier(self, multiplier):
        self.multiplier = multiplier
        for lora in self.text_encoder_loras + self.unet_loras:
            lora.multiplier = self.multiplier

    def load_weights(self, file):
        if os.path.splitext(file)[1] == ".safetensors":
            from safetensors.torch import load_file

            weights_sd = load_file(file)
        else:
            weights_sd = torch.load(file, map_location="cpu")
        info = self.load_state_dict(weights_sd, False)
        return info

    def prepare_optimizer_params(self, text_encoder_lr, unet_lr, default_lr):
        self.requires_grad_(True)
        all_params = []

        def enumerate_params(loras):
            params = []
            for lora in loras:
                params.extend(lora.parameters())
            return params

        if self.text_encoder_loras:
            param_data = {"params": enumerate_params(self.text_encoder_loras)}
            if text_encoder_lr is not None:
                param_data["lr"] = text_encoder_lr
            all_params.append(param_data)

        if self.unet_loras:
            param_data = {"params": enumerate_params(self.unet_loras)}
            if unet_lr is not None:
                param_data["lr"] = unet_lr
            all_params.append(param_data)

        return all_params

    def enable_gradient_checkpointing(self):
        pass

    def get_trainable_params(self):
        return self.parameters()

    def save_weights(self, file, dtype, metadata):
        if metadata is not None and len(metadata) == 0:
            metadata = None

        state_dict = self.state_dict()

        if dtype is not None:
            for key in list(state_dict.keys()):
                v = state_dict[key]
                v = v.detach().clone().to("cpu").to(dtype)
                state_dict[key] = v

        if os.path.splitext(file)[1] == ".safetensors":
            from safetensors.torch import save_file

            # Precalculate model hashes to save time on indexing
            if metadata is None:
                metadata = {}
            model_hash, legacy_hash = precalculate_safetensors_hashes(state_dict, metadata)
            metadata["sshs_model_hash"] = model_hash
            metadata["sshs_legacy_hash"] = legacy_hash

            save_file(state_dict, file, metadata)
        else:
            torch.save(state_dict, file)

def create_network(
    multiplier: float,
    network_dim: Optional[int],
    network_alpha: Optional[float],
    text_encoder: Union[T5EncoderModel, List[T5EncoderModel]],
    transformer,
    neuron_dropout: Optional[float] = None,
    skip_name: str = None,
    target_name: str = None,
    **kwargs,
):
    if network_dim is None:
        network_dim = 4  # default
    if network_alpha is None:
        network_alpha = 1.0

    network = LoRANetwork(
        text_encoder,
        transformer,
        multiplier=multiplier,
        lora_dim=network_dim,
        alpha=network_alpha,
        dropout=neuron_dropout,
        skip_name=skip_name,
        target_name=target_name,
        varbose=True,
    )
    return network

def _normalize_lora_key(key):
    # PEFT names can include the default adapter name between A/B and weight.
    key = key.replace("diffusion_model.", "")
    if "lora_unet__" not in key:
        key = "lora_unet__" + key
    key = key.replace(".lora_A.default.", ".lora_down.").replace(".lora_A.", ".lora_down.")
    key = key.replace(".lora_B.default.", ".lora_up.").replace(".lora_B.", ".lora_up.")
    key = key.replace(".", "_")
    for suffix in ("lora_up", "lora_down"):
        ending = f"_{suffix}_weight"
        if key.endswith(ending):
            return key[:-len(ending)] + f".{suffix}.weight"
    return key


def convert_peft_lora_to_kohya_lora(state_dict, alpha=None):
    new_state_dict = {_normalize_lora_key(key): value for key, value in state_dict.items()}
    if alpha is not None:
        for key in tuple(new_state_dict):
            if key.endswith(".lora_down.weight"):
                new_state_dict.setdefault(key[:-len(".lora_down.weight")] + ".alpha", torch.tensor(alpha, dtype=torch.float32))
    return new_state_dict


def load_lora_safetensors(path):
    """Load a LoRA file and restore PEFT scaling metadata for merging."""
    from safetensors import safe_open

    state = load_file(path)
    with safe_open(path, framework="pt", device="cpu") as file:
        metadata = file.metadata() or {}
    alpha = metadata.get("peft_lora_alpha")
    if alpha is not None:
        for key in tuple(state):
            if ".lora_A." in key:
                name = key.split(".lora_A.", 1)[0] + ".alpha"
                state.setdefault(name, torch.tensor(float(alpha), dtype=torch.float32))
    return state


# ---------------------------------------------------------------------------
# Official TaoMate-H3 adapter support
# ---------------------------------------------------------------------------
_TAOMATE_H3_LORA_TARGET_SUFFIXES = (
    "attn.qkv_proj",
    "attn.out_proj",
    "mlp.fc1",
    "mlp.fc2",
)
_TAOMATE_H3_REFINER_BLOCKS = 2
_TAOMATE_H3_MAIN_BLOCKS = 50


class TaomateH3LoRACheckpointError(RuntimeError):
    """The adapter directory does not match the released TaoMate-H3 contract."""


def canonical_taomate_h3_lora_targets() -> Tuple[str, ...]:
    """Return the adapter's exact 52-block x 4-projection inventory."""
    blocks = [f"token_refiner.blocks.{index}" for index in range(_TAOMATE_H3_REFINER_BLOCKS)]
    blocks.extend(f"blocks.{index}" for index in range(_TAOMATE_H3_MAIN_BLOCKS))
    return tuple(
        f"{block}.{suffix}" for block in blocks for suffix in _TAOMATE_H3_LORA_TARGET_SUFFIXES
    )


@dataclass(frozen=True)
class LoadedTaomateH3LoRA:
    """The validated official adapter, in its own `{module}.lora_a/lora_b` layout."""

    rank: int
    alpha: float
    state: Mapping[str, torch.Tensor]
    loaded_tensor_count: int

    @property
    def scale(self) -> float:
        return self.alpha / self.rank


def load_taomate_h3_adapter(adapter_dir: str) -> LoadedTaomateH3LoRA:
    r"""
    Load and validate the official TaoMate-H3 LoRA adapter from a directory.

    The directory must hold `config.json` (or `adapter_config.json`) with the
    integer `rank` and the positive `alpha`, and `adapter_model.safetensors`
    whose key set is exactly the canonical 52-block x 4-projection inventory
    with `.lora_a` / `.lora_b` leaves. Every tensor must be float32 with
    `lora_a` shaped `(rank, in_features)` and `lora_b` shaped
    `(out_features, rank)`.

    Args:
        adapter_dir (`str`): The adapter directory.

    Returns:
        [`LoadedTaomateH3LoRA`]
    """
    from safetensors import safe_open

    root = os.path.expanduser(str(adapter_dir))
    if not os.path.isdir(root):
        raise TaomateH3LoRACheckpointError(f"adapter directory does not exist: {root}")

    config_path = os.path.join(root, "config.json")
    if not os.path.isfile(config_path):
        config_path = os.path.join(root, "adapter_config.json")
    try:
        with open(config_path, "r", encoding="utf-8") as handle:
            config = json.load(handle)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise TaomateH3LoRACheckpointError(f"cannot read adapter config: {error}") from error
    if not isinstance(config, Mapping):
        raise TaomateH3LoRACheckpointError("adapter config must be a JSON object")

    rank = config.get("rank")
    alpha = config.get("alpha")
    if (
        isinstance(rank, bool)
        or not isinstance(rank, int)
        or rank <= 0
        or isinstance(alpha, bool)
        or not isinstance(alpha, (int, float))
        or not math.isfinite(float(alpha))
        or float(alpha) <= 0
    ):
        raise TaomateH3LoRACheckpointError(f"adapter rank/alpha is invalid: {config}")

    weights_path = os.path.join(root, "adapter_model.safetensors")
    if not os.path.isfile(weights_path):
        raise TaomateH3LoRACheckpointError(f"adapter weights are absent: {weights_path}")

    targets = canonical_taomate_h3_lora_targets()
    leaves = ("lora_a", "lora_b")
    expected = {f"{target}.{leaf}" for target in targets for leaf in leaves}
    selected: Dict[str, torch.Tensor] = {}
    with safe_open(weights_path, framework="pt", device="cpu") as handle:
        present = set(handle.keys())
        if present != expected:
            raise TaomateH3LoRACheckpointError(
                "adapter tensor inventory differs: "
                f"missing={len(expected - present)}, unexpected={len(present - expected)}"
            )
        for name in sorted(expected):
            tensor = handle.get_tensor(name)
            leaf = name.rsplit(".", 1)[-1]
            if (
                tensor.ndim != 2
                or tensor.dtype != torch.float32
                or (leaf == "lora_a" and int(tensor.shape[0]) != rank)
                or (leaf == "lora_b" and int(tensor.shape[1]) != rank)
            ):
                raise TaomateH3LoRACheckpointError(f"adapter tensor shape/dtype differs: {name}")
            selected[name] = tensor.contiguous()

    return LoadedTaomateH3LoRA(
        rank=int(rank),
        alpha=float(alpha),
        state=selected,
        loaded_tensor_count=len(selected),
    )


def _taomate_h3_diffusers_block_path(official_block: str) -> str:
    """Map an official block stem onto this repository's module tree."""
    if official_block.startswith("token_refiner.blocks."):
        index = official_block[len("token_refiner.blocks.") :]
        return f"token_refiner.refiner_blocks.{index}"
    if official_block.startswith("blocks."):
        index = official_block[len("blocks.") :]
        return f"transformer_blocks.{index}"
    raise TaomateH3LoRACheckpointError(f"unknown adapter block stem: {official_block}")


def official_to_kohya_lora_state_dict(loaded: LoadedTaomateH3LoRA) -> Dict[str, torch.Tensor]:
    r"""
    Convert the official adapter onto the kohya layout this module consumes.

    Keys follow `LoRANetwork`'s naming: `lora_unet` + the diffusers module
    path with dots replaced by underscores, e.g.
    `lora_unet_transformer_blocks_0_attn_to_q.lora_down.weight`. The effective
    update of every entry is `(alpha / rank) * up @ down(x)`, which is the
    official `(alpha / rank) * lora_b @ lora_a`.

    Every fused projection is split from its own tensor shape — the qkv
    `lora_b` into three contiguous thirds, the gated fc1 `lora_b` into two
    halves — so no per-block dimension table is involved. The released
    adapter ships one geometry for all 52 blocks, the 50 main and the 2
    token-refiner blocks alike: hidden size 5376, attention inner dim 7168
    and ffn 14336, hence `lora_b` row counts of 3 * 7168 (qkv), 5376
    (out_proj / fc2) and 2 * 14336 (fc1).

    Args:
        loaded ([`LoadedTaomateH3LoRA`]): The validated official adapter.

    Returns:
        `dict[str, torch.Tensor]`: the kohya state dict, float32 on CPU.
    """
    alpha = loaded.alpha
    state_dict: Dict[str, torch.Tensor] = {}

    def emit(diffusers_path: str, lora_a: torch.Tensor, lora_b: torch.Tensor) -> None:
        stem = "lora_unet_" + diffusers_path.replace(".", "_")
        state_dict[f"{stem}.lora_down.weight"] = lora_a.contiguous()
        state_dict[f"{stem}.lora_up.weight"] = lora_b.contiguous()
        state_dict[f"{stem}.alpha"] = torch.tensor(alpha, dtype=torch.float32)

    for target in canonical_taomate_h3_lora_targets():
        # Targets end with one of the known dotted projections; split on that,
        # not on the last dot ("attn.qkv_proj" itself contains a dot).
        suffix = next(
            candidate
            for candidate in _TAOMATE_H3_LORA_TARGET_SUFFIXES
            if target.endswith("." + candidate)
        )
        block_stem = target[: -(len(suffix) + 1)]
        lora_a = loaded.state[f"{target}.lora_a"]
        lora_b = loaded.state[f"{target}.lora_b"]
        path = _taomate_h3_diffusers_block_path(block_stem)

        if suffix == "attn.qkv_proj":
            # Contiguous thirds, exactly like the checkpoint's fused qkv weight
            # (`minimax_h3_conversion.split_fused_qkv`). The three projections
            # share `lora_a` and the thirds are views of one storage, so clone
            # every entry to keep the kohya tensors standalone (safetensors
            # refuses overlapping storages).
            fused_rows = int(lora_b.shape[0])
            if fused_rows % 3 != 0:
                raise TaomateH3LoRACheckpointError(
                    f"fused qkv lora_b rows do not split into three equal parts: {target}")
            inner_dim = fused_rows // 3
            query_b, key_b, value_b = lora_b.split(inner_dim, dim=0)
            emit(f"{path}.attn.to_q", lora_a.clone(), query_b.clone())
            emit(f"{path}.attn.to_k", lora_a.clone(), key_b.clone())
            emit(f"{path}.attn.to_v", lora_a.clone(), value_b.clone())
        elif suffix == "attn.out_proj":
            # `out_proj` maps the attention inner dim back to the hidden size and
            # diffusers' `to_out.0` is the matching projection, so both leaves
            # carry over as they are.
            emit(f"{path}.attn.to_out.0", lora_a, lora_b)
        elif suffix == "mlp.fc1":
            if int(lora_b.shape[0]) % 2 != 0:
                raise TaomateH3LoRACheckpointError(
                    f"fused fc1 lora_b rows do not split into two equal halves: {target}")
            # The reference fuses `[gate; value]`; diffusers' `SwiGLU` reads
            # `[value; gate]` — swap the halves, as `minimax_h3_conversion` does.
            gate_b, value_b = lora_b.chunk(2, dim=0)
            emit(f"{path}.ff.net.0.proj", lora_a, torch.cat([value_b, gate_b], dim=0))
        elif suffix == "mlp.fc2":
            # `fc2` maps the ffn width back to the hidden size and diffusers'
            # `ff.net.2` is the same projection, so both leaves carry over.
            emit(f"{path}.ff.net.2", lora_a, lora_b)
        else:  # pragma: no cover - the suffix list above is closed
            raise TaomateH3LoRACheckpointError(f"unknown adapter projection: {suffix}")

    return state_dict


def convert_taomate_h3_adapter(
    adapter_dir: str,
    output_path: str,
) -> Dict[str, Any]:
    r"""
    Convert the official adapter directory into a kohya safetensors file.

    The produced file plugs straight into `merge_lora` / `unmerge_lora`, so a
    converted adapter behaves like any other LoRA checkpoint of this
    repository.

    Args:
        adapter_dir (`str`): The official adapter directory.
        output_path (`str`): Destination `.safetensors` path.

    Returns:
        `dict`: a small receipt with the rank/alpha and tensor count.
    """
    from safetensors.torch import save_file

    loaded = load_taomate_h3_adapter(adapter_dir)
    state_dict = official_to_kohya_lora_state_dict(loaded)
    output_path = os.path.expanduser(str(output_path))
    parent = os.path.dirname(output_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    save_file(state_dict, output_path)
    return {
        "rank": loaded.rank,
        "alpha": loaded.alpha,
        "scale": loaded.scale,
        "tensor_count": len(state_dict),
        "output_path": output_path,
    }


def _load_lora_weights(lora_path):
    # Official TaoMate-H3 adapters need conversion to the Kohya layout.
    if os.path.isdir(lora_path):
        return official_to_kohya_lora_state_dict(load_taomate_h3_adapter(lora_path))
    if lora_path.endswith("safetensors"):
        return load_lora_safetensors(lora_path)
    return torch.load(lora_path, map_location="cpu")


def _group_lora_weights(state_dict):
    updates = defaultdict(dict)
    for key, value in state_dict.items():
        key = _normalize_lora_key(key)
        # Some checkpoints already use flattened PEFT keys.
        for suffix, weight in (("_lora_A_default_weight", "lora_down.weight"),
                               ("_lora_B_default_weight", "lora_up.weight"),
                               ("_lora_A_weight", "lora_down.weight"),
                               ("_lora_B_weight", "lora_up.weight"),
                               ("_alpha", "alpha")):
            if key.endswith(suffix):
                key = key[:-len(suffix)] + "." + weight
                break
        layer, name = key.split(".", 1)
        updates[layer][name] = value
    return updates


def _get_lora_layer(model, name):
    # Kohya uses underscores for both module boundaries and attribute names.
    # Prefer a direct match, then try short and long prefixes in turn.
    parts = name.split("_")
    for longest_first in (False, True):
        layer = model
        start = 0
        while start < len(parts):
            remaining = "_".join(parts[start:])
            if remaining in layer._modules:
                return layer._modules[remaining]
            ends = range(start + 1, len(parts))
            if longest_first:
                ends = reversed(ends)
            for end in ends:
                child = "_".join(parts[start:end])
                if child in layer._modules:
                    layer = layer._modules[child]
                    start = end
                    break
            else:
                break
    return None


@torch.no_grad()
def _update_lora_weight(layer, weights, multiplier, device, dtype):
    # Only unpack the current projection. Casting packed weights directly corrupts them.
    was_fp4 = float4_dequantize_linear(layer, dtype)
    was_fp8 = not was_fp4 and float8_dequantize_linear(layer, dtype)
    origin_dtype = layer.weight.dtype
    origin_device = layer.weight.device
    # Preserve projections that deliberately stay in FP32 on a BF16 model.
    merge_dtype = torch.float32 if origin_dtype == torch.float32 else dtype
    try:
        up = weights["lora_up.weight"].to(device, merge_dtype)
        down = weights["lora_down.weight"].to(device, merge_dtype)
        alpha = weights["alpha"].item() / up.shape[1] if "alpha" in weights else 1.0
        if up.ndim in (4, 5):
            # Flatten the spatial kernel for Conv2d and Conv3d.
            up = up.reshape(up.shape[0], up.shape[1])
            down = down.flatten(1)
            delta = torch.mm(up, down).reshape(layer.weight.shape)
        else:
            delta = torch.mm(up, down)
        layer.to(device, merge_dtype)
        layer.weight.add_(multiplier * alpha * delta)
    finally:
        layer.to(origin_device, origin_dtype)
        if was_fp4:
            float4_quantize_linear(layer, dtype, device=origin_device)
        elif was_fp8:
            float8_quantize_linear(layer, dtype, device=origin_device)


def _apply_lora_weights(
    pipeline, state_dict, multiplier, device, dtype, sub_transformer_name, *, transformer_only=False, unmerge=False
):
    action = "Unmerge" if unmerge else "Merge"
    updates = _group_lora_weights(state_dict)
    sequential_offload = pipeline.transformer.device == torch.device("meta")
    if sequential_offload:
        pipeline.remove_all_hooks()
        offload_device = device if unmerge else pipeline._offload_device

    applied = skipped = errors = 0
    try:
        for name, weights in updates.items():
            if "lora_te_" in name:
                if transformer_only:
                    skipped += 1
                    continue
                model = pipeline.text_encoder
                name = name.rsplit("lora_te_", 1)[-1]
            else:
                model = getattr(pipeline, sub_transformer_name)
                name = name.rsplit("lora_unet_", 1)[-1]
                if name.startswith("_"):
                    name = name[1:]

            layer = _get_lora_layer(model, name)
            if layer is None:
                print(f"[LoRA {action}] Failed to find layer: {name}")
                errors += 1
                continue
            _update_lora_weight(layer, weights, -multiplier if unmerge else multiplier, device, dtype)
            applied += 1
    finally:
        if sequential_offload:
            pipeline.enable_sequential_cpu_offload(device=offload_device)
        else:
            # Rebuild group offload references after moving the weights between devices.
            try:
                if _is_group_offload_enabled(getattr(pipeline, sub_transformer_name)):
                    safe_remove_group_offloading(pipeline)
                    register_auto_device_hook(getattr(pipeline, sub_transformer_name))
                    safe_enable_group_offload(
                        pipeline, onload_device=device, offload_device="cpu", offload_type="leaf_level", use_stream=True
                    )
            except Exception as e:
                print(f"[LoRA {action}] Warning: Failed to refresh group offload: {e}")

    print(f"[LoRA {action}] Completed: {applied} layers updated, {skipped} layers skipped, {errors} errors")
    return pipeline


def merge_lora(
    pipeline, lora_path, multiplier, device="cpu", dtype=torch.float32, state_dict=None,
    transformer_only=False, sub_transformer_name="transformer",
):
    if lora_path is None:
        return pipeline

    print(f"[LoRA Merge] Loading {lora_path or 'state_dict'} with multiplier {multiplier}")
    if state_dict is None:
        state_dict = _load_lora_weights(lora_path)
    return _apply_lora_weights(
        pipeline, state_dict, multiplier, device, dtype, sub_transformer_name, transformer_only=transformer_only
    )


def unmerge_lora(
    pipeline, lora_path, multiplier=1, device="cpu", dtype=torch.float32, sub_transformer_name="transformer",
):
    if lora_path is None:
        return pipeline

    print(f"[LoRA Unmerge] Removing {lora_path} with multiplier {multiplier}")
    state_dict = _load_lora_weights(lora_path)
    return _apply_lora_weights(pipeline, state_dict, multiplier, device, dtype, sub_transformer_name, unmerge=True)
