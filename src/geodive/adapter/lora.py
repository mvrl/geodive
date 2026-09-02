"""Provide dependency-free linear LoRA with named adapter sets."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

DINOV3_ATTENTION_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")
DINOV3_MLP_TARGETS = ("up_proj", "down_proj")
_ADAPTER_NAME = re.compile(r"^[a-z][a-z0-9_]*$")


def _validate_adapter_name(name: str) -> str:
    if not isinstance(name, str) or _ADAPTER_NAME.fullmatch(name) is None:
        raise ValueError(f"adapter: expected lowercase identifier, got {name!r}")
    return name


class LoRALinear(nn.Linear):
    """Apply one selected low-rank delta over an adopted frozen linear layer."""

    def __init__(
        self,
        base: nn.Linear,
        r: int,
        alpha: float,
        dropout: float = 0.0,
        *,
        adapter: str = "shared",
    ) -> None:
        if not isinstance(base, nn.Linear) or isinstance(base, LoRALinear):
            raise ValueError(f"base: expected unwrapped nn.Linear, got {type(base).__name__}")
        if int(r) <= 0:
            raise ValueError(f"rank: expected positive integer, got {r!r}")
        if float(alpha) <= 0:
            raise ValueError(f"alpha: expected positive number, got {alpha!r}")
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError(f"dropout: expected value in [0, 1), got {dropout!r}")
        adapter = _validate_adapter_name(adapter)
        factory = {"device": base.weight.device, "dtype": base.weight.dtype}
        super().__init__(base.in_features, base.out_features, bias=base.bias is not None, **factory)
        self.weight = base.weight
        self.weight.requires_grad_(False)
        if base.bias is not None:
            self.bias = base.bias
            self.bias.requires_grad_(False)
        self.r = int(r)
        self.lora_alpha = float(alpha)
        self.scaling = self.lora_alpha / self.r
        self.lora_dropout_p = float(dropout)
        self.lora_A = nn.Parameter(torch.empty(self.r, self.in_features, **factory))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, self.r, **factory))
        self.extra_lora_A = nn.ParameterDict()
        self.extra_lora_B = nn.ParameterDict()
        self.primary_adapter = adapter
        self.active_adapter = adapter
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    @property
    def adapters(self) -> tuple[str, ...]:
        """Return adapter names in stable state-dict order."""
        return (self.primary_adapter, *self.extra_lora_A.keys())

    def add_adapter(self, adapter: str) -> None:
        """Add a zero-delta adapter without changing the legacy parameter keys."""
        adapter = _validate_adapter_name(adapter)
        if adapter in self.adapters:
            raise ValueError(f"adapter: expected new name, got {adapter!r}")
        factory = {"device": self.weight.device, "dtype": self.weight.dtype}
        adapter_a = nn.Parameter(torch.empty(self.r, self.in_features, **factory))
        adapter_b = nn.Parameter(torch.zeros(self.out_features, self.r, **factory))
        nn.init.kaiming_uniform_(adapter_a, a=math.sqrt(5))
        self.extra_lora_A[adapter] = adapter_a
        self.extra_lora_B[adapter] = adapter_b

    def set_adapter(self, adapter: str) -> None:
        """Select the adapter used by subsequent forwards."""
        if adapter not in self.adapters:
            raise ValueError(f"adapter: expected one of {self.adapters}, got {adapter!r}")
        self.active_adapter = adapter

    def adapter_parameters(self, adapter: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the selected low-rank matrices."""
        if adapter == self.primary_adapter:
            return self.lora_A, self.lora_B
        if adapter not in self.extra_lora_A:
            raise ValueError(f"adapter: expected one of {self.adapters}, got {adapter!r}")
        return self.extra_lora_A[adapter], self.extra_lora_B[adapter]

    def delta_weight(self, adapter: str | None = None) -> torch.Tensor:
        """Return the dense delta for one adapter."""
        adapter_a, adapter_b = self.adapter_parameters(adapter or self.active_adapter)
        return self.scaling * (adapter_b.to(torch.float32) @ adapter_a.to(torch.float32))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        base_output = F.linear(inputs, self.weight, self.bias)
        adapter_a, adapter_b = self.adapter_parameters(self.active_adapter)
        adapter_input = inputs
        if self.lora_dropout_p > 0.0:
            adapter_input = F.dropout(adapter_input, p=self.lora_dropout_p, training=self.training)
        adapter_output = F.linear(F.linear(adapter_input, adapter_a), adapter_b)
        return base_output + self.scaling * adapter_output

    def extra_repr(self) -> str:
        names = ",".join(self.adapters)
        return (
            f"{super().extra_repr()}, r={self.r}, alpha={self.lora_alpha}, "
            f"dropout={self.lora_dropout_p}, adapters={names}"
        )


def _match_target(qualified_name: str, suffix: str) -> bool:
    return qualified_name == suffix or qualified_name.endswith("." + suffix)


def _find_matches(root: nn.Module, targets: Sequence[str]) -> dict[str, list[tuple[str, nn.Linear]]]:
    matches: dict[str, list[tuple[str, nn.Linear]]] = {target: [] for target in targets}
    linear_names = []
    for name, module in root.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        linear_names.append(name)
        hits = [target for target in targets if _match_target(name, target)]
        if len(hits) > 1:
            raise ValueError(f"targets: expected unambiguous suffixes, got {hits!r} for {name!r}")
        if hits:
            matches[hits[0]].append((name, module))
    unmatched = [target for target, hits in matches.items() if not hits]
    if unmatched:
        preview = sorted(linear_names)[:20]
        raise ValueError(f"targets: expected matches for {unmatched!r}, got linear modules {preview!r}")
    return matches


def inject(
    root: nn.Module,
    targets: Sequence[str],
    *,
    rank: int,
    alpha: float,
    dropout: float = 0.0,
    adapter: str = "shared",
) -> dict[str, list[str]]:
    """Inject or extend LoRA layers selected by module-name suffix."""
    adapter = _validate_adapter_name(adapter)
    if not targets or not all(isinstance(target, str) and target for target in targets):
        raise ValueError(f"targets: expected non-empty string suffixes, got {list(targets)!r}")
    if len(set(targets)) != len(targets):
        raise ValueError(f"targets: expected non-empty unique suffixes, got {list(targets)!r}")
    matches = _find_matches(root, targets)
    replaced = {target: [] for target in targets}
    for target, hits in matches.items():
        for qualified_name, module in hits:
            if isinstance(module, LoRALinear):
                settings = (module.r, module.lora_alpha, module.lora_dropout_p)
                requested = (int(rank), float(alpha), float(dropout))
                if settings != requested:
                    raise ValueError(f"adapter settings: expected {settings!r}, got {requested!r}")
                module.add_adapter(adapter)
            else:
                parent_name, _, attribute = qualified_name.rpartition(".")
                parent = root.get_submodule(parent_name) if parent_name else root
                wrapped = LoRALinear(module, rank, alpha, dropout, adapter=adapter)
                setattr(parent, attribute, wrapped)
            replaced[target].append(qualified_name)
    validate_adapter_coverage(root, (adapter,))
    return replaced


def activate_adapter(root: nn.Module, role: str) -> int:
    """Select a shared or role-named adapter on every LoRA layer."""
    if role not in {"gallery", "query"}:
        raise ValueError(f"role: expected gallery or query, got {role!r}")
    count = 0
    for module in root.modules():
        if not isinstance(module, LoRALinear):
            continue
        selected = "shared" if "shared" in module.adapters else role
        module.set_adapter(selected)
        count += 1
    return count


def validate_adapter_coverage(root: nn.Module, expected: Sequence[str]) -> int:
    """Require every LoRA layer to carry all expected adapter sets."""
    expected_set = set(expected)
    layers = [module for module in root.modules() if isinstance(module, LoRALinear)]
    if not layers:
        raise ValueError("adapters: expected at least one LoRA layer, got none")
    incomplete = [index for index, module in enumerate(layers) if not expected_set.issubset(module.adapters)]
    if incomplete:
        raise ValueError(f"adapters: expected {sorted(expected_set)!r} on every layer, got gaps {incomplete!r}")
    return len(layers)


def merge(root: nn.Module, adapter: str = "shared") -> int:
    """Replace each LoRA layer with its selected dense equivalent."""
    replacements: list[tuple[nn.Module, str, LoRALinear]] = []
    for name, module in root.named_modules():
        if not name or not isinstance(module, LoRALinear):
            continue
        parent_name, _, attribute = name.rpartition(".")
        parent = root.get_submodule(parent_name) if parent_name else root
        replacements.append((parent, attribute, module))
    for parent, attribute, module in replacements:
        selected = "shared" if adapter == "gallery" and "shared" in module.adapters else adapter
        dense = nn.Linear(
            module.in_features,
            module.out_features,
            bias=module.bias is not None,
            device=module.weight.device,
            dtype=module.weight.dtype,
        )
        with torch.no_grad():
            dense.weight.copy_((module.weight.float() + module.delta_weight(selected)).to(module.weight.dtype))
            if module.bias is not None:
                dense.bias.copy_(module.bias)
        dense.weight.requires_grad_(module.weight.requires_grad)
        if dense.bias is not None and module.bias is not None:
            dense.bias.requires_grad_(module.bias.requires_grad)
        setattr(parent, attribute, dense)
    return len(replacements)


def count_parameters(module: nn.Module) -> tuple[int, int]:
    """Return trainable and total parameter counts."""
    trainable = sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)
    total = sum(parameter.numel() for parameter in module.parameters())
    return trainable, total


def validate_lora_config(
    lora: Mapping[str, Any] | None,
    *,
    freeze_backbone: bool = True,
    unfreeze_last_n_blocks: int | None = None,
) -> dict[str, Any] | None:
    """Normalize old and lean LoRA configuration keys."""
    if lora is None:
        return None
    if not isinstance(lora, Mapping):
        raise ValueError(f"lora: expected mapping, got {type(lora).__name__}")
    if not bool(lora.get("enabled", True)):
        return None
    allowed = {"enabled", "rank", "r", "alpha", "dropout", "targets", "target_modules"}
    unknown = sorted(set(lora).difference(allowed))
    if unknown:
        raise ValueError(f"lora: expected known keys, got {unknown!r}")
    rank = lora.get("rank", lora.get("r"))
    alpha = lora.get("alpha")
    dropout = lora.get("dropout", 0.0)
    targets = lora.get("targets", lora.get("target_modules"))
    if not isinstance(rank, int) or isinstance(rank, bool) or rank <= 0:
        raise ValueError(f"lora.rank: expected positive integer, got {rank!r}")
    if not isinstance(alpha, (int, float)) or isinstance(alpha, bool) or alpha <= 0:
        raise ValueError(f"lora.alpha: expected positive number, got {alpha!r}")
    if not isinstance(dropout, (int, float)) or isinstance(dropout, bool) or not 0 <= dropout < 1:
        raise ValueError(f"lora.dropout: expected value in [0, 1), got {dropout!r}")
    if not isinstance(targets, (list, tuple)) or not targets:
        raise ValueError(f"lora.targets: expected non-empty list, got {targets!r}")
    if not all(isinstance(target, str) and target for target in targets) or len(set(targets)) != len(targets):
        raise ValueError(f"lora.targets: expected unique string suffixes, got {targets!r}")
    if not freeze_backbone:
        raise ValueError("freeze_backbone: expected true with LoRA, got false")
    if unfreeze_last_n_blocks is not None and unfreeze_last_n_blocks > 0:
        raise ValueError(f"unfreeze_last_n_blocks: expected null or zero with LoRA, got {unfreeze_last_n_blocks}")
    return {"rank": rank, "alpha": float(alpha), "dropout": float(dropout), "targets": tuple(targets)}


def inject_lora(
    root: nn.Module,
    target_modules: Sequence[str],
    *,
    r: int,
    alpha: float,
    dropout: float = 0.0,
    adapter: str = "shared",
) -> dict[str, list[str]]:
    """Inject LoRA through the released single-adapter call signature."""
    return inject(
        root,
        target_modules,
        rank=r,
        alpha=alpha,
        dropout=dropout,
        adapter=adapter,
    )

__all__ = [
    "DINOV3_ATTENTION_TARGETS",
    "DINOV3_MLP_TARGETS",
    "LoRALinear",
    "activate_adapter",
    "count_parameters",
    "inject",
    "inject_lora",
    "merge",
    "validate_adapter_coverage",
    "validate_lora_config",
]
