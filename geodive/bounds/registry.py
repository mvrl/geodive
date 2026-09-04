"""Define the flat immutable registry of supported bound heads."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import torch.nn as nn

from geodive.bounds.heads import (
    M1cModule,
    RungModule,
    SizeAwareBound,
    SizeZoomBound,
    TDMHead,
)


@dataclass(frozen=True)
class LossSpec:
    """Describe one fitted objective and its immutable defaults."""

    name: str
    hparams: MappingProxyType[str, Any]

    def as_dict(self) -> dict[str, Any]:
        """Return a serializable loss identity."""
        return {"name": self.name, "hparams": dict(self.hparams)}


@dataclass(frozen=True)
class HeadSpec:
    """Describe one head, seed stream, feature set, and fit objective."""

    name: str
    seed_label: str
    head_class: type[nn.Module]
    features: tuple[str, ...]
    default_loss: LossSpec
    hparams: MappingProxyType[str, Any]
    fit_kwargs: MappingProxyType[str, Any]
    seed_owned_reset: bool = False

    def create(self, dim: int, **overrides: Any) -> nn.Module:
        """Construct the registered head with validated dimension ownership."""
        hparams = dict(self.hparams)
        hparams.update(overrides)
        hparams["dim"] = int(dim)
        return self.head_class(**hparams)

    def as_dict(self) -> dict[str, Any]:
        """Return the stable serializable registry identity."""
        return {
            "name": self.name,
            "seed_label": self.seed_label,
            "class": self.head_class.__name__,
            "features": list(self.features),
            "default_loss": self.default_loss.as_dict(),
            "hparams": dict(self.hparams),
            "fit_kwargs": dict(self.fit_kwargs),
            "seed_owned_reset": self.seed_owned_reset,
        }


def _loss(name: str, **hparams: Any) -> LossSpec:
    return LossSpec(name=name, hparams=MappingProxyType(dict(hparams)))


def _head(
    name: str,
    seed_label: str,
    head_class: type[nn.Module],
    features: tuple[str, ...],
    loss: LossSpec,
    *,
    fit_kwargs: MappingProxyType[str, Any],
    seed_owned_reset: bool = False,
    **hparams: Any,
) -> HeadSpec:
    return HeadSpec(
        name=name,
        seed_label=seed_label,
        head_class=head_class,
        features=features,
        default_loss=loss,
        hparams=MappingProxyType(dict(hparams)),
        fit_kwargs=fit_kwargs,
        seed_owned_reset=seed_owned_reset,
    )


_PINBALL = _loss("pinball", quantile=0.99)
_TRAPEZOID = _loss("trapezoid", margin=0.05, lambda_tight=0.5)
_TWO_NEGATIVES = MappingProxyType({"n_neg": 2})
_TDM_FIT = MappingProxyType({"neg_mode": "level", "n_neg": 4})

_SPECS = (
    _head(
        "sizeaware",
        "sizeaware",
        SizeAwareBound,
        ("query", "node", "logn"),
        _PINBALL,
        hidden=256,
        feature="logn",
        fit_kwargs=_TWO_NEGATIVES,
        seed_owned_reset=True,
    ),
    _head(
        "zoomaware",
        "zoomaware",
        SizeAwareBound,
        ("query", "node", "zoom"),
        _PINBALL,
        hidden=256,
        feature="zoom",
        fit_kwargs=_TWO_NEGATIVES,
        seed_owned_reset=True,
    ),
    _head(
        "direct_pinball",
        "direct_pinball",
        M1cModule,
        ("query", "node"),
        _PINBALL,
        hidden=256,
        fit_kwargs=_TWO_NEGATIVES,
    ),
    _head(
        "direct_l2",
        "direct_l2",
        M1cModule,
        ("query", "node"),
        _loss("l2"),
        hidden=256,
        fit_kwargs=_TWO_NEGATIVES,
    ),
    _head(
        "direct_trapezoid",
        "direct_trapezoid",
        M1cModule,
        ("query", "node"),
        _TRAPEZOID,
        hidden=256,
        fit_kwargs=_TWO_NEGATIVES,
    ),
    # variance_shared is the frozen hashed seed-stream identity for variance_fixedk.
    _head(
        "variance_fixedk",
        "variance_shared",
        RungModule,
        ("query", "node"),
        _loss("beta_nll", beta=0.5),
        hidden=256,
        n_extra=0,
        fit_kwargs=_TWO_NEGATIVES,
    ),
    _head(
        "tdm",
        "tdm",
        TDMHead,
        ("query", "node", "depth"),
        _loss("bce"),
        hidden=256,
        fit_kwargs=_TDM_FIT,
        seed_owned_reset=True,
    ),
    _head(
        "sizezoom",
        "sizezoom",
        SizeZoomBound,
        ("query", "node", "logn", "zoom"),
        _PINBALL,
        hidden=256,
        fit_kwargs=_TWO_NEGATIVES,
        seed_owned_reset=True,
    ),
    # The text-adaptive protocol requires this distinct arm and seed identity.
    # bound is the frozen hashed seed-stream identity for cv_adaptive.bound.
    _head(
        "cv_adaptive.bound",
        "bound",
        M1cModule,
        ("query", "node"),
        _PINBALL,
        hidden=256,
        fit_kwargs=_TWO_NEGATIVES,
    ),
)

HEAD_SPECS = MappingProxyType({spec.name: spec for spec in _SPECS})
HEAD_GROUPS = MappingProxyType(
    {
        "image.all": (
            "tdm",
            "variance_fixedk",
            "zoomaware",
            "direct_pinball",
            "sizeaware",
            "sizezoom",
            "direct_l2",
            "direct_trapezoid",
        ),
    }
)


def get_head_spec(name: str) -> HeadSpec:
    """Return one registered head while rejecting the ambiguous alias."""
    if name == "bound":
        raise ValueError("name: expected cv_adaptive.bound, got 'bound'")
    try:
        return HEAD_SPECS[name]
    except KeyError as exc:
        choices = ", ".join(HEAD_SPECS)
        raise ValueError(f"name: expected one of {choices}, got {name!r}") from exc


def expand_head_spec(value: str) -> tuple[str, ...]:
    """Return the ordered heads that one registered name or group expands to."""
    if value in HEAD_GROUPS:
        return HEAD_GROUPS[value]
    return (get_head_spec(value).name,)


__all__ = [
    "HEAD_GROUPS",
    "HEAD_SPECS",
    "HeadSpec",
    "LossSpec",
    "expand_head_spec",
    "get_head_spec",
]
