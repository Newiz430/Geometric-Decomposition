from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


SUPPORTED_GEOMETRY_OBJECTS = frozenset(
    {"gram", "u_sigma", "covariance", "v_sigma", "difference"}
)
SUPPORTED_GEOMETRY_METRICS = frozenset(
    {"frobenius", "mse", "smooth_l1", "procrustes"}
)
SUPPORTED_POOLING_MODES = frozenset({"mean", "last", "mean_last_proj"})
SUPPORTED_NORMALIZATIONS = frozenset({"none", "diag"})
SUPPORTED_DIFFERENCE_SCHEMES = frozenset({"central", "forward"})
SUPPORTED_PROCRUSTES_GROUPS = frozenset({"o", "so"})
SUPPORTED_ALIGNMENT_MODES = frozenset({"pointwise", "soft_local", "op_sinkhorn"})
SUPPORTED_TARGET_SPACES = frozenset({"backbone", "decoder"})
SUPPORTED_LATENT_COUNT_MODES = frozenset({"fixed", "sentence"})
SUPPORTED_SVD_MODES = frozenset({"compact"})


class GeometryConfigError(ValueError):
    pass


class ReservedGeometryFeatureError(GeometryConfigError):
    pass


@dataclass(frozen=True)
class GeometryConfig:
    geometry_enable: bool = False
    geometry_object: str = "gram"
    geometry_metric: str = "frobenius"
    geometry_loss_factor: float = 0.0
    geometry_window_size: int = 3
    geometry_pooling: str = "mean"
    geometry_normalization: str = "none"
    geometry_difference_scheme: str = "central"
    geometry_procrustes_group: str = "so"
    svd_mode: str = "compact"
    svd_trunc_rank: Optional[int] = None
    alignment_mode: str = "pointwise"
    geometry_target_space: str = "backbone"
    latent_count_mode: str = "fixed"
    sentence_latent_cap: Optional[int] = None
    geometry_log_interval: int = 100
    geometry_artifact_interval: int = 1000
    geometry_probe_samples: int = 8
    dynamic_latent_mode: str = "disabled"
    halt_head_enable: bool = False
    sinkhorn_mode: str = "disabled"

    def __post_init__(self) -> None:
        object.__setattr__(self, "geometry_object", self.geometry_object.lower())
        object.__setattr__(self, "geometry_metric", self.geometry_metric.lower())
        object.__setattr__(self, "geometry_pooling", self.geometry_pooling.lower())
        object.__setattr__(
            self, "geometry_normalization", self.geometry_normalization.lower()
        )
        object.__setattr__(
            self,
            "geometry_difference_scheme",
            self.geometry_difference_scheme.lower(),
        )
        object.__setattr__(
            self, "geometry_procrustes_group", self.geometry_procrustes_group.lower()
        )
        object.__setattr__(self, "svd_mode", self.svd_mode.lower())
        object.__setattr__(self, "alignment_mode", self.alignment_mode.lower())
        object.__setattr__(
            self, "geometry_target_space", self.geometry_target_space.lower()
        )
        object.__setattr__(self, "latent_count_mode", self.latent_count_mode.lower())
        object.__setattr__(
            self, "dynamic_latent_mode", self.dynamic_latent_mode.lower()
        )
        object.__setattr__(self, "sinkhorn_mode", self.sinkhorn_mode.lower())
        self._validate()

    def _validate(self) -> None:
        _validate_choice("geometry_object", self.geometry_object, SUPPORTED_GEOMETRY_OBJECTS)
        _validate_choice("geometry_metric", self.geometry_metric, SUPPORTED_GEOMETRY_METRICS)
        _validate_choice("geometry_pooling", self.geometry_pooling, SUPPORTED_POOLING_MODES)
        _validate_choice(
            "geometry_normalization",
            self.geometry_normalization,
            SUPPORTED_NORMALIZATIONS,
        )
        _validate_choice(
            "geometry_difference_scheme",
            self.geometry_difference_scheme,
            SUPPORTED_DIFFERENCE_SCHEMES,
        )
        _validate_choice(
            "geometry_procrustes_group",
            self.geometry_procrustes_group,
            SUPPORTED_PROCRUSTES_GROUPS,
        )
        _validate_choice("alignment_mode", self.alignment_mode, SUPPORTED_ALIGNMENT_MODES)
        _validate_choice(
            "geometry_target_space",
            self.geometry_target_space,
            SUPPORTED_TARGET_SPACES,
        )
        _validate_choice(
            "latent_count_mode",
            self.latent_count_mode,
            SUPPORTED_LATENT_COUNT_MODES,
        )
        _validate_choice("svd_mode", self.svd_mode, SUPPORTED_SVD_MODES)

        if self.geometry_object == "difference":
            if self.geometry_difference_scheme == "central":
                if self.geometry_window_size < 3 or self.geometry_window_size % 2 == 0:
                    raise GeometryConfigError(
                        "geometry_window_size must be an odd integer greater than or equal to 3 "
                        "when geometry_object='difference' and geometry_difference_scheme='central'."
                    )
            elif self.geometry_window_size < 2:
                raise GeometryConfigError(
                    "geometry_window_size must be greater than or equal to 2 when "
                    "geometry_object='difference' and geometry_difference_scheme='forward'."
                )
        elif self.geometry_window_size < 3 or self.geometry_window_size % 2 == 0:
            raise GeometryConfigError(
                "geometry_window_size must be an odd integer greater than or equal to 3."
            )
        if self.geometry_loss_factor < 0:
            raise GeometryConfigError("geometry_loss_factor must be non-negative.")
        if self.svd_trunc_rank is not None and self.svd_trunc_rank <= 0:
            raise GeometryConfigError("svd_trunc_rank must be a positive integer.")
        if self.sentence_latent_cap is not None and self.sentence_latent_cap <= 0:
            raise GeometryConfigError("sentence_latent_cap must be a positive integer.")
        if self.geometry_log_interval <= 0:
            raise GeometryConfigError("geometry_log_interval must be positive.")
        if self.geometry_artifact_interval <= 0:
            raise GeometryConfigError("geometry_artifact_interval must be positive.")
        if self.geometry_probe_samples <= 0:
            raise GeometryConfigError("geometry_probe_samples must be positive.")

        if self.geometry_metric == "procrustes" and self.geometry_object not in {
            "gram",
            "covariance",
            "u_sigma",
            "v_sigma",
        }:
            raise GeometryConfigError(
                "geometry_metric='procrustes' requires geometry_object to be "
                "'gram', 'covariance', 'u_sigma', or 'v_sigma'."
            )
        if self.alignment_mode != "pointwise":
            raise ReservedGeometryFeatureError(
                f"alignment_mode='{self.alignment_mode}' is reserved for a future "
                "stage and is not implemented in stage one."
            )
        if self.geometry_target_space != "backbone":
            raise ReservedGeometryFeatureError(
                f"geometry_target_space='{self.geometry_target_space}' is reserved "
                "for a future stage and is not implemented in stage one."
            )
        if self.dynamic_latent_mode != "disabled":
            raise ReservedGeometryFeatureError(
                f"dynamic_latent_mode='{self.dynamic_latent_mode}' is reserved for a "
                "future stage and is not implemented in stage one."
            )
        if self.halt_head_enable:
            raise ReservedGeometryFeatureError(
                "halt_head_enable=True is reserved for a future stage and is not "
                "implemented in stage one."
            )
        if self.sinkhorn_mode != "disabled":
            raise ReservedGeometryFeatureError(
                f"sinkhorn_mode='{self.sinkhorn_mode}' is reserved for a future stage "
                "and is not implemented in stage one."
            )


def _validate_choice(name: str, value: str, supported_values: frozenset[str]) -> None:
    if value not in supported_values:
        supported = ", ".join(sorted(supported_values))
        raise GeometryConfigError(f"{name} must be one of: {supported}. Got: {value!r}")

