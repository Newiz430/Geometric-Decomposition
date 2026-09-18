from .analysis import analyze_geometry_alignment
from .batching import BucketedBatchSampler, build_bucketed_batches, bucket_indices_by_count
from .config import (
    GeometryConfig,
    GeometryConfigError,
    ReservedGeometryFeatureError,
)
from .difference import (
    build_difference_table,
    extract_difference_window,
    summarize_point_difference_table,
)
from .diagnostics import (
    discrete_curvature,
    discrete_torsion,
    summarize_chain_geometry,
)
from .inference import (
    InferenceReasoningTarget,
    build_inference_reasoning_target_from_text,
    maybe_build_inference_reasoning_target_from_sample,
    require_inference_reasoning_target_from_sample,
    resolve_inference_reasoning_target,
)
from .metrics import (
    compute_geometry_distance,
    orthogonal_procrustes_distance,
    reduce_masked_losses,
)
from .monitoring import GeometryMonitor
from .objects import build_geometry_object, normalize_geometry_object
from .pooling import SegmentPooler, pool_segments
from .segmentation import (
    CanonicalReasoningSegments,
    build_canonical_reasoning_segments,
    build_canonical_reasoning_segments_from_sample,
    canonicalize_reasoning_steps,
    normalize_reasoning_text,
    resolve_effective_latent_count,
)
from .svd import CompactSVDResult, compact_svd
from .windows import LocalWindowBatch, build_local_windows

__all__ = [
    "analyze_geometry_alignment",
    "BucketedBatchSampler",
    "CanonicalReasoningSegments",
    "CompactSVDResult",
    "GeometryConfig",
    "GeometryConfigError",
    "GeometryMonitor",
    "InferenceReasoningTarget",
    "LocalWindowBatch",
    "ReservedGeometryFeatureError",
    "SegmentPooler",
    "build_inference_reasoning_target_from_text",
    "bucket_indices_by_count",
    "build_bucketed_batches",
    "build_canonical_reasoning_segments",
    "build_canonical_reasoning_segments_from_sample",
    "build_difference_table",
    "build_geometry_object",
    "build_local_windows",
    "canonicalize_reasoning_steps",
    "compact_svd",
    "compute_geometry_distance",
    "discrete_curvature",
    "discrete_torsion",
    "maybe_build_inference_reasoning_target_from_sample",
    "normalize_geometry_object",
    "normalize_reasoning_text",
    "orthogonal_procrustes_distance",
    "pool_segments",
    "reduce_masked_losses",
    "extract_difference_window",
    "require_inference_reasoning_target_from_sample",
    "resolve_inference_reasoning_target",
    "resolve_effective_latent_count",
    "summarize_point_difference_table",
    "summarize_chain_geometry",
]
