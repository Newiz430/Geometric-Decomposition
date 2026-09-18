import html
import json
import os
import shutil
from itertools import combinations
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

try:
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
except ImportError:  # pragma: no cover
    PCA = None
    TSNE = None

from reasoning_geometry import (
    discrete_curvature,
    discrete_torsion,
    summarize_point_difference_table,
)

from src.teacher_vr import compute_teacher_vr_complex, extract_teacher_point_payload


PLOTLY_ASSET_SOURCE = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "assets", "plotly.min.js")
)
TEACHER_START = (158, 202, 225)
TEACHER_END = (8, 48, 107)
STUDENT_START = (252, 187, 161)
STUDENT_END = (153, 0, 13)
VR_EDGE_COLOR = "rgba(90, 90, 90, 0.85)"
VR_TRIANGLE_COLOR = "#a8dadc"
VR_TETRA_COLOR = "#ffd166"
PRINCIPAL_DIRECTION_TEACHER = "#16a34a"
PRINCIPAL_DIRECTION_STUDENT = "#c026d3"
PRINCIPAL_DIRECTION_CONE_MIN_SIZE = 0.30
PRINCIPAL_DIRECTION_CONE_MAX_SIZE = 0.65
PRINCIPAL_DIRECTION_CONE_REF_NORM = 5.0


def _require_pca() -> None:
    if PCA is None:  # pragma: no cover
        raise RuntimeError(
            "trajectory plotting requires scikit-learn to be installed in the local Python environment."
        )


def _require_tsne() -> None:
    if TSNE is None:  # pragma: no cover
        raise RuntimeError(
            "trajectory plotting with method='pca_tsne' requires scikit-learn TSNE support."
        )


def _require_plotly_asset() -> str:
    if not os.path.exists(PLOTLY_ASSET_SOURCE):  # pragma: no cover
        raise RuntimeError(
            "trajectory plotting requires CODI/assets/plotly.min.js for offline interactive rendering."
        )
    return PLOTLY_ASSET_SOURCE


def _ensure_plotly_asset(asset_root: str) -> str:
    source = _require_plotly_asset()
    asset_dir = os.path.join(os.path.abspath(asset_root), "_assets")
    os.makedirs(asset_dir, exist_ok=True)
    target = os.path.join(asset_dir, "plotly.min.js")
    if not os.path.exists(target) or os.path.getsize(target) != os.path.getsize(source):
        shutil.copyfile(source, target)
    return target


def _relative_web_path(source_path: str, target_path: str) -> str:
    return os.path.relpath(target_path, start=os.path.dirname(os.path.abspath(source_path))).replace("\\", "/")


def load_manifest(cache_dir: str) -> Dict[str, Any]:
    manifest_path = os.path.join(cache_dir, "manifest.json")
    with open(manifest_path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def load_epoch_payload(cache_dir: str, file_name: str) -> Dict[str, Any]:
    if torch is None:  # pragma: no cover
        raise RuntimeError("trajectory cache loading requires torch to be installed.")
    return torch.load(os.path.join(cache_dir, file_name), map_location="cpu")


def select_evenly_spaced_epochs(available_epochs: Sequence[int], max_epochs: int) -> List[int]:
    available_epochs = sorted(int(epoch) for epoch in available_epochs)
    if len(available_epochs) <= max_epochs:
        return available_epochs

    indices = np.linspace(0, len(available_epochs) - 1, num=max_epochs)
    selected = []
    for raw_index in indices:
        epoch = available_epochs[int(round(raw_index))]
        if epoch not in selected:
            selected.append(epoch)

    if available_epochs[0] not in selected:
        selected[0] = available_epochs[0]
    if available_epochs[-1] not in selected:
        selected[-1] = available_epochs[-1]
    return sorted(selected)


def _ensure_numpy(tensor_or_array) -> np.ndarray:
    if torch is not None and isinstance(tensor_or_array, torch.Tensor):
        return tensor_or_array.detach().cpu().float().numpy()
    return np.asarray(tensor_or_array, dtype=np.float32)


def _get_teacher_plot_payload(
    record: Dict[str, Any],
    teacher_pooling_mode: str = "mean",
) -> Dict[str, Any]:
    cache_key = f"_teacher_plot_payload_{str(teacher_pooling_mode).lower()}"
    cached = record.get(cache_key)
    if cached is not None:
        return cached

    explicit_point_texts = record.get("teacher_point_texts")
    explicit_point_mode = record.get("teacher_point_mode")
    if explicit_point_texts is not None and explicit_point_mode is not None:
        payload = {
            "states": _ensure_numpy(record["teacher_hidden_states"]).astype(np.float32),
            "labels": [str(label) for label in explicit_point_texts],
            "mode": str(explicit_point_mode),
            "source": "explicit",
            "pooling_mode": str(teacher_pooling_mode),
        }
        record[cache_key] = payload
        return payload

    point_payload = extract_teacher_point_payload(
        record,
        point_mode="auto",
        pooling_mode=teacher_pooling_mode,
    )
    payload = {
        "states": _ensure_numpy(point_payload["states"]).astype(np.float32),
        "labels": list(point_payload["labels"]),
        "mode": str(point_payload["mode"]),
        "pooling_mode": str(point_payload.get("pooling_mode", teacher_pooling_mode)),
    }

    record[cache_key] = payload
    return payload


def _teacher_student_color_key_panel() -> str:
    teacher_color = _hex_color(TEACHER_END)
    student_color = _hex_color(STUDENT_END)
    return f"""
    <div style="padding: 12px 16px; border-bottom: 1px solid #ddd; font-family: sans-serif; display:flex; gap:24px; align-items:center;">
      <div><strong>Color Key:</strong></div>
      <div style="display:flex; align-items:center; gap:8px;">
        <span style="display:inline-block; width:14px; height:14px; border-radius:50%; background:{teacher_color}; border:1px solid #ffffff;"></span>
        <span>Teacher chain (blue)</span>
      </div>
      <div style="display:flex; align-items:center; gap:8px;">
        <span style="display:inline-block; width:14px; height:14px; transform:rotate(45deg); background:{student_color}; border:1px solid #ffffff;"></span>
        <span>Student chain (orange)</span>
      </div>
    </div>
    """


def _display_teacher_cot_text(record: Dict[str, Any]) -> str:
    teacher_cot_text = str(record.get("teacher_cot_text") or "").strip()
    if teacher_cot_text:
        return teacher_cot_text
    return "(not available; teacher chain omitted)"


def _flatten_records(
    records: Sequence[Dict[str, Any]],
    key: str,
    teacher_pooling_mode: str = "mean",
) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    arrays = []
    spans = []
    cursor = 0
    feature_dim = None

    for record in records:
        if key == "teacher_hidden_states":
            array = _get_teacher_plot_payload(record, teacher_pooling_mode)["states"]
        else:
            array = _ensure_numpy(record[key])
        if array.ndim == 1:
            array = array[None, :]
        if feature_dim is None and array.size:
            feature_dim = array.shape[1]
        length = int(array.shape[0])
        spans.append((cursor, cursor + length))
        if length:
            arrays.append(array)
            cursor += length

    if arrays:
        flat = np.concatenate(arrays, axis=0)
    else:
        feature_dim = feature_dim or 1
        flat = np.zeros((0, feature_dim), dtype=np.float32)

    return flat, spans


def _slice_coords(coords: np.ndarray, spans: Sequence[Tuple[int, int]]) -> List[np.ndarray]:
    sequences = []
    for start, end in spans:
        sequences.append(coords[start:end])
    return sequences


def _empty_reduction_info(
    *,
    method: str,
    dims: int,
    input_points: int,
    input_dim: int,
    pca_stage_dims: int = 0,
    ratios: Sequence[float] | None = None,
) -> Dict[str, Any]:
    ratio_values = list(float(value) for value in (ratios or []))
    return {
        "method": str(method),
        "display_dims": int(dims),
        "input_points": int(input_points),
        "input_dim": int(input_dim),
        "pca_stage_dims": int(pca_stage_dims),
        "display_explained_variance_ratio": ratio_values,
        "display_explained_variance_sum": float(sum(ratio_values)),
    }


def _fit_pca_display_projector(
    data: np.ndarray,
    dims: int,
    random_seed: int = 11,
) -> Tuple[np.ndarray, Dict[str, Any], Dict[str, np.ndarray]]:
    _require_pca()
    input_dim = int(data.shape[1]) if data.ndim == 2 else 0
    if data.shape[0] == 0:
        return (
            np.zeros((0, dims), dtype=np.float32),
            _empty_reduction_info(
                method="pca",
                dims=dims,
                input_points=0,
                input_dim=input_dim,
            ),
            {
                "mean": np.zeros((input_dim,), dtype=np.float64),
                "components": np.zeros((0, input_dim), dtype=np.float64),
            },
        )

    if data.shape[0] == 1 or input_dim == 0:
        mean = (
            np.asarray(data[0], dtype=np.float64)
            if data.shape[0] > 0 and input_dim > 0
            else np.zeros((input_dim,), dtype=np.float64)
        )
        return (
            np.zeros((data.shape[0], dims), dtype=np.float32),
            _empty_reduction_info(
                method="pca",
                dims=dims,
                input_points=int(data.shape[0]),
                input_dim=input_dim,
                pca_stage_dims=1 if data.shape[0] > 0 else 0,
                ratios=[0.0] * min(dims, 1),
            ),
            {
                "mean": mean,
                "components": np.zeros((0, input_dim), dtype=np.float64),
            },
        )

    n_components = min(dims, data.shape[0], input_dim)
    reducer = PCA(n_components=n_components, random_state=random_seed)
    reduced = reducer.fit_transform(data)
    coords = np.zeros((data.shape[0], dims), dtype=np.float32)
    coords[:, : reduced.shape[1]] = reduced.astype(np.float32, copy=False)
    ratios = reducer.explained_variance_ratio_[
        : min(dims, len(reducer.explained_variance_ratio_))
    ]
    return (
        coords,
        _empty_reduction_info(
            method="pca",
            dims=dims,
            input_points=int(data.shape[0]),
            input_dim=input_dim,
            pca_stage_dims=int(n_components),
            ratios=ratios.tolist(),
        ),
        {
            "mean": np.asarray(reducer.mean_, dtype=np.float64),
            "components": np.asarray(reducer.components_, dtype=np.float64),
        },
    )


def _project_with_pca_display_projector(
    points: np.ndarray,
    projector: Dict[str, np.ndarray] | None,
    dims: int,
) -> np.ndarray:
    array = _ensure_numpy(points)
    if array.ndim == 1:
        array = array[None, :]
    out = np.zeros((array.shape[0], dims), dtype=np.float32)
    if array.shape[0] == 0 or projector is None:
        return out

    components = np.asarray(projector.get("components"), dtype=np.float64)
    mean = np.asarray(projector.get("mean"), dtype=np.float64)
    if components.ndim != 2 or components.shape[0] == 0:
        return out

    used_dims = min(dims, components.shape[0])
    centered = array.astype(np.float64, copy=False) - mean[None, :]
    projected = centered @ components[:used_dims].T
    out[:, :used_dims] = projected.astype(np.float32, copy=False)
    return out


def _run_pca(data: np.ndarray, dims: int, random_seed: int = 11) -> Tuple[np.ndarray, Dict[str, Any]]:
    coords, info, _ = _fit_pca_display_projector(
        data,
        dims,
        random_seed=random_seed,
    )
    return coords, info


def _reduce(
    data: np.ndarray,
    method: str,
    dims: int,
    random_seed: int,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    _require_pca()
    if data.shape[0] == 0:
        return (
            np.zeros((0, dims), dtype=np.float32),
            _empty_reduction_info(
                method=method,
                dims=dims,
                input_points=0,
                input_dim=int(data.shape[1]) if data.ndim == 2 else 0,
            ),
        )
    if method == "pca":
        return _run_pca(data, dims, random_seed=random_seed)
    if data.shape[0] <= max(2, dims):
        coords, info = _run_pca(data, dims, random_seed=random_seed)
        info["method"] = f"{method}_pca_fallback"
        return coords, info

    pca_dims = min(50, data.shape[1], max(2, data.shape[0] - 1))
    base_reducer = PCA(n_components=pca_dims, random_state=random_seed)
    base = base_reducer.fit_transform(data)
    display_ratios = base_reducer.explained_variance_ratio_[
        : min(dims, len(base_reducer.explained_variance_ratio_))
    ].tolist()
    info = _empty_reduction_info(
        method=method,
        dims=dims,
        input_points=int(data.shape[0]),
        input_dim=int(data.shape[1]),
        pca_stage_dims=int(pca_dims),
        ratios=display_ratios,
    )

    if method == "umap":
        try:
            import umap
        except ImportError as exc:
            raise RuntimeError("UMAP requested but umap-learn is not installed.") from exc

        reducer = umap.UMAP(
            n_components=dims,
            random_state=random_seed,
            transform_seed=random_seed,
        )
        return reducer.fit_transform(base).astype(np.float32), info

    perplexity = min(30, max(2, (data.shape[0] - 1) // 3))
    perplexity = min(perplexity, data.shape[0] - 1)
    if perplexity < 2:
        coords, fallback_info = _run_pca(data, dims, random_seed=random_seed)
        fallback_info["method"] = f"{method}_pca_fallback"
        return coords, fallback_info

    # Match sklearn's historical learning_rate="auto" behavior with the
    # default early_exaggeration=12.0 while staying compatible with older
    # environments that reject the string literal.
    _require_tsne()
    learning_rate = max(float(data.shape[0]) / 48.0, 50.0)
    reducer = TSNE(
        n_components=dims,
        perplexity=perplexity,
        random_state=random_seed,
        init="pca",
        learning_rate=learning_rate,
    )
    return reducer.fit_transform(base).astype(np.float32), info


def reduce_epoch_records(
    records: Sequence[Dict[str, Any]],
    method: str,
    dims: int,
    random_seed: int,
    teacher_pooling_mode: str = "mean",
) -> Dict[str, List[np.ndarray]]:
    teacher_flat, teacher_spans = _flatten_records(
        records,
        "teacher_hidden_states",
        teacher_pooling_mode=teacher_pooling_mode,
    )
    student_flat, student_spans = _flatten_records(records, "student_hidden_states")

    teacher_projector = None
    if method == "pca":
        teacher_coords, teacher_info, teacher_projector = _fit_pca_display_projector(
            teacher_flat,
            dims,
            random_seed=random_seed,
        )
    else:
        teacher_coords, teacher_info = _reduce(
            teacher_flat,
            method=method,
            dims=dims,
            random_seed=random_seed,
        )
    student_projector = None
    if method == "pca":
        student_coords, student_info, student_projector = _fit_pca_display_projector(
            student_flat,
            dims,
            random_seed=random_seed,
        )
    else:
        student_coords, student_info = _reduce(
            student_flat,
            method=method,
            dims=dims,
            random_seed=random_seed,
        )

    combined_arrays = []
    combined_spans = []
    cursor = 0
    for record in records:
        teacher = _get_teacher_plot_payload(record, teacher_pooling_mode)["states"]
        student = _ensure_numpy(record["student_hidden_states"])
        if teacher.ndim == 1:
            teacher = teacher[None, :]
        if student.ndim == 1:
            student = student[None, :]
        merged = np.concatenate([teacher, student], axis=0)
        combined_arrays.append(merged)
        combined_spans.append((cursor, cursor + merged.shape[0], teacher.shape[0], student.shape[0]))
        cursor += merged.shape[0]

    combined_flat = np.concatenate(combined_arrays, axis=0) if combined_arrays else np.zeros((0, 1), dtype=np.float32)
    combined_projector = None
    if method == "pca":
        combined_coords, combined_info, combined_projector = _fit_pca_display_projector(
            combined_flat,
            dims,
            random_seed=random_seed,
        )
    else:
        combined_coords, combined_info = _reduce(
            combined_flat,
            method=method,
            dims=dims,
            random_seed=random_seed,
        )

    combined_teacher_sequences = []
    combined_student_sequences = []
    for start, end, teacher_len, student_len in combined_spans:
        merged_coords = combined_coords[start:end]
        combined_teacher_sequences.append(merged_coords[:teacher_len])
        combined_student_sequences.append(merged_coords[teacher_len:teacher_len + student_len])

    return {
        "teacher": _slice_coords(teacher_coords, teacher_spans),
        "student": _slice_coords(student_coords, student_spans),
        "combined_teacher": combined_teacher_sequences,
        "combined_student": combined_student_sequences,
        "teacher_reduction_info": teacher_info,
        "student_reduction_info": student_info,
        "combined_reduction_info": combined_info,
        "teacher_projector": teacher_projector,
        "student_projector": student_projector,
        "combined_projector": combined_projector,
    }


def render_records_bundle(
    records: Sequence[Dict[str, Any]],
    output_dir: str,
    method: str,
    dims: int,
    random_seed: int,
    title_suffix: str = "",
    render_summary_plots: bool = False,
    teacher_pooling_mode: str = "mean",
    geometry_object: str = "gram",
    geometry_window_size: int = 3,
    geometry_difference_scheme: str = "central",
    principal_direction_cone_scale: float = 1.0,
    trajectory_metrics_enabled: bool = False,
) -> None:
    principal_direction_cone_scale = validate_principal_direction_cone_scale(
        principal_direction_cone_scale
    )
    reduced = reduce_epoch_records(
        records=records,
        method=method,
        dims=dims,
        random_seed=random_seed,
        teacher_pooling_mode=teacher_pooling_mode,
    )
    teacher_principal_segments = _summary_principal_direction_segments(
        records,
        kind="teacher",
        projector=reduced.get("teacher_projector"),
        dims=dims,
        teacher_pooling_mode=teacher_pooling_mode,
    )
    student_principal_segments = _summary_principal_direction_segments(
        records,
        kind="student",
        projector=reduced.get("student_projector"),
        dims=dims,
        teacher_pooling_mode=teacher_pooling_mode,
    )
    combined_teacher_principal_segments = _summary_principal_direction_segments(
        records,
        kind="teacher",
        projector=reduced.get("combined_projector"),
        dims=dims,
        teacher_pooling_mode=teacher_pooling_mode,
    )
    combined_student_principal_segments = _summary_principal_direction_segments(
        records,
        kind="student",
        projector=reduced.get("combined_projector"),
        dims=dims,
        teacher_pooling_mode=teacher_pooling_mode,
    )

    single_dir = os.path.join(output_dir, "single")
    os.makedirs(single_dir, exist_ok=True)
    if render_summary_plots:
        summary_dir = os.path.join(output_dir, "summary")
        os.makedirs(summary_dir, exist_ok=True)

        teacher_title = "Teacher Reasoning Trajectories"
        student_title = "Student Reasoning Trajectories"
        combined_title = "Teacher vs Student Reasoning Trajectories"
        if title_suffix:
            teacher_title = f"{teacher_title} | {title_suffix}"
            student_title = f"{student_title} | {title_suffix}"
            combined_title = f"{combined_title} | {title_suffix}"

        teacher_extra_info_lines: List[str] = []
        student_extra_info_lines: List[str] = []
        combined_extra_info_lines: List[str] = []
        if trajectory_metrics_enabled:
            teacher_resultant_stats = _summary_principal_direction_resultant_length_stats(
                records,
                kind="teacher",
                teacher_pooling_mode=teacher_pooling_mode,
            )
            student_resultant_stats = _summary_principal_direction_resultant_length_stats(
                records,
                kind="student",
                teacher_pooling_mode=teacher_pooling_mode,
            )
            alignment_stats = _teacher_student_principal_direction_alignment_stats(
                records,
                teacher_pooling_mode=teacher_pooling_mode,
            )
            orthogonal_stats = _student_orthogonal_step_strength_stats(records)
            teacher_extra_info_lines.append(
                _format_summary_resultant_length_line(
                    "Teacher principal-direction mean resultant length (high-dim, length-weighted):",
                    teacher_resultant_stats,
                )
            )
            student_extra_info_lines.extend(
                [
                    _format_summary_resultant_length_line(
                        "Student principal-direction mean resultant length (high-dim, length-weighted):",
                        student_resultant_stats,
                    ),
                    _format_student_orthogonal_step_strength_line(
                        "Student mean orthogonal step strength (high-dim):",
                        orthogonal_stats,
                    ),
                ]
            )
            combined_extra_info_lines.extend(
                teacher_extra_info_lines
                + student_extra_info_lines
                + [
                    _format_principal_direction_alignment_line(
                        "Teacher-student principal-axis alignment (high-dim, absolute cosine):",
                        alignment_stats,
                    )
                ]
            )

        write_summary_plot(
            path=os.path.join(summary_dir, "teacher.html"),
            asset_root=output_dir,
            records=records,
            coords_list=reduced["teacher"],
            reduction_info=reduced["teacher_reduction_info"],
            kind="teacher",
            dims=dims,
            title=teacher_title,
            teacher_pooling_mode=teacher_pooling_mode,
            geometry_object=geometry_object,
            geometry_window_size=geometry_window_size,
            geometry_difference_scheme=geometry_difference_scheme,
            principal_direction_segments=teacher_principal_segments,
            extra_info_lines=teacher_extra_info_lines,
            principal_direction_cone_scale=principal_direction_cone_scale,
        )
        write_summary_plot(
            path=os.path.join(summary_dir, "student.html"),
            asset_root=output_dir,
            records=records,
            coords_list=reduced["student"],
            reduction_info=reduced["student_reduction_info"],
            kind="student",
            dims=dims,
            title=student_title,
            geometry_object=geometry_object,
            geometry_window_size=geometry_window_size,
            geometry_difference_scheme=geometry_difference_scheme,
            principal_direction_segments=student_principal_segments,
            extra_info_lines=student_extra_info_lines,
            principal_direction_cone_scale=principal_direction_cone_scale,
        )
        write_combined_summary_plot(
            path=os.path.join(summary_dir, "combined.html"),
            asset_root=output_dir,
            records=records,
            teacher_coords_list=reduced["combined_teacher"],
            student_coords_list=reduced["combined_student"],
            reduction_info=reduced["combined_reduction_info"],
            dims=dims,
            title=combined_title,
            teacher_pooling_mode=teacher_pooling_mode,
            geometry_object=geometry_object,
            geometry_window_size=geometry_window_size,
            geometry_difference_scheme=geometry_difference_scheme,
            teacher_principal_direction_segments=combined_teacher_principal_segments,
            student_principal_direction_segments=combined_student_principal_segments,
            extra_info_lines=combined_extra_info_lines,
            principal_direction_cone_scale=principal_direction_cone_scale,
        )

        if trajectory_metrics_enabled and method == "pca":
            write_summary_plot(
                path=os.path.join(summary_dir, "teacher_chains.html"),
                asset_root=output_dir,
                records=records,
                coords_list=reduced["teacher"],
                reduction_info=reduced["teacher_reduction_info"],
                kind="teacher",
                dims=dims,
                title=f"{teacher_title} | Chains",
                teacher_pooling_mode=teacher_pooling_mode,
                geometry_object=geometry_object,
                geometry_window_size=geometry_window_size,
                geometry_difference_scheme=geometry_difference_scheme,
                principal_direction_segments=teacher_principal_segments,
                extra_info_lines=teacher_extra_info_lines,
                render_principal_directions=False,
                principal_direction_cone_scale=principal_direction_cone_scale,
            )
            write_summary_plot(
                path=os.path.join(summary_dir, "teacher_principal_directions.html"),
                asset_root=output_dir,
                records=records,
                coords_list=reduced["teacher"],
                reduction_info=reduced["teacher_reduction_info"],
                kind="teacher",
                dims=dims,
                title=f"{teacher_title} | Principal Directions",
                teacher_pooling_mode=teacher_pooling_mode,
                geometry_object=geometry_object,
                geometry_window_size=geometry_window_size,
                geometry_difference_scheme=geometry_difference_scheme,
                principal_direction_segments=teacher_principal_segments,
                extra_info_lines=teacher_extra_info_lines,
                render_chains=False,
                principal_direction_cone_scale=principal_direction_cone_scale,
            )
            write_summary_plot(
                path=os.path.join(summary_dir, "student_chains.html"),
                asset_root=output_dir,
                records=records,
                coords_list=reduced["student"],
                reduction_info=reduced["student_reduction_info"],
                kind="student",
                dims=dims,
                title=f"{student_title} | Chains",
                teacher_pooling_mode=teacher_pooling_mode,
                geometry_object=geometry_object,
                geometry_window_size=geometry_window_size,
                geometry_difference_scheme=geometry_difference_scheme,
                principal_direction_segments=student_principal_segments,
                extra_info_lines=student_extra_info_lines,
                render_principal_directions=False,
                principal_direction_cone_scale=principal_direction_cone_scale,
            )
            write_summary_plot(
                path=os.path.join(summary_dir, "student_principal_directions.html"),
                asset_root=output_dir,
                records=records,
                coords_list=reduced["student"],
                reduction_info=reduced["student_reduction_info"],
                kind="student",
                dims=dims,
                title=f"{student_title} | Principal Directions",
                teacher_pooling_mode=teacher_pooling_mode,
                geometry_object=geometry_object,
                geometry_window_size=geometry_window_size,
                geometry_difference_scheme=geometry_difference_scheme,
                principal_direction_segments=student_principal_segments,
                extra_info_lines=student_extra_info_lines,
                render_chains=False,
                principal_direction_cone_scale=principal_direction_cone_scale,
            )
            write_combined_summary_plot(
                path=os.path.join(summary_dir, "combined_chains.html"),
                asset_root=output_dir,
                records=records,
                teacher_coords_list=reduced["combined_teacher"],
                student_coords_list=reduced["combined_student"],
                reduction_info=reduced["combined_reduction_info"],
                dims=dims,
                title=f"{combined_title} | Chains",
                teacher_pooling_mode=teacher_pooling_mode,
                geometry_object=geometry_object,
                geometry_window_size=geometry_window_size,
                geometry_difference_scheme=geometry_difference_scheme,
                teacher_principal_direction_segments=combined_teacher_principal_segments,
                student_principal_direction_segments=combined_student_principal_segments,
                extra_info_lines=combined_extra_info_lines,
                render_principal_directions=False,
                principal_direction_cone_scale=principal_direction_cone_scale,
            )
            write_combined_summary_plot(
                path=os.path.join(summary_dir, "combined_principal_directions.html"),
                asset_root=output_dir,
                records=records,
                teacher_coords_list=reduced["combined_teacher"],
                student_coords_list=reduced["combined_student"],
                reduction_info=reduced["combined_reduction_info"],
                dims=dims,
                title=f"{combined_title} | Principal Directions",
                teacher_pooling_mode=teacher_pooling_mode,
                geometry_object=geometry_object,
                geometry_window_size=geometry_window_size,
                geometry_difference_scheme=geometry_difference_scheme,
                teacher_principal_direction_segments=combined_teacher_principal_segments,
                student_principal_direction_segments=combined_student_principal_segments,
                extra_info_lines=combined_extra_info_lines,
                render_chains=False,
                principal_direction_cone_scale=principal_direction_cone_scale,
            )

    for record, teacher_coords, student_coords in zip(
        records,
        reduced["combined_teacher"],
        reduced["combined_student"],
    ):
        file_name = single_task_file_name(record)
        item_title = f"Task {int(record['task_id'])}"
        if title_suffix:
            item_title = f"{item_title} | {title_suffix}"
        write_single_combined_plot(
            path=os.path.join(single_dir, file_name),
            asset_root=output_dir,
            record=record,
            teacher_coords=teacher_coords,
            student_coords=student_coords,
            reduction_info=reduced["combined_reduction_info"],
            dims=dims,
            title=item_title,
            teacher_pooling_mode=teacher_pooling_mode,
            geometry_object=geometry_object,
            geometry_window_size=geometry_window_size,
            geometry_difference_scheme=geometry_difference_scheme,
            include_trajectory_metrics=trajectory_metrics_enabled,
        )


def single_task_file_name(record: Dict[str, Any]) -> str:
    correctness = "true" if bool(record.get("student_correct")) else "false"
    return f"task_{int(record['task_id']):05d}_{correctness}.html"


def render_teacher_vr_bundle(
    records: Sequence[Dict[str, Any]],
    output_dir: str,
    method: str,
    random_seed: int,
    point_mode: str,
    vr_mode: str,
    local_window: int,
    title_suffix: str = "",
    teacher_pooling_mode: str = "mean",
) -> None:
    teacher_vr_dir = os.path.join(output_dir, "teacher_vr")
    os.makedirs(teacher_vr_dir, exist_ok=True)
    legacy_reduced = reduce_epoch_records(
        records=records,
        method=method,
        dims=3,
        random_seed=random_seed,
        teacher_pooling_mode=teacher_pooling_mode,
    )

    for record_index, record in enumerate(records):
        point_payload = extract_teacher_point_payload(
            record=record,
            point_mode=point_mode,
            pooling_mode=teacher_pooling_mode,
        )
        point_states = point_payload["states"]
        legacy_teacher_coords = legacy_reduced["combined_teacher"][record_index]
        if point_mode == "auto" and legacy_teacher_coords.shape[0] == point_states.shape[0]:
            coords = legacy_teacher_coords.astype(np.float32, copy=False)
        else:
            coords, _ = _reduce(
                point_states,
                method=method,
                dims=3,
                random_seed=random_seed,
            )
        vr_payload = compute_teacher_vr_complex(
            point_states=point_states,
            mode=vr_mode,
            local_window=local_window,
        )

        item_title = f"Task {int(record['task_id'])} | Teacher VR"
        if title_suffix:
            item_title = f"{item_title} | {title_suffix}"
        write_teacher_vr_plot(
            path=os.path.join(teacher_vr_dir, f"task_{int(record['task_id']):05d}.html"),
            asset_root=output_dir,
            record=record,
            point_payload=point_payload,
            vr_payload=vr_payload,
            coords=coords,
            title=item_title,
        )


def _hex_color(rgb: Tuple[int, int, int]) -> str:
    return "#{:02x}{:02x}{:02x}".format(*rgb)


def gradient_colors(length: int, start_rgb: Tuple[int, int, int], end_rgb: Tuple[int, int, int]) -> List[str]:
    if length <= 0:
        return []
    if length == 1:
        return [_hex_color(end_rgb)]

    colors = []
    for index in range(length):
        ratio = index / (length - 1)
        rgb = tuple(
            int(round(start_rgb[channel] + (end_rgb[channel] - start_rgb[channel]) * ratio))
            for channel in range(3)
        )
        colors.append(_hex_color(rgb))
    return colors


def _coords_to_lists(coords: np.ndarray, dims: int):
    if coords.size == 0:
        return [[] for _ in range(dims)]
    return [coords[:, dim].astype(float).tolist() for dim in range(dims)]


def _build_trace_meta(
    *,
    task_id: int | None = None,
    chain_index: int | None = None,
    chain_role: str | None = None,
    trace_role: str | None = None,
    segment_index: int | None = None,
) -> Dict[str, Any] | None:
    meta: Dict[str, Any] = {}
    if task_id is not None:
        meta["task_id"] = int(task_id)
    if chain_index is not None:
        meta["chain_index"] = int(chain_index)
    if chain_role is not None:
        meta["chain_role"] = str(chain_role)
    if trace_role is not None:
        meta["trace_role"] = str(trace_role)
    if segment_index is not None:
        meta["segment_index"] = int(segment_index)
    return meta or None


def _principal_direction_color(
    chain_role: str | None,
    fallback: str,
) -> str:
    if chain_role == "teacher":
        return PRINCIPAL_DIRECTION_TEACHER
    if chain_role == "student":
        return PRINCIPAL_DIRECTION_STUDENT
    return fallback


def _principal_direction_tip_symbol_2d(delta: np.ndarray) -> str:
    if delta.shape[0] < 2:
        return "diamond"
    if abs(float(delta[0])) >= abs(float(delta[1])):
        return "triangle-right" if float(delta[0]) >= 0.0 else "triangle-left"
    return "triangle-up" if float(delta[1]) >= 0.0 else "triangle-down"


def validate_principal_direction_cone_scale(scale: float) -> float:
    scale = float(scale)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("principal_direction_cone_scale must be positive.")
    return scale


def _principal_direction_cone_size(norm: float, scale: float = 1.0) -> float:
    scale = validate_principal_direction_cone_scale(scale)
    normalized = max(0.0, min(float(norm) / PRINCIPAL_DIRECTION_CONE_REF_NORM, 1.0))
    size_ratio = normalized ** 0.5
    return scale * (
        PRINCIPAL_DIRECTION_CONE_MIN_SIZE
        + (PRINCIPAL_DIRECTION_CONE_MAX_SIZE - PRINCIPAL_DIRECTION_CONE_MIN_SIZE) * size_ratio
    )


def _build_principal_direction_cone_trace(
    end: np.ndarray,
    delta: np.ndarray,
    arrow_color: str,
    *,
    name: str,
    meta: Dict[str, Any] | None,
    principal_direction_cone_scale: float = 1.0,
) -> Dict[str, Any]:
    norm = float(np.linalg.norm(delta[:3]))
    unit = delta[:3] / norm
    cone_size = _principal_direction_cone_size(norm, scale=principal_direction_cone_scale)
    trace: Dict[str, Any] = {
        "type": "cone",
        "name": name,
        "showlegend": False,
        "hoverinfo": "skip",
        "showscale": False,
        "colorscale": [[0.0, arrow_color], [1.0, arrow_color]],
        "cmin": 0.0,
        "cmax": 1.0,
        "anchor": "tip",
        "sizemode": "absolute",
        "sizeref": cone_size,
        "x": [float(end[0])],
        "y": [float(end[1])],
        "z": [float(end[2])],
        "u": [float(unit[0])],
        "v": [float(unit[1])],
        "w": [float(unit[2])],
    }
    if meta is not None:
        trace["meta"] = dict(meta)
    return trace


def _build_marker_trace(
    coords: np.ndarray,
    texts: Sequence[str],
    colors: Sequence[str],
    dims: int,
    name: str,
    symbol: str,
    showlegend: bool,
    task_id: int | None = None,
    chain_index: int | None = None,
    chain_role: str | None = None,
):
    axes = _coords_to_lists(coords, dims)
    trace_type = "scatter3d" if dims == 3 else "scattergl"
    trace = {
        "type": trace_type,
        "mode": "markers",
        "name": name,
        "showlegend": showlegend,
        "text": list(texts),
        "hoverinfo": "text",
        "marker": {
            "size": 6 if dims == 2 else 4,
            "color": list(colors),
            "symbol": symbol,
            "line": {"width": 0.4, "color": "#ffffff"},
        },
    }
    meta = _build_trace_meta(
        task_id=task_id,
        chain_index=chain_index,
        chain_role=chain_role,
        trace_role="marker",
    )
    if meta is not None:
        trace["meta"] = meta
    if dims == 3:
        trace["x"], trace["y"], trace["z"] = axes
    else:
        trace["x"], trace["y"] = axes
    return trace


def _build_segment_traces(
    coords: np.ndarray,
    colors: Sequence[str],
    dims: int,
    task_id: int | None = None,
    chain_index: int | None = None,
    chain_role: str | None = None,
):
    traces = []
    if coords.shape[0] < 2:
        return traces

    trace_type = "scatter3d" if dims == 3 else "scattergl"
    for index in range(coords.shape[0] - 1):
        trace = {
            "type": trace_type,
            "mode": "lines",
            "hoverinfo": "skip",
            "showlegend": False,
            "line": {
                "color": colors[min(index + 1, len(colors) - 1)],
                "width": 3,
            },
        }
        meta = _build_trace_meta(
            task_id=task_id,
            chain_index=chain_index,
            chain_role=chain_role,
            trace_role="segment",
            segment_index=index,
        )
        if meta is not None:
            trace["meta"] = meta
        if dims == 3:
            trace["x"] = [float(coords[index, 0]), float(coords[index + 1, 0])]
            trace["y"] = [float(coords[index, 1]), float(coords[index + 1, 1])]
            trace["z"] = [float(coords[index, 2]), float(coords[index + 1, 2])]
        else:
            trace["x"] = [float(coords[index, 0]), float(coords[index + 1, 0])]
            trace["y"] = [float(coords[index, 1]), float(coords[index + 1, 1])]
        traces.append(trace)
    return traces


def _build_principal_direction_traces(
    start_coord: np.ndarray,
    end_coord: np.ndarray,
    color: str,
    dims: int,
    *,
    name: str,
    showlegend: bool,
    task_id: int | None = None,
    chain_index: int | None = None,
    chain_role: str | None = None,
    principal_direction_cone_scale: float = 1.0,
) -> List[Dict[str, Any]]:
    start = _ensure_numpy(start_coord).reshape(-1)
    end = _ensure_numpy(end_coord).reshape(-1)
    if start.shape[0] < dims or end.shape[0] < dims:
        return []
    if not np.isfinite(start[:dims]).all() or not np.isfinite(end[:dims]).all():
        return []
    delta = end[:dims] - start[:dims]
    if float(np.linalg.norm(delta)) <= 1e-8:
        return []

    trace_type = "scatter3d" if dims == 3 else "scattergl"
    arrow_color = _principal_direction_color(chain_role, color)
    line_trace = {
        "type": trace_type,
        "mode": "lines",
        "name": name,
        "showlegend": showlegend,
        "hoverinfo": "skip",
        "line": {"color": arrow_color, "width": 5 if dims == 3 else 4},
    }
    meta = _build_trace_meta(
        task_id=task_id,
        chain_index=chain_index,
        chain_role=chain_role,
        trace_role="principal_direction",
    )
    if meta is not None:
        line_trace["meta"] = dict(meta)

    if dims == 3:
        line_trace["x"] = [float(start[0]), float(end[0])]
        line_trace["y"] = [float(start[1]), float(end[1])]
        line_trace["z"] = [float(start[2]), float(end[2])]
        cone_trace = _build_principal_direction_cone_trace(
            end,
            delta,
            arrow_color,
            name=name,
            meta=meta,
            principal_direction_cone_scale=principal_direction_cone_scale,
        )
        return [line_trace, cone_trace]

    start_trace = {
        "type": trace_type,
        "mode": "markers",
        "name": name,
        "showlegend": False,
        "hoverinfo": "skip",
        "marker": {
            "size": 9,
            "color": "#ffffff",
            "symbol": "circle",
            "line": {"width": 2.0, "color": arrow_color},
        },
    }
    tip_trace = {
        "type": trace_type,
        "mode": "markers",
        "name": name,
        "showlegend": False,
        "hoverinfo": "skip",
        "marker": {
            "size": 11,
            "color": arrow_color,
            "symbol": _principal_direction_tip_symbol_2d(delta),
            "line": {"width": 1.0, "color": "#ffffff"},
        },
    }
    if meta is not None:
        start_trace["meta"] = dict(meta)
        tip_trace["meta"] = dict(meta)
    line_trace["x"] = [float(start[0]), float(end[0])]
    line_trace["y"] = [float(start[1]), float(end[1])]
    start_trace["x"] = [float(start[0])]
    start_trace["y"] = [float(start[1])]
    tip_trace["x"] = [float(end[0])]
    tip_trace["y"] = [float(end[1])]
    return [line_trace, start_trace, tip_trace]


def _build_chain_geometry_cache(chain: np.ndarray) -> Dict[str, Any]:
    chain_tensor = torch.as_tensor(chain, dtype=torch.float32)
    if chain_tensor.ndim == 1:
        chain_tensor = chain_tensor.unsqueeze(0)
    if chain_tensor.numel() == 0:
        return {
            "curvature": torch.empty(0),
            "curvature_mask": torch.empty(0, dtype=torch.bool),
            "torsion": torch.empty(0),
            "torsion_mask": torch.empty(0, dtype=torch.bool),
        }
    curvature, curvature_mask = discrete_curvature(chain_tensor.unsqueeze(0))
    torsion, torsion_mask = discrete_torsion(chain_tensor.unsqueeze(0))
    return {
        "curvature": curvature.squeeze(0).detach().cpu(),
        "curvature_mask": curvature_mask.squeeze(0).detach().cpu(),
        "torsion": torsion.squeeze(0).detach().cpu(),
        "torsion_mask": torsion_mask.squeeze(0).detach().cpu(),
    }


def _format_preview(values: Sequence[float]) -> str:
    return "[" + ", ".join(f"{float(value):.4g}" for value in values) + "]"


def _difference_hover_lines(
    chain: np.ndarray,
    point_index: int,
    *,
    geometry_object: str,
    geometry_window_size: int,
    geometry_difference_scheme: str,
    chain_geometry: Dict[str, Any],
) -> List[str]:
    if str(geometry_object).lower() != "difference":
        return []

    lines = [
        f"difference_scheme: {html.escape(str(geometry_difference_scheme))}",
        f"difference_window_size: {int(geometry_window_size)}",
    ]
    try:
        summary = summarize_point_difference_table(
            torch.as_tensor(chain, dtype=torch.float32),
            point_index=point_index,
            window_size=int(geometry_window_size),
            scheme=str(geometry_difference_scheme),
        )
    except ValueError as exc:
        lines.append(f"difference_window: invalid ({html.escape(str(exc))})")
        return lines

    if summary is None:
        lines.append("difference_window: n/a")
    else:
        lines.append(
            f"difference_window: [{summary['window_start']}, {summary['window_end']}]"
        )
        for row in summary["rows"]:
            lines.append(
                "difference_order_{order}: norm={norm:.6g}, preview={preview}".format(
                    order=int(row["order"]),
                    norm=float(row["norm"]),
                    preview=html.escape(_format_preview(row["preview"])),
                )
            )

    curvature = chain_geometry["curvature"]
    curvature_mask = chain_geometry["curvature_mask"]
    if (
        point_index > 0
        and point_index - 1 < curvature.numel()
        and bool(curvature_mask[point_index - 1].item())
    ):
        lines.append(
            f"chain_curvature_at_index: {float(curvature[point_index - 1].item()):.6g}"
        )
    else:
        lines.append("chain_curvature_at_index: n/a")

    torsion = chain_geometry["torsion"]
    torsion_mask = chain_geometry["torsion_mask"]
    if point_index < torsion.numel() and bool(torsion_mask[point_index].item()):
        lines.append(
            f"chain_torsion_window_start_here: {float(torsion[point_index].item()):.6g}"
        )
    else:
        lines.append("chain_torsion_window_start_here: n/a")
    return lines


def build_teacher_hover(
    record: Dict[str, Any],
    teacher_pooling_mode: str = "mean",
    geometry_object: str = "gram",
    geometry_window_size: int = 3,
    geometry_difference_scheme: str = "central",
) -> List[str]:
    accuracy = "correct" if record["student_correct"] else "wrong"
    payload = _get_teacher_plot_payload(record, teacher_pooling_mode)
    chain_geometry = _build_chain_geometry_cache(payload["states"])
    if payload["mode"] == "step":
        hover_texts = []
        for step_index, label in enumerate(payload["labels"]):
            lines = [
                f"task_id: {record['task_id']}",
                f"step_index: {step_index}",
                f"step: {html.escape(label)}",
                f"student_accuracy: {accuracy}",
                f"student_prediction: {html.escape(str(record['student_prediction_text']))}",
            ]
            lines.extend(
                _difference_hover_lines(
                    payload["states"],
                    step_index,
                    geometry_object=geometry_object,
                    geometry_window_size=geometry_window_size,
                    geometry_difference_scheme=geometry_difference_scheme,
                    chain_geometry=chain_geometry,
                )
            )
            hover_texts.append("<br>".join(lines))
        return hover_texts

    hover_texts = []
    for token_index, token in enumerate(payload["labels"]):
        lines = [
            f"task_id: {record['task_id']}",
            f"token_index: {token_index}",
            f"token: {html.escape(token)}",
            f"student_accuracy: {accuracy}",
            f"student_prediction: {html.escape(str(record['student_prediction_text']))}",
        ]
        lines.extend(
            _difference_hover_lines(
                payload["states"],
                token_index,
                geometry_object=geometry_object,
                geometry_window_size=geometry_window_size,
                geometry_difference_scheme=geometry_difference_scheme,
                chain_geometry=chain_geometry,
            )
        )
        hover_texts.append("<br>".join(lines))
    return hover_texts


def build_student_hover(
    record: Dict[str, Any],
    geometry_object: str = "gram",
    geometry_window_size: int = 3,
    geometry_difference_scheme: str = "central",
) -> List[str]:
    accuracy = "correct" if record["student_correct"] else "wrong"
    student_states = _ensure_numpy(record["student_hidden_states"])
    total_steps = student_states.shape[0]
    eval_steps = record.get("student_eval_latent_count")
    plot_steps = record.get("student_plot_latent_count", total_steps)
    step_texts = record.get("student_step_texts") or []
    step_text_offset = max(0, total_steps - len(step_texts)) if step_texts else 0
    chain_geometry = _build_chain_geometry_cache(student_states)
    hover_texts = []
    for step_index in range(total_steps):
        lines = [
            f"task_id: {record['task_id']}",
            f"latent_step: {step_index}",
            f"student_accuracy: {accuracy}",
            f"student_prediction: {html.escape(str(record['student_prediction_text']))}",
        ]
        if step_texts and step_index < step_text_offset:
            lines.append("student_seed_step: question-conditioned seed latent")
        mapped_step_index = step_index - step_text_offset
        if 0 <= mapped_step_index < len(step_texts) and str(step_texts[mapped_step_index]).strip():
            lines.append(
                f"decoded_step_text: {html.escape(str(step_texts[mapped_step_index]))}"
            )
        if eval_steps is not None:
            lines.append(f"eval_latent_budget: {int(eval_steps)}")
        if plot_steps is not None:
            lines.append(f"plot_latent_budget: {int(plot_steps)}")
        if eval_steps is not None and step_index == int(eval_steps) - 1:
            lines.append("student_eval_final_step: final output used for accuracy")
        if eval_steps is not None and step_index >= int(eval_steps):
            lines.append("student_plot_only_step: excluded from answer generation")
        elif step_index == total_steps - 1:
            lines.append("student_final_step: final output")
        lines.extend(
            _difference_hover_lines(
                student_states,
                step_index,
                geometry_object=geometry_object,
                geometry_window_size=geometry_window_size,
                geometry_difference_scheme=geometry_difference_scheme,
                chain_geometry=chain_geometry,
            )
        )
        hover_texts.append("<br>".join(lines))
    return hover_texts


def _format_threshold(value: float) -> str:
    return f"{float(value):.6g}"


def _teacher_vr_simplex_name(simplex: Dict[str, Any]) -> str:
    simplex_size = len(simplex["vertices"])
    if simplex_size == 1:
        return "vertex"
    if simplex_size == 2:
        return "edge"
    if simplex_size == 3:
        return "triangle"
    if simplex_size == 4:
        return "tetrahedron"
    return f"{simplex['dimension']}-simplex"


def _teacher_vr_vertex_lines(simplex: Dict[str, Any], point_payload: Dict[str, Any]) -> str:
    parts = []
    labels = point_payload["labels"]
    for vertex_index in simplex["vertices"]:
        label = labels[vertex_index] if vertex_index < len(labels) else ""
        parts.append(f"{vertex_index}: {html.escape(str(label))}")
    return "<br>".join(parts)


def _teacher_vr_simplex_detail_html(simplex: Dict[str, Any], point_payload: Dict[str, Any]) -> str:
    simplex_name = _teacher_vr_simplex_name(simplex)
    vertex_list = ", ".join(str(vertex) for vertex in simplex["vertices"])
    return (
        f"<div><strong>Simplex Type:</strong> {simplex_name}</div>"
        f"<div><strong>Vertices:</strong> [{vertex_list}]</div>"
        f"<div><strong>Birth Threshold:</strong> {_format_threshold(simplex['birth'])}</div>"
        f"<div style=\"margin-top:8px;\"><strong>Vertex Labels:</strong><br>{_teacher_vr_vertex_lines(simplex, point_payload)}</div>"
    )


def _teacher_vr_metadata_panel(record: Dict[str, Any], point_payload: Dict[str, Any], vr_payload: Dict[str, Any]) -> str:
    tetra_note = ""
    if vr_payload["mode"] == "local" and not vr_payload["has_tetrahedron_threshold"]:
        tetra_note = "<div><strong>Local 3-simplex:</strong> not found, edge-threshold fallback used</div>"

    return f"""
    <div style="padding: 16px; border-bottom: 1px solid #ddd; font-family: sans-serif;">
      <div><strong>Task ID:</strong> {record['task_id']}</div>
      <div><strong>VR Mode:</strong> {html.escape(str(vr_payload['mode']))}</div>
      <div><strong>Point Source:</strong> {html.escape(str(point_payload['source']))}</div>
      <div><strong>Teacher Point Count:</strong> {vr_payload['point_count']}</div>
      <div><strong>Display Threshold:</strong> {_format_threshold(vr_payload['display_threshold'])}</div>
      <div><strong>Display Rule:</strong> {html.escape(str(vr_payload['display_reason']))}</div>
      {tetra_note}
      <div><strong>Question:</strong> {html.escape(record['question'])}</div>
      <div><strong>Teacher CoT:</strong> {html.escape(_display_teacher_cot_text(record))}</div>
    </div>
    """


def _teacher_vr_detail_panel(vr_payload: Dict[str, Any]) -> str:
    summary = (
        f"<div><strong>Display Threshold:</strong> {_format_threshold(vr_payload['display_threshold'])}</div>"
        "<div style=\"margin-top:8px;\">Click a VR edge, triangle, or tetrahedron to inspect its birth threshold.</div>"
    )
    return f"""
    <div style="display:grid; grid-template-columns:minmax(280px, 360px) 1fr; gap:16px; padding:16px; font-family:sans-serif;">
      <div id="simplex-detail" style="border:1px solid #ddd; border-radius:8px; padding:12px; min-height:110px;">
        {summary}
      </div>
      <div style="border:1px solid #ddd; border-radius:8px; padding:12px;">
        <div><strong>Visible at display threshold</strong></div>
        <div>Edges: {len(vr_payload['visible_edges'])}</div>
        <div>Triangles: {len(vr_payload['visible_triangles'])}</div>
        <div>Tetrahedra: {len(vr_payload['visible_tetrahedra'])}</div>
      </div>
    </div>
    """


def _teacher_vr_simplex_table(point_payload: Dict[str, Any], vr_payload: Dict[str, Any]) -> str:
    rows = []
    for simplex in vr_payload["simplices"]:
        rows.append(
            "<tr>"
            f"<td style=\"padding:6px 8px; border-bottom:1px solid #eee;\">{_teacher_vr_simplex_name(simplex)}</td>"
            f"<td style=\"padding:6px 8px; border-bottom:1px solid #eee;\">{simplex['dimension']}</td>"
            f"<td style=\"padding:6px 8px; border-bottom:1px solid #eee;\">[{', '.join(str(vertex) for vertex in simplex['vertices'])}]</td>"
            f"<td style=\"padding:6px 8px; border-bottom:1px solid #eee;\">{_format_threshold(simplex['birth'])}</td>"
            f"<td style=\"padding:6px 8px; border-bottom:1px solid #eee;\">{_teacher_vr_vertex_lines(simplex, point_payload)}</td>"
            "</tr>"
        )

    table_rows = "".join(rows) if rows else (
        "<tr><td colspan=\"5\" style=\"padding:8px;\">No simplices available for this task.</td></tr>"
    )
    return f"""
    <div style="padding: 0 16px 16px 16px; font-family: sans-serif;">
      <div style="font-weight:600; margin-bottom:8px;">All Simplices And Birth Thresholds</div>
      <div style="max-height:36vh; overflow:auto; border:1px solid #ddd; border-radius:8px;">
        <table style="width:100%; border-collapse:collapse; font-size:13px;">
          <thead style="position:sticky; top:0; background:#fafafa;">
            <tr>
              <th style="text-align:left; padding:8px;">Type</th>
              <th style="text-align:left; padding:8px;">Dimension</th>
              <th style="text-align:left; padding:8px;">Vertices</th>
              <th style="text-align:left; padding:8px;">Birth</th>
              <th style="text-align:left; padding:8px;">Labels</th>
            </tr>
          </thead>
          <tbody>{table_rows}</tbody>
        </table>
      </div>
    </div>
    """


def _build_teacher_vr_hover(record: Dict[str, Any], point_payload: Dict[str, Any]) -> List[str]:
    accuracy = "correct" if record["student_correct"] else "wrong"
    if point_payload["mode"] == "step":
        return [
            (
                f"task_id: {record['task_id']}<br>"
                f"step_index: {step_index}<br>"
                f"point_source: {html.escape(str(point_payload['source']))}<br>"
                f"step: {html.escape(str(label))}<br>"
                f"student_accuracy: {accuracy}<br>"
                f"student_prediction: {html.escape(str(record['student_prediction_text']))}"
            )
            for step_index, label in enumerate(point_payload["labels"])
        ]

    return [
        (
            f"task_id: {record['task_id']}<br>"
            f"token_index: {token_index}<br>"
            f"token: {html.escape(str(label))}<br>"
            f"student_accuracy: {accuracy}<br>"
            f"student_prediction: {html.escape(str(record['student_prediction_text']))}"
        )
        for token_index, label in enumerate(point_payload["labels"])
    ]


def _build_teacher_vr_edge_trace(coords: np.ndarray, simplex: Dict[str, Any], point_payload: Dict[str, Any]) -> Dict[str, Any]:
    vertex_a, vertex_b = simplex["vertices"]
    return {
        "type": "scatter3d",
        "mode": "lines",
        "showlegend": False,
        "name": "VR edge",
        "x": [float(coords[vertex_a, 0]), float(coords[vertex_b, 0])],
        "y": [float(coords[vertex_a, 1]), float(coords[vertex_b, 1])],
        "z": [float(coords[vertex_a, 2]), float(coords[vertex_b, 2])],
        "line": {"color": VR_EDGE_COLOR, "width": 2},
        "hovertemplate": (
            f"edge [{vertex_a}, {vertex_b}]<br>"
            f"birth: {_format_threshold(simplex['birth'])}<extra></extra>"
        ),
        "meta": {"detail_html": _teacher_vr_simplex_detail_html(simplex, point_payload)},
    }


def _build_teacher_vr_triangle_trace(coords: np.ndarray, simplex: Dict[str, Any], point_payload: Dict[str, Any]) -> Dict[str, Any]:
    simplex_coords = coords[list(simplex["vertices"])]
    return {
        "type": "mesh3d",
        "showlegend": False,
        "name": "VR triangle",
        "x": simplex_coords[:, 0].astype(float).tolist(),
        "y": simplex_coords[:, 1].astype(float).tolist(),
        "z": simplex_coords[:, 2].astype(float).tolist(),
        "i": [0],
        "j": [1],
        "k": [2],
        "color": VR_TRIANGLE_COLOR,
        "opacity": 0.35,
        "flatshading": True,
        "hovertemplate": (
            f"triangle [{', '.join(str(vertex) for vertex in simplex['vertices'])}]<br>"
            f"birth: {_format_threshold(simplex['birth'])}<extra></extra>"
        ),
        "meta": {"detail_html": _teacher_vr_simplex_detail_html(simplex, point_payload)},
    }


def _build_teacher_vr_tetra_trace(coords: np.ndarray, simplex: Dict[str, Any], point_payload: Dict[str, Any]) -> Dict[str, Any]:
    simplex_coords = coords[list(simplex["vertices"])]
    return {
        "type": "mesh3d",
        "showlegend": False,
        "name": "VR tetrahedron",
        "x": simplex_coords[:, 0].astype(float).tolist(),
        "y": simplex_coords[:, 1].astype(float).tolist(),
        "z": simplex_coords[:, 2].astype(float).tolist(),
        "i": [0, 0, 0, 1],
        "j": [1, 1, 2, 2],
        "k": [2, 3, 3, 3],
        "color": VR_TETRA_COLOR,
        "opacity": 0.22,
        "flatshading": True,
        "hovertemplate": (
            f"tetrahedron [{', '.join(str(vertex) for vertex in simplex['vertices'])}]<br>"
            f"birth: {_format_threshold(simplex['birth'])}<extra></extra>"
        ),
        "meta": {"detail_html": _teacher_vr_simplex_detail_html(simplex, point_payload)},
    }


def _teacher_vr_click_script(vr_payload: Dict[str, Any]) -> str:
    default_detail_html = (
        f"<div><strong>Display Threshold:</strong> {_format_threshold(vr_payload['display_threshold'])}</div>"
        "<div style=\"margin-top:8px;\">Click a VR edge, triangle, or tetrahedron to inspect its birth threshold.</div>"
    )
    return f"""
    const simplexDetailDiv = document.getElementById('simplex-detail');
    const defaultDetailHtml = {json.dumps(default_detail_html, ensure_ascii=False)};
    if (simplexDetailDiv) {{
      simplexDetailDiv.innerHTML = defaultDetailHtml;
      plotDiv.on('plotly_click', function(event) {{
        if (!event || !event.points || !event.points.length) {{
          return;
        }}
        const traceMeta = event.points[0].data && event.points[0].data.meta ? event.points[0].data.meta : null;
        if (traceMeta && traceMeta.detail_html) {{
          simplexDetailDiv.innerHTML = traceMeta.detail_html;
        }}
      }});
    }}
    """


def _single_task_metadata_panel(record: Dict[str, Any]) -> str:
    accuracy = "correct" if record["student_correct"] else "wrong"
    return f"""
    {_teacher_student_color_key_panel()}
    <div style="padding: 16px; border-bottom: 1px solid #ddd; font-family: sans-serif;">
      <div><strong>Task ID:</strong> {record['task_id']}</div>
      <div><strong>Student Accuracy:</strong> {accuracy}</div>
      <div><strong>Question:</strong> {html.escape(record['question'])}</div>
      <div><strong>Teacher CoT:</strong> {html.escape(_display_teacher_cot_text(record))}</div>
      <div><strong>Gold Answer:</strong> {html.escape(str(record['answer_text']))}</div>
      <div><strong>Student Final Output:</strong> {html.escape(str(record['student_prediction_text']))}</div>
    </div>
    """


def _format_reduction_info_line(info: Dict[str, Any] | None) -> str:
    if not info:
        return "<div><strong>Reduction:</strong> n/a</div>"
    method = str(info.get("method", "unknown"))
    ratios = [float(value) for value in info.get("display_explained_variance_ratio", [])]
    if ratios:
        ratio_text = ", ".join(f"PC{index + 1}={100.0 * value:.2f}%" for index, value in enumerate(ratios))
        sum_text = f"{100.0 * float(info.get('display_explained_variance_sum', 0.0)):.2f}%"
    else:
        ratio_text = "n/a"
        sum_text = "n/a"
    if method == "pca":
        label = "PCA explained variance"
    elif method == "pca_tsne":
        label = "Pre-TSNE PCA explained variance"
    elif method == "umap":
        label = "Pre-UMAP PCA explained variance"
    else:
        label = f"{method} explained variance"
    return (
        f"<div><strong>{html.escape(label)}:</strong> "
        f"{html.escape(ratio_text)} | cumulative={html.escape(sum_text)} | "
        f"fit points: {int(info.get('input_points', 0))}</div>"
    )


def _first_segment_vector(chain: np.ndarray) -> np.ndarray | None:
    chain = _ensure_numpy(chain)
    if chain.ndim == 1:
        chain = chain[None, :]
    if chain.shape[0] < 2:
        return None
    vector = chain[1].astype(np.float64, copy=False) - chain[0].astype(np.float64, copy=False)
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm <= 1e-12:
        return None
    return vector


def _chain_progress_reference(
    chain: np.ndarray,
    *,
    eps: float = 1e-12,
) -> np.ndarray | None:
    if chain.shape[0] < 2:
        return None
    displacement = chain[-1].astype(np.float64, copy=False) - chain[0].astype(np.float64, copy=False)
    displacement_norm = float(np.linalg.norm(displacement))
    if np.isfinite(displacement_norm) and displacement_norm > eps:
        return displacement

    deltas = chain[1:].astype(np.float64, copy=False) - chain[:-1].astype(np.float64, copy=False)
    if deltas.size == 0:
        return None
    step_norms = np.linalg.norm(deltas, axis=1)
    if step_norms.size == 0:
        return None
    best_index = int(np.argmax(step_norms))
    if not np.isfinite(step_norms[best_index]) or float(step_norms[best_index]) <= eps:
        return None
    return deltas[best_index]


def _principal_direction_payload(
    chain: np.ndarray,
    *,
    eps: float = 1e-7,
) -> Dict[str, Any] | None:
    array = _ensure_numpy(chain)
    if array.ndim == 1:
        array = array[None, :]
    if array.shape[0] < 2:
        return None

    array = np.nan_to_num(
        array.astype(np.float64, copy=False),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    centroid = array.mean(axis=0)
    centered = array - centroid[None, :]
    gram = centered @ centered.T / float(array.shape[0])
    gram = 0.5 * (gram + gram.T)
    try:
        eigvals, eigvecs = np.linalg.eigh(gram)
    except np.linalg.LinAlgError:
        return None

    top_index = int(np.argmax(eigvals))
    top_eigval = float(max(eigvals[top_index], 0.0))
    if not np.isfinite(top_eigval) or top_eigval <= eps:
        return None

    axis = centered.T @ eigvecs[:, top_index]
    axis = axis / max(np.sqrt(top_eigval), eps)
    axis = axis / (float(array.shape[0]) ** 0.5)
    axis_norm = float(np.linalg.norm(axis))
    if not np.isfinite(axis_norm) or axis_norm <= eps:
        return None
    axis = axis / axis_norm

    reference = _chain_progress_reference(array, eps=eps)
    if reference is not None and float(np.dot(axis, reference)) < 0.0:
        axis = -axis

    axis_scores = centered @ axis
    radius = float(np.max(np.abs(axis_scores))) if axis_scores.size else 0.0
    positive_extent = float(np.max(axis_scores)) if axis_scores.size else 0.0
    if not np.isfinite(radius) or radius <= eps:
        return None
    if not np.isfinite(positive_extent) or positive_extent <= eps:
        positive_extent = radius

    return {
        "centroid": centroid,
        "axis": axis,
        "radius": radius,
        "positive_extent": positive_extent,
    }


def _principal_direction_step_decomposition(
    chain: np.ndarray,
    *,
    eps: float = 1e-7,
) -> Dict[str, np.ndarray] | None:
    """Decompose consecutive high-dimensional steps around a chain's PCA axis."""
    array = _ensure_numpy(chain)
    if array.ndim == 1:
        array = array[None, :]
    if array.shape[0] < 2:
        return None

    array = np.nan_to_num(
        array.astype(np.float64, copy=False),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    axis_payload = _principal_direction_payload(array, eps=eps)
    if axis_payload is None:
        return None

    axis = np.asarray(axis_payload["axis"], dtype=np.float64)
    axis = axis / max(float(np.linalg.norm(axis)), eps)
    deltas = array[1:] - array[:-1]
    parallel = deltas @ axis
    orthogonal_vectors = deltas - parallel[:, None] * axis[None, :]
    orthogonal = np.linalg.norm(orthogonal_vectors, axis=1)
    ratio = orthogonal / (np.abs(parallel) + orthogonal + eps)
    return {
        "axis": axis,
        "parallel": parallel,
        "orthogonal": orthogonal,
        "ratio": ratio,
    }


def _teacher_student_principal_direction_alignment_stats(
    records: Sequence[Dict[str, Any]],
    *,
    teacher_pooling_mode: str = "mean",
    eps: float = 1e-7,
) -> Dict[str, Any]:
    alignments: List[float] = []
    for record in records:
        teacher = _get_teacher_plot_payload(record, teacher_pooling_mode)["states"]
        student = _ensure_numpy(record["student_hidden_states"])
        teacher_payload = _principal_direction_payload(teacher, eps=eps)
        student_payload = _principal_direction_payload(student, eps=eps)
        if teacher_payload is None or student_payload is None:
            continue
        alignment = float(
            np.clip(
                abs(np.dot(teacher_payload["axis"], student_payload["axis"])),
                -1.0,
                1.0,
            )
        )
        if np.isfinite(alignment):
            alignments.append(alignment)

    return {
        "valid_task_count": len(alignments),
        "mean_principal_direction_alignment": (
            float(np.mean(alignments)) if alignments else None
        ),
    }


def _student_orthogonal_step_strength_stats(
    records: Sequence[Dict[str, Any]],
    *,
    eps: float = 1e-7,
) -> Dict[str, Any]:
    chain_means: List[float] = []
    total_hop_count = 0
    for record in records:
        decomposition = _principal_direction_step_decomposition(
            _ensure_numpy(record["student_hidden_states"]),
            eps=eps,
        )
        if decomposition is None:
            continue
        orthogonal = np.asarray(decomposition["orthogonal"], dtype=np.float64)
        orthogonal = orthogonal[np.isfinite(orthogonal)]
        if orthogonal.size == 0:
            continue
        chain_means.append(float(np.mean(orthogonal)))
        total_hop_count += int(orthogonal.size)

    return {
        "valid_chain_count": len(chain_means),
        "total_hop_count": total_hop_count,
        "mean_orthogonal_step_strength": (
            float(np.mean(chain_means)) if chain_means else None
        ),
    }


def _pairwise_first_segment_angle_stats(
    chains: Sequence[np.ndarray],
) -> Dict[str, Any]:
    unit_vectors: List[np.ndarray] = []
    for chain in chains:
        vector = _first_segment_vector(chain)
        if vector is None:
            continue
        unit_vectors.append(vector / np.linalg.norm(vector))

    valid_chain_count = len(unit_vectors)
    if valid_chain_count < 2:
        return {
            "valid_chain_count": valid_chain_count,
            "pair_count": 0,
            "mean_angle_degrees": None,
        }

    angles: List[float] = []
    for left, right in combinations(unit_vectors, 2):
        cosine = float(np.clip(np.dot(left, right), -1.0, 1.0))
        angles.append(float(np.degrees(np.arccos(cosine))))

    return {
        "valid_chain_count": valid_chain_count,
        "pair_count": len(angles),
        "mean_angle_degrees": float(np.mean(angles)) if angles else None,
    }


def _pairwise_principal_direction_angle_stats(
    chains: Sequence[np.ndarray],
) -> Dict[str, Any]:
    unit_axes: List[np.ndarray] = []
    for chain in chains:
        payload = _principal_direction_payload(chain)
        if payload is None:
            continue
        unit_axes.append(payload["axis"] / np.linalg.norm(payload["axis"]))

    valid_chain_count = len(unit_axes)
    if valid_chain_count < 2:
        return {
            "valid_chain_count": valid_chain_count,
            "pair_count": 0,
            "mean_angle_degrees": None,
        }

    angles: List[float] = []
    for left, right in combinations(unit_axes, 2):
        cosine = float(np.clip(abs(np.dot(left, right)), -1.0, 1.0))
        angles.append(float(np.degrees(np.arccos(cosine))))

    return {
        "valid_chain_count": valid_chain_count,
        "pair_count": len(angles),
        "mean_angle_degrees": float(np.mean(angles)) if angles else None,
    }


def _principal_direction_resultant_length_stats(
    chains: Sequence[np.ndarray],
    *,
    eps: float = 1e-7,
) -> Dict[str, Any]:
    weighted_vectors: List[np.ndarray] = []
    total_magnitude = 0.0
    for chain in chains:
        payload = _principal_direction_payload(chain, eps=eps)
        if payload is None:
            continue
        magnitude = float(payload["positive_extent"])
        if not np.isfinite(magnitude) or magnitude <= eps:
            continue
        weighted_vectors.append(payload["axis"] * magnitude)
        total_magnitude += magnitude

    valid_chain_count = len(weighted_vectors)
    if valid_chain_count == 0 or total_magnitude <= eps:
        return {
            "valid_chain_count": valid_chain_count,
            "mean_resultant_length": None,
            "total_magnitude": float(total_magnitude),
        }

    resultant = np.sum(np.stack(weighted_vectors, axis=0), axis=0)
    mean_resultant_length = float(np.linalg.norm(resultant) / total_magnitude)
    return {
        "valid_chain_count": valid_chain_count,
        "mean_resultant_length": mean_resultant_length,
        "total_magnitude": float(total_magnitude),
    }


def _summary_chains(
    records: Sequence[Dict[str, Any]],
    *,
    kind: str,
    teacher_pooling_mode: str = "mean",
) -> List[np.ndarray]:
    if kind == "teacher":
        return [
            _get_teacher_plot_payload(record, teacher_pooling_mode)["states"]
            for record in records
        ]
    if kind == "student":
        return [_ensure_numpy(record["student_hidden_states"]) for record in records]
    raise ValueError(f"Unsupported summary angle kind: {kind!r}")


def _summary_first_segment_angle_stats(
    records: Sequence[Dict[str, Any]],
    *,
    kind: str,
    teacher_pooling_mode: str = "mean",
) -> Dict[str, Any]:
    chains = _summary_chains(
        records,
        kind=kind,
        teacher_pooling_mode=teacher_pooling_mode,
    )
    return _pairwise_first_segment_angle_stats(chains)


def _summary_principal_direction_angle_stats(
    records: Sequence[Dict[str, Any]],
    *,
    kind: str,
    teacher_pooling_mode: str = "mean",
) -> Dict[str, Any]:
    chains = _summary_chains(
        records,
        kind=kind,
        teacher_pooling_mode=teacher_pooling_mode,
    )
    return _pairwise_principal_direction_angle_stats(chains)


def _summary_principal_direction_resultant_length_stats(
    records: Sequence[Dict[str, Any]],
    *,
    kind: str,
    teacher_pooling_mode: str = "mean",
) -> Dict[str, Any]:
    chains = _summary_chains(
        records,
        kind=kind,
        teacher_pooling_mode=teacher_pooling_mode,
    )
    return _principal_direction_resultant_length_stats(chains)


def _summary_principal_direction_segments(
    records: Sequence[Dict[str, Any]],
    *,
    kind: str,
    projector: Dict[str, np.ndarray] | None,
    dims: int,
    teacher_pooling_mode: str = "mean",
) -> List[Tuple[np.ndarray, np.ndarray] | None]:
    if projector is None:
        return [None for _ in records]

    segments: List[Tuple[np.ndarray, np.ndarray] | None] = []
    chains = _summary_chains(
        records,
        kind=kind,
        teacher_pooling_mode=teacher_pooling_mode,
    )
    for chain in chains:
        payload = _principal_direction_payload(chain)
        if payload is None:
            segments.append(None)
            continue
        endpoints = np.stack(
            [
                payload["centroid"],
                payload["centroid"] + payload["axis"] * float(payload["positive_extent"]),
            ],
            axis=0,
        )
        projected = _project_with_pca_display_projector(
            endpoints,
            projector,
            dims,
        )
        if (
            projected.shape[0] != 2
            or not np.isfinite(projected).all()
            or float(np.linalg.norm(projected[1] - projected[0])) <= 1e-8
        ):
            segments.append(None)
            continue
        segments.append((projected[0], projected[1]))
    return segments


def _format_summary_angle_line(
    label: str,
    stats: Dict[str, Any],
) -> str:
    mean_angle = stats.get("mean_angle_degrees")
    if mean_angle is None:
        value_text = "n/a"
    else:
        value_text = f"{float(mean_angle):.2f}°"
    return (
        f"<div><strong>{html.escape(label)}</strong> "
        f"{html.escape(value_text)} | "
        f"valid chains: {int(stats.get('valid_chain_count', 0))} | "
        f"pairs: {int(stats.get('pair_count', 0))}</div>"
    )


def _format_summary_resultant_length_line(
    label: str,
    stats: Dict[str, Any],
) -> str:
    mean_resultant_length = stats.get("mean_resultant_length")
    if mean_resultant_length is None:
        value_text = "n/a"
    else:
        value_text = f"{float(mean_resultant_length):.4f}"
    return (
        f"<div><strong>{html.escape(label)}</strong> "
        f"{html.escape(value_text)} | "
        f"valid chains: {int(stats.get('valid_chain_count', 0))}</div>"
    )


def _format_principal_direction_alignment_line(
    label: str,
    stats: Dict[str, Any],
) -> str:
    alignment = stats.get("mean_principal_direction_alignment")
    value_text = "n/a" if alignment is None else f"{float(alignment):.4f}"
    return (
        f"<div><strong>{html.escape(label)}</strong> "
        f"{html.escape(value_text)} | "
        f"valid tasks: {int(stats.get('valid_task_count', 0))}</div>"
    )


def _format_student_orthogonal_step_strength_line(
    label: str,
    stats: Dict[str, Any],
) -> str:
    strength = stats.get("mean_orthogonal_step_strength")
    value_text = "n/a" if strength is None else f"{float(strength):.4f}"
    return (
        f"<div><strong>{html.escape(label)}</strong> "
        f"{html.escape(value_text)} | "
        f"valid chains: {int(stats.get('valid_chain_count', 0))} | "
        f"total hops: {int(stats.get('total_hop_count', 0))}</div>"
    )


def _summary_controls_panel(
    *,
    info_lines: Sequence[str],
    include_color_key: bool = False,
) -> str:
    color_key_html = _teacher_student_color_key_panel() if include_color_key else ""
    info_lines_html = "".join(info_lines)
    return f"""
    <div style="padding: 12px 16px; border-bottom: 1px solid #ddd; font-family: sans-serif; display:flex; gap:12px; align-items:center; flex-wrap:wrap;">
      <label for="chain-highlight-input"><strong>Highlight Task ID:</strong></label>
      <input id="chain-highlight-input" type="text" inputmode="numeric" placeholder="e.g. 12" style="padding:6px 8px; min-width:120px; border:1px solid #bbb; border-radius:4px;" />
      <button id="chain-highlight-apply" type="button" style="padding:6px 12px;">Highlight</button>
      <button id="chain-highlight-clear" type="button" style="padding:6px 12px;">Clear</button>
      <span id="chain-highlight-status" style="color:#555;">Matches the task_id shown in hover text.</span>
    </div>
    <div style="padding: 10px 16px; border-bottom: 1px solid #ddd; font-family: sans-serif; display:flex; flex-direction:column; gap:6px;">
      {info_lines_html}
    </div>
    {color_key_html}
    """


def _summary_highlight_script() -> str:
    return """
    const highlightInput = document.getElementById('chain-highlight-input');
    const highlightApply = document.getElementById('chain-highlight-apply');
    const highlightClear = document.getElementById('chain-highlight-clear');
    const highlightStatus = document.getElementById('chain-highlight-status');
    const baseTraceStyles = plotDiv.data.map((trace) => ({
      opacity: trace.opacity == null ? 1.0 : trace.opacity,
      lineWidth: trace.line && trace.line.width != null ? trace.line.width : null,
      markerSize: trace.marker && trace.marker.size != null ? trace.marker.size : null,
    }));

    function parseHighlightTarget(rawValue) {
      const text = String(rawValue || '').trim();
      if (!text) {
        return null;
      }
      const parsed = Number.parseInt(text, 10);
      return Number.isFinite(parsed) ? parsed : null;
    }

    function traceMatchesTarget(trace, target) {
      if (!trace.meta || target === null) {
        return false;
      }
      return Number(trace.meta.task_id) === target;
    }

    function restoreHighlight() {
      plotDiv.data.forEach((trace, traceIndex) => {
        const base = baseTraceStyles[traceIndex];
        const update = {opacity: base.opacity};
        if (trace.line && base.lineWidth != null) {
          update['line.width'] = base.lineWidth;
        }
        if (trace.marker && base.markerSize != null) {
          update['marker.size'] = base.markerSize;
        }
        Plotly.restyle(plotDiv, update, [traceIndex]);
      });
      if (highlightStatus) {
        highlightStatus.textContent = 'Matches the task_id shown in hover text.';
      }
    }

    function applyHighlight() {
      const target = parseHighlightTarget(highlightInput ? highlightInput.value : '');
      if (target === null) {
        restoreHighlight();
        return;
      }
      let matched = 0;
      plotDiv.data.forEach((trace, traceIndex) => {
        const base = baseTraceStyles[traceIndex];
        const isMatch = traceMatchesTarget(trace, target);
        if (isMatch) {
          matched += 1;
        }
        const update = {opacity: isMatch ? base.opacity : 0.10};
        if (trace.line && base.lineWidth != null) {
          update['line.width'] = isMatch ? Math.max(base.lineWidth, 5) : Math.max(base.lineWidth * 0.6, 1);
        }
        if (trace.marker && base.markerSize != null) {
          update['marker.size'] = isMatch ? base.markerSize + 2 : base.markerSize;
        }
        Plotly.restyle(plotDiv, update, [traceIndex]);
      });
      if (highlightStatus) {
        highlightStatus.textContent = matched > 0
          ? `Highlighted task ID ${target}.`
          : `No chain found for task ID ${target}.`;
      }
    }

    if (highlightApply) {
      highlightApply.addEventListener('click', applyHighlight);
    }
    if (highlightClear) {
      highlightClear.addEventListener('click', function() {
        if (highlightInput) {
          highlightInput.value = '';
        }
        restoreHighlight();
      });
    }
    if (highlightInput) {
      highlightInput.addEventListener('keydown', function(event) {
        if (event.key === 'Enter') {
          event.preventDefault();
          applyHighlight();
        }
      });
    }
    """


def _build_layout(title: str, dims: int) -> Dict[str, Any]:
    axis_template = {
        "showgrid": True,
        "gridcolor": "#e8e8e8",
        "zeroline": False,
        "title": "",
    }
    if dims == 3:
        return {
            "title": {"text": title},
            "template": "plotly_white",
            "scene": {
                "xaxis": axis_template,
                "yaxis": axis_template,
                "zaxis": axis_template,
            },
            "margin": {"l": 0, "r": 0, "t": 60, "b": 0},
            "legend": {"orientation": "h"},
            "hovermode": "closest",
        }
    return {
        "title": {"text": title},
        "template": "plotly_white",
        "xaxis": axis_template,
        "yaxis": axis_template,
        "margin": {"l": 40, "r": 20, "t": 60, "b": 40},
        "legend": {"orientation": "h"},
        "hovermode": "closest",
    }


def _write_plot_html(
    path: str,
    asset_root: str,
    traces: Sequence[Dict[str, Any]],
    layout: Dict[str, Any],
    extra_html: str = "",
    extra_script: str = "",
    post_plot_html: str = "",
    post_plot_script: str = "",
):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plotly_asset = _ensure_plotly_asset(asset_root=asset_root)
    plotly_script = _relative_web_path(path, plotly_asset)
    html_text = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>{html.escape(layout.get("title", {}).get("text", "Trajectory Plot"))}</title>
  <script src="{html.escape(plotly_script)}"></script>
</head>
<body style="margin:0; background:#ffffff;">
  {extra_html}
  <div id="plot" style="width:100%; height:85vh;"></div>
  {post_plot_html}
  <script>
    const data = {json.dumps(traces, ensure_ascii=False)};
    const layout = {json.dumps(layout, ensure_ascii=False)};
    const plotDiv = document.getElementById('plot');
    Plotly.newPlot(plotDiv, data, layout, {{responsive: true, displaylogo: false}});
    {extra_script}
    {post_plot_script}
  </script>
</body>
</html>
"""
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(html_text)


def write_teacher_vr_plot(
    path: str,
    asset_root: str,
    record: Dict[str, Any],
    point_payload: Dict[str, Any],
    vr_payload: Dict[str, Any],
    coords: np.ndarray,
    title: str,
):
    traces = []
    teacher_colors = gradient_colors(len(coords), TEACHER_START, TEACHER_END)

    for simplex in vr_payload["visible_triangles"]:
        traces.append(_build_teacher_vr_triangle_trace(coords=coords, simplex=simplex, point_payload=point_payload))
    for simplex in vr_payload["visible_tetrahedra"]:
        traces.append(_build_teacher_vr_tetra_trace(coords=coords, simplex=simplex, point_payload=point_payload))
    traces.extend(_build_segment_traces(coords, teacher_colors, dims=3))
    for simplex in vr_payload["visible_edges"]:
        traces.append(_build_teacher_vr_edge_trace(coords=coords, simplex=simplex, point_payload=point_payload))

    traces.append(
        _build_marker_trace(
            coords,
            texts=_build_teacher_vr_hover(record=record, point_payload=point_payload),
            colors=teacher_colors,
            dims=3,
            name="Teacher",
            symbol="circle",
            showlegend=True,
        )
    )

    extra_html = (
        _teacher_vr_metadata_panel(record=record, point_payload=point_payload, vr_payload=vr_payload)
        + _teacher_vr_detail_panel(vr_payload=vr_payload)
        + _teacher_vr_simplex_table(point_payload=point_payload, vr_payload=vr_payload)
    )
    _write_plot_html(
        path=path,
        asset_root=asset_root,
        traces=traces,
        layout=_build_layout(title=title, dims=3),
        extra_html=extra_html,
        extra_script=_teacher_vr_click_script(vr_payload=vr_payload),
    )


def write_single_combined_plot(
    path: str,
    asset_root: str,
    record: Dict[str, Any],
    teacher_coords: np.ndarray,
    student_coords: np.ndarray,
    reduction_info: Dict[str, Any],
    dims: int,
    title: str,
    teacher_pooling_mode: str = "mean",
    geometry_object: str = "gram",
    geometry_window_size: int = 3,
    geometry_difference_scheme: str = "central",
    include_trajectory_metrics: bool = False,
):
    traces = []
    teacher_colors = gradient_colors(len(teacher_coords), TEACHER_START, TEACHER_END)
    student_colors = gradient_colors(len(student_coords), STUDENT_START, STUDENT_END)

    traces.extend(_build_segment_traces(teacher_coords, teacher_colors, dims))
    traces.extend(_build_segment_traces(student_coords, student_colors, dims))
    traces.append(
        _build_marker_trace(
            teacher_coords,
            texts=build_teacher_hover(
                record,
                teacher_pooling_mode,
                geometry_object=geometry_object,
                geometry_window_size=geometry_window_size,
                geometry_difference_scheme=geometry_difference_scheme,
            ),
            colors=teacher_colors,
            dims=dims,
            name="Teacher",
            symbol="circle",
            showlegend=True,
        )
    )
    traces.append(
        _build_marker_trace(
            student_coords,
            texts=build_student_hover(
                record,
                geometry_object=geometry_object,
                geometry_window_size=geometry_window_size,
                geometry_difference_scheme=geometry_difference_scheme,
            ),
            colors=student_colors,
            dims=dims,
            name="Student",
            symbol="diamond",
            showlegend=True,
        )
    )

    info_lines = [_format_reduction_info_line(reduction_info)]
    if include_trajectory_metrics:
        alignment_stats = _teacher_student_principal_direction_alignment_stats(
            [record],
            teacher_pooling_mode=teacher_pooling_mode,
        )
        orthogonal_stats = _student_orthogonal_step_strength_stats([record])
        info_lines.extend(
            [
                _format_principal_direction_alignment_line(
                    "Teacher-student principal-axis alignment (high-dim, absolute cosine):",
                    alignment_stats,
                ),
                _format_student_orthogonal_step_strength_line(
                    "Student mean orthogonal step strength (high-dim):",
                    orthogonal_stats,
                ),
            ]
        )

    _write_plot_html(
        path=path,
        asset_root=asset_root,
        traces=traces,
        layout=_build_layout(title=title, dims=dims),
        extra_html=_single_task_metadata_panel(record) + f"""
        <div style="padding: 10px 16px; border-bottom: 1px solid #ddd; font-family: sans-serif;">
          {''.join(info_lines)}
        </div>
        """,
    )


def write_summary_plot(
    path: str,
    asset_root: str,
    records: Sequence[Dict[str, Any]],
    coords_list: Sequence[np.ndarray],
    reduction_info: Dict[str, Any],
    kind: str,
    dims: int,
    title: str,
    teacher_pooling_mode: str = "mean",
    geometry_object: str = "gram",
    geometry_window_size: int = 3,
    geometry_difference_scheme: str = "central",
    principal_direction_segments: Sequence[Tuple[np.ndarray, np.ndarray] | None] | None = None,
    extra_info_lines: Sequence[str] | None = None,
    post_plot_html: str = "",
    post_plot_script: str = "",
    render_chains: bool = True,
    render_principal_directions: bool = True,
    principal_direction_cone_scale: float = 1.0,
):
    principal_direction_cone_scale = validate_principal_direction_cone_scale(
        principal_direction_cone_scale
    )
    traces = []
    for index, (record, coords) in enumerate(zip(records, coords_list)):
        if kind == "teacher":
            colors = gradient_colors(len(coords), TEACHER_START, TEACHER_END)
            symbol = "circle"
            name = f"task_{record['task_id']}_teacher"
        else:
            colors = gradient_colors(len(coords), STUDENT_START, STUDENT_END)
            symbol = "diamond"
            name = f"task_{record['task_id']}_student"

        if render_chains:
            if kind == "teacher":
                texts = build_teacher_hover(
                    record,
                    teacher_pooling_mode,
                    geometry_object=geometry_object,
                    geometry_window_size=geometry_window_size,
                    geometry_difference_scheme=geometry_difference_scheme,
                )
            else:
                texts = build_student_hover(
                    record,
                    geometry_object=geometry_object,
                    geometry_window_size=geometry_window_size,
                    geometry_difference_scheme=geometry_difference_scheme,
                )
            traces.extend(
                _build_segment_traces(
                    coords,
                    colors,
                    dims,
                    task_id=int(record["task_id"]),
                    chain_role=kind,
                )
            )
            traces.append(
                _build_marker_trace(
                    coords,
                    texts=texts,
                    colors=colors,
                    dims=dims,
                    name=name,
                    symbol=symbol,
                    showlegend=False,
                    task_id=int(record["task_id"]),
                    chain_role=kind,
                )
            )
        if (
            render_principal_directions
            and principal_direction_segments is not None
            and index < len(principal_direction_segments)
        ):
            segment = principal_direction_segments[index]
            if segment is not None and colors:
                traces.extend(
                    _build_principal_direction_traces(
                        segment[0],
                        segment[1],
                        colors[-1],
                        dims,
                        name=f"task_{record['task_id']}_{kind}_principal_direction",
                        showlegend=False,
                        task_id=int(record["task_id"]),
                        chain_role=kind,
                        principal_direction_cone_scale=principal_direction_cone_scale,
                    )
                )

    angle_stats = _summary_first_segment_angle_stats(
        records,
        kind=kind,
        teacher_pooling_mode=teacher_pooling_mode,
    )
    principal_angle_stats = _summary_principal_direction_angle_stats(
        records,
        kind=kind,
        teacher_pooling_mode=teacher_pooling_mode,
    )
    info_lines = [
        _format_reduction_info_line(reduction_info),
        _format_summary_angle_line(
            f"{kind.title()} first-segment pairwise angle mean (high-dim):",
            angle_stats,
        ),
        _format_summary_angle_line(
            f"{kind.title()} principal-direction pairwise angle mean (high-dim):",
            principal_angle_stats,
        ),
    ]
    if extra_info_lines:
        info_lines.extend(str(line) for line in extra_info_lines)
    _write_plot_html(
        path=path,
        asset_root=asset_root,
        traces=traces,
        layout=_build_layout(title=title, dims=dims),
        extra_html=_summary_controls_panel(
            info_lines=info_lines,
        ),
        extra_script=_summary_highlight_script(),
        post_plot_html=post_plot_html,
        post_plot_script=post_plot_script,
    )


def write_combined_summary_plot(
    path: str,
    asset_root: str,
    records: Sequence[Dict[str, Any]],
    teacher_coords_list: Sequence[np.ndarray],
    student_coords_list: Sequence[np.ndarray],
    reduction_info: Dict[str, Any],
    dims: int,
    title: str,
    teacher_pooling_mode: str = "mean",
    geometry_object: str = "gram",
    geometry_window_size: int = 3,
    geometry_difference_scheme: str = "central",
    teacher_principal_direction_segments: Sequence[Tuple[np.ndarray, np.ndarray] | None] | None = None,
    student_principal_direction_segments: Sequence[Tuple[np.ndarray, np.ndarray] | None] | None = None,
    extra_info_lines: Sequence[str] | None = None,
    render_chains: bool = True,
    render_principal_directions: bool = True,
    principal_direction_cone_scale: float = 1.0,
):
    principal_direction_cone_scale = validate_principal_direction_cone_scale(
        principal_direction_cone_scale
    )
    traces = []
    for index, record in enumerate(records):
        teacher_coords = teacher_coords_list[index]
        student_coords = student_coords_list[index]

        teacher_colors = gradient_colors(len(teacher_coords), TEACHER_START, TEACHER_END)
        student_colors = gradient_colors(len(student_coords), STUDENT_START, STUDENT_END)

        if render_chains:
            traces.extend(
                _build_segment_traces(
                    teacher_coords,
                    teacher_colors,
                    dims,
                    task_id=int(record["task_id"]),
                    chain_role="teacher",
                )
            )
            traces.extend(
                _build_segment_traces(
                    student_coords,
                    student_colors,
                    dims,
                    task_id=int(record["task_id"]),
                    chain_role="student",
                )
            )
            traces.append(
                _build_marker_trace(
                    teacher_coords,
                    texts=build_teacher_hover(
                        record,
                        teacher_pooling_mode,
                        geometry_object=geometry_object,
                        geometry_window_size=geometry_window_size,
                        geometry_difference_scheme=geometry_difference_scheme,
                    ),
                    colors=teacher_colors,
                    dims=dims,
                    name=f"task_{record['task_id']}_teacher",
                    symbol="circle",
                    showlegend=False,
                    task_id=int(record["task_id"]),
                    chain_role="teacher",
                )
            )
            traces.append(
                _build_marker_trace(
                    student_coords,
                    texts=build_student_hover(
                        record,
                        geometry_object=geometry_object,
                        geometry_window_size=geometry_window_size,
                        geometry_difference_scheme=geometry_difference_scheme,
                    ),
                    colors=student_colors,
                    dims=dims,
                    name=f"task_{record['task_id']}_student",
                    symbol="diamond",
                    showlegend=False,
                    task_id=int(record["task_id"]),
                    chain_role="student",
                )
            )
        if (
            render_principal_directions
            and teacher_principal_direction_segments is not None
            and index < len(teacher_principal_direction_segments)
        ):
            teacher_segment = teacher_principal_direction_segments[index]
            if teacher_segment is not None:
                traces.extend(
                    _build_principal_direction_traces(
                        teacher_segment[0],
                        teacher_segment[1],
                        teacher_colors[-1] if teacher_colors else PRINCIPAL_DIRECTION_TEACHER,
                        dims,
                        name=f"task_{record['task_id']}_teacher_principal_direction",
                        showlegend=False,
                        task_id=int(record["task_id"]),
                        chain_role="teacher",
                        principal_direction_cone_scale=principal_direction_cone_scale,
                    )
                )
        if (
            render_principal_directions
            and student_principal_direction_segments is not None
            and index < len(student_principal_direction_segments)
        ):
            student_segment = student_principal_direction_segments[index]
            if student_segment is not None:
                traces.extend(
                    _build_principal_direction_traces(
                        student_segment[0],
                        student_segment[1],
                        student_colors[-1] if student_colors else PRINCIPAL_DIRECTION_STUDENT,
                        dims,
                        name=f"task_{record['task_id']}_student_principal_direction",
                        showlegend=False,
                        task_id=int(record["task_id"]),
                        chain_role="student",
                        principal_direction_cone_scale=principal_direction_cone_scale,
                    )
                )

    teacher_angle_stats = _summary_first_segment_angle_stats(
        records,
        kind="teacher",
        teacher_pooling_mode=teacher_pooling_mode,
    )
    teacher_principal_angle_stats = _summary_principal_direction_angle_stats(
        records,
        kind="teacher",
        teacher_pooling_mode=teacher_pooling_mode,
    )
    student_angle_stats = _summary_first_segment_angle_stats(
        records,
        kind="student",
        teacher_pooling_mode=teacher_pooling_mode,
    )
    student_principal_angle_stats = _summary_principal_direction_angle_stats(
        records,
        kind="student",
        teacher_pooling_mode=teacher_pooling_mode,
    )
    info_lines = [
        _format_reduction_info_line(reduction_info),
        _format_summary_angle_line(
            "Teacher first-segment pairwise angle mean (high-dim):",
            teacher_angle_stats,
        ),
        _format_summary_angle_line(
            "Teacher principal-direction pairwise angle mean (high-dim):",
            teacher_principal_angle_stats,
        ),
        _format_summary_angle_line(
            "Student first-segment pairwise angle mean (high-dim):",
            student_angle_stats,
        ),
        _format_summary_angle_line(
            "Student principal-direction pairwise angle mean (high-dim):",
            student_principal_angle_stats,
        ),
    ]
    if extra_info_lines:
        info_lines.extend(str(line) for line in extra_info_lines)
    _write_plot_html(
        path=path,
        asset_root=asset_root,
        traces=traces,
        layout=_build_layout(title=title, dims=dims),
        extra_html=_summary_controls_panel(
            info_lines=info_lines,
            include_color_key=True,
        ),
        extra_script=_summary_highlight_script(),
    )
