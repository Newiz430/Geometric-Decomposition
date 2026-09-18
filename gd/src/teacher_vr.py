import itertools
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import networkx as nx
except ImportError:  # pragma: no cover
    nx = None

try:
    import torch
except ImportError:  # pragma: no cover - exercised only in lightweight test environments
    torch = None

from src.cot_splitting import split_reasoning_steps


BRACKET_STEP_RE = re.compile(r"<<(.*?)>>", flags=re.DOTALL)
VALID_POINT_MODES = {"auto", "step", "token"}
VALID_VR_MODES = {"global", "local"}
VALID_STEP_POOLING_MODES = {"mean", "last", "mean_last_proj"}


def _require_networkx() -> None:
    if nx is None:  # pragma: no cover
        raise RuntimeError(
            "teacher VR plotting requires networkx to be installed in the local Python environment."
        )


def _ensure_numpy(tensor_or_array) -> np.ndarray:
    if torch is not None and isinstance(tensor_or_array, torch.Tensor):
        return tensor_or_array.detach().cpu().float().numpy()
    return np.asarray(tensor_or_array, dtype=np.float32)


def _build_token_payload(states: np.ndarray, token_texts: Sequence[str]) -> Dict[str, Any]:
    if states.ndim == 1:
        states = states[None, :]
    return {
        "states": states.astype(np.float32),
        "labels": list(token_texts),
        "mode": "token",
        "source": "token",
        "token_ranges": [[idx] for idx in range(states.shape[0])],
    }


def _normalize_step_pooling_mode(pooling_mode: str) -> str:
    mode = str(pooling_mode).lower()
    if mode not in VALID_STEP_POOLING_MODES:
        supported = ", ".join(sorted(VALID_STEP_POOLING_MODES))
        raise ValueError(f"Unsupported step pooling mode: {pooling_mode!r}. Supported: {supported}.")
    # Teacher plotting has no trainable projection layer, so keep the previous
    # mean behavior for projection-based training configs.
    if mode == "mean_last_proj":
        return "mean"
    return mode


def _pool_token_states(
    states: np.ndarray,
    token_indices: Sequence[int],
    pooling_mode: str,
) -> np.ndarray:
    selected = states[list(token_indices)]
    mode = _normalize_step_pooling_mode(pooling_mode)
    if mode == "last":
        return selected[-1]
    return selected.mean(axis=0)


def _is_angle_delimiter_token(token_text: str) -> bool:
    stripped = token_text.strip()
    return bool(stripped) and all(char in "<>" for char in stripped)


def _build_token_spans(token_texts: Sequence[str]) -> List[Tuple[int, int, str]]:
    spans = []
    cursor = 0
    for token_text in token_texts:
        token_len = len(token_text)
        spans.append((cursor, cursor + token_len, token_text))
        cursor += token_len
    return spans


def _collect_token_indices_for_span(
    token_spans: Sequence[Tuple[int, int, str]],
    start: int,
    end: int,
    skip_angle_tokens: bool = False,
) -> List[int]:
    token_indices: List[int] = []
    for token_index, (token_start, token_end, token_text) in enumerate(token_spans):
        if token_end <= start or token_start >= end:
            continue
        if not token_text.strip():
            continue
        if skip_angle_tokens and _is_angle_delimiter_token(token_text):
            continue
        token_indices.append(token_index)
    return token_indices


def _extract_bracket_step_payload(
    states: np.ndarray,
    token_texts: Sequence[str],
    pooling_mode: str,
) -> Optional[Dict[str, Any]]:
    full_text = "".join(token_texts)
    token_spans = _build_token_spans(token_texts)

    step_vectors: List[np.ndarray] = []
    step_labels: List[str] = []
    token_ranges: List[List[int]] = []

    for match in BRACKET_STEP_RE.finditer(full_text):
        inner_start = match.start() + 2
        inner_end = match.end() - 2
        token_indices = _collect_token_indices_for_span(
            token_spans=token_spans,
            start=inner_start,
            end=inner_end,
            skip_angle_tokens=True,
        )
        if not token_indices:
            continue
        step_vectors.append(_pool_token_states(states, token_indices, pooling_mode))
        step_labels.append(match.group(1).strip())
        token_ranges.append(token_indices)

    if not step_vectors:
        return None

    return {
        "states": np.stack(step_vectors, axis=0).astype(np.float32),
        "labels": step_labels,
        "mode": "step",
        "source": "bracket",
        "pooling_mode": _normalize_step_pooling_mode(pooling_mode),
        "token_ranges": token_ranges,
    }


def _align_step_spans(full_text: str, step_texts: Sequence[str]) -> List[Tuple[int, int, str]]:
    spans: List[Tuple[int, int, str]] = []
    cursor = 0
    for raw_step_text in step_texts:
        if not raw_step_text.strip():
            continue

        step_text = raw_step_text
        if full_text.startswith(step_text, cursor):
            start = cursor
        else:
            start = full_text.find(step_text, cursor)
            if start < 0:
                stripped = raw_step_text.strip()
                if not stripped:
                    continue
                start = full_text.find(stripped, cursor)
                if start < 0:
                    continue
                step_text = stripped
        end = start + len(step_text)
        spans.append((start, end, raw_step_text.strip()))
        cursor = end
    return spans


def _extract_sentence_step_payload(
    states: np.ndarray,
    token_texts: Sequence[str],
    pooling_mode: str,
) -> Optional[Dict[str, Any]]:
    full_text = "".join(token_texts)
    step_texts = split_reasoning_steps(full_text)
    if not step_texts:
        return None

    token_spans = _build_token_spans(token_texts)
    aligned_spans = _align_step_spans(full_text, step_texts)

    step_vectors: List[np.ndarray] = []
    step_labels: List[str] = []
    token_ranges: List[List[int]] = []
    for start, end, label in aligned_spans:
        token_indices = _collect_token_indices_for_span(
            token_spans=token_spans,
            start=start,
            end=end,
            skip_angle_tokens=False,
        )
        if not token_indices:
            continue
        step_vectors.append(_pool_token_states(states, token_indices, pooling_mode))
        step_labels.append(label)
        token_ranges.append(token_indices)

    if not step_vectors:
        return None

    return {
        "states": np.stack(step_vectors, axis=0).astype(np.float32),
        "labels": step_labels,
        "mode": "step",
        "source": "sentence",
        "pooling_mode": _normalize_step_pooling_mode(pooling_mode),
        "token_ranges": token_ranges,
    }


def extract_teacher_point_payload(
    record: Dict[str, Any],
    point_mode: str = "auto",
    pooling_mode: str = "mean",
) -> Dict[str, Any]:
    if point_mode not in VALID_POINT_MODES:
        raise ValueError(f"Unsupported teacher VR point mode: {point_mode!r}")
    normalized_pooling_mode = _normalize_step_pooling_mode(pooling_mode)

    cache_key = f"_teacher_vr_point_payload_{point_mode}_{normalized_pooling_mode}"
    cached = record.get(cache_key)
    if cached is not None:
        return cached

    states = _ensure_numpy(record["teacher_hidden_states"])
    token_texts = list(record["teacher_token_texts"])

    payload: Dict[str, Any]
    if point_mode == "token":
        payload = _build_token_payload(states=states, token_texts=token_texts)
    else:
        payload = _extract_bracket_step_payload(
            states=states,
            token_texts=token_texts,
            pooling_mode=normalized_pooling_mode,
        )
        if payload is None:
            payload = _extract_sentence_step_payload(
                states=states,
                token_texts=token_texts,
                pooling_mode=normalized_pooling_mode,
            )
        if payload is None:
            payload = _build_token_payload(states=states, token_texts=token_texts)
    payload.setdefault("pooling_mode", normalized_pooling_mode)

    record[cache_key] = payload
    return payload


def _pairwise_distances(states: np.ndarray) -> np.ndarray:
    if states.ndim == 1:
        states = states[None, :]
    if states.shape[0] == 0:
        return np.zeros((0, 0), dtype=np.float32)
    diffs = states[:, None, :] - states[None, :, :]
    return np.linalg.norm(diffs, axis=-1).astype(np.float32)


def _subset_birth(distance_matrix: np.ndarray, subset: Sequence[int]) -> float:
    if len(subset) <= 1:
        return 0.0
    max_distance = 0.0
    for idx_a, idx_b in itertools.combinations(subset, 2):
        max_distance = max(max_distance, float(distance_matrix[idx_a, idx_b]))
    return max_distance


def _is_admissible_subset(subset: Sequence[int], mode: str, local_window: int) -> bool:
    if mode == "global":
        return True
    if mode == "local":
        return (max(subset) - min(subset)) <= (local_window - 1)
    raise ValueError(f"Unsupported teacher VR mode: {mode!r}")


def _compute_global_display_threshold(distance_matrix: np.ndarray) -> float:
    _require_networkx()
    point_count = distance_matrix.shape[0]
    if point_count <= 1:
        return 0.0

    graph = nx.Graph()
    graph.add_nodes_from(range(point_count))
    edges = [
        (float(distance_matrix[row, col]), row, col)
        for row in range(point_count)
        for col in range(row + 1, point_count)
    ]
    edges.sort(key=lambda item: (item[0], item[1], item[2]))
    for threshold, row, col in edges:
        graph.add_edge(row, col, weight=threshold)
        if nx.is_connected(graph):
            return threshold
    return edges[-1][0] if edges else 0.0


def compute_teacher_vr_complex(
    point_states: np.ndarray,
    mode: str = "global",
    local_window: int = 4,
) -> Dict[str, Any]:
    if mode not in VALID_VR_MODES:
        raise ValueError(f"Unsupported teacher VR mode: {mode!r}")
    if local_window < 1:
        raise ValueError("Teacher VR local window must be at least 1.")

    states = _ensure_numpy(point_states)
    if states.ndim == 1:
        states = states[None, :]
    point_count = int(states.shape[0])
    distance_matrix = _pairwise_distances(states)

    simplices: List[Dict[str, Any]] = []
    for point_index in range(point_count):
        simplices.append(
            {
                "vertices": (point_index,),
                "dimension": 0,
                "birth": 0.0,
            }
        )

    for simplex_size in range(2, point_count + 1):
        for subset in itertools.combinations(range(point_count), simplex_size):
            if not _is_admissible_subset(subset=subset, mode=mode, local_window=local_window):
                continue
            simplices.append(
                {
                    "vertices": tuple(subset),
                    "dimension": simplex_size - 1,
                    "birth": _subset_birth(distance_matrix=distance_matrix, subset=subset),
                }
            )

    simplices.sort(key=lambda item: (item["dimension"], item["birth"], item["vertices"]))

    if mode == "global":
        display_threshold = _compute_global_display_threshold(distance_matrix=distance_matrix)
        display_reason = "first_connected_1_skeleton"
        has_tetrahedron_threshold = any(simplex["dimension"] == 3 for simplex in simplices)
    else:
        tetra_births = [simplex["birth"] for simplex in simplices if simplex["dimension"] == 3]
        if tetra_births:
            display_threshold = min(tetra_births)
            display_reason = "first_local_tetrahedron"
            has_tetrahedron_threshold = True
        else:
            edge_births = [simplex["birth"] for simplex in simplices if simplex["dimension"] == 1]
            display_threshold = max(edge_births) if edge_births else 0.0
            display_reason = "local_edge_fallback_no_tetrahedron"
            has_tetrahedron_threshold = False

    visible_edges = [
        simplex
        for simplex in simplices
        if simplex["dimension"] == 1 and simplex["birth"] <= display_threshold
    ]
    visible_triangles = [
        simplex
        for simplex in simplices
        if simplex["dimension"] == 2 and simplex["birth"] <= display_threshold
    ]
    visible_tetrahedra = [
        simplex
        for simplex in simplices
        if simplex["dimension"] == 3 and simplex["birth"] <= display_threshold
    ]

    return {
        "point_count": point_count,
        "mode": mode,
        "local_window": int(local_window),
        "distance_matrix": distance_matrix,
        "simplices": simplices,
        "display_threshold": float(display_threshold),
        "display_reason": display_reason,
        "has_tetrahedron_threshold": has_tetrahedron_threshold,
        "visible_edges": visible_edges,
        "visible_triangles": visible_triangles,
        "visible_tetrahedra": visible_tetrahedra,
    }
