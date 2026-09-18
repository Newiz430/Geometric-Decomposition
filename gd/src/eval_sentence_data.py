from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Iterable, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = Path(os.environ.get("SIMCOT_ARTIFACTS_DIR", PROJECT_ROOT / "artifacts"))
DATA_DIR = Path(os.environ.get("SIMCOT_DATA_DIR", ARTIFACTS_DIR / "data"))


def _is_numinamath_cot_name(data_name: str) -> bool:
    normalized = str(data_name).replace("\\", "/").lower().replace("-", "_")
    basename = normalized.rsplit("/", 1)[-1]
    stem = basename[:-5] if basename.endswith(".json") else basename
    return stem in {"numinamath", "numinamath_cot", "numinamath_cot_test"}


def _is_bare_data_name(data_name: str) -> bool:
    return "/" not in str(data_name).replace("\\", "/")


def _numinamath_cot_test_path(project_root: Path) -> Path:
    return (
        project_root
        / "artifacts"
        / "external_datasets"
        / "processed"
        / "numinamath_cot"
        / "numinamath_cot_test.json"
    )


def read_json_records(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {path}, but found {type(data).__name__}.")
    return [dict(record) for record in data]


def resolve_local_data_path(path_str: str, *, project_root: Path = PROJECT_ROOT) -> Path:
    path = Path(path_str).expanduser()
    if path.is_absolute():
        return path
    return (project_root / path).resolve()


def has_reasoning_fields(sample: Mapping[str, object]) -> bool:
    if isinstance(sample.get("cot"), str) and str(sample["cot"]).strip():
        return True
    steps = sample.get("steps")
    if isinstance(steps, Sequence) and not isinstance(steps, (str, bytes)):
        return any(str(step).strip() for step in steps)
    return False


def _load_first_existing_json(
    candidate_paths: Iterable[Path | str],
) -> list[dict]:
    for candidate in candidate_paths:
        path = Path(candidate)
        if path.exists():
            return read_json_records(path)
    raise FileNotFoundError(
        "None of the expected local JSON files exist: "
        + ", ".join(str(Path(candidate)) for candidate in candidate_paths)
    )


def _load_first_reasoning_json(
    candidate_paths: Iterable[Path | str],
) -> list[dict]:
    checked_paths: list[str] = []
    for candidate in candidate_paths:
        path = Path(candidate)
        checked_paths.append(str(path))
        if not path.exists():
            continue
        records = read_json_records(path)
        if records and all(has_reasoning_fields(record) for record in records):
            return records
    raise FileNotFoundError(
        "No local gold-CoT JSON was found at the expected paths, or the files that "
        "exist do not contain `cot`/`steps`: " + ", ".join(checked_paths)
    )


def _discover_reasoning_json_candidates(
    project_root: Path,
    patterns: Sequence[str],
) -> list[Path]:
    search_roots = [
        project_root / "data",
        project_root / "artifacts",
        project_root / "Coconut",
    ]
    discovered: list[Path] = []
    seen: set[Path] = set()
    for root in search_roots:
        if not root.exists():
            continue
        for pattern in patterns:
            for path in root.rglob(pattern):
                if path.is_file() and path not in seen:
                    discovered.append(path)
                    seen.add(path)
    return discovered


def _load_hf_records(dataset_name: str, split_candidates: Sequence[str]) -> list[dict]:
    from datasets import load_dataset

    dataset = load_dataset(dataset_name)
    for split_name in split_candidates:
        if split_name in dataset:
            return [dict(record) for record in dataset[split_name]]
    raise ValueError(
        f"Dataset {dataset_name!r} does not provide any of the expected splits: "
        f"{', '.join(split_candidates)}."
    )


def load_base_eval_records(
    data_name: str,
    *,
    project_root: Path = PROJECT_ROOT,
) -> list[dict]:
    normalized_name = data_name.lower()
    explicit_path = resolve_local_data_path(data_name, project_root=project_root)
    if explicit_path.exists():
        return read_json_records(explicit_path)
    if _is_bare_data_name(data_name) and _is_numinamath_cot_name(normalized_name):
        return _load_first_existing_json(
            [
                _numinamath_cot_test_path(project_root),
            ]
        )
    if normalized_name.endswith(".json"):
        return read_json_records(explicit_path)

    if normalized_name == "gsm8k":
        return _load_first_existing_json(
            [
                DATA_DIR / "gsm8k_test.json",
                Path("/mnt/shared-storage-user/weixilin/MLLM/coconut/data/gsm_test_clean.json"),
            ]
        )
    if normalized_name == "gsm-hard":
        return _load_first_existing_json(
            [
                DATA_DIR / "gsm_hard_test.json",
                Path("/mnt/shared-storage-user/weixilin/MLLM/coconut/data/gsm8k_hard_format.json"),
            ]
        )
    if normalized_name == "multi-arith":
        return _load_first_existing_json(
            [
                DATA_DIR / "multi_arith_test.json",
                Path("/mnt/shared-storage-user/weixilin/MLLM/coconut/data/multiarith_format.json"),
            ]
        )
    if normalized_name == "svamp":
        return _load_first_existing_json(
            [
                DATA_DIR / "svamp_test.json",
                Path("/mnt/shared-storage-user/weixilin/MLLM/coconut/data/svamp_format.json"),
            ]
        )
    if normalized_name in {
        "olympiadbench",
        "olympiadbench-math-physics",
        "olympiadbench-math-physics-comp",
        "olympiadbench_math_physics",
        "olympiadbench_math_physics_comp",
    }:
        return _load_first_existing_json(
            [
                DATA_DIR / "olympiadbench_math_physics_comp_test.json",
            ]
        )
    if normalized_name in {"aime", "aime-2024", "aime_2024"}:
        return _load_first_existing_json(
            [
                DATA_DIR / "aime_2024_test.json",
            ]
        )
    if normalized_name in {"amc23", "amc23-test", "amc23_test", "amc-2023", "amc_2023"}:
        return _load_first_existing_json(
            [
                DATA_DIR / "amc23_test.json",
            ]
        )
    if normalized_name in {"mathqa", "math_qa", "mathqa-test", "mathqa_test", "math-qa"}:
        return _load_first_existing_json(
            [
                DATA_DIR / "mathqa_test.json",
            ]
        )
    if normalized_name in {"aqua", "aqua-rat", "aqua_rat", "aquarat", "aqua-rat-raw"}:
        return _load_first_existing_json(
            [
                DATA_DIR / "aqua_rat_test.json",
            ]
        )
    if normalized_name == "commonsense":
        return _load_hf_records("zen-E/CommonsenseQA-GPT4omini", ("validation", "test", "train"))
    if normalized_name == "strategy":
        return _load_hf_records("zen-E/StrategyQA_CoT_GPT4o", ("validation", "test", "train"))
    if normalized_name == "prontoqa":
        return _load_first_existing_json(
            [
                project_root
                / "artifacts"
                / "external_datasets"
                / "processed"
                / "prontoqa"
                / "prontoqa_test.json",
                project_root / "data" / "prontoqa_test.json",
                DATA_DIR / "prontoqa_test.json",
                Path("/mnt/shared-storage-user/weixilin/MLLM/coconut/data/prontoqa_test.json"),
            ]
        )
    if _is_numinamath_cot_name(normalized_name):
        return _load_first_existing_json(
            [
                _numinamath_cot_test_path(project_root),
            ]
        )
    if normalized_name == "math":
        return _load_first_existing_json(
            [
                project_root
                / "artifacts"
                / "external_datasets"
                / "processed"
                / "math"
                / "math_test.json",
            ]
        )
    raise NotImplementedError(f"Unsupported evaluation dataset: {data_name!r}")


def load_sentence_gold_records(
    *,
    data_name: str,
    base_records: Sequence[Mapping[str, object]],
    sentence_eval_gold_path: str | None = None,
    project_root: Path = PROJECT_ROOT,
) -> list[dict]:
    if sentence_eval_gold_path:
        return read_json_records(
            resolve_local_data_path(sentence_eval_gold_path, project_root=project_root)
        )

    if all(has_reasoning_fields(record) for record in base_records):
        return [dict(record) for record in base_records]

    normalized_name = data_name.lower()
    if normalized_name == "gsm8k":
        return _load_first_reasoning_json(
            [
                project_root
                / "artifacts"
                / "coconut_repro"
                / "upstream_gsm_icot"
                / "processed"
                / "gsm_test.json",
                project_root / "data" / "gsm_test.json",
            ]
            + _discover_reasoning_json_candidates(
                project_root,
                ("*gsm*test*.json", "*gsm8k*aug*test*.json"),
            )
        )

    if normalized_name == "gsm-hard":
        return _load_first_reasoning_json(
            [
                project_root / "data" / "gsm_hard_test.json",
                DATA_DIR / "gsm_hard_test.json",
                project_root / "data" / "gsm8k_hard_format.json",
                DATA_DIR / "gsm8k_hard_format.json",
            ]
            + _discover_reasoning_json_candidates(
                project_root,
                ("*gsm*hard*test*.json", "*gsm8k*hard*format*.json"),
            )
        )

    if normalized_name == "multi-arith":
        return _load_first_reasoning_json(
            [
                project_root / "data" / "multi_arith_test.json",
                DATA_DIR / "multi_arith_test.json",
                project_root / "data" / "multiarith_format.json",
                DATA_DIR / "multiarith_format.json",
            ]
            + _discover_reasoning_json_candidates(
                project_root,
                ("*multi*arith*test*.json", "*multiarith*format*.json"),
            )
        )

    if normalized_name == "svamp":
        return _load_first_reasoning_json(
            [
                project_root / "data" / "svamp_test.json",
                DATA_DIR / "svamp_test.json",
                project_root / "data" / "svamp_format.json",
                DATA_DIR / "svamp_format.json",
            ]
            + _discover_reasoning_json_candidates(
                project_root,
                ("*svamp*test*.json", "*svamp*format*.json"),
            )
        )

    if normalized_name in {"commonsense", "strategy"}:
        return load_base_eval_records(normalized_name, project_root=project_root)

    if normalized_name == "prontoqa":
        return _load_first_reasoning_json(
            [
                project_root
                / "artifacts"
                / "external_datasets"
                / "processed"
                / "prontoqa"
                / "prontoqa_test.json",
                project_root / "data" / "prontoqa_test.json",
                DATA_DIR / "prontoqa_test.json",
            ]
            + _discover_reasoning_json_candidates(
                project_root,
                ("*prontoqa*test*.json",),
            )
        )

    if _is_numinamath_cot_name(normalized_name):
        return _load_first_reasoning_json(
            [
                _numinamath_cot_test_path(project_root),
            ]
        )

    if normalized_name == "math":
        return _load_first_reasoning_json(
            [
                project_root
                / "artifacts"
                / "external_datasets"
                / "processed"
                / "math"
                / "math_test.json",
            ]
        )

    raise ValueError(
        "Sentence-mode evaluation now requires dataset-provided gold reasoning chains to "
        "match training-time supervision. No default gold-CoT source is known for "
        f"{data_name!r}. Provide --sentence_eval_gold_path with a JSON file containing "
        "`question`, `answer`, and `cot` or `steps`."
    )


def _normalize_question(text: object) -> str:
    return re.sub(r"\s+", " ", str(text).strip())


def validate_sentence_gold_alignment(
    base_records: Sequence[Mapping[str, object]],
    gold_records: Sequence[Mapping[str, object]],
    *,
    data_name: str,
) -> None:
    if len(base_records) != len(gold_records):
        raise ValueError(
            f"Sentence-mode gold rationale set for {data_name!r} has {len(gold_records)} "
            f"examples, but the evaluation set has {len(base_records)}."
        )

    for index, (base_record, gold_record) in enumerate(zip(base_records, gold_records)):
        if _normalize_question(base_record.get("question", "")) != _normalize_question(
            gold_record.get("question", "")
        ):
            raise ValueError(
                f"Sentence-mode gold rationale set for {data_name!r} is misaligned at "
                f"example {index}: question text does not match the evaluation set."
            )
