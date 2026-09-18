from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    SummaryWriter = None

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


class GeometryMonitor:
    def __init__(
        self,
        run_dir,
        *,
        artifact_interval: int = 1000,
        tensorboard_enable: bool = True,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.artifact_interval = max(1, int(artifact_interval))
        self.jsonl_path = self.run_dir / "metrics.jsonl"
        self.artifact_root = self.run_dir / "artifacts"
        self.plot_root = self.run_dir / "plots"
        self.artifact_root.mkdir(parents=True, exist_ok=True)
        self.plot_root.mkdir(parents=True, exist_ok=True)
        self.writer = None
        if tensorboard_enable and SummaryWriter is not None:
            self.writer = SummaryWriter(log_dir=str(self.run_dir / "tensorboard"))
        self.history: Dict[str, Dict[str, list[tuple[int, float]]]] = {}

    def log(
        self,
        split: str,
        step: int,
        metrics: Dict[str, object],
        *,
        artifacts: Optional[Dict[str, object]] = None,
        force_artifacts: bool = False,
    ) -> None:
        scalar_metrics = {
            key: value
            for key, value in (_coerce_metric_item(key, value) for key, value in metrics.items())
            if value is not None
        }
        row = {"split": split, "step": int(step), **scalar_metrics}
        with self.jsonl_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")

        split_history = self.history.setdefault(split, {})
        for key, value in scalar_metrics.items():
            split_history.setdefault(key, []).append((int(step), float(value)))
            if self.writer is not None:
                self.writer.add_scalar(f"{split}/{key}", float(value), int(step))

        if artifacts and (force_artifacts or int(step) % self.artifact_interval == 0):
            self._save_artifacts(split, int(step), artifacts)

    def finalize(self) -> None:
        self._write_csvs()
        self._write_plots()
        if self.writer is not None:
            self.writer.flush()
            self.writer.close()

    def _write_csvs(self) -> None:
        for split, metrics in self.history.items():
            steps = sorted({step for values in metrics.values() for step, _ in values})
            csv_path = self.run_dir / f"{split}_metrics.csv"
            columns = sorted(metrics.keys())
            with csv_path.open("w", encoding="utf-8") as handle:
                handle.write("step," + ",".join(columns) + "\n")
                metric_maps = {
                    key: {step: value for step, value in values}
                    for key, values in metrics.items()
                }
                for step in steps:
                    row = [str(step)]
                    for key in columns:
                        value = metric_maps[key].get(step, "")
                        row.append("" if value == "" else str(value))
                    handle.write(",".join(row) + "\n")

    def _write_plots(self) -> None:
        if plt is None:
            return
        for split, metrics in self.history.items():
            loss_keys = sorted(key for key in metrics if "loss" in key)
            other_keys = sorted(key for key in metrics if "loss" not in key)
            if loss_keys:
                self._plot_metric_group(split, loss_keys, self.plot_root / f"{split}_losses.png")
            if other_keys:
                self._plot_metric_group(split, other_keys, self.plot_root / f"{split}_geometry.png")

    def _plot_metric_group(self, split: str, keys, output_path: Path) -> None:
        plt.figure(figsize=(10, 6))
        for key in keys:
            points = self.history[split].get(key, [])
            if not points:
                continue
            xs = [step for step, _ in points]
            ys = [value for _, value in points]
            plt.plot(xs, ys, label=key)
        plt.xlabel("step")
        plt.ylabel("value")
        plt.title(f"{split} metrics")
        plt.legend(loc="best")
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()

    def _save_artifacts(self, split: str, step: int, artifacts: Dict[str, object]) -> None:
        probe_dir = self.artifact_root / split / f"step_{step:08d}"
        probe_dir.mkdir(parents=True, exist_ok=True)
        metadata = {
            key: value
            for key, value in artifacts.items()
            if key != "probes"
        }
        with (probe_dir / "metadata.json").open("w", encoding="utf-8") as handle:
            json.dump(metadata, handle, ensure_ascii=True, indent=2)
        for probe in artifacts.get("probes", []):
            probe_prefix = probe_dir / f"probe_{int(probe['probe_index']):02d}"
            np.savez_compressed(
                str(probe_prefix) + ".npz",
                **{key: _to_numpy(value) for key, value in probe.items() if key not in {"probe_index", "batch_index", "window_index"}},
            )
            if plt is None:
                continue
            self._plot_matrix_trio(probe_prefix, probe)
            self._plot_spectrum(probe_prefix, probe)
            self._plot_trajectory(probe_prefix, probe)
            self._plot_curve_pair(
                probe_prefix.with_name(probe_prefix.name + "_curvature.png"),
                probe["teacher_curvature"],
                probe["student_curvature"],
                probe["curvature_abs_diff"],
                "Curvature",
            )
            self._plot_curve_pair(
                probe_prefix.with_name(probe_prefix.name + "_torsion.png"),
                probe["teacher_torsion"],
                probe["student_torsion"],
                probe["torsion_abs_diff"],
                "Torsion",
            )

    def _plot_matrix_trio(self, probe_prefix: Path, probe: Dict[str, object]) -> None:
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        for axis, key, title in zip(
            axes,
            ["teacher_object", "student_object", "object_diff"],
            ["Teacher", "Student", "Diff"],
        ):
            matrix = _to_numpy(probe[key])
            if matrix.ndim != 2:
                axis.axis("off")
                axis.set_title(title)
                continue
            image = axis.imshow(matrix, aspect="auto", cmap="coolwarm")
            axis.set_title(title)
            fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(probe_prefix.with_name(probe_prefix.name + "_objects.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)

    def _plot_spectrum(self, probe_prefix: Path, probe: Dict[str, object]) -> None:
        teacher_sigma = _to_numpy(probe["teacher_singular_values"])
        student_sigma = _to_numpy(probe["student_singular_values"])
        plt.figure(figsize=(6, 4))
        plt.plot(range(len(teacher_sigma)), teacher_sigma, label="teacher")
        plt.plot(range(len(student_sigma)), student_sigma, label="student")
        plt.xlabel("index")
        plt.ylabel("singular value")
        plt.title("Singular Value Spectrum")
        plt.legend(loc="best")
        plt.tight_layout()
        plt.savefig(probe_prefix.with_name(probe_prefix.name + "_spectrum.png"), dpi=150, bbox_inches="tight")
        plt.close()

    def _plot_trajectory(self, probe_prefix: Path, probe: Dict[str, object]) -> None:
        teacher_coords = _to_numpy(probe["teacher_projected_chain"])
        student_coords = _to_numpy(probe["student_projected_chain"])
        fig = plt.figure(figsize=(6, 5))
        axis = fig.add_subplot(111, projection="3d")
        axis.plot(teacher_coords[:, 0], teacher_coords[:, 1], teacher_coords[:, 2], label="teacher")
        axis.plot(student_coords[:, 0], student_coords[:, 1], student_coords[:, 2], label="student")
        axis.set_title("Projected Chain Trajectory")
        axis.legend(loc="best")
        fig.tight_layout()
        fig.savefig(probe_prefix.with_name(probe_prefix.name + "_trajectory.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)

    def _plot_curve_pair(self, output_path: Path, teacher_values, student_values, diff_values, title: str) -> None:
        teacher_values = _to_numpy(teacher_values)
        student_values = _to_numpy(student_values)
        diff_values = _to_numpy(diff_values)
        plt.figure(figsize=(6, 4))
        if len(teacher_values) > 0:
            plt.plot(range(len(teacher_values)), teacher_values, label="teacher")
        if len(student_values) > 0:
            plt.plot(range(len(student_values)), student_values, label="student")
        if len(diff_values) > 0:
            plt.plot(range(len(diff_values)), diff_values, label="abs diff")
        plt.xlabel("index")
        plt.ylabel(title.lower())
        plt.title(title)
        plt.legend(loc="best")
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()


def _coerce_metric_item(key: str, value: object):
    if key == "geometry_artifacts":
        return key, None
    if value is None:
        return key, None
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            return key, None
        return key, float(value.detach().float().cpu().item())
    if isinstance(value, (int, float)):
        return key, float(value)
    return key, None


def _to_numpy(value: object):
    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu()
        if tensor.is_floating_point() and tensor.dtype not in (torch.float32, torch.float64):
            tensor = tensor.float()
        return tensor.numpy()
    return np.asarray(value)

