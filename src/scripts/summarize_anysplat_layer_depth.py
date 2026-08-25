from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("/home/intern02/anysplat_layer_depth_experiment"),
    )
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    root = parse_args().root.resolve()
    conditions = {
        "depth24_zero_shot": [
            root / order / "depth_24_zero_shot"
            for order in ("forward", "reverse")
        ],
        "depth18_zero_shot": [
            root / order / "depth_18_zero_shot"
            for order in ("forward", "reverse")
        ],
        "depth12_zero_shot": [
            root / order / "depth_12_zero_shot"
            for order in ("forward", "reverse")
        ],
        "depth8_zero_shot": [
            root / order / "depth_8_zero_shot"
            for order in ("forward", "reverse")
        ],
        "depth6_zero_shot": [
            root / order / "depth_6_zero_shot"
            for order in ("forward", "reverse")
        ],
        "depth18_distill_1k": [
            root / f"depth18_distill_eval_run{run}" for run in (1, 2)
        ],
    }

    rows: list[dict[str, object]] = []
    for name, evaluations in conditions.items():
        timing: list[float] = []
        quality: dict[tuple[str, str], float] = {}
        counts: list[float] = []
        peak_vram: list[float] = []
        depth = int(name.removeprefix("depth").split("_", 1)[0])
        for evaluation in evaluations:
            timing.extend(
                float(row["generation_wall_ms"])
                for row in read_csv(evaluation / "timing_raw.csv")
            )
            for row in read_csv(evaluation / "quality_raw.csv"):
                quality[(row["scene"], row["target_index"])] = float(
                    row["psnr_db"]
                )
            summary = json.loads((evaluation / "summary.json").read_text())
            counts.append(float(summary["gaussian_count_mean"]))
            peak_vram.append(float(summary["peak_vram_max_gb"]))
        rows.append(
            {
                "name": name,
                "aggregator_depth": depth,
                "fine_tuning_steps": 1000 if name.endswith("1k") else 0,
                "timed_runs": len(timing),
                "generation_wall_mean_ms": statistics.fmean(timing),
                "generation_wall_std_ms": statistics.stdev(timing),
                "gaussian_count_mean": statistics.fmean(counts),
                "peak_vram_max_gb": max(peak_vram),
                "quality_samples": len(quality),
                "heldout_gt_psnr_mean_db": statistics.fmean(quality.values()),
            }
        )

    baseline = rows[0]
    baseline_ms = float(baseline["generation_wall_mean_ms"])
    baseline_psnr = float(baseline["heldout_gt_psnr_mean_db"])
    for row in rows:
        wall_ms = float(row["generation_wall_mean_ms"])
        row["speedup_percent_vs_baseline"] = (
            (baseline_ms - wall_ms) / baseline_ms * 100.0
        )
        row["psnr_delta_db_vs_baseline"] = (
            float(row["heldout_gt_psnr_mean_db"]) - baseline_psnr
        )

    with (root / "combined_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (root / "combined_summary.json").write_text(
        json.dumps(rows, indent=2), encoding="utf-8"
    )
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
