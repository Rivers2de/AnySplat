from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path


EVALUATIONS = {
    "sh4_s1_baseline": (("fair_eval", "sh4_s1_baseline"), ("reverse_eval", "sh4_s1_baseline")),
    "sh2_s1_zero_shot": (("fair_eval", "sh2_s1_zero_shot"), ("reverse_eval", "sh2_s1_zero_shot")),
    "sh4_s2_zero_shot": (("reverse_eval", "sh4_s2_zero_shot"),),
    "sh2_s2_zero_shot": (("reverse_eval", "sh2_s2_zero_shot"),),
    "sh4_s2_ft5k": (("fair_eval", "sh4_s2_ft5k"), ("reverse_eval", "sh4_s2_ft5k")),
    "sh2_s2_ft5k": (("fair_eval", "sh2_s2_ft5k"), ("reverse_eval", "sh2_s2_ft5k")),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("/home/intern02/anysplat_lightweight_finetuning"),
    )
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    summaries: list[dict[str, object]] = []
    for name, locations in EVALUATIONS.items():
        timing: list[dict[str, str]] = []
        quality_by_target: dict[tuple[str, str], dict[str, str]] = {}
        metadata: dict[str, object] | None = None
        for directory, variant in locations:
            evaluation = root / directory / variant
            timing.extend(read_csv(evaluation / "timing_raw.csv"))
            for row in read_csv(evaluation / "quality_raw.csv"):
                quality_by_target[(row["scene"], row["target_index"])] = row
            metadata = json.loads((evaluation / "summary.json").read_text())

        wall = [float(row["generation_wall_ms"]) for row in timing]
        psnr = [float(row["psnr_db"]) for row in quality_by_target.values()]
        assert metadata is not None
        summaries.append(
            {
                "name": name,
                "sh_degree": int(metadata["sh_degree"]),
                "output_stride": int(metadata["output_stride"]),
                "fine_tuning_steps": 5000 if name.endswith("ft5k") else 0,
                "timed_runs": len(wall),
                "generation_wall_mean_ms": statistics.fmean(wall),
                "generation_wall_std_ms": statistics.stdev(wall),
                "gaussian_count_mean": statistics.fmean(
                    int(row["gaussian_count"]) for row in timing
                ),
                "peak_vram_max_gb": max(
                    float(row["peak_vram_gb"]) for row in timing
                ),
                "quality_samples": len(psnr),
                "heldout_gt_psnr_mean_db": statistics.fmean(psnr),
            }
        )

    baseline = next(
        row for row in summaries if row["name"] == "sh4_s1_baseline"
    )
    baseline_ms = float(baseline["generation_wall_mean_ms"])
    baseline_psnr = float(baseline["heldout_gt_psnr_mean_db"])
    for row in summaries:
        wall_ms = float(row["generation_wall_mean_ms"])
        row["speedup_percent_vs_baseline"] = (baseline_ms - wall_ms) / baseline_ms * 100.0
        row["psnr_delta_db_vs_baseline"] = (
            float(row["heldout_gt_psnr_mean_db"]) - baseline_psnr
        )

    csv_path = root / "combined_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    (root / "combined_summary.json").write_text(
        json.dumps(summaries, indent=2), encoding="utf-8"
    )
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
