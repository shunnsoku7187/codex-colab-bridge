"""Summarize the complete 15-category float/quantized evaluation without raw logs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "results/patchcore_int8_preparation_001/profiles_and_results.json"
RESULTS = Path(r"C:\AMDDesignTools\Downloads\fpga_dpu_model_prep_001\quantized\full_eval_20pc")
OUT = ROOT / "fpga/evidence/quant_quality_001/full_eval_20pc_summary.json"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    profile_rows = json.loads(SOURCE.read_text(encoding="utf-8"))
    expected = {row["category"]: row["test_values"] // (196 * row["profile"]["feature_dim"]) for row in profile_rows}
    if len(expected) != 15:
        raise RuntimeError("Expected 15 selected categories")
    reports = []
    for category, count in expected.items():
        path = RESULTS / f"{category}.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        if report["category"] != category or report["image_count"] != count or len(report["rows"]) != count:
            raise RuntimeError(f"Missing or incomplete result: {category}")
        if report["bank_raw_sha256"] != next(row["bank_raw_sha256"] for row in profile_rows if row["category"] == category):
            raise RuntimeError(f"Bank hash mismatch: {category}")
        reports.append((path, report))
    all_rows = [(report, row) for _, report in reports for row in report["rows"]]
    changed = {"good_to_anomaly": 0, "good_to_normal": 0, "defect_to_anomaly": 0, "defect_to_normal": 0}
    pass_counts = {"float_good": 0, "float_defect": 0, "quant_good": 0, "quant_defect": 0}
    for report, row in all_rows:
        threshold = report["threshold"]
        floating = row["float_topk"] >= threshold
        quantized = row["quant_topk"] >= threshold
        label = "good" if row["label"] == 0 else "defect"
        pass_counts[f"float_{label}"] += not floating
        pass_counts[f"quant_{label}"] += not quantized
        if floating != quantized:
            changed[f"{label}_to_{'anomaly' if quantized else 'normal'}"] += 1
    categories = [
        {
            "category": report["category"], "images": report["image_count"],
            "good": report["good_count"], "defect": report["defect_count"],
            "float_auroc": report["float_quality"]["image_auroc"],
            "quant_auroc": report["quant_quality"]["image_auroc"],
            "float_good_pass_rate": report["float_quality"]["good_pass_rate"],
            "quant_good_pass_rate": report["quant_quality"]["good_pass_rate"],
            "float_false_pass_rate_defect": report["float_quality"]["false_pass_rate_defect"],
            "quant_false_pass_rate_defect": report["quant_quality"]["false_pass_rate_defect"],
            "decision_disagreements": report["decision_disagreements"],
            "result_sha256": digest(path),
        }
        for path, report in reports
    ]
    summary = {
        "scope": "all 1725 labelled MVTec test images, exact selected float K=3000 banks, unchanged float thresholds, 20pc-quantized CNN; no DPU runtime",
        "images": len(all_rows), "good": sum(x["good"] for x in categories),
        "defect": sum(x["defect"] for x in categories),
        "macro_auroc_float": mean(x["float_auroc"] for x in categories),
        "macro_auroc_quant": mean(x["quant_auroc"] for x in categories),
        "pass_counts": pass_counts, "changed_decisions": changed,
        "mean_patch_absolute_delta": mean(row["patch_mean_abs_delta"] for _, row in all_rows),
        "max_patch_absolute_delta": max(row["patch_max_abs_delta"] for _, row in all_rows),
        "categories": categories,
        "interpretation": "This frozen-threshold 20pc model rejects all good test images; phase-1 detection quality is not accepted. Threshold recalibration alone cannot establish equivalence because AUROC falls in several categories.",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"FULL_EVAL_SUMMARY_PASS categories=15 images={len(all_rows)} quant_good_pass={pass_counts['quant_good']}")


if __name__ == "__main__":
    main()
