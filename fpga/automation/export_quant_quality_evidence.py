"""Export small, exact experiment records to Git without image/model binaries."""

from __future__ import annotations

import hashlib
import json
import shutil
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "fpga/evidence/quant_quality_001"
BUILD = ROOT / "fpga/vivado/build"
BASE = Path(r"C:\AMDDesignTools\Downloads\fpga_dpu_model_prep_001")
QUANT = BASE / "quantized"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    summary = json.loads((EVIDENCE / "full_eval_20pc_summary.json").read_text(encoding="utf-8"))
    state_source = BUILD / "full_eval_20pc_state.json"
    state = json.loads(state_source.read_text(encoding="utf-8"))
    if set(state["categories"]) != {row["category"] for row in summary["categories"]}:
        raise RuntimeError("State categories differ from summary")
    if any(item["status"] != "pass" for item in state["categories"].values()):
        raise RuntimeError("Full evaluation state is not complete")
    shutil.copyfile(state_source, EVIDENCE / "full_eval_20pc_state.json")

    reports = EVIDENCE / "full_eval_20pc"
    reports.mkdir(parents=True, exist_ok=True)
    for row in summary["categories"]:
        name = f"{row['category']}.json"
        source = QUANT / "full_eval_20pc" / name
        if sha256(source) != row["result_sha256"]:
            raise RuntimeError(f"Report hash differs from summary: {name}")
        shutil.copyfile(source, reports / name)

    inputs = EVIDENCE / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    archives = {
        "calibration_2pc": BASE / "calibration_train_good_2percategory.tar.gz",
        "calibration_20pc": BASE / "calibration_train_good_20percategory.tar.gz",
        "evaluation_pilot": BASE / "evaluation_pilot_1good_1defect_per_category.tar.gz",
    }
    for name, path in archives.items():
        with tarfile.open(path, "r:gz") as archive:
            member = archive.extractfile("manifest.json")
            if member is None:
                raise RuntimeError(f"Missing manifest: {path}")
            (inputs / f"{name}_manifest.json").write_bytes(member.read())
    for name in ("quantize_result_packed", "quantize_result_packed_20pc"):
        shutil.copyfile(QUANT / name / "quant_info.json", inputs / f"{name}_quant_info.json")

    large_files = {
        "float_model_checkpoint": BASE / "wrn50_2_l12_timm_1.0.28.pth",
        **archives,
        "quantized_2pc_xmodel": QUANT / "quantize_result_packed/FeatureExtractor_int.xmodel",
        "quantized_20pc_xmodel": QUANT / "quantize_result_packed_20pc/FeatureExtractor_int.xmodel",
        "compiled_2pc_b512_xmodel": QUANT / "compiled_packed/wrn_l12_packed_b512.xmodel",
    }
    manifest = {
        "scope": "Source hashes for large binaries kept outside Git; all per-image full evaluation JSON reports and small input manifests are tracked",
        "source_files": {
            name: {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}
            for name, path in large_files.items()
        },
        "full_test_category_archives": {
            category: {
                "path": str(BASE / "full_eval_archive_20pc" / f"{category}.tar"),
                "sha256_from_completed_state": item["archive_sha256"],
            }
            for category, item in state["categories"].items()
        },
    }
    (EVIDENCE / "artifact_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"QUANT_EVIDENCE_EXPORT_PASS categories={len(summary['categories'])} reports={len(list(reports.glob('*.json')))}")


if __name__ == "__main__":
    main()
