# Shared-CNN quantization quality: evaluation protocol

Target: Ultra96-V2 DPUCZDX8G B512, WideResNet50-2 shared layer indices 1 and 2. This folder tracks **phase 1** of `fpga/BOARDLESS_GAPS.md`: numerical feature and detection-quality verification before board arrival.

## Exact pilot contract

- Input: first sorted `test/good` and `test/<defect>` PNG for each of the 15 MVTec AD categories. This is a 30-image pipeline pilot, not a representative estimate of detection quality.
- Source banks: the selected K=3000 float banks from `results/patchcore_int8_preparation_001/profiles_and_results.json`; each array's raw SHA256 is checked against that file.
- Preprocessing and scoring mirror the research code in `scripts/mvtec_ad_parquet_anomaly_probe.py` and `scripts/ksdd2_industrial_anomaly_baselines.py`: RGB, bilinear resize to 224x224, ImageNet channel normalization, selected feature layers bilinearly resized to 14x14, channel concatenation, L2 normalization, Euclidean distance to the closest bank point, then mean of the largest `round(196 * topk_fraction)` patch scores.
- The packed DPU candidate output holds index 1 in the first 256 channels and nearest-neighbor-expanded index 2 in the remaining 512. Taking every second position recovers the latter's 28x28 grid before research-style interpolation.
- Compare float and quantized CNN with **the same existing float bank and frozen threshold**. This isolates CNN quantization drift. It does not optimize a new bank or threshold.
- Archive SHA256: `f35d5ebb7295993188b7f24ad26f877bc84c5e6d459065a340102ad84fb31985`; local archive is outside Git at `C:\AMDDesignTools\Downloads\fpga_dpu_model_prep_001\evaluation_pilot_1good_1defect_per_category.tar.gz`.

## Acceptance boundary

A successful pilot means the pipeline produced finite, source-checked float and quantized scores for all 30 images. It does **not** mean the quantized detector is accurate. Full phase-1 acceptance still needs a representative train calibration set, all held-out test images, per-category quality metrics, score/threshold analysis, and all-patch numerical comparison. A DPU runtime comparison is a later hardware/software integration check.

## First result: 2 normal calibration images per category

The 30-image pilot completed (`evaluation_pilot_2pc.json`). Mean absolute top-k score change was 0.0873, with maximum 0.2330. Under the **unchanged frozen float thresholds**, 10 of 30 image decisions changed, all from normal to anomalous. The float path matched the known label on 27/30 pilot images; the quantized path matched on 17/30. These small, first-sorted samples do not estimate population accuracy, but they reject treating this 30-image calibration as deployment-ready. The 20-per-category run below uses the same pilot images and banks without threshold reselection.

## Second result: 20 normal calibration images per category

The 300-image normal training calibration completed. Archive SHA256: `81d7e71e72f26dbf18534504f848c39c27ed635114c42f0838dfff92fdf2e69d`. On the same fixed 30-image pilot (`evaluation_pilot_20pc.json`), mean absolute top-k score change was 0.1403 and maximum 0.3405. Frozen-threshold disagreements increased to 12/30; the quantized path matched the known label on 15/30. Thus simply increasing this calibration sample did not resolve the drift. The full-test result below confirms the 20pc model is unusable with the frozen float thresholds.

## Full held-out test result: 20pc model

The overnight evaluation completed all 15 categories and all 1,725 labelled test images. `full_eval_20pc_summary.json` records the per-category report hashes and aggregates. Exact per-image JSON reports are now tracked in `full_eval_20pc/`. The finished runner state was copied byte-for-byte from `fpga/vivado/build/full_eval_20pc_state.json` to `full_eval_20pc_state.json` for Git access. `artifact_manifest.json` gives hashes and local paths of the large source/model binaries, which remain outside Git; `inputs/` contains the small archive manifests and quantization settings.

- Macro-average image AUROC: float **0.9708**, quantized **0.8516**. The largest drops were pill (0.960 to 0.448) and screw (0.795 to 0.404).
- With the unchanged float thresholds, **all 467 good images were rejected** by the quantized path. The float path passed 393/467. All 1,258 defect images were rejected by the quantized path; that alone is not useful when every good image is also rejected.
- 416/1,725 decisions changed, all from float-normal to quantized-anomalous (393 good and 23 defect images). No decision changed in the opposite direction.
- The mean per-image absolute difference across all normalized patch-feature components was 0.0108. Small per-component changes can still change nearest-bank distances and threshold decisions.

**Conclusion:** this 20pc quantized candidate does not meet the detector-quality requirement. Do not promote it to the board design as a validated model. Investigate feature quantization and score calibration with a separate validation split, then repeat all-category held-out evaluation without tuning on the test images. The full test report is an outcome, not a license to select a threshold on that same test set.
