# Committed result summaries

These are small copies of the results behind every number in the report, so the numbers can be checked without a
GPU or the (gitignored) `results/` and `experiments/` folders. Each subfolder mirrors `results/<same name>/`, which
is where the scripts write when you re-run the pipeline (see the main README, "Reproducing the report").
Images, predictions and checkpoints are not included.

| Path | Produced by | Used in the report |
|---|---|---|
| `test_allinone_*/metrics_<set>.csv` | `basicsr/test.py` with `options/test/allinone/*.yml`. One row per test image: `mask_frac`, `out_mae`, `psnr`, `ssim`, `lpips`; runs made after the align-fail penalty was added also have the authors' raw values `<metric>_raw`, `align_fail` and `mask_in` | Tab. 1, Tab. 2, Tab. 4, Fig. 3, Fig. 7 |
| `analysis_convir/selected_test.md`, `summary.md` | `scripts/analysis/compare_runs.py`, `analyze_test_results.py` | Tab. 1, Tab. 2 |
| `analysis_convir/ckpt_selection*.md` | `scripts/analysis/select_checkpoint.py` (val sweeps) | checkpoint selection (70k / 60k / 40k) |
| `aligned_eval/{val,train,ovf,test}_*.csv` | `scripts/analysis/aligned_eval.py` (`own_*` = authors' protocol, `fix_*` = fixed-target protocol) | Fig. 4, Tab. 1/4 fixed-target numbers |
| `analysis_convir/capacity_vs_loss.md`, `fit_curves.md` | `scripts/analysis/capacity_vs_loss.py`, `plot_fit_curves.py` | Sec. 4.3, Fig. 4 |
| `analysis_convir/fine_grained.{md,csv}` | `scripts/analysis/fine_grained.py` | Fig. 5 (severity) |
| `depth_da3/metrics_*.csv`, `summary*.md` | `scripts/depth/depth_eval.py`, `summarize_depth.py` | Tab. 3, Fig. 6, Sec. 4.5 v2 depth |
| `analysis_convir/v2_imbalance.md` | `scripts/analysis/v2_analysis.py` | Tab. 1/2 v2 rows, Tab. 4 |
| `analysis_convir/train_stability_v2.md`, `train_logs/<exp>.log` | `scripts/analysis/train_stability.py` on the BasicSR training logs (absolute paths replaced by `<repo>`/`<scratch>`) | Fig. 8 |
| `analysis_convir/bn_diag.md` | `scripts/analysis/bn_diagnostics.py growth` | BatchNorm / EMA discussion |

Clean subset (used in every table): output not broken (mean |output − input| ≤ 60 on 0–255) and alignment mask
≥ 0.9. "Macro" is the unweighted mean of the Defog, Desmoke and Desplash means.

`aligned_eval/val_Lwide_40k.csv.diverged` is excluded on purpose (the suffix keeps `capacity_vs_loss.py` from reading it);
the ConvIR-L-wide numbers in the report use `val_Lwide_20k.csv`.
