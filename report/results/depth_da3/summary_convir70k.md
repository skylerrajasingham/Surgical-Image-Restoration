# Downstream depth: Depth Anything 3 on degraded input vs. ConvIR 70k

Test set: SurgClean all-in-one test (489 images; size-mismatched pairs excluded). Reference = DA3 depth on the clean GT frame, warped onto each image with its own PWC-Net flow and mask (per-method warp). Per-image least-squares scale+shift alignment, then metrics over valid pixels.

Clean subset: both warps mask_frac ≥ 0.9, restored out_mae ≤ 60.0. Sanity (DA3(GT) vs. GT depth warped onto GT): AbsRel 0.00006.

## All images

| set | n | metric | input | ConvIR 70k | Δ | improved | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| all | 489 | AbsRel ↓ | 0.1376 | 0.1433 | +0.0056 | 37% | 1.7e-09 |
| all | 489 | δ<1.25 ↑ | 0.8549 | 0.8476 | -0.0073 | 42% | 0.00029 |
| all | 489 | RMSE ↓ | 0.1088 | 0.1116 | +0.0027 | 40% | 3.1e-07 |
| all | 489 | SILog ↓ | 18.8667 | 19.5694 | +0.7027 | 42% | 4.8e-07 |
| defog | 161 | AbsRel ↓ | 0.1578 | 0.1602 | +0.0024 | 38% | 0.019 |
| defog | 161 | δ<1.25 ↑ | 0.8111 | 0.8064 | -0.0047 | 47% | 0.38 |
| defog | 161 | RMSE ↓ | 0.1208 | 0.1227 | +0.0018 | 42% | 0.034 |
| defog | 161 | SILog ↓ | 20.4525 | 21.2248 | +0.7723 | 42% | 0.052 |
| desmoke | 305 | AbsRel ↓ | 0.1284 | 0.1364 | +0.0080 | 35% | 7.4e-10 |
| desmoke | 305 | δ<1.25 ↑ | 0.8755 | 0.8662 | -0.0093 | 39% | 3.5e-05 |
| desmoke | 305 | RMSE ↓ | 0.1035 | 0.1071 | +0.0037 | 38% | 1.1e-07 |
| desmoke | 305 | SILog ↓ | 18.2503 | 18.9223 | +0.6720 | 40% | 4.3e-07 |
| desplash | 23 | AbsRel ↓ | 0.1186 | 0.1152 | -0.0034 | 57% | 0.25 |
| desplash | 23 | δ<1.25 ↑ | 0.8891 | 0.8897 | +0.0006 | 57% | 0.38 |
| desplash | 23 | RMSE ↓ | 0.0953 | 0.0926 | -0.0028 | 61% | 0.065 |
| desplash | 23 | SILog ↓ | 15.9400 | 16.5638 | +0.6237 | 57% | 0.6 |

## Clean images

| set | n | metric | input | ConvIR 70k | Δ | improved | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| all | 366 | AbsRel ↓ | 0.1157 | 0.1218 | +0.0060 | 36% | 8.5e-10 |
| all | 366 | δ<1.25 ↑ | 0.8920 | 0.8820 | -0.0101 | 40% | 2.9e-05 |
| all | 366 | RMSE ↓ | 0.0940 | 0.0972 | +0.0031 | 37% | 3.1e-08 |
| all | 366 | SILog ↓ | 16.1079 | 17.0041 | +0.8962 | 40% | 3.5e-07 |
| defog | 105 | AbsRel ↓ | 0.1158 | 0.1200 | +0.0041 | 33% | 0.00098 |
| defog | 105 | δ<1.25 ↑ | 0.8772 | 0.8709 | -0.0062 | 44% | 0.12 |
| defog | 105 | RMSE ↓ | 0.0950 | 0.0979 | +0.0029 | 35% | 0.00051 |
| defog | 105 | SILog ↓ | 15.4123 | 16.5516 | +1.1393 | 38% | 0.0061 |
| desmoke | 239 | AbsRel ↓ | 0.1153 | 0.1230 | +0.0077 | 35% | 1.7e-08 |
| desmoke | 239 | δ<1.25 ↑ | 0.8990 | 0.8862 | -0.0128 | 37% | 1.4e-05 |
| desmoke | 239 | RMSE ↓ | 0.0935 | 0.0973 | +0.0038 | 36% | 5.1e-07 |
| desmoke | 239 | SILog ↓ | 16.4302 | 17.2412 | +0.8109 | 40% | 4e-06 |
| desplash | 22 | AbsRel ↓ | 0.1198 | 0.1163 | -0.0034 | 55% | 0.29 |
| desplash | 22 | δ<1.25 ↑ | 0.8878 | 0.8886 | +0.0008 | 59% | 0.31 |
| desplash | 22 | RMSE ↓ | 0.0947 | 0.0918 | -0.0029 | 59% | 0.063 |
| desplash | 22 | SILog ↓ | 15.9261 | 16.5882 | +0.6621 | 55% | 0.63 |

Image PSNR gain vs. depth AbsRel change (clean, n=366): Pearson r = 0.193 (negative = better restoration ↔ better depth).

Figures: `fig_depth_by_task.png`, `fig_psnr_vs_depth.png`, `fig_qualitative.png` (last column: rel. error reduction, blue = restoration helped).
