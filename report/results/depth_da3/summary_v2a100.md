# Downstream depth: Depth Anything 3 on degraded input vs. v2 70k

Test set: SurgClean all-in-one test (489 images; size-mismatched pairs excluded). Reference = DA3 depth on the clean GT frame, warped onto each image with its own PWC-Net flow and mask (per-method warp). Per-image least-squares scale+shift alignment, then metrics over valid pixels.

Clean subset: both warps mask_frac ≥ 0.9, restored out_mae ≤ 60.0. Sanity (DA3(GT) vs. GT depth warped onto GT): AbsRel 0.00006.

## All images

| set | n | metric | input | v2 70k | Δ | improved | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| all | 489 | AbsRel ↓ | 0.1376 | 0.1462 | +0.0086 | 42% | 0.00022 |
| all | 489 | δ<1.25 ↑ | 0.8549 | 0.8441 | -0.0108 | 45% | 0.0039 |
| all | 489 | RMSE ↓ | 0.1088 | 0.1129 | +0.0041 | 40% | 2.4e-05 |
| all | 489 | SILog ↓ | 18.8670 | 19.0802 | +0.2131 | 41% | 6.3e-05 |
| defog | 161 | AbsRel ↓ | 0.1578 | 0.1679 | +0.0101 | 46% | 0.44 |
| defog | 161 | δ<1.25 ↑ | 0.8111 | 0.8065 | -0.0046 | 49% | 0.97 |
| defog | 161 | RMSE ↓ | 0.1208 | 0.1248 | +0.0040 | 43% | 0.11 |
| defog | 161 | SILog ↓ | 20.4526 | 20.2258 | -0.2268 | 44% | 0.2 |
| desmoke | 305 | AbsRel ↓ | 0.1284 | 0.1369 | +0.0085 | 38% | 1.8e-05 |
| desmoke | 305 | δ<1.25 ↑ | 0.8755 | 0.8608 | -0.0147 | 42% | 0.00018 |
| desmoke | 305 | RMSE ↓ | 0.1035 | 0.1081 | +0.0046 | 38% | 1.6e-05 |
| desmoke | 305 | SILog ↓ | 18.2508 | 18.7494 | +0.4986 | 38% | 2.7e-05 |
| desplash | 23 | AbsRel ↓ | 0.1186 | 0.1176 | -0.0010 | 52% | 0.89 |
| desplash | 23 | δ<1.25 ↑ | 0.8891 | 0.8858 | -0.0034 | 52% | 1 |
| desplash | 23 | RMSE ↓ | 0.0953 | 0.0942 | -0.0012 | 57% | 0.89 |
| desplash | 23 | SILog ↓ | 15.9401 | 15.4472 | -0.4929 | 48% | 0.92 |

## Clean images

| set | n | metric | input | v2 70k | Δ | improved | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| all | 371 | AbsRel ↓ | 0.1156 | 0.1240 | +0.0085 | 40% | 0.00054 |
| all | 371 | δ<1.25 ↑ | 0.8913 | 0.8819 | -0.0094 | 44% | 0.0062 |
| all | 371 | RMSE ↓ | 0.0943 | 0.0981 | +0.0038 | 40% | 9.2e-05 |
| all | 371 | SILog ↓ | 16.1093 | 17.1440 | +1.0347 | 39% | 6.5e-05 |
| defog | 106 | AbsRel ↓ | 0.1209 | 0.1348 | +0.0139 | 43% | 0.38 |
| defog | 106 | δ<1.25 ↑ | 0.8691 | 0.8695 | +0.0004 | 49% | 0.96 |
| defog | 106 | RMSE ↓ | 0.0992 | 0.1032 | +0.0040 | 42% | 0.075 |
| defog | 106 | SILog ↓ | 15.9893 | 16.8729 | +0.8837 | 42% | 0.23 |
| desmoke | 243 | AbsRel ↓ | 0.1129 | 0.1199 | +0.0070 | 38% | 0.00015 |
| desmoke | 243 | δ<1.25 ↑ | 0.9013 | 0.8870 | -0.0143 | 42% | 0.00039 |
| desmoke | 243 | RMSE ↓ | 0.0921 | 0.0963 | +0.0042 | 38% | 0.00011 |
| desmoke | 243 | SILog ↓ | 16.1783 | 17.4277 | +1.2494 | 37% | 2.7e-05 |
| desplash | 22 | AbsRel ↓ | 0.1198 | 0.1182 | -0.0016 | 55% | 0.7 |
| desplash | 22 | δ<1.25 ↑ | 0.8878 | 0.8852 | -0.0026 | 55% | 0.85 |
| desplash | 22 | RMSE ↓ | 0.0947 | 0.0929 | -0.0018 | 59% | 0.66 |
| desplash | 22 | SILog ↓ | 15.9261 | 15.3167 | -0.6094 | 50% | 0.87 |

Image PSNR gain vs. depth AbsRel change (clean, n=371): Pearson r = 0.045 (negative = better restoration ↔ better depth).

Figures: `fig_depth_by_task.png`, `fig_psnr_vs_depth.png`, `fig_qualitative.png` (last column: rel. error reduction, blue = restoration helped).
