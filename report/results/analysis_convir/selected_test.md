Runs: **Identity** = `results/test_allinone_identity`, **EMA 200k (old baseline)** = `results/test_allinone_convir_baseline`, **Selected 70k (val)** = `results/test_allinone_convir_selected_70000`

broken = mean |output − input| > 60; clean = not broken and mask ≥ 0.9; common = clean for every run (361 of 489 images).

### all (n=489, common=361)

| run | broken | logged PSNR | clean n | clean PSNR | clean SSIM | clean LPIPS | common PSNR | common SSIM | common LPIPS | median ΔPSNR vs ref | % LPIPS better |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Identity | 0 | 17.76 | 387 | 18.05 | 0.6426 | 0.3647 | 18.22 | 0.6455 | 0.3582 | – | – |
| EMA 200k (old baseline) | 5 | 19.06 | 380 | 19.31 | 0.6717 | 0.3832 | 19.37 | 0.6755 | 0.3776 | +1.27 | 19% |
| Selected 70k (val) | 0 | 19.15 | 370 | 19.49 | 0.6753 | 0.3737 | 19.54 | 0.6774 | 0.3712 | +1.21 | 25% |

### defog (n=161, common=104)

| run | broken | logged PSNR | clean n | clean PSNR | clean SSIM | clean LPIPS | common PSNR | common SSIM | common LPIPS | median ΔPSNR vs ref | % LPIPS better |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Identity | 0 | 17.62 | 112 | 18.29 | 0.6019 | 0.4116 | 18.50 | 0.6048 | 0.4018 | – | – |
| EMA 200k (old baseline) | 3 | 18.93 | 111 | 19.41 | 0.6305 | 0.4356 | 19.55 | 0.6386 | 0.4251 | +1.30 | 18% |
| Selected 70k (val) | 0 | 19.04 | 108 | 19.73 | 0.6357 | 0.4232 | 19.85 | 0.6405 | 0.4172 | +1.42 | 27% |

### desmoke (n=305, common=235)

| run | broken | logged PSNR | clean n | clean PSNR | clean SSIM | clean LPIPS | common PSNR | common SSIM | common LPIPS | median ΔPSNR vs ref | % LPIPS better |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Identity | 0 | 17.61 | 253 | 17.70 | 0.6577 | 0.3502 | 17.84 | 0.6607 | 0.3451 | – | – |
| EMA 200k (old baseline) | 2 | 19.03 | 247 | 19.17 | 0.6868 | 0.3640 | 19.20 | 0.6885 | 0.3607 | +1.44 | 20% |
| Selected 70k (val) | 0 | 19.08 | 240 | 19.24 | 0.6893 | 0.3563 | 19.27 | 0.6901 | 0.3556 | +1.27 | 26% |

### desplash (n=23, common=22)

| run | broken | logged PSNR | clean n | clean PSNR | clean SSIM | clean LPIPS | common PSNR | common SSIM | common LPIPS | median ΔPSNR vs ref | % LPIPS better |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Identity | 0 | 20.85 | 22 | 20.95 | 0.6766 | 0.2927 | 20.95 | 0.6766 | 0.2927 | – | – |
| EMA 200k (old baseline) | 0 | 20.30 | 22 | 20.33 | 0.7108 | 0.3340 | 20.33 | 0.7108 | 0.3340 | -0.58 | 9% |
| Selected 70k (val) | 0 | 20.94 | 22 | 21.00 | 0.7165 | 0.3200 | 21.00 | 0.7165 | 0.3200 | +0.06 | 9% |

