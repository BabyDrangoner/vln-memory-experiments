IR2R navigation performance with persistent memory and retrieval

| Methods | Val Seen TL ↓ | Val Seen NE ↓ | Val Seen nDTW ↑ | Val Seen SR ↑ | Val Seen SPL ↑ | Val Seen t-nDTW ↑ | Val Unseen TL ↓ | Val Unseen NE ↓ | Val Unseen nDTW ↑ | Val Unseen SR ↑ | Val Unseen SPL ↑ | Val Unseen t-nDTW ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SOTA | 11.8 ± 0.4 | 3.0 ± 0.0 | 74.1 ± 0.3 | 72.2 ± 0.2 | 66.7 ± 0.5 | 61.9 ± 0.3 | 10.2 ± 0.2 | 2.5 ± 0.0 | 79.2 ± 0.2 | 77.6 ± 0.5 | 73.3 ± 0.1 | 66.9 ± 0.7 |
| Memoir + Mamba-2 (2 × 512)<br>(IR2R post-training, P = 20) | **11.42 ± 0.02** | 3.50 ± 0.02 | 72.06 ± 0.08 | 68.02 ± 0.21 | 63.05 ± 0.20 | 60.29 ± 0.05 | 10.43 ± 0.03 | 2.71 ± 0.01 | 77.63 ± 0.05 | 75.27 ± 0.11 | 70.73 ± 0.07 | 65.14 ± 0.08 |
| Memoir + Mamba-2 (2 × 512)<br>(World model pretraining only) | 12.13 ± 0.00 | 2.94 ± 0.02 | 74.17 ± 0.12 | 73.19 ± 0.20 | 67.23 ± 0.15 | 61.97 ± 0.12 | 10.28 ± 0.02 | 2.60 ± 0.02 | 78.65 ± 0.11 | 76.97 ± 0.19 | 72.60 ± 0.12 | 65.92 ± 0.30 |
| Memoir + Mamba-2 (4 × 768)<br>(IR2R post-training, P = 10) | 11.90 ± 0.06 | 3.18 ± 0.02 | 72.90 ± 0.14 | 69.67 ± 0.11 | 64.52 ± 0.06 | 60.06 ± 0.13 | 10.73 ± 0.01 | 2.69 ± 0.02 | 77.37 ± 0.11 | 75.72 ± 0.02 | 70.49 ± 0.12 | 63.50 ± 0.17 |
| Memoir + Mamba-2 (4 × 768)<br>(World model pretraining only) | 12.11 ± 0.03 | 2.97 ± 0.00 | 74.04 ± 0.07 | 73.00 ± 0.00 | 66.91 ± 0.08 | 61.88 ± 0.01 | 10.26 ± 0.05 | 2.58 ± 0.01 | 78.70 ± 0.09 | 77.22 ± 0.11 | 72.85 ± 0.14 | 65.84 ± 0.32 |
| Memoir + Hybrid<br>(3 Mamba-2 + 1 Attention, 768) | 12.34 ± 0.02 | 3.29 ± 0.03 | 71.87 ± 0.11 | 70.19 ± 0.21 | 64.13 ± 0.12 | 58.37 ± 0.13 | 11.32 ± 0.04 | 2.71 ± 0.04 | 76.35 ± 0.24 | 75.25 ± 0.28 | 69.79 ± 0.22 | 61.23 ± 0.59 |
| Memoir + Hybrid<br>(World model pretraining only) | 12.17 ± 0.03 | 2.94 ± 0.02 | 74.07 ± 0.04 | 73.03 ± 0.11 | 66.86 ± 0.01 | 62.01 ± 0.04 | 10.28 ± 0.03 | 2.59 ± 0.02 | 78.62 ± 0.19 | 77.14 ± 0.23 | 72.72 ± 0.21 | 65.79 ± 0.19 |
| Memoir + Loop (R = 2)<br>(World model pretraining only) | 12.15 ± 0.01 | 2.95 ± 0.02 | 74.05 ± 0.06 | 72.96 ± 0.11 | 66.79 ± 0.19 | 61.91 ± 0.13 | 10.29 ± 0.04 | 2.56 ± 0.02 | 78.76 ± 0.07 | 77.32 ± 0.36 | 72.92 ± 0.25 | 65.96 ± 0.24 |
| Memoir U08 (Loop + TSSM) | 11.63 ± 0.05 | 2.97 ± 0.02 | 74.85 ± 0.20 | 73.69 ± 0.20 | 68.46 ± 0.18 | 62.77 ± 0.19 | 10.35 ± 0.03 | 2.50 ± 0.02 | 79.59 ± 0.15 | 78.29 ± 0.33 | 73.92 ± 0.26 | 66.20 ± 0.41 |
| ScaleVLN-H14<br>+ cross-instruction memory | 12.43 ± 0.00 | 2.13 ± 0.00 | **80.69 ± 0.00** | 81.21 ± 0.00 | **75.88 ± 0.00** | **68.11 ± 0.00** | 10.22 ± 0.00 | **2.09 ± 0.00** | **82.94 ± 0.00** | 80.97 ± 0.00 | 77.23 ± 0.00 | **69.46 ± 0.00** |
| H14-RCMA | 12.65 ± 0.00 | **2.13 ± 0.00** | 79.77 ± 0.00 | **82.29 ± 0.00** | 75.54 ± 0.00 | 66.69 ± 0.00 | 10.07 ± 0.00 | 2.14 ± 0.00 | 82.22 ± 0.00 | 82.97 ± 0.00 | 78.79 ± 0.00 | 69.29 ± 0.00 |
| H14-Route Transformer | 12.59 ± 0.00 | 2.15 ± 0.00 | 80.28 ± 0.00 | 82.00 ± 0.00 | 75.66 ± 0.00 | 67.74 ± 0.00 | **10.07 ± 0.00** | 2.15 ± 0.00 | 82.38 ± 0.00 | **83.01 ± 0.00** | **79.02 ± 0.00** | 69.04 ± 0.00 |

For t-nDTW, bold compares the three H14 rows that include every visited viewpoint. Other methods retain their original trajectory sampling.

The SOTA row reports Memoir (GR-DUET) results from Table II of Memoir v2. For TL, NE, nDTW, SR and SPL, bold marks the best unrounded mean among our three-seed evaluations.

Val Seen NE rounds to 2.13 m (2.1317 m for H14-RCMA, 2.1338 m for the memory baseline). Val Unseen TL rounds to 10.07 m (10.0663 m for H14-Route Transformer, 10.0738 m for H14-RCMA).

Our evaluations cover 1,011 Seen or 2,349 Unseen instructions per seed. Values with ± give the mean and sample SD across seeds 0, 1 and 2 for each fixed model. TL and NE are in meters. Other metrics use a 0–100 scale.

P is the retrieval cap. The post-trained 2 × 512 model uses P = 20. Other Memoir variants in this table use P = 10.

The 2 × 512 pair shares pretraining step 1,000, selected by world-model loss on train_dev. The 4 × 768 pair shares the final pretraining checkpoint at step 5,000.

The IR2R post-training checkpoints are step 15,001 for 2 × 512, step 10,103 for 4 × 768 and step 5,079 for Hybrid. The 4 × 768 model used all training tours. The other two used train_fit.

The four models labeled “World model pretraining only” use the author’s IR2R policy and encoders with five imagination steps. Hybrid uses pretraining step 5,000. Loop uses step 3,000, selected by val_unseen SR across five checkpoints.

Hybrid uses three Mamba-2 layers and one causal attention layer at width 768. Loop applies the shared attention layer twice (R = 2).

U08 combines the Loop policy at step 6,004 and its E8 STOP adapter with the author’s TSSM policy at step 9,501, using five imagination steps.

All three H14 methods use frozen ScaleVLN-H14 encoders and cross-instruction memory. H14-RCMA uses Route-Conditioned Memory Attention. H14-Route Transformer replaces all three action heads and selects a stopping point by predicted target coverage.
