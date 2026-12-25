# Vision-and-language navigation experiments

[Experiment reports](results/README.md) · [Navigation replay](navigation_replay/README.md)

## GSA-R2R · GR-DUET B16 + Route Transformer

All checkpoints use the same Route Transformer architecture, panorama memory and stopping rule at inference. The strongest complete result came from **adapt**, which fine-tunes both graph encoders and the final three language layers. Each row below covers three instruction orders (627, 628, 629) at batch size 4. The table weights the eight Test subsets equally.

| Checkpoint | Training steps | Test SR (%) | Test SPL (%) |
|:--|--:|--:|--:|
| Frozen encoders, original protocol | 40,000 | 47.22 | 45.35 |
| **adapt** | 40,000 | **52.57** | **50.78** |
| combined | 41,536 | 52.49 | 50.37 |

The original run used a validation subset for checkpoint selection. Subsequent experiments used 49 training scenes for fitting and 12 held-out training scenes for selection. The latest **anneal** checkpoint reached 53.33% SR and 51.32% SPL across orders 627 and 628. Order 629 was interrupted, so the table excludes this checkpoint.

[Results and comparison with Memoir](results/20261225-gsa-training/README.md) · [All completed groups](results/20261225-gsa-training/metrics.csv) · [Training ablations](results/20261225-gsa-training/train-dev.csv) · [Code](experiments/gsa-route-transformer/training/README.md) · [Original protocol](experiments/gsa-route-transformer/README.md)

## IR2R world-model comparison (Table II)

![IR2R Table II. H14-Route Transformer reaches 82.00% SR on Val Seen and 83.01% on Val Unseen.](results/20261130-table-ii-multiseed/table-ii.png)

**H14-Route Transformer** retains the frozen ScaleVLN-H14 encoders and uses a shared action score for STOP and every legal destination. It selects a reachable stopping point by the predicted probability of finishing within three meters of the goal.

Across evaluation seeds 0, 1 and 2, it averages **82.00% SR and 75.66% SPL** on Val Seen and **83.01% SR and 79.02% SPL** on Val Unseen. Each seed produced the same predictions by instruction despite different tour schedules. [Six runs](results/20261221-routeformer-sap5-table2/README.md) · [Architecture](experiments/route-transformer/README.md#architecture) · [Training and inference](experiments/route-transformer/README.md) · [Development ablations](results/20261221-routeformer-sap5/ablation.md)

**H14-RCMA** uses Route-Conditioned Memory Attention with a frozen ScaleVLN-H14 policy. At each preview step, a candidate route queries past panoramas unique to that route.

H14-RCMA averages **82.29% SR and 75.54% SPL** on Val Seen and **82.97% SR and 78.79% SPL** on Val Unseen. With the same frozen weights, evaluation seeds 0, 1, and 2 produced identical predictions per instruction. Compared with cross-instruction memory alone, H14-RCMA adds 11 successes on Val Seen and 47 on Val Unseen. [Three-seed results](results/20261214-nokey2-table2/README.md) · [Model and training code](experiments/h14-cfmem/README.md)

H14 with cross-instruction memory averages **81.21% SR and 75.88% SPL** on Val Seen and **80.97% SR and 77.23% SPL** on Val Unseen. U08 averages 73.69% SR and 68.46% SPL on Val Seen and 78.29% SR and 73.92% SPL on Val Unseen. [Full table](results/20261130-table-ii-multiseed/table-ii.md) · [Per-seed results](results/20261130-table-ii-multiseed/per-seed.tsv) · [U08 code](experiments/u08/README.md)

The three H14 methods count every visited viewpoint for t-nDTW, including intermediate viewpoints within each movement segment. The memory baseline scores **68.11** on Val Seen and **69.46** on Val Unseen. The corresponding scores are 66.69 and 69.29 for H14-RCMA, and 67.74 and 69.04 for H14-Route Transformer. Boldface in these columns compares the three H14 methods because the other rows retain their original trajectory sampling. [Scoring code](experiments/route-transformer/table2/verify_scores.py)

The [single-H14 navigation code](experiments/h14-memory/README.md) adds a cross-instruction panorama cache to frozen ScaleVLN-H14. The memory-only configuration achieved 80.97% SR and 77.23% SPL on IR2R val_unseen (2,349 instructions, batch 8, seed 0). [Configuration and evaluated source hashes](experiments/h14-memory/release.json)

## RouteFormer

The three-layer decoder compares two candidate routes using instruction tokens and panoramas from earlier instructions. It shares the frozen H14 encoders and keeps the V2 stopping policy. On IR2R val_unseen (batch 8, seed 0), it completed **1,939 of 2,349 instructions** with **82.55% SR and 78.25% SPL**. H14-RCMA completed 10 more instructions in the matched run.

[Architecture and code](experiments/routeformer/README.md) · [Training and ablations](results/20261219-routeformer/training.md) · [Validation and paired comparisons](results/20261219-routeformer/README.md)

## Table II rendering skill

The reusable [memoir-table2 skill](skills/memoir-table2/SKILL.md) includes the table layout, JSON input schema, renderer, and an example using archived navigation results. It produces a Methods column and grouped Val Seen / Val Unseen metrics in PNG, vector PDF, and Markdown. The example is illustrative; use the checkpoints and metrics selected for your experiment.

From the repository root:

```bash
python skills/memoir-table2/scripts/render_table.py \
  skills/memoir-table2/assets/example.json \
  --output outputs/table-ii --formats png,pdf,md
```

PNG/PDF rendering requires Matplotlib (`python -m pip install matplotlib`). Markdown-only output (`--formats md`) uses the Python standard library. For tables with Chinese text, provide a suitable installed font with `--font /path/to/font.ttf`. To keep a white background and emphasize selected values only, omit row-level `highlight` and set `"bold": true` on the desired cells. For the current project style, mark each column's best value only among the user's methods (minimum TL/NE; maximum nDTW/SR/SPL/t-nDTW; include ties), leaving author baseline rows outside that comparison unless requested. The renderer uses explicit input flags; it does not infer winners. See the [input reference](skills/memoir-table2/references/input.md) for details.
