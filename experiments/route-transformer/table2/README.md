# Table II evaluation

The [six runs](../../../results/20261221-routeformer-sap5-table2/README.md) use one fixed H14-Route Transformer checkpoint and the same endpoint rule. Each process starts with its own simulator, RNG and panorama bank. Evaluation seeds 0, 1 and 2 affect the schedule of tours. They do not alter the order of instructions inside a tour or retrain the network.

## Verify the published numbers

Run these commands from the repository root. The summary check reads the archived results and requires no weights, raw trajectories or GPU. The table compiler also checks the individual TSV values and the model identity. The renderer uses Matplotlib.

```bash
T=experiments/route-transformer/table2
R=results/20261221-routeformer-sap5-table2
python -B "$T/summarize.py" "$R"
python -B scripts/compile_memoir_u08_table2.py --route-transformer --output output/table-ii
python -B skills/memoir-table2/scripts/render_table.py output/table-ii/table-ii.json \
  --output output/table-ii/table-ii --formats png,pdf,md
```

The [release instructions](../README.md) explain how to assemble a Linux runtime with external assets. Each new evaluation requires its own run identity. In the assembled directory, print the identities before navigation. Replace the output name with the run ID from your study. Use one independent process per split and seed.

```bash
python -B src/formal/evaluate_b4.py --panel val_seen --seed 0 --batch 4 --output runs/"$RUN_ID" --identity-only
```

Each run reads a plan from `access/<run_id>/plan.json`. It contains the exact returned object under `identity` and the split's `access_id` and `count` under `runs[split]`. The evaluator requires a corresponding preregistration receipt for every unseen run. The published IDs identify completed runs. Keep the original ledger and follow the study's access limits. From the runtime with the frozen plan in place, the unseen invocation is

```bash
python -B src/formal/evaluate_b4.py --panel val_unseen --seed "$SEED" --batch 4 \
  --output runs/"$RUN_ID" --receipt access/"$RUN_ID"/registration.json
```

For the seen split, use `--panel val_seen` with its own ID and omit the receipt. The two split sizes are 1,011 and 2,349. The same procedure applies to all three seeds.

## Independent scoring

After each rollout, record checksums on the evaluation machine. For the archived experiment they were checked again after transfer to a second machine. Use the matching R2R annotation files and connectivity graphs. Set `T` to the absolute path of the source directory containing this document.

```bash
(
  cd runs/"$RUN_ID"
  sha256sum identity.json complete.json metrics.json predictions.json episodes.jsonl physical-timeline.jsonl.gz >checksums.txt
)
python -B "$T/audit_run.py" runs/"$RUN_ID" "$MEMOIR_DATASETS/R2R" access/"$RUN_ID"/plan.json \
  --seed "$SEED" --split "$SPLIT" >runs/"$RUN_ID"/verified.json
```

[audit_run.py](audit_run.py) checks panorama ownership, observed edges, camera positions and charged distance. It rejects any invocation of the three original H14 decision heads. [verify_scores.py](verify_scores.py) recomputes the metrics from physical trajectories, including intermediate viewpoints inside each movement segment. Tour nDTW uses instruction boundaries as alignment anchors and weights each tour by its instruction count.

When all six reports have passed the checks, `python -B "$T/summarize.py" "$OUTPUT" --runs runs` builds the JSON and TSV in a new output directory. Predictions are sorted by instruction ID before hashing. The execution-order digest refers to the actual rollout order.
