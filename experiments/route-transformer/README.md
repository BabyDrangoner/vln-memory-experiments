# Route Transformer for all navigation actions

[Table II, batch 4 and three evaluation seeds](../../results/20261221-routeformer-sap5-table2/README.md) · [Batch 8 development result](../../results/20261221-routeformer-sap5/README.md) · [Training ablations](../../results/20261221-routeformer-sap5/ablation.md)

The policy scores STOP and every legal destination in the observed navigation graph. It keeps the ScaleVLN-H14 language, panorama, global graph and local visual encoders frozen. Three attention blocks and a shared readout replace Global SAP, Local SAP and Dynamic Fusion. The deployed policy has **1,864,129 parameters** in addition to the frozen encoders. The [two-route RouteFormer](../routeformer/README.md) is a separate experiment.

On IR2R `val_unseen` at batch 8, seed 0, the selected policy completed 1,950 of 2,349 instructions with **83.01% SR and 79.02% SPL**. The original Stage 3 policy completed 1,899. On the 552-instruction development confirmation split, changing only the stopping rule raised successes from 533 to 537. The selected combination of training and decoding achieved 536. The strongest consistent evidence favors the stopping rule. The batch 8 run measures the combined change.

## Architecture

![H14-Route Transformer uses frozen H14 encoders, global and local attention blocks, and an action block to score every legal action. The example shows how coverage changes the stopping point.](figure/route-transformer-en.png)

[English PDF](figure/route-transformer-en.pdf) · [中文高清图](figure/route-transformer-zh.png) · [中文 PDF](figure/route-transformer-zh.pdf) · [TikZ source and caption](figure/route-transformer-tikz.zip) · [Figure notes and build instructions](figure/README.md)

Blue marks frozen encoders, green marks trainable modules, and gray marks operations without learned parameters. The dashed arrow shows the fine-tuning losses. Panel (c) uses illustrative probabilities to show how the decoder balances coverage against additional travel.

## One decision

1. The [tour memory](../h14-memory/planner.py) keeps panoramas acquired by the physical robot and the outgoing edges observed at those positions. Querying a known panorama reuses its stored visual input. Acquiring a new one requires actual travel. The instruction-local graph resets on each instruction and the photo bank resets on each tour.
2. [evaluate.py](src/evaluate.py) extracts H14 features before the three action heads. Forward hooks reject a call to any transferred head. The global block reads the language and compares global destinations with a graph-distance bias. The local block reads the same language and compares visible directions.
3. [Router](src/model.py) aligns each destination with local evidence. A direct neighbor uses its bearing. A remote destination pools bearings toward visited neighbors. The action block attends to local tokens and compares destinations. One readout scores the aligned global, local and action representations. All three blocks have width 192 and four attention heads.
4. [terminal.py](lab/terminal.py) starts from the visited viewpoint with the highest STOP probability. At termination it applies a temperature of 2.5 to the most recent STOP logits and final frontier logits. It sums the resulting probability within 3 m of each possible stop on the observed graph. A new stop must be photographed, reachable along observed directed edges and strictly within 3 m of the original stop. The gain must exceed 0.07 after a penalty of 0.03 per additional meter. The robot drives to that stop and pays for every edge. This computation adds no learned parameters or extra visual queries.

## Check the release

Run commands from this repository's root with Python 3.11 and assertions enabled. [release.json](release.json) records SHA-256 values for the source files, the parent checkpoint, the selected checkpoint and the batch 8 identity. The verifier uses only the standard library.

```bash
RT=experiments/route-transformer
python "$RT/release.py" verify
```

The CPU tests use PyTorch, NumPy, NetworkX, h5py and Transformers. They cover padding, candidate permutations, transferred heads, gradients, repeated visits, real graph reachability and encoder cache isolation.

```bash
(
  export PYTHONPATH="$RT/src:$RT/lab:experiments/h14-memory:."
  python -B "$RT/tests/test_policy.py" -v
  python -B "$RT/tests/test_objectives.py" -v
  python -B "$RT/tests/test_terminal.py"
  python -B "$RT/lab/replay.py"
)
```

## Prepare a new run

Use the [H14 environment and asset instructions](../h14-memory/README.md). The experiment used Python 3.11.16, PyTorch 2.5.1+cu121, Transformers 4.44.2, NumPy 1.26.4, NetworkX 3.6.1 and MatterSim. The [H14 configuration](../h14-memory/config-h14-alone.json) pins the ScaleVLN code revision, data release, feature file and backbone checkpoint. The repository supplies the IR2R environment, planner and scorers. Provide the external files on Linux and keep them available throughout a run. Model weights, panorama features and datasets are excluded from Git.

| Variable | Value |
|---|---|
| `RT_RUN` | New, empty destination path outside the checkout. The directory must not already exist. |
| `MEMOIR_DATASETS` | Directory containing `R2R/` with connectivity, `tours_iVLN.json` and the required split annotations |
| `SCALEVLN_MODELS` | ScaleVLN's `VLN-DUET/map_nav_src/models/` directory |
| `H14_WEIGHTS` | Published `duet_vit-h14_ft_best_val_unseen` |
| `H14_FEATURES` | Published `clip_vit-h14_mp3d_original.hdf5` |

Choose one starting point. The default below trains the parent policy using the external H14 inputs. The other two require access to archived checkpoints. Both checkpoint options verify exact SHA-256 matches before use.

```bash
RT=experiments/route-transformer
start=()
# For fine-tuning an archived parent, set start=(--parent "$PARENT_STAGE3")
# For the frozen evaluation, set start=(--selected "$SELECTED_STAGE3")
python "$RT/release.py" assemble \
  --datasets "$MEMOIR_DATASETS" --models "$SCALEVLN_MODELS" \
  --weights "$H14_WEIGHTS" --features "$H14_FEATURES" \
  --output "$RT_RUN" "${start[@]}"
release_script="$PWD/$RT/release.py"
cd "$RT_RUN"
export PYTHONPATH="$PWD/lab:$PWD/src:$PWD/scale:$PWD/Memoir:${PYTHONPATH:-}"
export MEMOIR_DATASETS="$PWD/datasets" PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

## Training

**Distill the parent.** Skip this step when supplying either checkpoint. [collector.py](src/collector.py) runs the H14 teacher on training houses. [train.py](src/train.py) fits the global block, the local block and the joint policy in that order. The teacher supplies action logits during this stage. Only `train_fit` contributes gradients. The model selects epochs using the loss on `discovery`.

```bash
python src/collector.py --output trace1 --panels train_fit discovery
python src/train.py --data trace1 --output train1 --batch 96 --epochs 10 10 8
parent_sha=$(python -c 'import json; print(json.load(open("train1/stage3.json"))["checkpoint"])')
python "$release_script" bind-parent --run "$PWD" --sha256 "$parent_sha"
```

A fresh training run can produce different bytes and a different selected epoch. The binding command checks completion, source digests and the new checkpoint SHA. It records the new identity in `parent-binding.json` and updates the pinned digest and epoch in the **run's copy** of `lab/capture.py`. The archived parent used epoch 8. Keep new training results separate from the published run.

**Train on the policy's own trajectories.** Skip this step when using `--selected`. [collect.py](lab/collect.py) records policy inputs and outputs before the training process joins reference distances. The [roster](src/roster.json) reserves 49 houses for fitting, six for selection and six for confirmation. Each uses the first ordered tour per house. The archived training set contains 3,712 instructions and 23,082 decisions.

```bash
python lab/collect.py
python lab/fit.py --output fit1 --batch 16 --epochs 4
python lab/develop.py --fit fit1 --output dev1
```

[fit.py](lab/fit.py) starts all three recipes from identical parent weights and keeps a KL and logit-scale constraint. The `step` recipe rewards the set of better moves when the original choice misses the success region and a substantially closer candidate exists. `temporal` adds an objective over historical STOP probabilities. `region` also supervises a distribution over visited nodes and remaining destinations. Seed 417 controls training. The optimizer is AdamW with an initial learning rate of 1.5 × 10⁻⁵ and cosine decay. Each checkpoint includes optimizer, scheduler and random states. A resume requires the original arguments, a new output directory, the appropriate single `--modes` value, `--resume` and `--resume-sha`.

[develop.py](lab/develop.py) tests each trained recipe with both stopping rules. It ranks the six combinations by successes and then SPL on `discovery`, subject to retaining 97.5% of the original SPL. The parent runs serve as controls. It freezes the selected combination before running `confirm`. The recorded selection is [step-cover, epoch 4](selection.json). See the [parent manifest](parent-manifest.json) and [fine-tuning manifest](selected-manifest.json) for the original identities.

## Frozen evaluation

Use `--selected` for the archived policy, or finish development to obtain a new policy and its own selection record. The following commands print identities without starting navigation.

```bash
python src/formal/b8.py --panel val_unseen --batch 8 --seed 0 --output unused --identity-only
python src/formal/evaluate_b4.py --panel val_seen --batch 4 --seed 0 --output unused --identity-only
```

The [batch 8 evaluator](src/formal/b8.py) expects a fresh plan in `formal/access/plan.json`. The [Table II evaluator](table2/evaluate_b4.py) uses a separate `access/<access_id>/plan.json` per split and seed. Both require a matching registration receipt for `val_unseen` before loading validation instructions. Archived identifiers are complete. For a new evaluation, register its exact configuration, code and checkpoint identities and supply the corresponding `--receipt`. The [batch 8 scorer](src/formal/verify_scores.py) independently recomputes trajectory metrics from the recorded physical edges. See [Table II](../../results/20261221-routeformer-sap5-table2/README.md) for the separate batch 4 experiment.
