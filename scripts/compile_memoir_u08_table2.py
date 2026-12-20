"""Compile the archived U08 results or extend Table II with the audited Route Transformer."""

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import re
from statistics import mean, stdev

import networkx as nx


METRIC_FIELDS = {
    "TL": "lengths",
    "NE": "nav_error",
    "nDTW": "nDTW",
    "SR": "sr",
    "SPL": "spl",
    "t-nDTW": "t-nDTW",
}
UNSEEN_COUNT = 2349
GROUPS = {
    "seen_b4": ("val_seen", 4, [0, 1, 2]),
    "unseen_b2": ("val_unseen", 2, [0, 1, 2]),
    "unseen_b8": ("val_unseen", 8, [0]),
}
TABLE_DIR = "20261130-table-ii-multiseed"
ROUTE_DIR = "20261221-routeformer-sap5-table2"
ROUTE_NAME = "H14-Route Transformer"
ROUTE_ID = "h14_route_transformer"
ROUTE_FIELDS = {**METRIC_FIELDS, "t-nDTW": "t_ndtw"}
H14_NAMES = {
    "ScaleVLN-H14\n+ cross-instruction memory": "the memory baseline",
    "H14-RCMA": "H14-RCMA",
    ROUTE_NAME: ROUTE_NAME,
}


def read_json(path):
    return json.loads(path.read_bytes())


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_hash(path, expected):
    require(sha256(path) == expected, f"SHA-256 mismatch: {path}")


def load_tour_metric(project, outputs, protocol):
    relative_path = Path(protocol["tour_metric_helper"]).relative_to("outputs")
    helper_path = outputs / relative_path
    if not helper_path.is_file():
        helper_path = project / "experiments/u08/outputs" / relative_path

    expected_hash = protocol["tour_metric_helper_sha256"]
    verify_hash(helper_path, expected_hash)
    spec = importlib.util.spec_from_file_location("table2_routes", helper_path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    return helper, {str(relative_path): expected_hash}


def load_tour_assets(assets, hashes, helper):
    tour_file = "tours_iVLN.json"
    annotation_file = "annotations/R2R_val_unseen_enc.json"
    for name in (tour_file, annotation_file):
        verify_hash(assets / name, hashes[name])

    tours = read_json(assets / tour_file)["val_unseen"]
    require(
        len(tours) == 11 and sum(len(group) for group in tours.values()) == 33,
        "Unexpected val_unseen tours",
    )
    references = {}
    for annotation in read_json(assets / annotation_file):
        for index in range(len(annotation["instructions"])):
            instruction_id = f"{annotation['path_id']}_{index}"
            references[instruction_id] = (annotation["scan"], annotation["path"])

    graphs = {}
    for scan in tours:
        relative_path = f"connectivity/{scan}_connectivity.json"
        verify_hash(assets / relative_path, hashes[relative_path])
        graphs[scan] = helper.graph_distances(assets / relative_path, nx)
    return tours, references, graphs


def tour_score(predictions, tours, references, graphs, helper):
    expected_ids = [
        instruction_id
        for scan_tours in tours.values()
        for tour in scan_tours
        for instruction_id in tour
    ]
    by_id = {row["instr_id"]: row for row in predictions}
    require(
        len(expected_ids) == len(set(expected_ids)) == len(predictions) == UNSEEN_COUNT
        and set(expected_ids) == by_id.keys(),
        "Incorrect prediction coverage",
    )
    weighted_scores = []
    for scan, scan_tours in tours.items():
        for tour in scan_tours:
            paths, targets = [], []
            for instruction_id in tour:
                prediction = by_id[instruction_id]
                scene, target = references[instruction_id]
                require(
                    scene == prediction["scan"] == scan
                    and prediction["gt_path"] == target,
                    f"Annotation mismatch: {instruction_id}",
                )
                # Tour nDTW uses the first viewpoint of each action segment.
                paths.append([segment[0] for segment in prediction["trajectory"]])
                targets.append(target)
            score = helper.tour_ndtw(paths, targets, graphs[scan])
            weighted_scores.append(len(tour) * 100 * score)
    return math.fsum(weighted_scores) / UNSEEN_COUNT


def table_metrics(metrics):
    return {name: metrics[field] for name, field in METRIC_FIELDS.items()}


def unseen_runs(matrix, protocol):
    full = {source["batch"]: source for source in protocol["sources"] if source["full"]}
    for cell in matrix["cells"]:
        access_id = cell["access_id"]
        seed = cell["seed"]
        # The matrix reused seed zero from the preceding full evaluation.
        if seed == 0:
            folder = full[2]["folder"]
        else:
            folder = f"memoir-u08-matrix-20261204/official/{access_id}"
        yield 2, seed, access_id, cell["files"], folder
    yield 8, 0, full[8]["id"], full[8]["files"], full[8]["folder"]


def summarize(group_name, records):
    split, batch_size, expected_seeds = GROUPS[group_name]
    records = sorted(records, key=lambda record: record["seed"])
    seeds = [record["seed"] for record in records]
    require(seeds == expected_seeds, f"Unexpected seeds in {group_name}")
    samples = {
        name: [row["metrics"][name] for row in records] for name in METRIC_FIELDS
    }
    sample_sd = None
    if len(seeds) > 1:
        sample_sd = {name: stdev(values) for name, values in samples.items()}
    return {
        "split": split,
        "batch_size": batch_size,
        "seeds": seeds,
        "mean": {name: mean(values) for name, values in samples.items()},
        "sample_sd": sample_sd,
        "per_seed": records,
    }


def collect(project, reports, outputs, assets):
    seen_path = reports / "20261205-u08-b4-val-seen/summary.json"
    matrix_path = reports / "20261204-u08-batch-seed/summary.json"
    quality_dir = reports / "20261205-u08-batch-quality"
    quality_path = quality_dir / "summary.json"
    protocol_path = quality_dir / "protocol.json"

    seen = read_json(seen_path)
    matrix = read_json(matrix_path)
    quality = read_json(quality_path)
    verify_hash(protocol_path, quality["protocol_sha256"])
    protocol = read_json(protocol_path)
    require(
        seen["model_identity"] == matrix["model_identity"] == protocol["model_weights"],
        "Different model weights",
    )
    require(
        seen["original_method_sha256"]
        == matrix["original_method_sha256"]
        == protocol["method_sha256"],
        "Different U08 method",
    )
    helper, helper_hash = load_tour_metric(project, outputs, protocol)
    tours, references, graphs = load_tour_assets(assets, matrix["assets"], helper)

    groups = {name: [] for name in GROUPS}
    for cell in seen["cells"]:
        groups["seen_b4"].append({
            "seed": cell["seed"],
            "metrics": table_metrics(cell["metrics"]),
            "source_metrics_sha256": cell["files"]["metrics.json"],
        })
    for batch, seed, access_id, hashes, run_folder in unseen_runs(matrix, protocol):
        folder = outputs / run_folder
        for filename in ("metrics.json", "complete.json", "predictions.json"):
            verify_hash(folder / filename, hashes[filename])
        complete = read_json(folder / "complete.json")
        expected = {
            "split": "val_unseen",
            "batch_size": batch,
            "seed": seed,
            "secondary_seed": 37591 + seed,
            "composite_checkpoint_sha256": protocol["checkpoint_sha256"],
        }
        for field, value in expected.items():
            require(
                complete[field] == value, f"Run identity mismatch: {access_id} {field}"
            )

        metrics = read_json(folder / "metrics.json")
        predictions = read_json(folder / "predictions.json")
        metrics["t-nDTW"] = tour_score(predictions, tours, references, graphs, helper)
        values = table_metrics(metrics)
        if seed == 0:
            previous = quality["full"][str(batch)]["metrics"]
            for name, value in values.items():
                require(
                    math.isclose(value, previous[name], abs_tol=1e-8, rel_tol=0),
                    f"Seed zero audit differs: {access_id} {name}",
                )
        groups[f"unseen_b{batch}"].append({
            "seed": seed,
            "metrics": values,
            "access_id": access_id,
            "source_metrics_sha256": hashes["metrics.json"],
            "predictions_sha256": hashes["predictions.json"],
        })

    sources = (seen_path, matrix_path, quality_path, protocol_path)
    return {
        "groups": {name: summarize(name, rows) for name, rows in groups.items()},
        "original_method_sha256": seen["original_method_sha256"],
        "source_sha256": {
            str(Path("..") / path.relative_to(reports)): sha256(path)
            for path in sources
        },
        "archive_outputs_sha256": helper_hash,
        "tour_metric": (
            "t-nDTW in percent, tour-length weighted, boundary-constrained, "
            "using action-segment heads in original tour order"
        ),
    }


def publish(data, template, destination):
    # Preserve all historical TSV rows verbatim while replacing matching U08 rows.
    lines = template.read_bytes().splitlines(keepends=True)
    expected_header = ["model", "split", "evaluation_seed", *METRIC_FIELDS]
    require(
        lines and lines[0].decode().rstrip("\r\n").split("\t") == expected_header,
        "Unexpected TSV schema",
    )
    model_ids = {b"u08", b"u08_unseen_b8"}
    insertion = next((i for i, line in enumerate(lines) if line.split(b"\t", 1)[0] in model_ids), len(lines))
    extra = io.StringIO()
    writer = csv.writer(extra, delimiter="\t", lineterminator="\n")
    for name in ("seen_b4", "unseen_b2"):
        group = data["groups"][name]
        for row in group["per_seed"]:
            values = [row["metrics"][metric] for metric in METRIC_FIELDS]
            writer.writerow(["u08", group["split"], row["seed"], *values])

    destination.mkdir(parents=True, exist_ok=True)
    json_text = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    (destination / "u08-metrics.json").write_text(json_text + "\n", encoding="utf-8")
    before = b"".join(lines[:insertion])
    after = b"".join(line for line in lines[insertion:] if line.split(b"\t", 1)[0] not in model_ids)
    if not before.endswith(b"\n"):
        before += b"\n"
    (destination / "per-seed.tsv").write_bytes(before + extra.getvalue().encode() + after)


def route_runs(report, per_seed):
    """Cross-check all six B4 results, keeping full precision for ranking and sample SD."""
    require(report["batch"] == 4 and report["seeds"] == [0, 1, 2], "Unexpected B4 protocol")
    counts = {"val_seen": 1011, "val_unseen": UNSEEN_COUNT}
    expected = [(split, seed) for split in counts for seed in report["seeds"]]
    runs = {(r["split"], r["seed"]): r for r in report["runs"]}
    records = list(csv.DictReader(per_seed, delimiter="\t"))
    rows = {(r["split"], int(r["seed"])): r for r in records}
    require(len(report["runs"]) == len(records) == len(expected)
            and set(expected) == runs.keys() == rows.keys(), "Missing or duplicate split/seed")
    for field in ("checkpoint_sha256", "code_sha256"):
        hashes = {r[field] for r in runs.values()}
        require(len(hashes) == 1 and re.fullmatch("[0-9a-f]{64}", next(iter(hashes))),
                f"Inconsistent Route Transformer {field}")

    samples = {}
    for key in expected:
        split = key[0]
        r, line = runs[key], rows[key]
        require(r["batch"] == int(line["batch"]) == 4
                and r["instructions"] == int(line["instructions"]) == counts[split]
                and r["successes"] == int(line["successes"]), f"Run size mismatch for {key}")
        require(r["trajectory"] == "all physical viewpoints" and r["tour_weight"] == "instruction_count",
                f"Unexpected tour scoring for {key}")
        values = {name: r["metrics"][field] for name, field in ROUTE_FIELDS.items()}
        for name, value in values.items():
            require(math.isfinite(value) and value >= 0 and (name in ("TL", "NE") or value <= 100)
                    and math.isclose(value, float(line[name]), rel_tol=0, abs_tol=1e-12),
                    f"Invalid or inconsistent {name} for {key}")
        require(math.isclose(values["SR"], 100 * r["successes"] / counts[split], rel_tol=0, abs_tol=1e-10)
                and values["SPL"] <= values["SR"] + 1e-10, f"Inconsistent success metrics for {key}")
        samples[key] = values
    return samples


def rank_table(rows, decimals):
    """Apply the existing column rules to means before display rounding."""
    evaluated = [row for row in rows if row["method"] != "SOTA"]
    h14 = [row for row in evaluated if row["method"] in H14_NAMES]
    require({r["method"] for r in h14} == H14_NAMES.keys(), "Missing H14 baseline")
    ties = []
    for split in ("seen", "unseen"):
        for i, metric in enumerate(METRIC_FIELDS):
            group = h14 if metric == "t-nDTW" else evaluated
            optimum = min if metric in ("TL", "NE") else max
            best = optimum(row[split][i]["value"] for row in group)
            for row in evaluated:
                row[split][i]["bold"] = row in group and row[split][i]["value"] == best
            # Explain rounded ties with previous H14 results in the table notes.
            close = [(r[split][i]["value"], H14_NAMES[r["method"]]) for r in h14
                     if round(r[split][i]["value"], decimals) == round(best, decimals)]
            if len({value for value, _ in close}) > 1:
                units = " m" if metric in ("TL", "NE") else ""
                details = ", ".join(f"{value:.4f}{units} for {name}" for value, name in sorted(close))
                ties.append(f"Val {split.title()} {metric} rounds to {best:.{decimals}f}{units} "
                            f"({details}).")
    return " ".join(ties)


def publish_route_transformer(reports, destination):
    source = reports / TABLE_DIR
    folder = reports / ROUTE_DIR
    report = read_json(folder / "metrics.json")
    with (folder / "per-seed.tsv").open(encoding="utf-8", newline="") as f:
        samples = route_runs(report, f)

    table = read_json(source / "table-ii.json")
    table["rows"] = [r for r in table["rows"] if r["method"] != ROUTE_NAME]
    row = {"method": ROUTE_NAME, "group_before": False}
    for split in ("seen", "unseen"):
        row[split] = []
        for metric in METRIC_FIELDS:
            values = [samples["val_" + split, seed][metric] for seed in report["seeds"]]
            row[split].append({"value": mean(values), "std": stdev(values)})
    table["rows"].append(row)
    ties = rank_table(table["rows"], table["decimals"])
    notes = table["notes"]
    notes[0] = ("For t-nDTW, bold compares the three H14 rows that include every visited viewpoint. "
                "Other methods retain their original trajectory sampling.")
    require("H14" in notes[-1], "Missing Table II note about H14")
    if notes[2].startswith("Val ") and "rounds to" in notes[2]:
        del notes[2]
    if ties:
        notes.insert(2, ties)
    notes[-1] = ("All three H14 methods use frozen ScaleVLN-H14 encoders and cross-instruction memory. "
                 "H14-RCMA uses Route-Conditioned Memory Attention. H14-Route Transformer replaces all "
                 "three action heads and selects a stopping point by predicted target coverage.")

    hashes = read_json(source / "source-sha256.json")
    prefix = f"../{ROUTE_DIR}/"
    for name in ("metrics.json", "per-seed.tsv"):
        hashes[prefix + name] = sha256(folder / name)
    table["sources"]["experiments"][ROUTE_NAME] = prefix + "metrics.json"
    first = report["runs"][0]
    table["route_transformer_provenance"] = {
        "display_name": ROUTE_NAME, "per_seed_tsv_id": ROUTE_ID, "recipe": "step-cover",
        "training_seed": 417, "evaluation_seeds": report["seeds"], "batch_size": report["batch"],
        "checkpoint_sha256": first["checkpoint_sha256"], "code_sha256": first["code_sha256"],
        "metrics_sha256": hashes[prefix + "metrics.json"], "reported_t_ndtw_field": "t_ndtw",
        "tour_metric": "all physical viewpoints, weighted by instructions per tour",
    }
    lines = (source / "per-seed.tsv").read_bytes().splitlines(keepends=True)
    require(lines[0].decode().split() == ["model", "split", "evaluation_seed", *METRIC_FIELDS],
            "Unexpected Table II TSV schema")
    previous = b"".join(line for line in lines if line.split(b"\t", 1)[0] != ROUTE_ID.encode())
    extra = io.StringIO()
    writer = csv.writer(extra, delimiter="\t", lineterminator="\n")
    for (split, seed), values in samples.items():
        writer.writerow([ROUTE_ID, split, seed, *values.values()])
    destination.mkdir(parents=True, exist_ok=True)
    for name, data in (("table-ii.json", table), ("source-sha256.json", hashes)):
        text = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)
        (destination / name).write_text(text + "\n", encoding="utf-8")
    (destination / "per-seed.tsv").write_bytes(previous.rstrip(b"\r\n") + b"\n" + extra.getvalue().encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument(
        "--outputs", type=Path, help="Root of the archived prediction runs"
    )
    parser.add_argument(
        "--assets", type=Path, help="R2R assets containing tours and navigation graphs"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Destination for the JSON and TSV"
    )
    parser.add_argument("--template", type=Path, help="Existing per-seed.tsv to extend")
    parser.add_argument("--route-transformer", action="store_true",
                        help="Update the full Table II from the six published B4 runs")
    args = parser.parse_args()

    project = args.project.resolve()
    reports = project / "results"
    if (reports / "memoir").is_dir():
        reports = reports / "memoir"
    if args.route_transformer:
        publish_route_transformer(reports, args.output)
        return
    outputs = args.outputs or project / "outputs"
    assets = args.assets or outputs / "memoir-colab-20261119/assets/datasets/R2R"
    existing = args.output / "per-seed.tsv"
    template = args.template or (existing if existing.is_file() else reports / "20261130-table-ii-multiseed/per-seed.tsv")
    publish(collect(project, reports, outputs, assets), template, args.output)


if __name__ == "__main__":
    main()
