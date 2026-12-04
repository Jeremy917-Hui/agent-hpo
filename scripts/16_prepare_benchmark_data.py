"""Prepare pinned tabular benchmark inputs and separate answer files without training."""

import argparse
import csv
import hashlib
import io
import json
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile

from sklearn.model_selection import train_test_split

SEED = 2021
SPLIT_COLUMN = "__benchmark_split"
ML_TASKS = {
    "house-price": ("home-data-for-ml-course", "Id", "SalePrice", "mae"),
    "spaceship-titanic": ("spaceship-titanic", "PassengerId", "Transported", "accuracy"),
}


def fingerprint(path):
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    return {"path": path.name, "bytes": path.stat().st_size, "sha256": digest}


def prepare(task, output, *, train, train_again, test=None, answers=None):
    name, id_column, target, metric = task
    train_columns = next(train)
    columns = [column for column in train_columns if column != target]
    if id_column not in columns or target not in train_columns or SPLIT_COLUMN in train_columns:
        raise ValueError(f"{name}: unexpected training header")
    id_index = columns.index(id_column)
    train_id_index = train_columns.index(id_column)
    target_index = train_columns.index(target)
    if next(train_again) != train_columns:
        raise ValueError(f"{name}: training header changed")
    if answers is not None and (next(test) != columns or next(answers) != [id_column, target]):
        raise ValueError(f"{name}: unexpected held-out data or answer header")
    ids, labels = [], []
    for row in train:
        ids.append(row[train_id_index])
        labels.append(row[target_index])
    if len(set(ids)) != len(ids) or any(not key.strip() for key in ids) or any(not label.strip() for label in labels):
        raise ValueError(f"{name}: training IDs must be unique and labels present")
    dev_stop = int(len(ids) * 0.8) if answers is None else len(ids)
    classification = metric in {"accuracy", "roc_auc", "normalized_gini"}
    _, validation = train_test_split(range(dev_stop), test_size=0.2, random_state=SEED,
                                     stratify=labels[:dev_stop] if classification else None)
    validation = set(validation)
    output.mkdir()
    agent_dir = output / "agent-input"
    score_dir = output / "scorer-only"
    agent_dir.mkdir()
    score_dir.mkdir()
    input_path, answer_path = agent_dir / "input.csv", score_dir / "answer.csv"
    # For Porto Seguro, the competition defines -1 as missing and _cat as nominal.
    porto = name == "porto-seguro-safe-driver-prediction"
    nominal = {index for index, column in enumerate(columns) if porto and column.endswith("_cat")}
    feature_indices = set(range(len(columns))) - {id_index}
    counts = dict.fromkeys(("train", "validation", "test"), 0)
    used_ids = set()
    with input_path.open("x", encoding="utf-8", newline="") as destination, \
            answer_path.open("x", encoding="utf-8", newline="") as private:
        agent_writer, scorer_writer = csv.writer(destination), csv.writer(private)
        agent_writer.writerow([*columns, target, SPLIT_COLUMN])
        scorer_writer.writerow([id_column, target])

        def emit(features, value, partition):
            key = features[id_index]
            if len(features) != len(columns) or not key.strip() or key in used_ids or not value.strip():
                raise ValueError(f"{name}: invalid features, ID or label at row {len(used_ids)}")
            used_ids.add(key)
            if porto:
                for index in feature_indices:
                    if features[index] == "-1":
                        features[index] = ""
                    elif index in nominal and features[index]:
                        features[index] = "category_" + features[index]
            if partition == "test":
                scorer_writer.writerow([key, value])
                value = ""
            agent_writer.writerow([*features, value, partition])
            counts[partition] += 1

        for index, row in enumerate(train_again):
            features = row[:target_index] + row[target_index + 1:]
            partition = "test" if index >= dev_stop else ("validation" if index in validation else "train")
            emit(features, row[target_index], partition)
        if answers is not None:
            for features, (key, value) in zip(test, answers, strict=True):
                if features[id_index] != key:
                    raise ValueError(f"{name}: test and reference answer IDs differ")
                emit(features, value, "test")
    return {
        "task": name, "metric": metric, "target_column": target, "split_column": SPLIT_COLUMN,
        "submission_id_column": id_column, "partition_counts": counts,
        "validation": {"development_fraction": 0.2, "seed": SEED, "stratified": classification},
        "outer_split": "DSBench data_resplit" if answers is not None else "MLAgentBench in original row order, 80/20",
        "preprocessing": {"missing_token": "-1", "nominal_columns": [columns[index] for index in sorted(nominal)],
                          "nominal_prefix": "category_"} if porto else {},
        "agent_input": {"folder": agent_dir.name, **fingerprint(input_path)},
        "scorer_only": {"folder": score_dir.name, **fingerprint(answer_path)},
        "prepare_memory_estimate_bytes": sum(counts.values()) * (len(columns) + 2) * 96,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", type=Path, required=True)
    parser.add_argument("--kaggle", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", action="append", help="Prepare only the named task. Repeat for multiple tasks.")
    args = parser.parse_args()
    ds_root = args.preflight / "dsbench"
    ds_checks = json.loads((args.preflight / "dsbench-compatibility.json").read_text(encoding="utf-8"))
    ds_sources = json.loads((ds_root / "source-manifest.json").read_text(encoding="utf-8"))
    ds_index = {record["path"]: record for record in ds_sources["files"]}
    expected = {
        **{d["task"]: (d["id_column"], d["target"], {
            "porto-seguro-safe-driver-prediction": "normalized_gini",
            "playground-series-s4e2": "accuracy",
            "playground-series-s4e4": "rmsle",
        }.get(d["task"], "roc_auc")) for d in ds_checks},
        **{name: data[1:] for name, data in ML_TASKS.items()},
    }
    names = args.task or sorted(expected)
    if not set(names).issubset(expected) or len(names) != len(set(names)):
        parser.error("--task must name distinct registered benchmark tasks")
    args.output.mkdir(parents=True)
    manifest = {}
    for name in names:
        task = (name, *expected[name])
        with ExitStack() as stack:
            if name in ML_TASKS:
                filename = ML_TASKS[name][0] + ".zip"
                path = args.kaggle / filename if args.kaggle else None
                if path is None or not path.is_file():
                    manifest[name] = {"status": "missing_kaggle_archive", "filename": filename}
                    continue
                archive = stack.enter_context(ZipFile(path))
                csv_sources = [fingerprint(path)]
                readers = [csv.reader(stack.enter_context(io.TextIOWrapper(archive.open("train.csv"),
                           encoding="utf-8-sig", newline="")), strict=True) for _ in range(2)]
                manifest[name] = prepare(task, args.output / name, train=readers[0], train_again=readers[1])
            else:
                paths = [f"data_resplit/{name}/train.csv", f"data_resplit/{name}/test.csv",
                         f"answers/{name}/test_answer.csv"]
                csv_sources = []
                for relative in paths:
                    current = fingerprint(ds_root / relative)
                    if current["sha256"] != ds_index[relative]["sha256"]:
                        raise ValueError(f"Source fingerprint mismatch: {relative}")
                    csv_sources.append({**current, "path": relative})
                readers = [csv.reader(stack.enter_context((ds_root / relative).open(
                           encoding="utf-8-sig", newline="")), strict=True) for relative in (paths[0], *paths)]
                manifest[name] = prepare(task, args.output / name, train=readers[0], train_again=readers[1],
                                         test=readers[2], answers=readers[3])
            manifest[name].update(status="prepared", source_files=csv_sources)
            with (args.output / name / "data-config.json").open("x", encoding="utf-8") as handle:
                json.dump(manifest[name], handle, indent=2)
            print(name, manifest[name]["partition_counts"], flush=True)
    with (args.output / "manifest.json").open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)


if __name__ == "__main__":
    main()
