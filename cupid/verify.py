"""Offline validation, per-question export and optional same-dataset comparison."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.cupid.data import sample, inputs
from benchmarks.cupid.evaluator.result import process_inference_result
from core.client import digest, read, save
from cupid.run_amem import metrics, summarize


def verify_case(folder, i, row, k, baseline=None, store=None):
    pred, memory, result = (read(folder / name) for name in
                            ("prediction.json", "memory.json", "result.json"))
    inf = result["inference"]
    query, sessions = inputs(row)
    if not (result["index"] == i and row["persona_id"] == result["persona_id"]
            and result["instance_type"] == row["instance_type"]
            and result["request"] == pred["request"] == query
            and result["preference"] == pred["preference"] == inf["inferred"]["preference"]
            and inf["groundtruth"]["checklist"] == row["current_checklist"]
            and inf["groundtruth"]["preference"] == row["current_contextual_preference"]
            and result["metrics"] == metrics(process_inference_result(inf))):
        raise ValueError(f"Invalid score or input in case {i}")
    for direction, side in [("infer_to_gt", "inferred"), ("gt_to_infer", "groundtruth")]:
        items = inf["match"][direction]
        n = len(inf[side]["checklist"]) if pred["preference"].strip() else 0
        if (sorted(item["index"] for item in items) != list(range(1, n + 1)) or
                any(item["label"] not in ("Fully Covered", "Partially Covered", "Not Covered")
                    for item in items)):
            raise ValueError(f"Invalid matches in case {i}")
    with np.load(folder / "vectors.npz", allow_pickle=False) as state:
        q = state["query"]
        if baseline == "MemoryBank":
            from cupid.run_memorybank import candidates, exchanges, recall
            if store is None:  # Original single-stage runs
                bank = read(folder / "bank.json")
                v = state["vectors"]
            else:
                source = store / "cases" / folder.name
                bank = read(source / "bank.json")
                with np.load(source / "index.npz", allow_pickle=False) as index:
                    if not digest(bank) == state["bank_hash"].item() == index["bank_hash"].item():
                        raise ValueError(f"MemoryBank index mismatch in case {i}")
                    v = index["vectors"]
            if bank["history"] != [exchanges(s) for s in sessions]:
                raise ValueError(f"Invalid MemoryBank history in case {i}")
            docs = candidates(bank, sessions)
            if memory != recall(bank, docs, state["cosine"], k):
                raise ValueError(f"Invalid MemoryBank retrieval in case {i}")
            count = len(docs)
        else:
            v = state["vectors"]
            notes = json.loads(state["state"].item())["notes"]
            history = ["\n".join(m["role"] + ": " + m["content"] for m in s) for s in sessions]
            if [note["content"] for note in notes] != history:
                raise ValueError(f"Invalid history in case {i}")
            count = len(history)
        if count == 0 and v.shape == (0, 0):
            v = v.reshape(0, q.size)
        if (v.shape != (count, q.size) or not np.isfinite(v).all()
                or not np.isfinite(q).all()):
            raise ValueError(f"Invalid vectors in case {i}")
        scores = v @ q / (np.linalg.norm(q) * np.linalg.norm(v, axis=1))
        np.testing.assert_allclose(scores, state["cosine"], atol=1e-6)
        np.testing.assert_allclose(scores, memory["cosine"], atol=1e-6)
        order = np.argsort(state["cosine"])[::-1]
        if baseline == "MemoryBank":
            rank = list(dict.fromkeys(docs[j]["session"] for j in order))
        else:
            rank = order + 1
        np.testing.assert_array_equal(rank, state["ranking"])
        np.testing.assert_array_equal(rank, memory["ranking"])
        np.testing.assert_array_equal(sorted(rank[:k]), memory["selected"])
    return result


def compare(current, reference):
    changes = {}
    for group, scores in current.items():
        prev = reference[group].get("inference", reference[group])
        if scores["n_true"] != prev["n_true"]:
            raise ValueError("Reference checklist count differs")
        delta = {key: (scores[key] - prev[key]) * 100 for key in ("precision", "recall", "f1")}
        passed = delta["precision"] > 0 and delta["recall"] >= 0 and delta["f1"] > 0
        changes[group] = dict(delta_percentage_points=delta, meets_target=passed)
    return changes


def verify(out, data, reference=None):
    manifest = read(out / "manifest.json")
    config = manifest["config"]
    if "top_k" not in config:
        raise ValueError("Select an evaluation directory, not a memory store")
    store = out.parent / config["store"] if "store" in config else None
    rows = sample(data, config["people"], config["offset"])
    if digest(rows) != config["data_hash"] or len(rows) != manifest["total"]:
        raise ValueError("Dataset mismatch")
    results = {}
    for i, row in rows:
        folder = out / "cases" / f"{i:04d}"
        if (folder / "result.json").exists():
            results[i] = verify_case(folder, i, row, config["top_k"], config["baseline"], store)
    summary = summarize(results)
    print(f"Verified {len(results)}/{len(rows)} cases")
    if manifest["status"] != "complete":
        print("Run in progress or incomplete. Final metrics are unavailable.")
        return
    if (len(results) != len(rows) or len(results) != manifest["completed"]
            or manifest["failed"] or manifest["metrics"] != summary
            or read(out / "summary.json") != summary):
        raise ValueError("Run or summary is incomplete")
    for group, values in summary.items():
        print(group, *(f"{k}={values[k]:.4%}" for k in ("precision", "recall", "f1")))
    path = out / "per_question.csv"
    tmp = path.with_suffix(".tmp")
    fields = ["index", "persona_id", "instance_type", "request", "preference"]
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields + list(next(iter(results.values()))["metrics"]))
        writer.writeheader()
        for i in sorted(results):
            r = results[i]
            writer.writerow({**{k: r[k] for k in fields}, **r["metrics"]})
    tmp.replace(path)
    if reference:
        previous = read(reference / "manifest.json")
        if (reference.resolve() == out.resolve() or previous["status"] != "complete"
                or any(previous["config"][k] != config[k] for k in
                       ("data_hash", "benchmark", "model", "protocol", "base_url"))):
            raise ValueError("Use a different completed run with the same data and judge")
        changes = compare(summary, read(reference / "summary.json"))
        save(out / "comparison.json", dict(reference=str(reference.resolve()), changes=changes))
        print(json.dumps(changes, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--data", type=Path, default=ROOT / "data/cupid.jsonl")
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    verify(args.run, args.data, args.reference)
