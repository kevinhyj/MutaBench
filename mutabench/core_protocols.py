"""Frozen fewshot and multiround bundles and independent offline result replay."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

from .evaluation import evaluate
from .runner.prompts import assert_label_free

DATASET_SYSTEM = {"proteingym": "protein", "rnagym": "rna", "ppi": "protein_protein"}
MODELS = {"gemini-4-argon", "deepseek-v4.1-flash historical max family", "gemini-3.8-flash",
          "qwen-3.8-27b historical max/xhigh family", "gpt-6.1-sol"}


class SourceCache:
    """Trusted build-time cache; never mounted into an agent container."""
    def __init__(self, directory):
        self.directory = Path(directory)
        index_path = self.directory / "INDEX.json"
        if not index_path.exists():
            index_path = self.directory / "SOURCE_INDEX.json"
        self.index = json.loads(index_path.read_text())
        if self.index.get("issues"):
            raise ValueError("Source cache has unresolved frozen artifacts")
        self.records = self.index["records"]
        self.verified = set()

    def find(self, *, filename=None, **tags):
        return [r for r in self.records if all(r.get(k) == v for k, v in tags.items())
                and (filename is None or Path(r["source"]).name == filename)]

    def select(self, plan, protocols):
        allowed = {p: {(r["system"], r["assay_id"]) for r in plan[p]["selected"]}
                   for p in protocols if p in {"fewshot", "multiround"}}

        def wanted(row):
            p = row["protocol"]
            system = DATASET_SYSTEM.get(row["system"], row["system"])
            return p in allowed and (row["assay"] is None or (system, row["assay"]) in allowed[p])

        self.records = [r for r in self.records if wanted(r)]
        self.index = self.index | {"records": self.records}

    def path(self, row):
        relative = Path(row["object"])
        if relative.is_absolute() or ".." in relative.parts or relative.parts[0] != "objects":
            raise ValueError("Unsafe cached object path")
        path = self.directory / relative
        if row["object"] not in self.verified:
            blob = path.read_bytes()
            if len(blob) != row["bytes"] or hashlib.sha256(blob).hexdigest() != row["sha256"]:
                raise ValueError("Cached artifact checksum mismatch")
            if re.search(rb"(?:sk-[A-Za-z0-9_-]{24,}|AIza[A-Za-z0-9_-]{30,}|hf_[A-Za-z0-9]{30,}|-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----)", blob):
                raise ValueError("Credential-like content in cached artifact; refusing to package")
            self.verified.add(row["object"])
        return path

    def one(self, **tags):
        rows = {r["sha256"]: r for r in self.find(**tags)}
        if len(rows) != 1:
            raise ValueError(f"Expected one frozen object for {tags}, found {len(rows)}")
        row = next(iter(rows.values()))
        return row, json.loads(self.path(row).read_text())

    def materialize(self, stage):
        # A shared object is stored once across all protocol/model indices.
        for row in self.records:
            path = self.path(row)
            dest = stage / row["object"]
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(path, dest)
                except OSError:
                    shutil.copyfile(path, dest)
        from .core import write_json

        write_json(stage / "SOURCE_INDEX.json", self.index)


def _csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        writer.writerows(rows)


def build_fewshot(hf_dir, out, plan, cache):
    from .core import _parquet, _table, write_json

    selected = {(r["system"], r["assay_id"]) for r in plan["fewshot"]["selected"]}
    tables, sources = {}, []
    for name in ("final_queries", "final_evaluator_labels", "final_results", "final_predictions"):
        data, source = _table(hf_dir, "results/browse/" + name)
        if source["sha256"] != plan["hf_tables"][source["path"]]:
            raise ValueError("Frozen fewshot table checksum mismatch")
        sources.append(source)
        tables[name] = [r for r in data if (DATASET_SYSTEM[r["dataset"]], r["assay"]) in selected]
    def primary(r):
        return r["protocol"] == "ordinary_few_shot_matched_n250" and r["model"] in MODELS and not (
            r["model"] == "gemini-3.8-flash" and r["thinking_level"] != "high")
    results = [r for r in tables["final_results"] if primary(r)]
    predictions = [r for r in tables["final_predictions"] if primary(r)]
    if len(results) != len(selected) * 10:
        raise ValueError("Each fewshot assay requires five models and both support conditions")
    query_map = defaultdict(dict)
    for r in tables["final_queries"]:
        key = r["dataset"], r["assay"]
        if r["variant_id"] in query_map[key]:
            raise ValueError("Duplicate fewshot query")
        content = json.loads(r["content_json"])
        assert_label_free(content)
        query_map[key][r["variant_id"]] = content | {"variant_id": r["variant_id"]}
    labels = {}
    for r in tables["final_evaluator_labels"]:
        key = r["dataset"], r["assay"], r["case_id"], r["variant_id"]
        if key in labels:
            raise ValueError("Duplicate fewshot label")
        labels[key] = float(r["label"])
    cases, tasks, queries, label_rows = {}, [], [], []
    for r in results:
        key = r["dataset"], r["assay"], r["case_id"]
        if key in cases:
            continue
        domain = DATASET_SYSTEM[r["dataset"]]
        tid = f"fewshot/{domain}/{r['assay']}/support-le{r['support_max_order']}"
        cases[key] = tid
        ids = list(query_map[key[:2]])
        if len(ids) != 250 or int(r["N"]) != 250:
            raise ValueError("Fewshot query must retain all 250 candidates")
        refs = cache.find(protocol="fewshot", assay=r["assay"], system=r["dataset"], condition=r["support_max_order"], role="request")
        models = {a["model"] for a in refs}
        if models != MODELS:
            raise ValueError("Missing frozen requests for a fewshot model/condition")
        assets = [{"object": a["object"], "sha256": a["sha256"], "model": a["model"], "source_filename": Path(a["source"]).name}
                  for a in refs]
        tasks.append({"task_id": tid, "domain": domain, "metric": "spearman", "higher_label_is_better": True,
                      "candidate_ids": ids, "protocol": "fewshot", "support_max_order": int(r["support_max_order"]),
                      "shot": int(r["shot"]), "query_sha256": r["query_sha256"], "source_case_id": r["case_id"]})
        queries.append({"task_id": tid, "context": {"protocol": "fewshot", "support_max_order": int(r["support_max_order"]),
                        "shot": int(r["shot"]), "frozen_request_assets": assets}, "candidates": list(query_map[key[:2]].values())})
        for variant in ids:
            label_rows.append([tid, variant, labels[(*key, variant)]])
    prediction_rows, seen = [], set()
    for r in predictions:
        key = r["dataset"], r["assay"], r["case_id"]
        tid = cases[key]
        identity = tid, r["model"], r["variant_id"]
        if identity in seen:
            raise ValueError("Duplicate fewshot prediction")
        seen.add(identity)
        prediction_rows.append([tid, r["variant_id"], float(r["prediction"]), r["model"], "ordinary_fewshot"])
    if len(prediction_rows) != len(selected) * 10 * 250:
        raise ValueError("Incomplete fewshot predictions")
    write_json(out / "tasks.json", {"schema": "mutabench-tasks-v1", "tasks": tasks})
    write_json(out / "queries.json", {"tasks": queries})
    _csv(out / "evaluator/labels.csv", ["task_id", "variant_id", "label"], label_rows)
    _csv(out / "reference/predictions.csv", ["task_id", "variant_id", "score", "model", "condition"], prediction_rows)
    evaluation = evaluate(out / "tasks.json", out / "evaluator/labels.csv", out / "reference/predictions.csv")
    actual = {(r["task_id"], r["model"]): r["value"] for r in evaluation["per_task"]}
    errors = []
    for r in results:
        key = r["dataset"], r["assay"], r["case_id"]
        error = abs(actual[cases[key], r["model"]] - float(r["recomputed_spearman"]))
        if error > 1e-12:
            raise ValueError("Fewshot raw predictions differ from frozen result")
        errors.append(error)
    write_json(out / "reference/eval.json", evaluation)
    _parquet(out / "reference/results.parquet", results)
    return {"protocol": "fewshot", "assays": len(selected), "tasks": len(tasks), "saved_llm_results": len(results),
            "raw_predictions": len(prediction_rows), "max_recomputed_error": max(errors), "sources": sources,
            "support_conditions": [1, 2], "frozen_requests": "SOURCE_INDEX.json role=request; original bytes in objects/"}


def _support_id(row):
    return row.get("id", row.get("candidate_id"))


def replay_multiround(cache, plan):
    """Recompute selections, feedback chains and inclusive top-decile hits."""
    ref_row = cache.find(protocol="multiround", role="reference")
    if len(ref_row) != 1:
        raise ValueError("Expected one frozen multiround reference table")
    with cache.path(ref_row[0]).open(encoding="utf-8-sig") as handle:
        reference = list(csv.DictReader(handle))
    expected = {(r["domain"], r["assay"], r["method"], int(r["round"])): float(r["hit_rate_percent"]) / 100 for r in reference}
    rows, trajectories = [], []
    for record in plan["multiround"]["selected"]:
        assay, system = record["assay_id"], record["system"]
        ppi = system == "protein_protein"
        for model in ("argon_high", "flash_high"):
            tags = {"protocol": "multiround", "assay": assay, "system": system, "model": model}
            initial_ref, initial = cache.one(role="initial_support", **tags)
            measurements = initial["measurements"]
            visible = {_support_id(v): float(v["fitness"]) for v in measurements}
            if len(visible) != 32:
                raise ValueError("Expected 32 unique initial support records")
            chain = [initial_ref["sha256"]]
            if ppi:
                _, pool = cache.one(role="pool", filename="POOL.json", **tags)
                _, batches = cache.one(role="pool", filename="BATCHES.json", **tags)
                _, private = cache.one(role="evaluator", filename="LABELS.json", **tags)
                _, thresholds = cache.one(role="evaluator", filename="THRESHOLDS.json", **tags)
                batches = {b["batch"]: b["candidate_ids"] for b in batches["batches"]}
            pool_ids = set()
            for rd in range(1, 6):
                pred_ref, pred = cache.one(role="all1000_scores", round=rd, **tags)
                selection_ref, selection = cache.one(role="selection", round=rd, **tags)
                feedback_ref, feedback = cache.one(role="feedback", round=rd, **tags)
                fit_ref, fit = cache.one(role="fit_input", round=rd, **tags)
                _, metric = cache.one(role="metric", round=rd, **tags)
                if not ppi:
                    _, pool = cache.one(role="pool", round=rd, **tags)
                    _, private = cache.one(role="evaluator", round=rd, **tags)
                    ids = set(pool["candidates"])
                    threshold = private["thresholds"]["0.1"]["threshold"]
                else:
                    ids = set(batches[rd])
                    threshold = thresholds[str(rd)]["0.1"]["threshold"]
                if len(ids) != 1000 or pool_ids & ids or ids & visible.keys():
                    raise ValueError("Pools must be disjoint from earlier pools and support")
                pool_ids.update(ids)
                scores = dict(zip(pred["ids"], pred["scores"]))
                if len(pred["ids"]) != 1000 or len(pred["scores"]) != 1000 or set(scores) != ids or not all(math.isfinite(float(v)) for v in scores.values()):
                    raise ValueError("Each round requires 1000 unique finite predictions")
                if selection.get("prediction_sha256") != pred_ref["sha256"] or selection.get("fit_input_sha256") != fit_ref["sha256"]:
                    raise ValueError("Selection references wrong prediction/support inputs")
                if selection.get("seed") != 42 or not fit.get("own_feedback_only") or fit.get("current_or_future_unselected_labels_used", False):
                    raise ValueError("Frozen seed/feedback isolation differs")
                support = {_support_id(v): float(v["fitness"]) for v in fit["unique_support"]}
                if len(fit["unique_support"]) != 32 * rd or support != visible:
                    raise ValueError("Support must contain exactly this model's previously revealed measurements")
                hashes = fit.get("support_chain_sha256", list(fit.get("feedback_sha256", {}).values()))
                if set(hashes) != set(chain) or len(hashes) != len(chain):
                    raise ValueError("Feedback hash chain differs")
                chosen = selection.get("selected_ids", selection.get("candidate_ids"))
                if ppi:
                    shuffled = list(pred["ids"])
                    random.Random(42).shuffle(shuffled)
                    tie = {v: i for i, v in enumerate(shuffled)}
                    expected_selected = sorted(pred["ids"], key=lambda v: (-float(scores[v]), tie[v]))[:32]
                else:
                    order = np.lexsort((np.random.default_rng(42).permutation(1000), -np.asarray(pred["scores"])))[:32]
                    expected_selected = [pred["ids"][int(i)] for i in order]
                if chosen != expected_selected:
                    raise ValueError(f"Committed selection differs from frozen score/tie rule: {system}/{assay}/{model}/round{rd}")
                if feedback["selection_sha256"] != selection_ref["sha256"]:
                    raise ValueError("Feedback references wrong committed selection")
                revealed = {_support_id(v): float(v["fitness"]) for v in feedback["measurements"]}
                if len(revealed) != 32 or set(revealed) != set(chosen) or any(revealed[v] != float(private["labels"][v]) for v in chosen):
                    raise ValueError("Revealed labels do not match selected candidates")
                hits = sum(float(private["labels"][v]) >= threshold for v in chosen)
                actual = hits / 32
                stored = metric["fractions"]["0.1"]["new_hit_rate"] if ppi else metric["top0.1"]["batch_hit_rate"]
                baseline = expected["ppi" if ppi else system, assay, model, rd]
                if max(abs(actual - stored), abs(actual - baseline)) > 1e-12:
                    raise ValueError("Multiround metric differs from saved selections and labels")
                rows.append({"system": system, "assay_id": assay, "model": model, "round": rd,
                             "n_candidates": 1000, "selected": 32, "support_before": 32 * rd, "hits": hits,
                             "value": actual, "metric": "inclusive_top_decile_selected_hit_rate", "max_error": abs(actual - baseline),
                             "tie_rule": "python-random42-shuffle" if ppi else "numpy-default_rng42-permutation"})
                visible.update(revealed)
                chain.append(feedback_ref["sha256"])
            trajectories.append({"system": system, "assay_id": assay, "model": model, "rounds": 5,
                                 "pool_candidates": len(pool_ids), "final_support": len(visible), "feedback_chain": chain})
    return rows, trajectories


def build_multiround(out, plan, cache):
    from .core import write_json, write_jsonl

    rows, trajectories = replay_multiround(cache, plan)
    write_json(out / "trajectories.json", {"schema": "mutabench-core-trajectories-v1", "trajectories": trajectories,
                                         "source_index": "../SOURCE_INDEX.json", "protocol_definition": "../protocols.json"})
    write_jsonl(out / "reference/results.jsonl", rows)
    write_json(out / "reference/replay.json", {"rounds_checked": len(rows), "trajectories": trajectories,
                                               "all_feedback_chains_verified": True, "model_calls": 0})
    return {"protocol": "multiround", "assays": len(plan["multiround"]["selected"]), "models": ["argon_high", "flash_high"],
            "trajectories": len(trajectories), "rounds_checked": len(rows), "max_recomputed_error": max(r["max_error"] for r in rows),
            "scoring": "32 selections per round; inclusive current-pool top-decile; native fractions"}
