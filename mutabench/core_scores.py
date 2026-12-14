"""Native per-system Core/Full summaries; no mixed-metric leaderboard score."""
from __future__ import annotations

import csv
import json
import math
import statistics
from collections import defaultdict

from scipy.stats import rankdata

from .core_protocols import DATASET_SYSTEM, MODELS

FEW_MODEL = {"gemini-4-argon": "argon_high", "deepseek-v4.1-flash historical max family": "deepseek_max",
             "gemini-3.8-flash": "flash_high", "qwen-3.8-27b historical max/xhigh family": "qwen_27b",
             "gpt-6.1-sol": "sol_max"}


def summary_rows(full, core):
    """Group keys: protocol, system, model, condition, metric; assays are units."""
    rows = []
    for key, selected in sorted(core.items()):
        whole = full[key]
        if not selected or not set(selected) <= set(whole):
            raise ValueError("Core score members must be a subset of current Full")
        for assay, value in selected.items():
            if value != whole[assay]:
                raise ValueError("Core changed an archived assay score")
        def stats(values):
            n = len(values)
            mean = math.fsum(values) / n
            sd = statistics.stdev(values) if n > 1 else None
            return n, mean, sd, sd / math.sqrt(n) if sd is not None else None
        nf, mf, sf, ef = stats(list(whole.values()))
        nc, mc, sc, ec = stats(list(selected.values()))
        protocol, system, model, condition, metric = key
        rows.append({"protocol": protocol, "system": system, "model": model, "condition": condition, "metric": metric,
                     "full_n": nf, "core_n": nc, "full_mean": mf, "core_mean": mc, "delta": mc - mf,
                     "full_sd": sf, "core_sd": sc, "full_sem": ef, "core_sem": ec})
    groups = defaultdict(list)
    for row in rows:
        groups[row["protocol"], row["system"], row["condition"], row["metric"]].append(row)
    for group in groups.values():
        for side in ("full", "core"):
            ranks = rankdata([-r[side + "_mean"] for r in group], method="average")
            for row, rank in zip(group, ranks):
                row[side + "_rank"] = float(rank)
    return rows


def build_score_table(hf_dir, stage, protocols, cache=None):
    from .core import _table

    full, core = defaultdict(dict), defaultdict(dict)
    def add(target, key, assay, value):
        value = float(value)
        if not math.isfinite(value) or assay in target[key]:
            raise ValueError("Duplicate/nonfinite assay score in summary")
        target[key][assay] = value
    if "zeroshot" in protocols:
        import pyarrow.parquet as pq

        source, _ = _table(hf_dir, "results/browse/zeroshot_results")
        selected = pq.read_table(stage / "zeroshot/reference/results.parquet").to_pylist()
        for target, data in ((full, source), (core, selected)):
            for r in data:
                if r["kind"] != "llm":
                    continue
                model = "flash38" if r["model_key"].startswith("flash38_") else r["model_key"]
                add(target, ("zeroshot", r["system"], model, "archived_configuration", r["metric"]), r["assay_id"], r["value"])
    if "fewshot" in protocols:
        import pyarrow.parquet as pq

        source, _ = _table(hf_dir, "results/browse/final_results")
        selected = pq.read_table(stage / "fewshot/reference/results.parquet").to_pylist()
        for target, data in ((full, source), (core, selected)):
            for r in data:
                if r["protocol"] != "ordinary_few_shot_matched_n250" or r["model"] not in MODELS or (r["model"] == "gemini-3.8-flash" and r["thinking_level"] != "high"):
                    continue
                add(target, ("fewshot", DATASET_SYSTEM[r["dataset"]], FEW_MODEL[r["model"]], "support_le" + r["support_max_order"], "spearman"), r["assay"], r["recomputed_spearman"])
    if "multiround" in protocols:
        refs = cache.find(protocol="multiround", role="reference")
        with cache.path(refs[0]).open(encoding="utf-8-sig") as handle:
            source = list(csv.DictReader(handle))
        selected = [json.loads(line) for line in (stage / "multiround/reference/results.jsonl").read_text().splitlines()]
        means = {"full": defaultdict(list), "core": defaultdict(list)}
        for side, target, data in (("full", full, source), ("core", core, selected)):
            for r in data:
                if side == "full":
                    system = "protein_protein" if r["domain"] == "ppi" else r["domain"]
                    model, assay, value = r["method"], r["assay"], float(r["hit_rate_percent"]) / 100
                else:
                    system, model, assay, value = r["system"], r["model"], r["assay_id"], r["value"]
                if model not in {"argon_high", "flash_high"}:
                    continue
                add(target, ("multiround", system, model, f"round{r['round']}", "selected_top_decile_hit_rate"), assay, value)
                means[side][system, model, assay].append(value)
            for (system, model, assay), values in means[side].items():
                if len(values) != 5:
                    raise ValueError("A trajectory must have five complete rounds")
                add(target, ("multiround", system, model, "round_mean", "selected_top_decile_hit_rate"), assay, math.fsum(values) / 5)
    rows = summary_rows(full, core)
    with (stage / "scores.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    _build_cost_table(hf_dir, stage, protocols, cache)
    return rows


def _build_cost_table(hf_dir, stage, protocols, cache):
    from .core import _table, write_json

    costs = []
    plan = json.loads((stage / "protocols.json").read_text())
    if "zeroshot" in protocols:
        source, _ = _table(hf_dir, "results/browse/zeroshot_predictions")
        selected = {(r["domain"], r["canonical_assay_id"]) for r in plan["zeroshot"]["canonical_aliases"]}
        groups = defaultdict(lambda: {"full_requests": set(), "core_requests": set(), "full_predictions": 0, "core_predictions": 0})
        for row in source:
            model = "flash38" if row["model_key"].startswith("flash38_") else row["model_key"]
            group = groups[model]
            group["full_requests"].add(row["request_id"])
            group["full_predictions"] += 1
            if (row["system"], row["assay_id"]) in selected:
                group["core_requests"].add(row["request_id"])
                group["core_predictions"] += 1
        for model, counts in sorted(groups.items()):
            costs.append({"protocol": "zeroshot", "model": model, "full_assays": 206, "core_assays": 40,
                          "full_logical_requests": len(counts["full_requests"]), "core_logical_requests": len(counts["core_requests"]),
                          "full_candidate_predictions": counts["full_predictions"], "core_candidate_predictions": counts["core_predictions"]})
    if "fewshot" in protocols:
        source, _ = _table(hf_dir, "results/browse/final_results")
        groups = defaultdict(set)
        for row in source:
            if row["protocol"] == "ordinary_few_shot_matched_n250" and row["model"] in MODELS and not (row["model"] == "gemini-3.8-flash" and row["thinking_level"] != "high"):
                groups[FEW_MODEL[row["model"]]].add((row["dataset"], row["assay"]))
        for model, assays in sorted(groups.items()):
            n = len(plan["fewshot"]["selected"])
            costs.append({"protocol": "fewshot", "model": model, "full_assays": len(assays), "core_assays": n,
                          "full_logical_requests": len(assays) * 20, "core_logical_requests": n * 20,
                          "full_candidate_predictions": len(assays) * 500, "core_candidate_predictions": n * 500})
    if "multiround" in protocols:
        ref = cache.find(protocol="multiround", role="reference")[0]
        with cache.path(ref).open(encoding="utf-8-sig") as handle:
            source = list(csv.DictReader(handle))
        for model in ("argon_high", "flash_high"):
            full_n = len({(r["domain"], r["assay"]) for r in source if r["method"] == model})
            n = len(plan["multiround"]["selected"])
            costs.append({"protocol": "multiround", "model": model, "full_assays": full_n, "core_assays": n,
                          "full_logical_requests": full_n * 200, "core_logical_requests": n * 200,
                          "full_candidate_predictions": full_n * 5000, "core_candidate_predictions": n * 5000})
    for row in costs:
        row["request_ratio"] = row["core_logical_requests"] / row["full_logical_requests"]
        row["candidate_prediction_ratio"] = row["core_candidate_predictions"] / row["full_candidate_predictions"]
    write_json(stage / "costs.json", {"scope": "Per archived model. Logical CR25 calls and candidate-round observations; excludes retries and is not token or money cost.", "rows": costs})
