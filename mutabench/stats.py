"""Statistical summaries, bootstrap confidence intervals, and paired run comparisons."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon


def bootstrap_ci(values: list[float], n_resamples: int = 1000, seed: int = 42, alpha: float = 0.05) -> dict[str, float | None]:
    """Compute sample std and percentile bootstrap confidence interval."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return {"std": None, "ci95_low": None, "ci95_high": None}
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    if arr.size < 2 or n_resamples < 1:
        mean = float(np.mean(arr))
        return {"std": std, "ci95_low": mean, "ci95_high": mean}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    means = np.mean(arr[idx], axis=1)
    low = float(np.quantile(means, alpha / 2.0))
    high = float(np.quantile(means, 1.0 - alpha / 2.0))
    return {"std": std, "ci95_low": low, "ci95_high": high}


def _load_eval(source: dict | str | Path) -> dict:
    if isinstance(source, dict):
        return source
    return json.loads(Path(source).read_text(encoding="utf-8"))


def compare_evaluations(
    eval_a: dict | str | Path,
    eval_b: dict | str | Path,
    *,
    bootstrap_samples: int = 1000,
    seed: int = 42,
) -> dict:
    """Compare two evaluation outputs strictly on their matched complete task intersection."""
    a = _load_eval(eval_a)
    b = _load_eval(eval_b)

    def _index(payload: dict) -> dict[tuple[str, str, str], dict]:
        out: dict[tuple[str, str, str], dict] = {}
        for row in payload.get("per_task", []):
            if row.get("status") == "complete" and row.get("value") is not None:
                out[(row["domain"], row["metric"], row["task_id"])] = row
        return out

    idx_a = _index(a)
    idx_b = _index(b)
    common = sorted(set(idx_a) & set(idx_b))

    grouped: dict[tuple[str, str], list[tuple[str, float, float]]] = {}
    for domain, metric, task_id in common:
        grouped.setdefault((domain, metric), []).append(
            (task_id, float(idx_a[(domain, metric, task_id)]["value"]), float(idx_b[(domain, metric, task_id)]["value"]))
        )

    comparisons = []
    for (domain, metric), items in sorted(grouped.items()):
        vals_a = [x[1] for x in items]
        vals_b = [x[2] for x in items]
        diffs = [va - vb for va, vb in zip(vals_a, vals_b)]
        mean_a = math.fsum(vals_a) / len(vals_a)
        mean_b = math.fsum(vals_b) / len(vals_b)
        delta = mean_a - mean_b
        wins_a = sum(1 for d in diffs if d > 0)
        ties = sum(1 for d in diffs if d == 0)
        win_rate_a = (wins_a + 0.5 * ties) / len(diffs)
        ci = bootstrap_ci(diffs, n_resamples=bootstrap_samples, seed=seed)
        p_val: float | None = None
        if len(diffs) >= 2 and any(d != 0 for d in diffs):
            try:
                res = wilcoxon(vals_a, vals_b, zero_method="wilcox")
                if math.isfinite(float(res.pvalue)):
                    p_val = float(res.pvalue)
            except ValueError:
                p_val = None
        comparisons.append(
            {
                "domain": domain,
                "metric": metric,
                "n_matched": len(items),
                "mean_a": mean_a,
                "mean_b": mean_b,
                "delta": delta,
                "delta_ci95_low": ci["ci95_low"],
                "delta_ci95_high": ci["ci95_high"],
                "win_rate_a": win_rate_a,
                "wilcoxon_p": p_val,
            }
        )

    return {
        "schema": "mutabench-comparison-v1",
        "policy": "strict_matched_complete_intersection",
        "comparisons": comparisons,
    }
