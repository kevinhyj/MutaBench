"""Dataset cohort catalog, local cache management, and Hugging Face downloads."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "mutabench"

SPLIT_PATTERNS: dict[str, list[str]] = {
    "core": [
        "README.md",
        "resources/browse/zeroshot_queries/*",
        "resources/browse/zeroshot_labels/*",
        "resources/browse/zeroshot_requests/*",
        "results/browse/zeroshot_results/*",
        "results/browse/zeroshot_predictions/*",
        "resources/zeroshot/runtime/**",
    ],
    "browse": [
        "README.md",
        "SOURCES.md",
        "browse/*",
        "browse/*/*",
    ],
    "previews": [
        "README.md",
        "docs/previews/*",
    ],
    "tables": [
        "README.md",
        "SOURCES.md",
        "RELEASE.json",
        "PLAN.json",
        "FILES.jsonl",
        "resources/tables/*",
        "tables/*",
    ],
    "full": [
        "README.md",
        "SOURCES.md",
        "RELEASE.json",
        "PLAN.json",
        "FILES.jsonl",
        "resources/tables/*",
        "tables/*",
        "browse/*",
        "browse/*/*",
        "archives/*",
    ],
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_data_release(root: Path | None = None) -> dict:
    base = root or ROOT
    return json.loads((base / "benchmark" / "data_release.json").read_text(encoding="utf-8"))


def load_core_cohort(root: Path | None = None) -> dict:
    base = root or ROOT
    return json.loads((base / "benchmark" / "core_cohort.json").read_text(encoding="utf-8"))


def load_singlechain_catalog(root: Path | None = None) -> dict:
    base = root or ROOT
    return json.loads((base / "benchmark" / "singlechain_catalog.json").read_text(encoding="utf-8"))


def verify_pinned_artifacts(directory: Path, tables_only: bool = False) -> dict:
    release = json.loads((directory / "RELEASE.json").read_text(encoding="utf-8"))
    if release.get("schema") != "mutabench-data-release-v1":
        raise ValueError("Unknown release schema")
    records = release["manifests"] + release["tables"] + ([] if tables_only else release["archives"])
    for record in records:
        relative = Path(record["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Unsafe artifact path")
        path = directory / relative
        if not path.is_file() or path.stat().st_size != record["bytes"] or sha256_file(path) != record["sha256"]:
            raise ValueError("Artifact checksum mismatch: " + str(relative))
    return release


def download_split(
    split: str = "core",
    output_dir: Path | None = None,
    *,
    revision: str | None = None,
) -> dict:
    """Download a MutaBench split from Hugging Face Hub using huggingface_hub."""
    if split not in SPLIT_PATTERNS:
        raise ValueError(f"Unknown split {split!r}; expected one of {sorted(SPLIT_PATTERNS)}")
    binding = load_data_release()
    repo_id = binding.get("repo_id")
    if binding.get("status") != "available" or not repo_id:
        raise RuntimeError("Dataset release binding is unavailable")
    target = Path(output_dir) if output_dir is not None else (DEFAULT_CACHE_DIR / split)
    target.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError("Install data dependencies first: pip install 'mutabench[data]'") from exc

    core_plan = json.loads((ROOT / "benchmark/core_protocols.json").read_text()) if split == "core" else None
    rev = revision or (core_plan["hf_revision"] if core_plan else "main" if split in {"browse", "previews"} else binding["revision"])
    if core_plan and rev != core_plan["hf_revision"]:
        raise ValueError("Core inputs are frozen to core_protocols.json; update the binding before changing revision")
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        revision=rev,
        local_dir=target,
        allow_patterns=SPLIT_PATTERNS[split],
    )
    release_file = target / "RELEASE.json"
    if split in {"tables", "full"} and release_file.is_file() and rev == binding["revision"]:
        if sha256_file(release_file) != binding["release_manifest_sha256"]:
            raise ValueError("Pinned release manifest checksum mismatch")
        verify_pinned_artifacts(target, tables_only=(split == "tables"))
    result = {
        "status": "PASS",
        "split": split,
        "repo_id": repo_id,
        "revision": rev,
        "local_dir": str(target),
    }
    if split == "core":
        from .core import build_code_bindings, build_core

        manifest_path = target / "core/MANIFEST.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            if manifest["protocol_definition_sha256"] != sha256_file(ROOT / "benchmark/core_protocols.json"):
                raise ValueError("Existing Core output uses a different definition; choose a fresh output directory")
            if manifest.get("build_code_sha256") != build_code_bindings():
                raise ValueError("Existing Core output uses different build/scoring code; choose a fresh output directory")
            for relative, record in manifest["files"].items():
                if sha256_file(target / "core" / relative) != record["sha256"]:
                    raise ValueError("Existing Core output checksum mismatch")
        else:
            manifest = build_core(target, target)
        result["materialized_core"] = str(target / "core")
        result["tasks"] = manifest["protocols"][0]["tasks"]
    return result


def list_available_tasks(
    *,
    tasks_path: Path | None = None,
    split: str = "core",
    domain: str | None = None,
) -> list[dict]:
    """List task metadata from a mutabench-tasks-v1 manifest or built-in cohort registries."""
    if tasks_path is not None:
        from .evaluation import load_tasks

        tasks = load_tasks(tasks_path)
        rows = [
            {
                "task_id": t["task_id"],
                "domain": t["domain"],
                "metric": t["metric"],
                "higher_label_is_better": t["higher_label_is_better"],
                "n_candidates": len(t["candidate_ids"]),
            }
            for t in tasks
        ]
    elif split == "core":
        cohort = load_core_cohort()
        rows = []
        for track in cohort["tracks"]:
            for assay in track["assays"]:
                rows.append(
                    {
                        "task_id": f"{track['domain']}/{assay}",
                        "domain": track["domain"],
                        "track": track["track"],
                        "metric": track["metric"],
                        "source_cohort": track["source_cohort"],
                        "assay": assay,
                    }
                )
    elif split == "singlechain":
        catalog = load_singlechain_catalog()
        rows = [
            {
                "task_id": f"{a['domain']}/{a['assay']}",
                "domain": a["domain"],
                "assay": a["assay"],
                "metric": "spearman",
                "n_candidates": a["n"],
                "evidence": a.get("evidence", {}),
            }
            for a in catalog["assays"]
        ]
    else:
        raise ValueError(f"Unsupported list split {split!r}; use 'core', 'singlechain', or pass --tasks")

    if domain:
        allowed = {d.strip() for d in domain.split(",") if d.strip()}
        rows = [r for r in rows if r["domain"] in allowed]
    return rows
