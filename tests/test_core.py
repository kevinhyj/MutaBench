"""Core selection invariants and atomic rejection of incomplete releases."""
import json
from pathlib import Path

import pytest

from mutabench.core import build_core, select_protocol_members

ROOT = Path(__file__).resolve().parents[1]


def test_missing_scientific_tables_never_emit_partial_core(tmp_path):
    with pytest.raises(FileNotFoundError, match="Missing canonical table"):
        build_core(tmp_path / "absent", tmp_path / "out")
    assert not (tmp_path / "out/core").exists()
    assert not list((tmp_path / "out").glob(".core-build-*"))


def test_core_definition_remains_forty_and_protocol_extensions_are_explicit():
    plan = json.loads((ROOT / "benchmark/core_protocols.json").read_text())
    assert len(plan["zeroshot"]["canonical_aliases"]) == 40
    for protocol in ("fewshot", "multiround"):
        rows = plan[protocol]["selected"]
        for domain, n in plan[protocol]["quotas"].items():
            selected = [r for r in rows if r["system"] == domain]
            assert len(selected) == n
            assert len({r["category_assay_id"] for r in selected}) == n


def selection_records():
    records = []
    for domain in ("protein", "rna", "protein_protein"):
        for i in range(12):
            records.append({"protocol": "fewshot", "system": domain, "assay_id": f"{domain}{i}",
                            "category_assay_id": f"{domain}{i}", "category": str(i % 3),
                            "source_family": "fixture", "source_sha256": "0" * 64,
                            "category_extension": False, "category_join_method": "exact", "complete": True,
                            "scores": {"deliberately_irrelevant": i}})
    return records


def test_selection_ignores_scores_and_record_order():
    records = selection_records()
    a = select_protocol_members(records, [], "fewshot")
    b = select_protocol_members([{k: v for k, v in r.items() if k != "scores"} for r in reversed(records)], [], "fewshot")
    assert a == b


def test_reference_family_is_not_proof_of_same_assay():
    records = selection_records()
    ppi = [r for r in records if r["system"] == "protein_protein"]
    ppi[0]["category_assay_id"] = ppi[1]["category_assay_id"] = "same_reference_family"
    aliases = [{"domain": "protein_protein", "canonical_assay_id": "same_reference_family",
                "core_assay_id": "legacy", "protocol_aliases": {"fewshot": [ppi[1]["assay_id"]]}}]
    rows = select_protocol_members(records, aliases, "fewshot")
    assert next(r for r in rows if r["assay_id"] == ppi[1]["assay_id"])["core_overlap"]
    assert ppi[0]["assay_id"] not in {r["assay_id"] for r in rows}
