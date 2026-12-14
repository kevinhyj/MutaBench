"""Test Harbor task export, label isolation, oracle solution execution, and clipped01 rewards."""
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

from mutabench.harbor import export_harbor_tasks
from mutabench.harbor.reward import compute_harbor_reward


def test_harbor_export_and_local_oracle_verifier(tmp_path):
    root = Path(__file__).resolve().parents[1]
    out = tmp_path / "harbor_out"
    res = export_harbor_tasks(
        tasks_path=root / "examples/tasks.json",
        labels_path=root / "examples/labels.csv",
        output_dir=out,
        reward_mode="clipped01",
    )
    assert res["tasks_exported"] == 2
    registry = json.loads((out / "registry.json").read_text())
    assert registry[0]["name"] == "mutabench-core"
    assert len(registry[0]["tasks"]) == 2

    task_dir = out / "tasks" / "synthetic__regression"
    assert (task_dir / "task.toml").is_file()
    assert (task_dir / "instruction.md").is_file()
    assert (task_dir / "environment/Dockerfile").is_file()
    # Strict label isolation check inside environment/
    cand_text = (task_dir / "environment/data/candidates.csv").read_text()
    cand_cols = cand_text.splitlines()[0].lower().split(",")
    assert "label" not in cand_cols and "labels" not in cand_cols
    ctx = json.loads((task_dir / "environment/data/task_context.json").read_text())
    from mutabench.runner.prompts import assert_label_free
    assert_label_free(ctx)
    assert "labels" not in ctx

    # Simulate Harbor verifier using test.sh with oracle_predictions.csv
    verifier_dir = tmp_path / "verifier"
    env = dict(os.environ)
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    env["PYTHONPATH"] = str(root) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["VERIFIER_DIR"] = str(verifier_dir)
    env["PRED_PATH"] = str(task_dir / "solution/oracle_predictions.csv")
    subprocess.run(["bash", str(task_dir / "tests/test.sh")], check=True, env=env)

    assert float((verifier_dir / "reward.txt").read_text().strip()) == 1.0
    reward_json = json.loads((verifier_dir / "reward.json").read_text())
    assert reward_json["schema_valid"] == 1.0
    assert all(type(value) in (float,int) for value in reward_json.values())
    diagnostics = json.loads((verifier_dir / "diagnostics.json").read_text())
    assert diagnostics["primary_metric"] == diagnostics["reward_clipped01"] == 1.0
    config = tomllib.loads((task_dir / "task.toml").read_text())
    assert config["artifacts"] == [{"source":"/workspace/predictions.csv","destination":"predictions.csv"}]


def test_clipped01_clamps_negative_spearman_while_keeping_raw_in_json(tmp_path):
    tasks_path = tmp_path / "tasks.json"
    tasks_path.write_text(
        json.dumps(
            {
                "schema": "mutabench-tasks-v1",
                "tasks": [
                    {
                        "task_id": "neg/test",
                        "domain": "protein",
                        "metric": "spearman",
                        "higher_label_is_better": True,
                        "candidate_ids": ["a", "b", "c"],
                    }
                ],
            }
        )
    )
    labels_path = tmp_path / "labels.csv"
    preds_path = tmp_path / "preds.csv"
    with labels_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task_id", "variant_id", "label"])
        w.writerows([["neg/test", "a", 1], ["neg/test", "b", 2], ["neg/test", "c", 3]])
    with preds_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task_id", "variant_id", "score"])
        w.writerows([["neg/test", "a", 3], ["neg/test", "b", 2], ["neg/test", "c", 1]])

    vdir = tmp_path / "verifier_neg"
    payload = compute_harbor_reward(
        tasks_path=tasks_path,
        labels_path=labels_path,
        predictions_path=preds_path,
        verifier_dir=vdir,
        reward_mode="clipped01",
    )
    assert payload["primary_metric"] == -1.0
    assert payload["reward_clipped01"] == 0.0
    assert float((vdir / "reward.txt").read_text().strip()) == 0.0


def test_harbor_reward_handles_missing_predictions(tmp_path):
    root = Path(__file__).resolve().parents[1]
    vdir = tmp_path / "verifier_missing"
    payload = compute_harbor_reward(
        tasks_path=root / "examples/tasks.json",
        labels_path=root / "examples/labels.csv",
        predictions_path=tmp_path / "nonexistent.csv",
        verifier_dir=vdir,
        reward_mode="clipped01",
    )
    assert payload["schema_valid"] == 0.0
    assert float((vdir / "reward.txt").read_text().strip()) == 0.0
    assert sys.executable


def test_nonroot_and_protected_input_defaults(tmp_path):
    root = Path(__file__).resolve().parents[1]
    out = tmp_path / "export"
    export_harbor_tasks(tasks_path=root / "examples/tasks.json", labels_path=root / "examples/labels.csv", output_dir=out)
    task = out / "tasks/synthetic__regression"
    config = tomllib.loads((task / "task.toml").read_text())
    assert config["agent"]["user"] == "10001:10001"
    assert config["verifier"]["environment_mode"] == "separate"
    assert config["verifier"]["user"] == "0:0"
    docker = (task / "environment/Dockerfile").read_text()
    assert "chmod -R a-w /workspace/data" in docker
    assert "chmod 1777 /workspace" in docker
    assert docker.endswith("USER 10001:10001\n")
    with pytest.raises(ValueError, match="empty Harbor"):
        export_harbor_tasks(tasks_path=root / "examples/tasks.json", labels_path=root / "examples/labels.csv", output_dir=out)


def test_fewshot_is_not_silently_exported_as_zeroshot(tmp_path):
    root = Path(__file__).resolve().parents[1]
    data = json.loads((root / "examples/tasks.json").read_text())
    data["tasks"][0]["protocol"] = "fewshot"
    path = tmp_path / "tasks.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="single-pass"):
        export_harbor_tasks(tasks_path=path, labels_path=root / "examples/labels.csv", output_dir=tmp_path / "export")
