"""End-to-end CLI tests covering all 7 subcommands."""
import json
from pathlib import Path

from mutabench.cli import main


def test_cli_end_to_end(tmp_path, capsys):
    root = Path(__file__).resolve().parents[1]

    # 1. list
    main(["list", "--split", "core"])
    listed = json.loads(capsys.readouterr().out)
    assert listed["count"] == 40

    # 2. run
    run_dir = tmp_path / "cli_run"
    main(
        [
            "run",
            "--tasks",
            str(root / "examples/tasks.json"),
            "--labels",
            str(root / "examples/labels.csv"),
            "--adapter",
            "mock",
            "--model",
            "mock-cli",
            "--output",
            str(run_dir),
        ]
    )
    capsys.readouterr()
    assert (run_dir / "eval.json").is_file()

    # 3. evaluate
    eval_out = tmp_path / "eval_boot.json"
    main(
        [
            "evaluate",
            "--tasks",
            str(root / "examples/tasks.json"),
            "--labels",
            str(root / "examples/labels.csv"),
            "--predictions",
            str(run_dir / "predictions.csv"),
            "--bootstrap",
            "50",
            "--output",
            str(eval_out),
        ]
    )
    capsys.readouterr()
    assert eval_out.is_file()

    # 4. compare
    cmp_out = tmp_path / "compare.json"
    main(["compare", "--runs", str(eval_out), str(eval_out), "--bootstrap", "50", "--output", str(cmp_out)])
    cmp_data = json.loads(capsys.readouterr().out)
    assert cmp_data["schema"] == "mutabench-comparison-v1"

    # 5. pack-submission
    sub_out = tmp_path / "sub.json"
    main(
        [
            "pack-submission",
            "--run",
            str(run_dir),
            "--model-name",
            "MockCLI",
            "--output",
            str(sub_out),
        ]
    )
    capsys.readouterr()
    main(["pack-submission", "--verify-only", "--model-name", "MockCLI", "--output", str(sub_out)])
    ver = json.loads(capsys.readouterr().out)
    assert ver["status"] == "PASS"

    # 6. export-harbor
    hb_out = tmp_path / "hb"
    main(
        [
            "export-harbor",
            "--tasks",
            str(root / "examples/tasks.json"),
            "--labels",
            str(root / "examples/labels.csv"),
            "--output",
            str(hb_out),
        ]
    )
    hb_res = json.loads(capsys.readouterr().out)
    assert hb_res["tasks_exported"] == 2
