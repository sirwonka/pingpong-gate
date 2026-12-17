import json
from unittest.mock import patch

import pytest

import pingpong_cli as cli

GOOD = {
    "verdict": "PASS",
    "decision": "Keep the gate.",
    "risk": "Missing tests.",
    "test": "Reject empty suites.",
}


@pytest.mark.parametrize("status,code", [(0, 0), (1, 1), (5, 2)])
def test_gate(tmp_path, status, code):
    with (
        patch.object(
            cli, "turn", return_value=(json.dumps(GOOD), {"total_tokens": 12}, 0)
        ) as turn,
        patch.object(cli.subprocess, "run") as run,
    ):
        run.return_value.returncode = status
        assert (
            cli.main(["--topic", "test", "--out-dir", str(tmp_path), "--gate"]) == code
        )
        assert turn.call_count == 5
        assert len(next(tmp_path.glob("*/events.jsonl")).read_text().splitlines()) == 8


@pytest.mark.parametrize("bad", ["{}", "null", "PASS", json.dumps(dict(GOOD, test=""))])
def test_invalid(bad):
    with pytest.raises(ValueError):
        cli.validate(bad)


def test_preflight(tmp_path):
    with patch.object(
        cli, "request", side_effect=[{"prompt": "p"}, {"tokens": [1] * 100}]
    ) as req:
        assert (
            cli.main(
                ["--topic", "test", "--out-dir", str(tmp_path), "--ctx-limit", "710"]
            )
            == 2
        )
        assert req.call_count == 2


def test_truncated(tmp_path):
    with patch.object(
        cli,
        "request",
        side_effect=[
            {"prompt": "p"},
            {"tokens": [1]},
            {
                "choices": [
                    {"finish_reason": "length", "message": {"content": "partial"}}
                ]
            },
        ],
    ):
        assert cli.main(["--topic", "test", "--out-dir", str(tmp_path)]) == 2


@pytest.mark.parametrize("prefix", ['{"verdict":"HOLD",', "{}"])
def test_ambiguous_verdict(prefix):
    body = json.dumps(GOOD)
    with pytest.raises(ValueError):
        cli.validate(prefix + (body[1:] if prefix.endswith(",") else body))


def test_hold_with_green_suite(tmp_path):
    with (
        patch.object(
            cli,
            "turn",
            return_value=(
                json.dumps(dict(GOOD, verdict="HOLD")),
                {"total_tokens": 12},
                0,
            ),
        ),
        patch.object(cli.subprocess, "run") as run,
    ):
        run.return_value.returncode = 0
        assert cli.main(["--topic", "test", "--out-dir", str(tmp_path), "--gate"]) == 1


PATCH = """diff --git a/demo file b/demo file
--- a/demo file
+++ b/demo file
@@ -10,2 +10,2 @@
 same
--- old
+++ new
@@ -22 +22,0 @@
-last
"""


def test_coordinates():
    _, refs = cli.annotate(PATCH)
    assert [(r["side"], r["line"], r["quote"]) for r in refs.values()] == [
        ("old", 11, "-- old"),
        ("new", 11, "++ new"),
        ("old", 22, "last"),
    ]
    assert refs["E2"]["path"] == "demo file"


@pytest.mark.parametrize("ids", [[], None, ["E999"], "E2", [1], ["E1", "E4"]])
def test_reject_bad_ids(ids):
    with pytest.raises(ValueError):
        cli.validate(json.dumps({**GOOD, "citations": ids}), cli.annotate(PATCH)[1])


@pytest.mark.parametrize("drift", [True, False])
def test_history(tmp_path, capsys, drift):
    opts = ["--out-dir", str(tmp_path)]
    response = json.dumps({**GOOD, "citations": ["E2"]})
    with (
        patch.object(cli, "turn", return_value=(response, {"total_tokens": 42}, 0)),
        patch.object(
            cli,
            "read_patch",
            side_effect=[PATCH, PATCH + "+changed" if drift else PATCH],
        ),
    ):
        assert cli.main([*opts, "--topic", "check", "--diff", "staged"]) == (
            2 if drift else 0
        )
    capsys.readouterr()
    assert cli.main([*opts, "--history"]) == 0
    row = json.loads(capsys.readouterr().out)
    assert row["state"] == ("ERROR" if drift else "PASS")
    assert cli.main([*opts, "--show", row["id"]]) == 0
    detail = json.loads(capsys.readouterr().out)
    assert (tmp_path / row["id"] / "snapshot.txt").read_bytes() == PATCH.encode()
    if not drift:
        assert detail["report"]["citations"][0]["quote"] == "++ new"


def test_real_git(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def git(*args):
        cli.subprocess.run(["git", *args], check=True)

    git("init", "-q")
    path = tmp_path / "demo file"
    path.write_text("stage\n", encoding="utf8")
    git("add", "demo file")
    path.write_text("working\n", encoding="utf8")
    assert cli.annotate(cli.read_patch("staged"))[1]["E1"]["quote"] == "stage"
    assert cli.annotate(cli.read_patch("working"))[1]["E2"]["quote"] == "working"


@pytest.mark.parametrize(
    "patch_text",
    [
        "+orphan",
        "diff --git a/x b/x\n@@ invalid @@\n+bad",
        "Binary files a/x and b/x differ",
    ],
)
def test_malformed_diff(patch_text):
    with pytest.raises(ValueError):
        cli.annotate(patch_text)


def test_file_evidence(tmp_path):
    source = tmp_path / "src.py"
    source.write_bytes(b"\nhello\n")
    opts = ["--topic", "test", "--evidence", str(source), "--out-dir", str(tmp_path)]
    with patch.object(
        cli, "turn", return_value=(json.dumps(GOOD), {"total_tokens": 20}, 0)
    ):
        assert cli.main(opts) == 2
    with patch.object(
        cli,
        "turn",
        return_value=(
            json.dumps({**GOOD, "citations": ["E1"]}),
            {"total_tokens": 20},
            0,
        ),
    ):
        assert cli.main(opts) == 0
    assert cli.annotate(source.read_text(), str(source))[1]["E1"]["line"] == 2


def test_ref_integrity():
    refs = cli.annotate(PATCH)[1]
    response = json.dumps({**GOOD, "citations": ["E1"], "E1": 123})
    assert cli.validate(response, refs)["citations"] == [{"id": "E1", **refs["E1"]}]
    with pytest.raises(ValueError):
        cli.validate(response, {"E1": 123})
    with pytest.raises(ValueError):
        cli.validate(
            json.dumps({**GOOD, "citations": [{"id": "E1", "line": 999}]}), refs
        )
