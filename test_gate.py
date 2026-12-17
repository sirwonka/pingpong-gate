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
