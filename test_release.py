import io
import json
from unittest.mock import patch

import pytest

import pingpong_cli as cli

GOOD = {
    "verdict": "PASS",
    "decision": "Keep the revised code.",
    "risk": "Inspect failures carefully.",
    "test": "Run a regression test.",
}
PATCH = """diff --git a/src/pkg/auth.py b/src/pkg/auth.py
--- a/src/pkg/auth.py
+++ b/src/pkg/auth.py
@@ -8 +8,2 @@
-return old
+return new
+fallback
"""


def test_polarity_and_deleted_hold():
    text, refs = cli.annotate(PATCH)
    assert "[E1 | OLD/DELETED src/pkg/auth.py:8] -return old" in text
    assert "[E2 | NEW/ADDED src/pkg/auth.py:8] +return new" in text
    assert refs["E1"] == {
        "path": "src/pkg/auth.py",
        "side": "old",
        "line": 8,
        "quote": "return old",
    }
    assert cli.annotate("value", "ok.py")[0] == "[E1 | ok.py:1] value"
    hold = {**GOOD, "verdict": "HOLD", "citations": ["E1"]}
    with pytest.raises(
        ValueError, match="HOLD verdict cannot cite only deleted old lines when new lines exist"
    ):
        cli.validate(json.dumps(hold), refs)
    assert cli.validate(json.dumps(hold), {"E1": refs["E1"]})["verdict"] == "HOLD"
    hold["citations"].append("E2")
    assert cli.validate(json.dumps(hold), refs)["verdict"] == "HOLD"


def test_changed_modules():
    refs = cli.annotate(PATCH)[1]
    for file in ("test_demo.py", "demo_test.py", "conftest.py", "README.md"):
        refs[file] = {"path": file, "side": "new"}
    assert cli.target_modules(refs) == {"auth", "pkg.auth"}


@pytest.mark.parametrize(
    "code",
    [
        "def test_fake():\n cand_rc=5\n code=1 if cand_rc==1 else 2\n assert code==2",
        "import pingpong_cli\ndef test_fake():\n assert True",
        "import pingpong_cli as x\nanswer=x.validate\ndef test_fake():\n assert answer",
        "from pingpong_cli import validate\ndef test_fake(validate):\n assert validate()",
        "import pingpong_cli as x\ndef test_fake():\n x=object()\n assert x.foo()",
        "import other as pingpong_cli\ndef test_fake():\n assert pingpong_cli.validate()",
    ],
)
def test_reject_unbound_candidate(code):
    with pytest.raises(
        ValueError, match="candidate test must import and exercise a changed target module"
    ):
        cli.validate_candidate_test(code, {"pingpong_cli"})


@pytest.mark.parametrize(
    "code",
    [
        "import pkg.auth as a\ndef test_check():\n assert a.check()",
        "import pkg.auth\ndef test_check():\n assert pkg.auth.check()",
        "def test_check():\n from pkg.auth import check as ok\n assert ok()",
        "from pkg import auth\ndef test_check():\n assert auth.check()",
    ],
)
def test_accept_bound_candidate(code):
    assert cli.validate_candidate_test(code, {"pkg.auth"}) == code + "\n"


def saved(tmp_path):
    path = next(tmp_path.glob("review-*/events.jsonl"))
    return json.loads(path.read_text(encoding="utf8").splitlines()[-1])


@pytest.mark.parametrize(
    "before,after,kind", [(1, 0, "regression_proof"), (0, 0, "invariant_guard"), (0, 1, "failed")]
)
def test_differential(tmp_path, monkeypatch, before, after, kind):
    monkeypatch.chdir(tmp_path)

    def git(*args):
        cli.subprocess.run(["git", *args], check=True)

    git("init", "-q")
    module = tmp_path / "calc.py"
    module.write_text(f"VALUE = {before}\n", encoding="utf8")
    git("add", "calc.py")
    git("-c", "user.name=test", "-c", "user.email=test@example.org", "commit", "-qm", "base")
    module.write_text(f"VALUE = {after}\n# changed\n", encoding="utf8")
    git("add", "calc.py")
    answer = json.dumps({**GOOD, "citations": ["E1"]})
    source = "import calc\n\ndef test_change():\n    assert calc.VALUE == 0\n"
    replies = [(answer, {"total_tokens": 10}, 0)] * 5 + [(source, {"total_tokens": 20}, 0)]
    with patch.object(cli, "turn", side_effect=replies) as model:
        code = cli.main(
            [
                "--topic",
                "check",
                "--diff",
                "staged",
                "--isolate",
                "--gen-test",
                "--write-test",
                "output.py",
                "--out-dir",
                str(tmp_path),
            ]
        )
    prompt = model.call_args.args[0]
    assert len(prompt) == 2
    assert "calc" in prompt[-1]["content"]
    assert "NEW/ADDED calc.py:" in prompt[-1]["content"]
    assert code == after
    result = saved(tmp_path)["candidate_test"]
    assert (result["before_pytest"], result["pytest"], result["classification"]) == (
        before,
        after,
        kind,
    )
    assert result["isolated"]
    assert (tmp_path / "output.py").exists() == (after == 0)


@pytest.mark.parametrize("held", [True, False])
def test_consensus_reviewer_sarif(tmp_path, monkeypatch, held):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".pingpong.toml").write_text(
        'reviewer_base_url = "http://localhost:9999"\nreviewer_model = "peer"\n'
        'seeds = [42,7,99]\nbanned_patterns = ["return new"]\n',
        encoding="utf8",
    )

    def reply(messages, args, final):
        assert len(messages) in (2, 4, 6, 8, 10)
        assert (args.model, args.base_url) == (
            ("peer", "http://localhost:9999") if final else ("local", cli.BASE)
        )
        verdict = "HOLD" if args.seed == 7 and held else "PASS"
        ids = {42: ["E2"], 7: ["E1", "E2"], 99: ["E3"]}[args.seed]
        return json.dumps({**GOOD, "verdict": verdict, "citations": ids}), {"total_tokens": 7}, 0

    with (
        patch.object(cli, "turn", side_effect=reply) as model,
        patch.object(cli, "read_patch", return_value=PATCH),
    ):
        code = cli.main(
            [
                "--topic",
                "test",
                "--out-dir",
                str(tmp_path),
                "--diff",
                "staged",
                "--sarif",
                "out/a.sarif",
            ]
        )
    assert code == 1  # policy vetoes even unanimous PASS
    assert model.call_count == 15
    row = saved(tmp_path)
    assert row["verdict"] == ("HOLD" if held else "PASS")
    consensus = row["consensus"]
    assert consensus["verdict_counts"] == {"PASS": 3 - int(held), "HOLD": int(held)}
    assert consensus["agreement_ratio"] == pytest.approx((3 - int(held)) / 3)
    assert consensus["citation_jaccard"] == pytest.approx(1 / 6)
    assert [p["citation_jaccard"] for p in consensus["pairwise"]] == [0.5, 0, 0]
    data = json.loads((tmp_path / "out/a.sarif").read_text(encoding="utf8"))
    assert data["version"] == "2.1.0"
    assert data["$schema"] == "https://json.schemastore.org/sarif-2.1.0.json"
    results = data["runs"][0]["results"]
    assert [r["ruleId"] for r in results] == ["PPG-POLICY-001"] + (
        ["PPG-REVIEW-HOLD"] if held else []
    )
    assert results[0]["level"] == "error"
    for r in results:
        loc = r["locations"][0]["physicalLocation"]
        assert loc == {"artifactLocation": {"uri": "src/pkg/auth.py"}, "region": {"startLine": 8}}


@pytest.mark.parametrize("verdict,code", [("PASS", 0), ("HOLD", 1), ("BAD", 2)])
def test_seed_veto_and_errors(tmp_path, verdict, code):
    def reply(messages, args, final):
        assert args.model == ("judge" if final else "local")
        return (
            json.dumps({**GOOD, "verdict": verdict if args.seed == 2 else "PASS"}),
            {"total_tokens": 5},
            0,
        )

    with patch.object(cli, "turn", side_effect=reply) as model:
        result = cli.main(
            [
                "--topic",
                "test",
                "--out-dir",
                str(tmp_path),
                "--seeds",
                "1",
                "2",
                "3",
                "--reviewer-model",
                "judge",
                "--sarif",
                str(tmp_path / "result.sarif"),
            ]
        )
    assert result == code
    assert model.call_count == (10 if code == 2 else 15)
    if code != 2:
        assert saved(tmp_path)["consensus"]["citation_jaccard"] == 1
        results = json.loads((tmp_path / "result.sarif").read_text())["runs"][0]["results"]
        if code == 1:
            assert results[0]["locations"][0]["physicalLocation"] == {
                "artifactLocation": {"uri": "review"},
                "region": {"startLine": 1},
            }
        else:
            assert not results


def test_seed_options(tmp_path):
    with patch.object(cli, "turn") as model:
        for args in (["--seeds", "42", "42"], ["--reviewer-base-url", "file:///tmp/x"]):
            assert cli.main(["--topic", "bad", "--out-dir", str(tmp_path), *args]) == 2
        model.assert_not_called()
    config = tmp_path / "policy.toml"
    for invalid in ("[]", "[true]", '"wrong"'):
        config.write_text(f"seeds = {invalid}", encoding="utf8")
        with pytest.raises(ValueError):
            cli.load_policy(str(config))


def _rpc(*requests):
    out = io.StringIO()
    data = "".join(
        (r if isinstance(r, str) else json.dumps({"jsonrpc": "2.0", **r})) + "\n" for r in requests
    )
    assert cli.serve_mcp_stdio(io.StringIO(data), out) == 0
    return [json.loads(line) for line in out.getvalue().splitlines()]


def _tool(name, **args):
    return {"id": name, "method": "tools/call", "params": {"name": name, "arguments": args}}


def test_mcp_stdio_roundtrip(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    folder = str(tmp_path / "reviews")
    held = json.dumps({**GOOD, "verdict": "HOLD"})
    with patch.object(cli, "turn", return_value=(held, {"total_tokens": 20}, 0)):
        init, listing, review, history = _rpc(
            {"id": 0, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
            {"method": "notifications/initialized"},
            {"id": 1, "method": "tools/list"},
            _tool("pingpong_review", topic="test", gate=False, isolate=False, out_dir=folder),
            _tool("pingpong_history", out_dir=folder),
        )
    assert init["result"]["protocolVersion"] == "2024-11-05"
    assert init["result"]["serverInfo"]["version"] == "0.4.0"
    assert {tool["name"] for tool in listing["result"]["tools"]} == {
        "pingpong_review",
        "pingpong_history",
        "pingpong_show",
        "pingpong_ledger",
    }
    assert not review["result"]["isError"]
    data = json.loads(review["result"]["content"][0]["text"])
    assert data["exit_code"] == 1
    rows = json.loads(history["result"]["content"][0]["text"])
    assert rows[0]["id"] == data["review_id"]
    (show,) = _rpc(_tool("pingpong_show", review_id=rows[0]["id"], out_dir=folder))
    assert json.loads(show["result"]["content"][0]["text"])["report"]["verdict"] == "HOLD"
    assert not capsys.readouterr().out


def test_mcp_errors_and_dispatch(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    parsed, invalid, method, bad, unknown, missing, ping = _rpc(
        "{",
        {},
        {"method": "unavailable", "id": 1},
        _tool("pingpong_review", topic="test", diff="staged", path=["x.py", "--mcp"]),
        _tool("unknown"),
        _tool("pingpong_show", review_id="missing"),
        {"id": 2, "method": "ping"},
    )
    assert [r["error"]["code"] for r in [parsed, invalid, method, bad, unknown]] == [
        -32700,
        -32600,
        -32601,
        -32602,
        -32602,
    ]
    assert missing["result"]["isError"]
    assert ping["result"] == {}
    with patch.object(cli, "serve_mcp_stdio", return_value=0) as serve:
        assert cli.main(["--mcp"]) == 0
        serve.assert_called_once()
        for mode in (["--history"], ["--show", "missing"], ["--ledger-list"], ["--ledger-audit"]):
            with pytest.raises(SystemExit):
                cli.main(["--mcp", *mode])


def test_routing_is_confined_to_turn_five(tmp_path):
    calls = []
    reviewer = "https://reviewer.example.org"

    def respond(url, path, **data):
        calls.append((url, path))
        if path == "/apply-template":
            return {"prompt": "test"}
        if path == "/tokenize":
            return {"tokens": [1, 2]}
        assert data["model"] == ("peer" if url == reviewer else "local")
        source = "def test_example():\n    assert True"
        content = source if len(data["messages"]) == 12 else json.dumps(GOOD)
        return {
            "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
            "usage": {"total_tokens": 20},
        }

    with patch.object(cli, "request_url", side_effect=respond):
        assert (
            cli.main(
                [
                    "--topic",
                    "route",
                    "--seeds",
                    "8",
                    "9",
                    "--reviewer-base-url",
                    reviewer,
                    "--reviewer-model",
                    "peer",
                    "--gen-test",
                    "--out-dir",
                    str(tmp_path),
                ]
            )
            == 0
        )
    expected = ([cli.BASE] * 4 + [reviewer]) * 2 + [cli.BASE]
    assert calls == [
        (base, path)
        for base in expected
        for path in ("/apply-template", "/tokenize", "/v1/chat/completions")
    ]


def test_mcp_review_with_file_and_policy(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "demo.py").write_text("def f(): pass", encoding="utf8")
    response = json.dumps({**GOOD, "citations": ["E1"]})
    with patch.object(cli, "turn", return_value=(response, {"total_tokens": 42}, 0)):
        (result,) = _rpc(_tool("pingpong_review", topic="check", evidence="demo.py"))
    citation = json.loads(result["result"]["content"][0]["text"])["review"]["citations"][0]
    assert citation["path"] == "demo.py"
    assert citation["side"] == "file"
