import io
import json
import tomllib
from pathlib import Path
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
    assert init["result"]["serverInfo"]["version"] == "0.4.1"
    tools = listing["result"]["tools"]
    assert {tool["name"] for tool in tools} == {
        "pingpong_review",
        "pingpong_history",
        "pingpong_show",
        "pingpong_ledger",
        "pingpong_ledger_list",
        "pingpong_ledger_audit",
        "pingpong_ledger_record",
    }
    expected_hints = ("readOnlyHint", "destructiveHint", "idempotentHint", "openWorldHint")
    read_only_names = {
        "pingpong_history",
        "pingpong_show",
        "pingpong_ledger_list",
        "pingpong_ledger_audit",
    }
    for tool in tools:
        ann = tool["annotations"]
        for hint in expected_hints:
            assert hint in ann and type(ann[hint]) is bool
        assert ann["readOnlyHint"] is (tool["name"] in read_only_names)
        assert ann["destructiveHint"] is (tool["name"] not in read_only_names)
        assert ann["idempotentHint"] is ann["readOnlyHint"]
        assert isinstance(tool["description"], str) and tool["description"].strip()
        schema = tool["inputSchema"]
        assert schema["additionalProperties"] is False
        if "claim" in schema["properties"]:
            claim = schema["properties"]["claim"]
            assert claim["additionalProperties"] is False
            assert set(claim["properties"]) == cli.CLAIM_KEYS
        assert ann["openWorldHint"] is (tool["name"] == "pingpong_review")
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
    assert [r["error"]["code"] for r in [parsed, invalid, method, unknown]] == [
        -32700,
        -32600,
        -32601,
        -32602,
    ]
    assert bad["result"]["isError"]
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


def test_mcp_ids_notifications_and_frame_recovery(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ignored = _tool(
        "pingpong_ledger_record",
        claim={"claim_id": "test", "statement": "Sample claim", "status": "assumed"},
    )
    del ignored["id"]
    valid = json.dumps({"jsonrpc": "2.0", "method": "ping", "id": 42})
    malformed = [
        *({"id": rid, "method": "ping"} for rid in (True, False, None, 1.0, {}, [])),
        {"method": "notifications/initialized", "id": None},
        '{"jsonrpc":"2.0","method":"ping","id":1,"id":2}',
        *(
            '{"jsonrpc":"2.0","id":1,"method":"ping","params":{"bad":' + n + "}}"
            for n in ["NaN", "Infinity", "-Infinity", "1e999"]
        ),
        "[" * 20000 + "]" * 20000,
        " " * 131075 + valid,
    ]
    replies = _rpc(
        ignored,
        {"method": "notifications/initialized"},
        *malformed,
        valid.ljust(65536),
        {"method": "ping", "id": ""},
    )
    assert not (tmp_path / "sessions").exists()
    assert len(replies) == len(malformed) + 2
    for reply in replies[:-2]:
        assert reply["error"]["code"] == -32600 and reply.get("id") is None
    assert replies[-2:] == [{"jsonrpc": "2.0", "id": value, "result": {}} for value in (42, "")]


def test_mcp_version_negotiation_and_call_errors(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    versions = ["2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25", "unsupported"]
    replies = _rpc(
        *(
            {"method": "initialize", "params": {"protocolVersion": v}, "id": i}
            for i, v in enumerate(versions)
        ),
        {"method": "tools/call", "id": 12, "params": {"name": "pingpong_history", "arguments": []}},
        {"method": "tools/call", "id": 13, "params": {"name": "pingpong_history", "extra": True}},
        _tool("pingpong_history", extra=True),
        _tool("pingpong_review", topic="check", gate=1),
        _tool("pingpong_review", topic="check", diff="invalid"),
    )
    assert [reply["result"]["protocolVersion"] for reply in replies[:5]] == [
        *versions[:-1],
        "2025-11-25",
    ]
    assert all(reply["error"]["code"] == -32602 for reply in replies[5:7])
    assert all(reply["result"]["isError"] for reply in replies[7:])
    assert not (tmp_path / "sessions").exists()


def test_mcp_read_tools_do_not_create_or_migrate_storage(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    reads = [
        _tool("pingpong_history"),
        _tool("pingpong_ledger_list"),
        _tool("pingpong_ledger_audit"),
        _tool("pingpong_show", review_id="missing"),
    ]
    folder = tmp_path / "sessions"
    results = _rpc(*reads)
    assert not folder.exists()
    assert [r["result"]["isError"] for r in results] == [False, False, False, True]
    folder.mkdir()
    path = folder / "reviews.sqlite3"
    db = cli.sqlite3.connect(path)
    try:
        db.execute("CREATE TABLE reviews(id,created,topic,source,state,code,pytest)")
    finally:
        db.close()
    before = path.read_bytes()
    with patch.object(cli.sqlite3, "connect", wraps=cli.sqlite3.connect) as connect:
        assert _rpc(*reads) == results
        assert all(call.args[0].endswith("?mode=ro") for call in connect.call_args_list)
    assert path.read_bytes() == before


def test_mcp_workspace_paths_and_link_chains(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    outside = tmp_path / "outside"
    outside.mkdir()
    target = outside / "demo.py"
    target.write_text("x = 1\n", encoding="utf8")
    (workspace / "ancestor").symlink_to(outside, target_is_directory=True)
    (workspace / "linked.py").symlink_to(target)
    sessions = workspace / "sessions"
    sessions.mkdir()
    (sessions / "reviews.sqlite3-journal").symlink_to(target)
    with patch.object(cli, "turn") as turn:
        replies = _rpc(
            *(
                _tool("pingpong_review", topic="check", evidence=p, out_dir="safe")
                for p in (
                    "../outside/demo.py",
                    str(target),
                    "ancestor/demo.py",
                    "linked.py",
                    "ancestor/../demo.py",
                    ".git/config",
                    ".env.test",
                )
            ),
            _tool(
                "pingpong_review", topic="check", diff="staged", path=":(top)file", out_dir="safe"
            ),
            _tool("pingpong_history", out_dir="ancestor/output"),
            _tool("pingpong_history", out_dir=str(outside)),
            _tool("pingpong_history"),
        )
        turn.assert_not_called()
    assert all(reply["result"]["isError"] is True for reply in replies)
    assert all(str(outside) not in str(reply) for reply in replies)
    assert not (workspace / "safe").exists()
    assert not (sessions / "reviews.sqlite3").exists()


def _serve_request(request, *options):
    stdin = io.StringIO(json.dumps({"jsonrpc": "2.0", **request}) + "\n")
    stdout = io.StringIO()
    with patch("sys.stdin", stdin), patch("sys.stdout", stdout):
        assert cli.main(["--mcp", *options]) == 0
    return json.loads(stdout.getvalue())["result"]


def test_mcp_requires_operator_approval_for_subprocesses(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SYNTHETIC_PRIVATE_MARKER", "redacted")
    monkeypatch.setenv("PYTHONPATH", "untrusted")
    req = _tool("pingpong_review", topic="check", gate=True)
    with (
        patch.object(cli, "turn", return_value=(json.dumps(GOOD), {"total_tokens": 12}, 0)),
        patch.object(cli.subprocess, "run") as run,
    ):
        assert _serve_request(req)["isError"]
        assert _serve_request(_tool("pingpong_review", topic="check", allow_test_execution=True))[
            "isError"
        ]
        run.assert_not_called()
        run.return_value.returncode = 0
        assert not _serve_request(req, "--allow-test-execution")["isError"]
        kwargs = run.call_args.kwargs
        assert kwargs["capture_output"] and kwargs["stdin"] == cli.subprocess.DEVNULL
        assert set(kwargs["env"]) <= {
            *cli.STRICT_ENV_ALLOWLIST,
            "PYTHONUTF8",
            "PYTHONNOUSERSITE",
            "GIT_TERMINAL_PROMPT",
        }
        assert "PYTHONPATH" not in kwargs["env"] and "SYNTHETIC_PRIVATE_MARKER" not in kwargs["env"]
        assert not cli._MCP_REQUEST.get()


def test_mcp_operator_policy_and_git_root(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    policy = workspace / ".pingpong.toml"
    policy.write_text('base_url = "http://127.0.0.1:8080"\n', encoding="utf8")
    assert cli.main(["--mcp"]) == 2
    assert not _serve_request(_tool("pingpong_history"), "--config", policy.name)["isError"]
    policy.write_text("gen_test = true\nisolate = true\n", encoding="utf8")
    request = _tool("pingpong_review", topic="check", diff="working")
    assert "requires" in _serve_request(request)["content"][0]["text"]
    policy.write_text("", encoding="utf8")
    with patch.object(cli.subprocess, "run") as run:
        run.return_value.stdout = str(tmp_path)
        assert _serve_request(request)["isError"]
        run.assert_called_once()
        assert run.call_args.kwargs["stdin"] == cli.subprocess.DEVNULL
    assert _serve_request(_tool("pingpong_history", out_dir="other"), "--out-dir", "fixed")[
        "isError"
    ]
    assert not _serve_request(_tool("pingpong_history", out_dir="fixed/app"), "--out-dir", "fixed")[
        "isError"
    ]


def test_registry_starts_packaged_server() -> None:
    root = Path(__file__).parent
    config = tomllib.loads((root / "pyproject.toml").read_text("utf-8"))
    project = config["project"]
    manifest = json.loads((root / "server.json").read_bytes())
    (package,) = manifest["packages"]
    assert package["identifier"] == project["name"] == "pingpong-gate"
    assert package["identifier"] in project["scripts"]
    assert package["transport"] == {"type": "stdio"}
    assert package["packageArguments"] == [{"type": "positional", "value": "--mcp"}]
    assert manifest["version"] == project["version"] == package["version"]
    assert f"mcp-name: {manifest['name']}" in (root / "README.md").read_text("utf-8")
    skill = (root / "skills" / "pingpong-gate" / "SKILL.md").read_text("utf-8")
    assert f'version: "{project["version"]}"' in skill.split("---", 2)[1]
    assert project["dependencies"] == []
    assert config["tool"]["hatch"]["build"]["targets"]["wheel"]["only-include"] == [
        "pingpong_cli.py"
    ]
