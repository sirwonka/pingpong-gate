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
        patch.object(cli, "turn", return_value=(json.dumps(GOOD), {"total_tokens": 12}, 0)) as turn,
        patch.object(cli.subprocess, "run") as run,
    ):
        run.return_value.returncode = status
        assert cli.main(["--topic", "test", "--out-dir", str(tmp_path), "--gate"]) == code
        assert turn.call_count == 5
        assert len(next(tmp_path.glob("*/events.jsonl")).read_text().splitlines()) == 8


@pytest.mark.parametrize("bad", ["{}", "null", "PASS", json.dumps(dict(GOOD, test=""))])
def test_invalid(bad):
    with pytest.raises(ValueError):
        cli.validate(bad)


def test_preflight(tmp_path):
    with patch.object(cli, "request", side_effect=[{"prompt": "p"}, {"tokens": [1] * 100}]) as req:
        assert cli.main(["--topic", "test", "--out-dir", str(tmp_path), "--ctx-limit", "710"]) == 2
        assert req.call_count == 2


def test_truncated(tmp_path):
    with patch.object(
        cli,
        "request",
        side_effect=[
            {"prompt": "p"},
            {"tokens": [1]},
            {"choices": [{"finish_reason": "length", "message": {"content": "partial"}}]},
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
        assert cli.main([*opts, "--topic", "check", "--diff", "staged"]) == (2 if drift else 0)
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
    with patch.object(cli, "turn", return_value=(json.dumps(GOOD), {"total_tokens": 20}, 0)):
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
        cli.validate(json.dumps({**GOOD, "citations": [{"id": "E1", "line": 999}]}), refs)


def test_annotated_line_includes_path_and_number():
    annotated, refs = cli.annotate(PATCH)
    assert "[E1 | OLD/DELETED demo file:11] --- old" in annotated
    assert "[E2 | NEW/ADDED demo file:11] +++ new" in annotated
    assert refs["E2"]["line"] == 11


def test_openai_404_fallback_and_non_404_error(tmp_path):
    import urllib.error

    err_404 = urllib.error.HTTPError(
        "http://127.0.0.1:8080/apply-template", 404, "Not Found", {}, None
    )
    completion = {
        "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
        "usage": {"total_tokens": 25},
    }
    ns = type(
        "Args",
        (),
        {
            "base_url": cli.BASE,
            "think": False,
            "model": "m",
            "temp": 0.2,
            "max_tokens": 50,
            "ctx_limit": 500,
            "seed": 1,
        },
    )()
    with patch.object(cli, "request", side_effect=[err_404, completion]):
        ans, usage, _ = cli.turn([{"role": "user", "content": "hi"}], ns, False)
        assert ans == "ok"
        assert usage["total_tokens"] == 25

    # Exceeding budget under fallback estimation still raises ValueError
    ns_tight = type(
        "Args",
        (),
        {
            "base_url": cli.BASE,
            "think": False,
            "model": "m",
            "temp": 0.2,
            "max_tokens": 50,
            "ctx_limit": 90,
            "seed": 1,
        },
    )()
    with patch.object(cli, "request", side_effect=err_404):
        with pytest.raises(ValueError, match="context budget"):
            cli.turn([{"role": "user", "content": "x" * 300}], ns_tight, False)

    # 400 error must still fail closed
    err_400 = urllib.error.HTTPError(
        "http://127.0.0.1:8080/apply-template", 400, "Bad Request", {}, None
    )
    with patch.object(cli, "request", side_effect=err_400):
        with pytest.raises(urllib.error.HTTPError):
            cli.turn([{"role": "user", "content": "hi"}], ns, False)


@pytest.mark.parametrize("bad_url", ["file:///etc/passwd", "ftp://example.com", "not-a-url"])
def test_base_url_validation_rejects_bad_schemes(bad_url):
    with pytest.raises(ValueError, match="unsupported base URL"):
        cli.validate_base_url(bad_url)
    assert cli.main(["--topic", "test", "--base-url", bad_url]) == 2


def test_toml_policy_loading_and_banned_patterns(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".pingpong.toml").write_text(
        'min_citations = 2\nmax_tokens = 400\nbanned_patterns = ["eval\\\\("]\n',
        encoding="utf8",
    )
    policy = cli.load_policy()
    assert policy["min_citations"] == 2
    assert policy["max_tokens"] == 400

    # Unknown policy key fails closed
    bad_cfg = tmp_path / "bad.toml"
    bad_cfg.write_text("unknown_flag = true\n", encoding="utf8")
    with pytest.raises(ValueError, match="unknown policy key"):
        cli.load_policy(str(bad_cfg))

    # Banned pattern in diff forces exit 1 even if model returns PASS with 2 citations
    src = tmp_path / "app.py"
    src.write_text("x = 1\ny = eval('1+1')\n", encoding="utf8")
    resp_one_cit = json.dumps({**GOOD, "citations": ["E1"]})
    resp_two_cits = json.dumps({**GOOD, "citations": ["E1", "E2"]})

    with patch.object(cli, "turn", return_value=(resp_one_cit, {"total_tokens": 15}, 0)):
        # Fails min_citations = 2 -> exit 2
        assert (
            cli.main(
                ["--topic", "policy", "--evidence", str(src), "--out-dir", str(tmp_path / "s1")]
            )
            == 2
        )

    with patch.object(cli, "turn", return_value=(resp_two_cits, {"total_tokens": 15}, 0)):
        # Has 2 citations, but matches banned_patterns -> exit 1
        assert (
            cli.main(
                ["--topic", "policy", "--evidence", str(src), "--out-dir", str(tmp_path / "s2")]
            )
            == 1
        )


def test_path_scoped_diff(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cli.subprocess.run(["git", "init", "-q"], check=True)
    cli.subprocess.run(["git", "config", "user.name", "t"], check=True)
    cli.subprocess.run(["git", "config", "user.email", "t@t.local"], check=True)
    (tmp_path / "a.py").write_text("a = 1\n", encoding="utf8")
    (tmp_path / "b.md").write_text("doc\n", encoding="utf8")
    cli.subprocess.run(["git", "add", "."], check=True)
    cli.subprocess.run(["git", "commit", "-q", "-m", "init"], check=True)

    (tmp_path / "a.py").write_text("a = 2\n", encoding="utf8")
    (tmp_path / "b.md").write_text("doc2\n", encoding="utf8")
    cli.subprocess.run(["git", "add", "."], check=True)

    scoped = cli.read_patch("staged", ["a.py"])
    assert "a.py" in scoped
    assert "b.md" not in scoped


def test_isolated_worktree_catches_broken_staged_despite_fixed_working(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cli.subprocess.run(["git", "init", "-q"], check=True)
    cli.subprocess.run(["git", "config", "user.name", "t"], check=True)
    cli.subprocess.run(["git", "config", "user.email", "t@t.local"], check=True)

    mod = tmp_path / "calc.py"
    tst = tmp_path / "test_calc.py"
    mod.write_text("def add(a, b):\n    return a + b\n", encoding="utf8")
    tst.write_text(
        "from calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n", encoding="utf8"
    )
    cli.subprocess.run(["git", "add", "."], check=True)
    cli.subprocess.run(["git", "commit", "-q", "-m", "init"], check=True)

    # Stage a broken change, then fix it ONLY in the working tree
    mod.write_text("def add(a, b):\n    return a - b\n", encoding="utf8")
    cli.subprocess.run(["git", "add", "calc.py"], check=True)
    mod.write_text("def add(a, b):\n    return a + b\n", encoding="utf8")

    resp = json.dumps({**GOOD, "citations": ["E1"]})
    with patch.object(cli, "turn", return_value=(resp, {"total_tokens": 20}, 0)):
        # --isolate must run pytest against HEAD + staged diff (broken!), returning exit 1
        rc = cli.main(
            [
                "--topic",
                "check staged",
                "--diff",
                "staged",
                "--gate",
                "--isolate",
                "--out-dir",
                str(tmp_path / "sessions"),
            ]
        )
        assert rc == 1
    # Working tree remains untouched
    assert "return a + b" in mod.read_text(encoding="utf8")


def test_validate_candidate_test_ast_and_gen_test_flow(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    valid = cli.validate_candidate_test("```python\ndef test_ok():\n    assert 1 + 1 == 2\n```")
    assert "def test_ok():" in valid

    for bad in [
        "def helper():\n    assert True\n",
        "def test_no_assert():\n    x = 1\n",
        "import socket\ndef test_net():\n    assert True\n",
        "def test_eval():\n    eval('1')\n    assert True\n",
        "def test_syntax(:\n    pass\n",
    ]:
        with pytest.raises((ValueError, SyntaxError)):
            cli.validate_candidate_test(bad)

    # End-to-end --gen-test --isolate --write-test in real repo
    cli.subprocess.run(["git", "init", "-q"], check=True)
    cli.subprocess.run(["git", "config", "user.name", "t"], check=True)
    cli.subprocess.run(["git", "config", "user.email", "t@t.local"], check=True)
    mod = tmp_path / "math_mod.py"
    mod.write_text("def mul(a, b):\n    return a * b\n", encoding="utf8")
    cli.subprocess.run(["git", "add", "math_mod.py"], check=True)
    cli.subprocess.run(["git", "commit", "-q", "-m", "init"], check=True)

    mod.write_text("def mul(a, b):\n    return a * b + 0\n", encoding="utf8")
    cli.subprocess.run(["git", "add", "math_mod.py"], check=True)

    resp_pass = json.dumps({**GOOD, "citations": ["E1"]})
    cand_src = "from math_mod import mul\n\ndef test_mul_zero():\n    assert mul(3, 0) == 0\n"
    side_effects = [(resp_pass, {"total_tokens": 20}, 0)] * 5 + [
        (cand_src, {"total_tokens": 30}, 0)
    ]
    out_test = tmp_path / "tests" / "test_generated.py"
    with patch.object(cli, "turn", side_effect=side_effects):
        rc = cli.main(
            [
                "--topic",
                "verify mul",
                "--diff",
                "staged",
                "--isolate",
                "--gen-test",
                "--write-test",
                str(out_test),
                "--out-dir",
                str(tmp_path / "sessions"),
            ]
        )
        assert rc == 0
    assert out_test.is_file()
    assert "test_mul_zero" in out_test.read_text(encoding="utf8")


@pytest.mark.parametrize(
    "flags",
    [["--isolate", "--gate"], ["--write-test", "out.py"], ["--gen-test", "--write-test", "out.py"]],
)
def test_require_execution_context(tmp_path, flags):
    with patch.object(cli, "run", return_value=0) as review:
        assert cli.main(["--topic", "audit", "--out-dir", str(tmp_path), *flags]) == 2
        review.assert_not_called()


def test_preserve_infrastructure_failure(tmp_path):
    turns = [(json.dumps(GOOD), {"total_tokens": 5}, 0)] * 5 + [
        ("def test_demo():\n    assert 1 == 1\n", {"total_tokens": 5}, 0)
    ]
    with (
        patch.object(cli, "turn", side_effect=turns),
        patch.object(cli.subprocess, "run") as suite,
        patch.object(cli, "_run_candidate_pytest", return_value=1),
    ):
        suite.return_value.returncode = 5
        assert (
            cli.main(["--topic", "audit", "--out-dir", str(tmp_path), "--gate", "--gen-test"]) == 2
        )


def test_policy_isolation_can_be_disabled_for_topic(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".pingpong.toml").write_text("isolate = true\n", encoding="utf8")
    args = ["--topic", "audit"]
    with patch.object(cli, "turn", return_value=(json.dumps(GOOD), {"total_tokens": 5}, 0)) as turn:
        assert cli.main(args) == 2
        assert "--isolate requires --diff" in capsys.readouterr().err
        turn.assert_not_called()
        assert cli.main([*args, "--no-isolate"]) == 0
        assert turn.call_count == 5
