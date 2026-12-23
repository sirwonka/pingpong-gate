import io
import json
import sqlite3
from contextlib import closing
from itertools import combinations, product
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


def _rpc(*requests):
    out = io.StringIO()
    data = "".join(
        (r if isinstance(r, str) else json.dumps({"jsonrpc": "2.0", **r})) + "\n" for r in requests
    )
    assert cli.serve_mcp_stdio(io.StringIO(data), out) == 0
    return [json.loads(line) for line in out.getvalue().splitlines()]


def _tool(name, **args):
    return {"id": name, "method": "tools/call", "params": {"name": name, "arguments": args}}


def _claim(cid="A", status="established", **fields):
    data = {"claim_id": cid, "status": status, "statement": "A testable claim.", **fields}
    return cli.parse_claim_payload(json.dumps(data))


def test_dpll_matches_truth_table_and_handles_deep_branching():
    clauses = [frozenset(c) for c in ([], [1], [-1], [1, -1], [1, 2], [-1, 2], [1, -2], [-1, -2])]
    for size in range(len(clauses) + 1):
        for cnf in combinations(clauses, size):
            models = [
                {1: a, 2: b}
                for a, b in product([True, False], repeat=2)
                if all(any({1: a, 2: b}[abs(lit)] == (lit > 0) for lit in cl) for cl in cnf)
            ]
            solution = cli._dpll_solve(list(cnf))
            if models:
                assert solution is not None
                assert any(solution.items() <= model.items() for model in models)
            else:
                assert solution is None

    deep = [[f"x{i}", f"y{i}"] for i in range(1050)]
    assert cli.audit_ledger_presheaf([_claim(clauses=deep)])["has_global_section"]


def test_empty_passive_and_single_claim_audits():
    contradiction = [["x"], ["-x"]]
    passive = _claim(status="unresolved", clauses=contradiction)
    for claims in ([], [passive]):
        audit = cli.audit_ledger_presheaf(claims)
        assert audit["active_claim_count"] == 0 and audit["total_claim_count"] == len(claims)
        assert audit["has_global_section"] and audit["witness"] == {}
        assert audit["minimal_unsatisfiable_cores"] == []

    tautology = _claim("T", clauses=[["x", "-x"]])
    assert cli._compile_claims_cnf([tautology], [])[0] == {"T": []}
    assert cli.audit_ledger_presheaf([tautology])["has_global_section"]
    bad = _claim(clauses=contradiction)
    audit = cli.audit_ledger_presheaf([bad, tautology])
    assert audit["individual_conflicts"] == ["A"] and audit["pairwise_conflicts"] == []
    assert audit["minimal_unsatisfiable_cores"] == [{"claims": ["A"], "order": 1}]
    assert not audit["has_global_section"] and audit["witness"] is None


@pytest.mark.parametrize("count", [14, 15, 19])
def test_mixed_conflicts_are_minimal_and_pairs_do_not_consume_search_budget(count):
    ids = [f"a{i}" for i in range(count)]
    claims = [_claim(cid, assumptions=[cid]) for cid in ids]
    pairs = [ids[i : i + 2] for i in range(3, count - 1, 2)] if count == 19 else [ids[3:5]]
    exclusions = [ids[:3], *pairs]
    for ordered in (claims, claims[::-1]):
        audit = cli.audit_ledger_presheaf(ordered, exclusions)
        cores = audit["minimal_unsatisfiable_cores"]
        assert len(cores) == len(exclusions)
        assert {frozenset(c["claims"]) for c in cores} == set(map(frozenset, exclusions))
        for core in cores:
            members = [c for c in claims if c["claim_id"] in core["claims"]]
            assert core["order"] == len(members)
            assert not cli.audit_ledger_presheaf(members, exclusions)["has_global_section"]
            for sub in combinations(members, len(members) - 1):
                assert cli.audit_ledger_presheaf(list(sub), exclusions)["has_global_section"]


def test_pair_member_can_belong_to_a_different_higher_order_core():
    claims = [_claim(str(i), assumptions=[str(i)]) for i in range(15)]
    for shared in ("0", "1"):
        exclusions = [["0", "1"], [shared, "2", "3"]]
        cores = cli.audit_ledger_presheaf(claims, exclusions)["minimal_unsatisfiable_cores"]
        assert [c["claims"] for c in cores] == exclusions


@pytest.mark.parametrize("blocked", sorted(cli.BLOCKED_LEDGER_STATUSES))
@pytest.mark.parametrize("passive", sorted(cli.PASSIVE_LEDGER_STATUSES))
def test_ratchet_survives_status_hops_and_evidence_deletion(tmp_path, capsys, blocked, passive):
    def record(status, **kwargs):
        payload = json.dumps(_claim(status=status, **kwargs))
        code = cli.main(["--out-dir", str(tmp_path), "--ledger-record", payload])
        result = json.loads(capsys.readouterr().out)
        assert code == result["exit_code"] == int(not result["recorded"])
        return result["resurrection_violation"]

    assert record("established", evidence=["old"]) is None
    assert record(blocked, assumptions=["x"], evidence=["E1"]) is None
    assert record("established", evidence=["old"])["prior_status"] == blocked
    assert record(passive) is None
    for state in cli.ACTIVE_LEDGER_STATUSES:
        assert record(state, evidence=["E1"])["prior_status"] == blocked
    assert cli.main(["--out-dir", str(tmp_path), "--ledger-list"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == passive
    if blocked == "argument_invalidated":
        assert record("refuted") is None
        same = record("assumed", assumptions=["x"], evidence=["E2"])
        assert same["prior_status"] == blocked
    # Evidence collected during the investigation is fresh relative to the block.
    assert record(passive, evidence=["E2"]) is None
    assert record("assumed", assumptions=["y"], evidence=["E1"])["prior_status"] == blocked
    assert record("established", assumptions=["y"], evidence=["E2"]) is None
    assert record("unresolved") is None
    assert record("assumed", assumptions=["y"], evidence=["E2"]) is None
    assert record("refuted") is None
    assert record(passive, evidence=["E3"]) is None
    assert record("refuted") is None
    assert record("established", evidence=["E3"])["prior_status"] == "refuted"


def test_equivalent_clause_edits_do_not_repair_an_invalidated_argument():
    blocked = _claim(status="argument_invalidated", clauses=[["x"], ["-y"], ["p", "q"]])
    for fields in (
        {"clauses": [["q", "p"], ["x"], ["-y"]]},
        {"clauses": [*blocked["clauses"], ["z", "-z"]]},
        {"assumptions": ["x"], "forbids": ["y"], "clauses": [["p", "q"]]},
    ):
        assert cli.check_resurrection(blocked, _claim(evidence=["E2"], **fields))


def test_legacy_claim_seeds_ratchet_and_failed_write_rolls_back():
    with closing(sqlite3.connect(":memory:")) as db:
        db.row_factory = sqlite3.Row
        cli.init_ledger_schema(db)
        with db:
            db.execute(
                """INSERT INTO ledger_claims(claim_id, status, statement, evidence)
                   VALUES('A', 'refuted', 'Legacy claim.', '["E1"]')"""
            )
        assert cli.record_ledger_claim(db, _claim(status="unresolved"))[0] == 0
        retry = _claim(evidence=["E1"])
        assert cli.record_ledger_claim(db, retry)[1]["recorded"] is False
        db.execute(
            """CREATE TEMP TRIGGER reject_update BEFORE UPDATE ON ledger_claims
               BEGIN SELECT RAISE(ABORT, 'write failed'); END"""
        )
        repaired = _claim(evidence=["E2"])
        with pytest.raises(sqlite3.IntegrityError, match="write failed"):
            cli.record_ledger_claim(db, repaired)
        db.execute("DROP TRIGGER reject_update")
        assert cli.load_ledger_claims(db)[0]["status"] == "unresolved"
        assert cli.record_ledger_claim(db, retry)[1]["recorded"] is False
        assert cli.record_ledger_claim(db, repaired)[1]["recorded"] is True


def test_claim_input_boundaries_and_exact_atoms(tmp_path):
    text = json.dumps(_claim())
    with pytest.raises(ValueError, match="duplicate"):
        cli.parse_claim_payload('{"status":"refuted",' + text[1:])
    # Different Python JSON decoders reach their nesting limits at different depths.
    with pytest.raises(ValueError):
        cli.parse_claim_payload("[" * 2000 + "]" * 2000)
    for key in ("assumptions", "forbids"):
        for bad in ("-x", "x\n"):
            with pytest.raises(ValueError, match="invalid"):
                _claim(**{key: [bad]})
    with pytest.raises(ValueError, match="invalid"):
        _claim("A\n")
    path = tmp_path / "claim.json"
    for size in (65536, 65537):
        data = text.ljust(size)
        path.write_text(data, encoding="utf8")
        for source in (data, f"@{path}"):
            if size == 65536:
                assert cli.parse_claim_payload(source) == _claim()
            else:
                with pytest.raises(ValueError, match="65536"):
                    cli.parse_claim_payload(source)
    path.write_bytes(text.ljust(65535).encode() + b"\r\n")
    with pytest.raises(ValueError, match="65536"):
        cli.parse_claim_payload(f"@{path}")


def test_overruled_pass_emits_ppg_candidate_fail_sarif(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def git(*args):
        cli.subprocess.run(["git", *args], check=True)

    git("init", "-q")
    module = tmp_path / "calc.py"
    module.write_text("VALUE = 1\n", encoding="utf8")
    git("add", "calc.py")
    git("-c", "user.name=test", "-c", "user.email=test@example.org", "commit", "-qm", "base")
    module.write_text("VALUE = 2\n", encoding="utf8")
    git("add", "calc.py")

    answer = json.dumps({**GOOD, "verdict": "PASS", "citations": ["E2"]})
    failing_cand = "import calc\n\ndef test_wrong():\n    assert calc.VALUE == 999\n"
    replies = [(answer, {"total_tokens": 10}, 0)] * 5 + [(failing_cand, {"total_tokens": 20}, 0)]
    sarif_path = tmp_path / "overruled.sarif"

    with patch.object(cli, "turn", side_effect=replies):
        code = cli.main(
            [
                "--topic",
                "verify candidate failure sarif",
                "--diff",
                "staged",
                "--isolate",
                "--gen-test",
                "--sarif",
                str(sarif_path),
                "--out-dir",
                str(tmp_path),
            ]
        )

    assert code == 1
    sarif = json.loads(sarif_path.read_text(encoding="utf8"))
    assert sarif["runs"][0]["tool"]["driver"]["semanticVersion"] == "0.4.1"
    results = sarif["runs"][0]["results"]
    assert [r["ruleId"] for r in results] == ["PPG-CANDIDATE-FAIL"]
    assert results[0]["level"] == "error"
    assert results[0]["locations"][0]["physicalLocation"] == {
        "artifactLocation": {"uri": "calc.py"},
        "region": {"startLine": 1},
    }


def test_resurrection_ratchet_refuted_and_argument_invalidated(tmp_path, capsys):
    opts = ["--out-dir", str(tmp_path)]
    sarif_path = tmp_path / "resurrect.sarif"

    refuted = {
        "claim_id": "CLM-1",
        "status": "refuted",
        "statement": "Random finite posets spontaneously yield 4D manifolds.",
        "assumptions": ["uniform_poset"],
        "evidence": ["E1"],
    }
    assert cli.main([*opts, "--ledger-record", json.dumps(refuted)]) == 0
    capsys.readouterr()

    # Attempt to reactivate refuted claim without new evidence -> blocked (exit 1), DB preserved
    retry_same = {**refuted, "status": "established"}
    assert (
        cli.main([*opts, "--ledger-record", json.dumps(retry_same), "--sarif", str(sarif_path)])
        == 1
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["recorded"] is False
    assert payload["resurrection_violation"]["prior_status"] == "refuted"
    sarif = json.loads(sarif_path.read_text(encoding="utf8"))
    assert [r["ruleId"] for r in sarif["runs"][0]["results"]] == ["PPG-LEDGER-RESURRECT"]

    # Verify DB kept status == refuted
    assert cli.main([*opts, "--ledger-list", "--status", "refuted"]) == 0
    listed = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [c["claim_id"] for c in listed] == ["CLM-1"]

    # Adding genuine new evidence unlocks reactivation
    retry_new_ev = {**retry_same, "evidence": ["E1", "E9"]}
    assert cli.main([*opts, "--ledger-record", json.dumps(retry_new_ev)]) == 0
    capsys.readouterr()

    # Now test argument_invalidated: requires BOTH new evidence AND updated assumptions/clauses
    inv = {
        "claim_id": "CLM-2",
        "status": "argument_invalidated",
        "statement": "Syntactic arity fixes domain cardinality.",
        "assumptions": ["binary_arity"],
        "evidence": ["E2"],
    }
    assert cli.main([*opts, "--ledger-record", json.dumps(inv)]) == 0
    capsys.readouterr()

    # New evidence alone with identical assumptions is still rejected
    only_ev = {**inv, "status": "conditionally_established", "evidence": ["E2", "E3"]}
    assert cli.main([*opts, "--ledger-record", json.dumps(only_ev)]) == 1
    capsys.readouterr()

    # Changed assumptions alone without new evidence is also rejected
    only_assump = {**inv, "status": "conditionally_established", "assumptions": ["bijection_axiom"]}
    assert cli.main([*opts, "--ledger-record", json.dumps(only_assump)]) == 1
    capsys.readouterr()

    # Both new evidence AND updated assumptions succeeds
    valid_upgrade = {
        **inv,
        "status": "conditionally_established",
        "assumptions": ["bijection_axiom"],
        "evidence": ["E2", "E3"],
    }
    assert cli.main([*opts, "--ledger-record", json.dumps(valid_upgrade)]) == 0
    capsys.readouterr()


def test_mobius_presheaf_3cycle_without_manual_exclusions(tmp_path, capsys):
    """Three claims over binary overlaps: every pair is SAT, global section is UNSAT (order 3)."""
    opts = ["--out-dir", str(tmp_path)]
    claims = [
        {
            "claim_id": "ADR-A",
            "status": "established",
            "statement": "Edge frame statefulness matches replay window statefulness.",
            "clauses": [
                ["-edge_stateful", "replay_stateful"],
                ["edge_stateful", "-replay_stateful"],
            ],
        },
        {
            "claim_id": "ADR-B",
            "status": "established",
            "statement": "Replay window statefulness matches key rotation statefulness.",
            "clauses": [["-replay_stateful", "key_stateful"], ["replay_stateful", "-key_stateful"]],
        },
        {
            "claim_id": "ADR-C",
            "status": "assumed",
            "statement": "Key rotation and edge frame statefulness must be opposite.",
            "clauses": [["-key_stateful", "-edge_stateful"], ["key_stateful", "edge_stateful"]],
        },
    ]

    assert cli.main([*opts, "--ledger-record", json.dumps(claims[0])]) == 0
    assert cli.main([*opts, "--ledger-record", json.dumps(claims[1])]) == 0
    capsys.readouterr()

    # Third claim closes the Cech 1-cocycle parity loop -> recorded, exit 1
    sarif_path = tmp_path / "conflict.sarif"
    assert (
        cli.main([*opts, "--ledger-record", json.dumps(claims[2]), "--sarif", str(sarif_path)]) == 1
    )
    rec = json.loads(capsys.readouterr().out)
    audit = rec["audit"]
    assert audit["individual_consistent"] is True
    assert audit["pairwise_consistent"] is True
    assert audit["has_global_section"] is False
    assert audit["minimal_unsatisfiable_cores"] == [
        {"claims": ["ADR-A", "ADR-B", "ADR-C"], "order": 3}
    ]
    sarif = json.loads(sarif_path.read_text(encoding="utf8"))
    assert [r["ruleId"] for r in sarif["runs"][0]["results"]] == ["PPG-LEDGER-CONFLICT"]

    # Demoting ADR-C to unresolved restores a valid global section
    demote = {**claims[2], "status": "unresolved"}
    assert cli.main([*opts, "--ledger-record", json.dumps(demote)]) == 0
    capsys.readouterr()
    assert cli.main([*opts, "--ledger-audit"]) == 0
    clean = json.loads(capsys.readouterr().out)["audit"]
    assert clean["has_global_section"] is True
    assert clean["witness"]["edge_stateful"] == clean["witness"]["key_stateful"]


def test_policy_exclusion_sets_and_review_ledger_gate(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".pingpong.toml").write_text(
        "ledger = true\n"
        'exclusion_sets = [["single_mtu_1200b", "mldsa87_auth", "stateless_inband_keys"]]\n',
        encoding="utf8",
    )
    for idx, atom in enumerate(
        ("single_mtu_1200b", "mldsa87_auth", "stateless_inband_keys"), start=1
    ):
        claim_file = tmp_path / f"c{idx}.json"
        claim_file.write_text(
            json.dumps(
                {
                    "claim_id": f"PQC-{idx}",
                    "status": "established",
                    "statement": f"Architectural requirement {atom} enabled.",
                    "assumptions": [atom],
                    "evidence": [f"E{idx}"],
                }
            ),
            encoding="utf8",
        )
        rc = cli.main(["--ledger-record", f"@{claim_file}", "--out-dir", str(tmp_path)])
        assert rc == (1 if idx == 3 else 0)

    # Running a review with ledger = true in .pingpong.toml injects compact ledger context
    # WITHOUT leaking ledger lines into Turn 6's _citation_windows, and vetoes PASS -> exit 1!
    (tmp_path / "app.py").write_text("VALUE = 1\n", encoding="utf8")
    seen_prompts = []

    def fake_turn(messages, args, final):
        seen_prompts.append(list(messages))
        if len(messages) == 2 and "TestAuthor:" in messages[-1]["content"]:
            return (
                "import app\n\ndef test_ok():\n    assert app.VALUE == 1\n",
                {"total_tokens": 12},
                0,
            )
        return json.dumps({**GOOD, "citations": ["E1"]}), {"total_tokens": 12}, 0

    sarif_path = tmp_path / "review_ledger.sarif"
    with patch.object(cli, "turn", side_effect=fake_turn):
        code = cli.main(
            [
                "--topic",
                "verify mtu budget",
                "--evidence",
                "app.py",
                "--gen-test",
                "--sarif",
                str(sarif_path),
                "--out-dir",
                str(tmp_path),
            ]
        )

    assert code == 1
    assert "[L:PQC-1 | established]" in seen_prompts[0][-1]["content"]
    # Turn 6 prompt must remain isolated from ledger prose
    assert "Ledger constraints" not in seen_prompts[-1][-1]["content"]
    sarif = json.loads(sarif_path.read_text(encoding="utf8"))
    assert [r["ruleId"] for r in sarif["runs"][0]["results"]] == ["PPG-LEDGER-CONFLICT"]


def test_large_ledger_linear_deletion_mus_and_fail_closed_validation(tmp_path):
    # >14 clean active claims exercises the polynomial linear-deletion MUS fallback
    claims = [
        {
            "claim_id": f"SAFE-{i:02d}",
            "status": "established",
            "statement": f"Independent invariant {i} holds.",
            "assumptions": [f"atom_{i:02d}"],
            "forbids": [],
            "clauses": [],
            "evidence": [],
        }
        for i in range(16)
    ]
    exclusions = [["atom_02", "atom_07", "atom_13"]]
    audit = cli.audit_ledger_presheaf(claims, exclusions)
    assert audit["pairwise_consistent"] is True
    assert audit["has_global_section"] is False
    assert audit["minimal_unsatisfiable_cores"] == [
        {"claims": ["SAFE-02", "SAFE-07", "SAFE-13"], "order": 3}
    ]

    # Malformed payloads fail closed with exit 2
    bad_inputs = [
        "{bad json",
        json.dumps({"claim_id": "X", "status": "unknown", "statement": "Valid length text."}),
        json.dumps({"claim_id": "-neg", "status": "assumed", "statement": "Valid length text."}),
        json.dumps(
            {
                "claim_id": "C1",
                "status": "assumed",
                "statement": "Valid length text.",
                "clauses": [[]],
            }
        ),
        json.dumps(
            {
                "claim_id": "C1",
                "status": "assumed",
                "statement": "Valid length text.",
                "extra_key": 1,
            }
        ),
    ]
    for bad in bad_inputs:
        assert cli.main([f"--ledger-record={bad}", "--out-dir", str(tmp_path)]) == 2


def test_mcp_ledger_roundtrip_and_isolation(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    folder = str(tmp_path / "mcp_ledger")
    c1 = {
        "claim_id": "M1",
        "status": "established",
        "statement": "Primary service requires token signature.",
        "assumptions": ["sig_required"],
        "evidence": ["E1"],
    }
    c2 = {
        "claim_id": "M2",
        "status": "assumed",
        "statement": "Legacy path forbids token signature.",
        "forbids": ["sig_required"],
        "evidence": ["E2"],
    }
    r1, r2, listed, audited, bad = _rpc(
        _tool("pingpong_ledger", action="record", claim=c1, out_dir=folder),
        _tool("pingpong_ledger", action="record", claim=c2, out_dir=folder),
        _tool("pingpong_ledger", action="list", status="established", out_dir=folder),
        _tool("pingpong_ledger", action="audit", out_dir=folder),
        _tool("pingpong_ledger", action="audit", status="established", out_dir=folder),
    )
    assert not r1["result"]["isError"]
    assert json.loads(r1["result"]["content"][0]["text"])["exit_code"] == 0
    assert not r2["result"]["isError"]
    assert json.loads(r2["result"]["content"][0]["text"])["exit_code"] == 1
    rows = json.loads(listed["result"]["content"][0]["text"])
    assert [r["claim_id"] for r in rows] == ["M1"]
    audit_data = json.loads(audited["result"]["content"][0]["text"])
    assert audit_data["exit_code"] == 1
    assert audit_data["audit"]["pairwise_conflicts"] == [["M1", "M2"]]
    assert bad["result"]["isError"] is True
    assert not capsys.readouterr().out


def test_mcp_ledger_rejects_bad_input_without_polluting_stdio(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    claim_file = tmp_path / "claim.json"
    claim_file.write_text(json.dumps(_claim("FILE")), encoding="utf8")

    def record(claim):
        return _tool("pingpong_ledger", action="record", claim=claim)

    invalid = [
        _tool("pingpong_ledger", action=[]),
        _tool("pingpong_ledger", action="list", status={}),
        _tool("pingpong_ledger", action="audit", out_dir=42),
        _tool("pingpong_ledger", action="record", claim=_claim(), extra=True),
        _tool("pingpong_ledger", action="list", claim={}),
        record(None),
        record([]),
        record(f"@{claim_file}"),
    ]
    duplicate = json.dumps({"jsonrpc": "2.0", **record(_claim())}).replace(
        '"status":', '"status": "refuted", "status":'
    )
    replies = _rpc(
        *invalid,
        duplicate,
        record({**_claim(), "extra": 1}),
        record({**_claim(), "clauses": [True]}),
        record({**_claim(), "statement": "x" * 65537}),
        _tool("pingpong_ledger", action="list"),
        record(_claim(status="refuted")),
        record(_claim()),
        {"id": 1, "method": "ping"},
    )
    assert len(replies) == len(invalid) + 8
    assert all(r["result"]["isError"] for r in replies[: len(invalid)])
    assert replies[-8]["error"]["code"] == -32600  # Duplicate field
    assert all(r["result"]["isError"] for r in replies[-7:-5])
    assert replies[-5]["error"]["code"] == -32600  # Oversized frame
    assert json.loads(replies[-4]["result"]["content"][0]["text"]) == []
    for reply, expected in zip(replies[-3:-1], (0, 1), strict=True):
        assert reply["result"]["isError"] is (expected == 1)
        assert json.loads(reply["result"]["content"][0]["text"])["exit_code"] == expected
    assert replies[-1]["result"] == {}
    assert capsys.readouterr() == ("", "")


def test_mcp_server_propagates_explicit_config_and_output_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "policy.toml").write_text('exclusion_sets = [["x"]]\n', encoding="utf8")
    req = _tool("pingpong_ledger", action="record", claim=_claim(assumptions=["x"]))
    stdin = io.StringIO(json.dumps({"jsonrpc": "2.0", **req}) + "\n")
    stdout = io.StringIO()
    with patch("sys.stdin", stdin), patch("sys.stdout", stdout):
        assert cli.main(["--mcp", "--config", "policy.toml", "--out-dir", "custom"]) == 0
    result = json.loads(stdout.getvalue())["result"]
    assert result["isError"] is False
    assert json.loads(result["content"][0]["text"])["exit_code"] == 1
    assert (tmp_path / "custom" / "reviews.sqlite3").exists()
    assert not (tmp_path / "sessions").exists()


def test_ledger_cli_exclusivity_precedes_dispatch_and_writes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with patch.object(cli, "serve_mcp_stdio", return_value=0) as serve:
        for mode in (["--mcp"], ["--history"], ["--diff", "working"], ["--evidence", "a"]):
            with pytest.raises(SystemExit, match="2"):
                cli.main([*mode, "--ledger-record", json.dumps(_claim())])
        for args in (
            ["--mcp", "--status", "assumed"],
            ["--ledger-audit", "--status", "refuted"],
            ["--ledger-list", "--path", "a"],
            ["--ledger-record", json.dumps(_claim()), "--topic", "review"],
            ["--ledger-audit", "--gate"],
            ["--ledger-list", "--ledger"],
            ["--ledger-list", "--sarif", "ignored.sarif"],
        ):
            assert cli.main(args) == 2
        serve.assert_not_called()
    assert not (tmp_path / "sessions").exists()
    (tmp_path / ".pingpong.toml").write_text("ledger = true\ngate = true\n", encoding="utf8")
    assert cli.main(["--ledger-list", "--status", "assumed"]) == 0


def test_all_sarif_rules_coexist(tmp_path):
    path = tmp_path / "all.sarif"
    ref = {"side": "new", "path": "code/app file.py", "line": 3}
    report = {
        **GOOD,
        "verdict": "HOLD",
        "citations": [ref],
        "policy_violations": [{**ref, "pattern": "bad"}],
        "candidate_test": {"pytest": 1},
        "resurrection_violation": {"claim_id": "X", "reason": "missing evidence"},
        "audit": cli.audit_ledger_presheaf([_claim(clauses=[["x"], ["-x"]])]),
    }
    cli.write_sarif(path, report)
    data = json.loads(path.read_text(encoding="utf8"))
    assert data["version"] == "2.1.0"
    run = data["runs"][0]
    expected = [
        "PPG-POLICY-001",
        "PPG-REVIEW-HOLD",
        "PPG-CANDIDATE-FAIL",
        "PPG-LEDGER-RESURRECT",
        "PPG-LEDGER-CONFLICT",
    ]
    assert [rule["id"] for rule in run["tool"]["driver"]["rules"]] == expected
    assert [result["ruleId"] for result in run["results"]] == expected
    for result in run["results"]:
        assert result["level"] == ("warning" if result["ruleId"] == "PPG-REVIEW-HOLD" else "error")
        uri = result["locations"][0]["physicalLocation"]["artifactLocation"]["uri"]
        assert uri == (
            "ledger" if result["ruleId"] == "PPG-LEDGER-RESURRECT" else "code/app%20file.py"
        )


@pytest.mark.parametrize("source", [False, True])
def test_testauthor_never_replays_ledger_context(tmp_path, monkeypatch, source):
    monkeypatch.chdir(tmp_path)
    claim = _claim("PRIVATE", clauses=[["x"], ["-x"]])
    assert cli.main(["--ledger-record", json.dumps(claim)]) == 1
    (tmp_path / ".pingpong.toml").write_text('banned_patterns = ["forbidden"]\n', encoding="utf8")
    (tmp_path / "evidence.txt").write_text("forbidden\n", encoding="utf8")
    args = ["--topic", "scope", "--ledger", "--gate", "--gen-test", "--sarif", "out.sarif"]
    answer = {**GOOD, "verdict": "HOLD"}
    if source:
        args += ["--evidence", "evidence.txt"]
        answer["citations"] = ["E1"]
    prompts = []

    def turn(messages, args, final):
        prompts.append("\n".join(m["content"] for m in messages))
        text = (
            "def test_candidate():\n    assert False" if len(prompts) == 6 else json.dumps(answer)
        )
        return text, {"total_tokens": 10}, 0

    with patch.object(cli, "turn", turn), patch.object(cli, "_pytest", side_effect=[0, 1]):
        assert cli.main(args) == 1
    assert len(prompts) == 6
    assert all("[L:PRIVATE" in prompt for prompt in prompts[:5])
    assert "TestAuthor:" in prompts[-1] and "scope" in prompts[-1]
    assert "Ledger constraints" not in prompts[-1] and "[L:PRIVATE" not in prompts[-1]
    assert ("[E1 | evidence.txt:1]" in prompts[-1]) == source
    results = json.loads((tmp_path / "out.sarif").read_text(encoding="utf8"))["runs"][0]["results"]
    expected = ["PPG-REVIEW-HOLD", "PPG-CANDIDATE-FAIL", "PPG-LEDGER-CONFLICT"]
    assert [r["ruleId"] for r in results] == (["PPG-POLICY-001"] if source else []) + expected


def test_mcp_split_read_only_and_write_ledger_tools(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    folder = str(tmp_path / "split_mcp")
    c1 = _claim("SPLIT-1", status="established", assumptions=["a1"])
    c2 = _claim("SPLIT-2", status="assumed", forbids=["a1"])

    rec1, rec2, listed, audited, bad_extra = _rpc(
        _tool("pingpong_ledger_record", claim=c1, out_dir=folder),
        _tool("pingpong_ledger_record", claim=c2, out_dir=folder),
        _tool("pingpong_ledger_list", status="established", out_dir=folder),
        _tool("pingpong_ledger_audit", out_dir=folder),
        _tool("pingpong_ledger_audit", status="established", out_dir=folder),
    )
    assert rec1["result"]["isError"] is False
    assert json.loads(rec1["result"]["content"][0]["text"])["exit_code"] == 0
    assert rec2["result"]["isError"] is False
    assert json.loads(rec2["result"]["content"][0]["text"])["exit_code"] == 1
    rows = json.loads(listed["result"]["content"][0]["text"])
    assert [r["claim_id"] for r in rows] == ["SPLIT-1"]
    audit_payload = json.loads(audited["result"]["content"][0]["text"])
    assert audit_payload["exit_code"] == 1
    assert audit_payload["audit"]["has_global_section"] is False
    assert bad_extra["result"]["isError"] is True


def test_mcp_nested_claim_schema_rejection_precedes_storage(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    invalid = (
        {"unknown": "value"},
        {"domain": " " + "x" * 64},
        {"forbids": [1]},
        {"assumptions": False},
        {"review_id": {}},
        {"clauses": [["-"]]},
    )
    replies = _rpc(
        *(_tool("pingpong_ledger_record", claim={**_claim(), **fields}) for fields in invalid)
    )
    assert len(replies) == len(invalid)
    assert all(r["result"]["isError"] for r in replies)
    assert not (tmp_path / "sessions").exists()
