[![PingPong Gate v0.4.1 — Break the idea before the build](docs/preview.png)](https://sirwonka.github.io/pingpong-gate/)

<p align="center">
  <a href="https://github.com/sirwonka/pingpong-gate/actions/workflows/test.yml"><img src="https://github.com/sirwonka/pingpong-gate/actions/workflows/test.yml/badge.svg" alt="Review gates"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue.svg" alt="License: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-3776ab.svg" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/dependencies-zero-34d399.svg" alt="Zero Dependencies">
  <img src="https://img.shields.io/badge/LLM-llama.cpp%20%7C%20Ollama%20%7C%20vLLM-fb923c.svg" alt="Local LLM Backends">
  <a href="https://sirwonka.github.io/pingpong-gate/"><img src="https://img.shields.io/badge/docs-GitHub%20Pages-0b0f17.svg" alt="Live Docs"></a>
</p>

# PingPong Gate v0.4.1

[Interactive example](https://sirwonka.github.io/pingpong-gate/) · [Solo, Pro and R&D Lab](PLANS.md)

Review a Git diff with a local model, trace its verdict to changed lines, run a generated test before and after the patch and audit cross-session architectural assumptions with a zero-dependency epistemic presheaf ledger. Solo includes multi-seed reviews, a separate reviewer endpoint, SARIF export, epistemic ledger solving and an MCP server.

## Run Solo

Use Python 3.11 or newer and start a chat model on a compatible server. The default is llama.cpp at `http://127.0.0.1:8080`. For Ollama or vLLM, supply the server root with `--base-url` and the served model name with `--model`. Solo uses the Python standard library. Git diff reviews also need Git. Install pytest and your project's test dependencies in the same environment to run tests.

```sh
python -m pip install git+https://github.com/sirwonka/pingpong-gate.git@v0.4.1
pingpong-gate --topic "Can a timed-out checkout double-charge a customer?"
```

## Verify a patch

Run this from the root of a trusted repository after staging a change to `app.py`. Omit `--path app.py` to include the entire staged diff.

```sh
pingpong-gate --diff staged --path app.py --topic "Can checkout retries double-charge?" \
  --isolate --gate --gen-test --write-test tests/test_candidate.py --sarif review.sarif
```

1. **Trace the decision.** The reviewer sees lines such as `[E9 | OLD/DELETED app.py:18]` and `[E10 | NEW/ADDED app.py:18]`. If a patch includes added lines, a HOLD based solely on deleted lines fails validation. Pure deletions can still cite old lines. Use `--evidence app.py` for a file review with plain `[E1 | app.py:1]` citations.
2. **Exercise the implementation.** After the five review turns, `--gen-test` asks for a pytest candidate. When the changes include Python modules outside the test suite, the AST check requires a test function to use an import from a changed module. Check the assertion yourself to confirm it tests the intended behavior.
3. **Compare outcomes.** With `--isolate` and a diff, the candidate runs before and after the patch in a temporary Git worktree. The optional `--gate` runs the project's suite on the patched snapshot. Use `--diff working` for unstaged changes relative to the index. A successful post-patch candidate can be copied to `--write-test`.

| Candidate classification | Before pytest | After pytest |
| --- | --- | --- |
| `regression_proof` | Nonzero | Passed |
| `invariant_guard` | Passed | Passed |
| `failed` | Any | Nonzero |

Inspect the baseline failure before treating it as proof. Import and collection errors can also return nonzero. A worktree separates files, and AST validation checks syntax and selected behaviors. Neither provides a security sandbox. Only execute generated code and tests in a trusted environment.

## Compare reviewers and seeds

```sh
pingpong-gate --diff staged --topic "Check retries" --seeds 42 7 99 \
  --reviewer-base-url http://127.0.0.1:8081 --reviewer-model verifier
```

Each seed runs five turns. Only turn five goes to the reviewer endpoint, which receives the review history and supplied source. Choose endpoints authorized to receive that data. The primary model handles turns one through four and the optional single candidate generation.

Consensus requires **unanimous PASS**. Any HOLD blocks the review with exit 1. An invalid response or other review error aborts with exit 2. The report records `verdict_counts`, `agreement_ratio` (largest vote count divided by number of votes) and `citation_jaccard` (mean pairwise overlap of citation sets, measured as intersection over union). Two empty sets score 1. A unanimous HOLD also has an agreement ratio of 1.

## Policies, reports and exit codes

Set defaults in `.pingpong.toml` or under `[tool.pingpong]` in `pyproject.toml`. For example, use this standalone file with a second local reviewer.

```toml
reviewer_base_url = "http://127.0.0.1:8081"
reviewer_model = "verifier"
seeds = [42, 7, 99]
min_citations = 1
banned_patterns = ['print\(password\)']
ledger = true
exclusion_sets = [["single_mtu_1200b", "mldsa87_auth", "stateless_inband_keys"]]
```

Use `--no-isolate`, `--no-gate`, `--no-gen-test` or `--no-ledger` to override enabled defaults. Isolation requires a diff. The `--sarif review.sarif` option exports SARIF 2.1.0 with `PPG-POLICY-001` for banned patterns, `PPG-REVIEW-HOLD` for a blocked review, `PPG-CANDIDATE-FAIL` when a generated pytest candidate overrules a pass, `PPG-LEDGER-RESURRECT` for an ungrounded reactivation of a refuted claim and `PPG-LEDGER-CONFLICT` when active ledger assumptions lack a global section. Use `pingpong-gate --history` and `pingpong-gate --show REVIEW_ID` to read local SQLite records offline. Reuse the same `--out-dir` and keep the reports and snapshots private.

## Audit cross-session assumptions (Epistemic Ledger)

Track architectural decisions and research hypotheses across iterations in `reviews.sqlite3` without external dependencies. Active claims (`established`, `conditionally_established`, `assumed`) are checked with a built-in DPLL presheaf solver and Minimal Unsatisfiable Core (MUS) extractor to catch higher-order contradictions where every pair of decisions is compatible yet no global assignment exists. Blocked claims (`refuted`, `argument_invalidated`) cannot be reactivated without new evidence (and updated assumptions/clauses for `argument_invalidated`).

```sh
pingpong-gate --ledger-record '{"claim_id":"ADR-A","status":"established","statement":"Edge framing matches replay statefulness.","clauses":[["-edge_stateful","replay_stateful"],["edge_stateful","-replay_stateful"]],"evidence":["E1"]}'
pingpong-gate --ledger-list
pingpong-gate --ledger-audit --sarif ledger.sarif
```

For the standalone R&D Lab quantum contextuality & presheaf LP showcase (excluded from the zero-dependency wheel), run `uv run --with numpy python examples/verify_presheaf_bound.py`.

| Exit | Meaning |
| --- | --- |
| 0 | PASS, clean policy and all required post-patch tests passed |
| 1 | HOLD, policy violation or test failure |
| 2 | Incomplete review, invalid output, configuration or infrastructure error |

## Connect an MCP client

Run `pingpong-gate --mcp` over stdio. For clients that use `mcpServers`, replace `/path/to/pingpong-gate` with an absolute path to your CLI checkout. Set the server's working directory to the repository under review and install pytest and test dependencies in the server's Python environment if running gates.

```json
{
  "mcpServers": {
    "pingpong-gate": {
      "command": "uv",
      "args": ["run", "--project", "/path/to/pingpong-gate", "pingpong-gate", "--mcp"]
    }
  }
}
```

- `pingpong_review` (`readOnlyHint: false`, `openWorldHint: true`) takes a `topic` and optional `diff`, `evidence`, `path`, `gate`, `isolate`, `ledger` and `out_dir`.
- `pingpong_history` and `pingpong_show` (`readOnlyHint: true`) list and retrieve saved reviews offline.
- `pingpong_ledger_list` and `pingpong_ledger_audit` (`readOnlyHint: true`) list claims and run DPLL presheaf global-section audits without mutating state.
- `pingpong_ledger_record` (and multi-action `pingpong_ledger`, `readOnlyHint: false`) records or updates claims under the No-Resurrection Ratchet.

Start the server at the Git root for diff reviews. Keep evidence and output paths under the working directory. A configured output directory restricts where clients can write. Use an explicit, trusted `--config` for endpoint overrides. The server reads policy at startup. Use `--allow-test-execution` only in a disposable environment if MCP clients need to run pytest or generated tests. Review the [security policy](SECURITY.md) before sharing a snapshot.

## Development

```sh
uv run --with pytest python -m pytest -q
uvx ruff check .
uvx ruff format --check .
```

<!-- mcp-name: io.github.sirwonka/pingpong-gate -->
