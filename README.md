[![PingPong Gate v0.2 — Break the idea before the build](docs/preview.png)](https://sirwonka.github.io/pingpong-gate/)

<p align="center">
  <a href="https://github.com/sirwonka/pingpong-gate/actions/workflows/test.yml"><img src="https://github.com/sirwonka/pingpong-gate/actions/workflows/test.yml/badge.svg" alt="Review gates"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue.svg" alt="License: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-3776ab.svg" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/dependencies-zero-34d399.svg" alt="Zero Dependencies">
  <img src="https://img.shields.io/badge/LLM-llama.cpp%20%7C%20Ollama%20%7C%20vLLM-fb923c.svg" alt="Local LLM Backends">
  <a href="https://sirwonka.github.io/pingpong-gate/"><img src="https://img.shields.io/badge/docs-GitHub%20Pages-0b0f17.svg" alt="Live Docs"></a>
</p>

# PingPong Gate

[Interactive example](https://sirwonka.github.io/pingpong-gate/) · [Solo, Pro and R&D Lab](PLANS.md)

Five local LLM calls turn a design question or Git diff into a challenge, proposal, counterexample, revision, and validated JSON verdict—with `[E## | path:line]` source provenance, optional isolated `git worktree` `pytest` gating (`--isolate --gate`), AST-validated candidate test synthesis (`--gen-test`), and offline SQLite audit history. Zero runtime dependencies.

## Run Solo

Use Python 3.11+ and a running `llama-server` on `127.0.0.1:8080` (or any OpenAI-compatible `--base-url` such as Ollama, LM Studio, or vLLM; `/apply-template` and `/tokenize` fall back automatically on HTTP 404).

```sh
# Run directly via uvx without cloning
uvx --from git+https://github.com/sirwonka/pingpong-gate pingpong-gate --diff staged --topic "Audit staged changes" --isolate --gate

# Or clone and install locally
git clone https://github.com/sirwonka/pingpong-gate.git
cd pingpong-gate
python pingpong_cli.py --topic "Can checkout retries double-charge?"
```

## Review a Git Diff in Isolation (`v0.2.0`)

```sh
# Scope diff to specific paths, run pytest in a clean detached git worktree, and synthesize a regression test
python pingpong_cli.py \
  --diff staged \
  --path pingpong_cli.py \
  --topic "What can regress?" \
  --isolate \
  --gate \
  --gen-test \
  --write-test tests/test_candidate.py

# Target Ollama or LM Studio instead of llama.cpp
python pingpong_cli.py --base-url http://127.0.0.1:11434 --model gemma3:27b --diff working --topic "Audit diff"

# Revisit offline SQLite audit history
python pingpong_cli.py --history
python pingpong_cli.py --show REVIEW_ID
```

- **Exact Snapshots (`--isolate`):** Executes `pytest` and candidate tests in a detached `git worktree` matching `HEAD + staged diff` (or `HEAD + working diff`), so unstaged edits never mask a broken commit.
- **AST-Validated Candidate Tests (`--gen-test`):** Turn 6 proposes a standalone `pytest` module, validates it via `ast.parse` (blocking network/socket/ctypes/eval calls), executes it in isolation, and writes to `--write-test` only if green.
- **Zero-Dependency TOML Policies (`.pingpong.toml` or `[tool.pingpong]` in `pyproject.toml`):** Supports default flags, `min_citations` (`1..5`), and `banned_patterns` regex rules that block exit `0` when matched in added diff lines.
- **Exit Codes:** `0` = model `PASS` + policy clean + all requested tests pass; `1` = `HOLD`, policy violation, or test failure; `2` = incomplete review, invalid JSON/citations, or infrastructure error.

## Development

```sh
uv run --with pytest python -m pytest -q
uvx ruff check .
uvx ruff format --check .
```
