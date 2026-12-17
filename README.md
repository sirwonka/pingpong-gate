[![PingPong Gate — Break the idea before the build](docs/preview.png)](https://sirwonka.github.io/pingpong-gate/)

# PingPong Gate

[Interactive example](https://sirwonka.github.io/pingpong-gate/) · [Solo, Pro and R&D Lab](PLANS.md)

Five local llama.cpp calls turn a design question into a challenge, proposal, counterexample, revision and final review. One model plays all roles in one growing conversation. This can reuse a single KV slot. Shared blind spots remain possible.

## Run Solo

Use Python 3.11+ and a running llama-server on 127.0.0.1:8080 with a chat template and the apply-template, tokenize and chat completions endpoints. Tested locally with Gemma 4. Manage the server separately. No automatic sudo or cloud fallback.

```sh
git clone https://github.com/sirwonka/pingpong-gate.git
cd pingpong-gate
python pingpong_cli.py --topic "Can checkout retries double-charge?"
python pingpong_cli.py --help
```

For a source review with tests, install pytest in your project environment or use uv in this checkout.

```sh
uv run --with pytest python pingpong_cli.py --topic "Challenge the exit code mapping" --evidence pingpong_cli.py --gate
```

- Use one trusted UTF-8 file up to 65,536 characters. Each turn checks the rendered prompt plus maximum output and a 32-token margin. Keep --ctx-limit within the server slot. Default 13000, --max-tokens 700. Optional --think consumes the same generation budget.
- --gate runs python -m pytest -q in the current directory with a 300-second timeout after a valid review. Only use trusted projects. Tests and plugins execute local code. Model text is never executed. A suggested test may still need to be written.
- Exit 0 means model PASS and any requested suite passed. Exit 1 means HOLD or failing tests. Exit 2 indicates incomplete review, invalid output, usage error or test infrastructure error. A model PASS can describe a hypothetical revision. Require human review and independent CI before merging.
- Each sessions/ subdirectory contains report.md and incremental events.jsonl with inputs, source, answers and token statistics. Treat both as sensitive, untrusted text. The separate reasoning channel is discarded. Keep logs out of Git.

## Development

```sh
uv run --with pytest python -m pytest -q
uvx ruff check .
uvx ruff format --check .
```

CI uses mock completions. A local model is required for live reviews. To reproduce the demo, open docs/index.html. The interactive rally uses a scripted example.
