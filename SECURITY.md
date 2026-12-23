# Security Policy & Threat Model

## Supported Versions

| Version | Supported |
| :--- | :---: |
| `0.4.1` | Yes |
| `< 0.4.1` | Upgrade to `0.4.1+` |

## Reporting a Vulnerability

Please **do not** open public GitHub issues for suspected security vulnerabilities in `pingpong-gate`.

Send vulnerability reports privately to **[sirwonka.dev@gmail.com](mailto:sirwonka.dev@gmail.com?subject=SECURITY%20DISCLOSURE%20-%20pingpong-gate)** including:
- Affected CLI option, AST validator, DPLL ledger check, or MCP tool.
- Minimal reproduction steps or proof-of-concept input.
- Impact assessment.

We acknowledge valid reports within **48 hours** and coordinate remediation prior to public disclosure.

---

## Operator controls

- Launch `pingpong-gate --mcp` from the intended repository root. MCP paths stay under the working directory. Set `--out-dir` to confine client-selected outputs further. Protect saved reviews, evidence, generated tests and ledger history as sensitive source material.
- The server snapshots its policy at startup. Model endpoint overrides require an explicit trusted `--config`. Review the destinations before sending code or claims. HTTP and HTTPS are permitted for model connections, with ambient proxies and redirects disabled. Prefer HTTPS outside loopback. An operator can still select a private endpoint.
- `pingpong_review` may disclose source and save files. `pingpong_ledger_record` and the combined `pingpong_ledger` tool can replace claim state. History, show, ledger list and ledger audit use read-only access. Review ledger entries and model output as data. A citation or a consistent claim set cannot establish truth.
- Only use `--allow-test-execution` with a trusted repository, policy and model. MCP child processes use a filtered environment. The standalone CLI can inherit its caller's environment. Git configuration, pytest plugins and generated tests can execute code with the operator's privileges. AST checks and detached worktrees do not isolate those privileges. The single-file package has no runtime dependencies. Running test gates additionally requires pytest and the project's dependencies.

## MCP protocol and trust

The stdio server supports MCP through `2025-11-25`. It reads bounded JSON lines (65,536 characters), rejects duplicate keys and non-finite numbers, and accepts only strings and integers for request IDs. Omitting the ID denotes a notification and never dispatches a tool. Explicit null IDs are invalid.

Malformed calls and unknown tools return protocol errors. Invalid inputs to known tools and execution failures return `isError: true`. Inspect the returned verdict or findings even when `isError` is false. Each tool declares four boolean hints and rejects extra argument properties. Treat hints, repository content and tool output as untrusted data. Keep client approval enabled for code execution, writes and disclosure.

Run the installed server in a dedicated, trusted workspace. Path checks cannot prevent concurrent replacement of files by another local process. Use a disposable container with restricted mounts and egress for untrusted workloads. Child environment filtering does not restrict access to files, other processes, or network resources available to the OS account.
