# Owner-triggered Colab API runtime lifecycle (experimental)

The read-only API probe passed in PR #4 and confirmed standard CPU, T4 and
V5E1 eligibility. That does not establish VM availability or zero cost.
This separate experiment uses the official REST lifecycle and MCP execution
endpoints. It is **disabled on ordinary CI and has no schedule**. Only an
explicit owner event can perform a live check or request one bounded runtime.

## Credentials

Keep `COLAB_OAUTH_JSON` unchanged (read-only). In the VoxBridge Google Auth
Platform project add `https://www.googleapis.com/auth/colaboratory` in Data
Access. Prefer a separate Desktop app OAuth client for execution, so read-only
consent remains isolated. Keep it in testing with the owner test user.
Use the existing downloaded client JSON or the separate execution client's
JSON outside the repository. From PowerShell, in a checkout of this branch:

```powershell
py -m pip install google-auth-oauthlib
py scripts/colab_runtime_smoke.py authorize --client "$HOME\Downloads\client_secret.json" --output "$HOME\Downloads\colab_exec_oauth.json"
```

Approve Colab execution only; no Drive scope is requested. Paste the entire
generated file into a new GitHub Actions repository secret
`COLAB_EXEC_OAUTH_JSON`. Do not share the JSON, commit it or print it in logs.
The original source client file is not the generated refresh credential.
External/testing refresh tokens can expire after seven days, at which point
the owner must reauthorize.

## Launch order

1. Owner applies `colab-runtime-check` to PR #4 to verify the execution-scope
   OAuth token, Colab MCP availability, subscription tier, eligible CPU/T4
   and active runtime count. **This creates no runtime.**
2. Only after a successful check, the owner confirms Colab is free with no
   prepaid compute units and the Cloud project has no billing enabled or
   paid resources. Set the Actions **repository variable**
   `COLAB_FREE_CONFIRMED=true` only if this is true. The MCP subscription
   check is an additional safeguard, not a billing balance API. Never enable
   paid resources to work around a refusal.
3. End existing Colab sessions only when their saved work is safe. The
   lifecycle preflight refuses to touch existing runtimes rather than
   reuse or terminate the user's notebook. It requests a single standard CPU
   runtime with `colab-cpu-smoke`. Once CPU succeeds, the owner may explicitly
   apply `colab-t4-smoke`. After merge the owner may run the workflow manually
   with mode check/cpu/t4. Remove and reapply a label to request another
   attempt only after investigating prior results and respecting quotas.
4. The smoke performs eight PyTorch optimizer steps on fixed synthetic
   tensors, checks actual device, verifies decreased loss and checkpoint
   serialization/reload, and reports aggregate numbers only. No real
   model/data, Drive, paid inference APIs or long-running job are used.
5. It deletes **only** its own uniquely named runtime, even on execution
   failure. If creation or cleanup is ambiguous, the log gives the runtime
   name and the job fails. Check the account's runtimes manually before
   retrying; do not delete a user's own notebook runtime. A CI hard kill can
   prevent cleanup, and Colab can terminate a VM at any time.

The script never retries runtime creation, requests no premium spec, does
not acquire another account or fall back to a paid plan, and refuses unknown
subscription tiers, invalid token scopes and active runtimes. CPU/GPU
provisioning remains an experiment until an actual run passes. Full speech
training is not enabled: a subsequent milestone must implement verified
private dataset transfer and durable checkpoint handoff, plus real WER and
latency evaluation. No automatic model publication.

References:
- [Colab API create](https://developers.google.com/colab/api/reference/rest/v1beta/runtimes/create)
- [Colab API delete](https://developers.google.com/colab/api/reference/rest/v1beta/runtimes/delete)
- [Colab MCP subscription check](https://developers.google.com/colab/api/reference/mcp/tools_list/get_subscription)
- [Colab MCP execution](https://developers.google.com/colab/api/reference/mcp/tools_list/execute_code)
- [Colab terms and limits](https://research.google.com/colaboratory/faq.html)

## Follow-up: private data and checkpoints

The separate owner-gated workflow in [COLAB_REMOTE_TRAINING.md](COLAB_REMOTE_TRAINING.md)
adds the CPU transfer/reload smoke, private checkpoint store, bounded training
and CPU evaluation phases. No real training or automatic schedules are
enabled by a successful lifecycle smoke alone.
