# Private, bounded remote speech-training lab

PR #4, experimental. VoxBridge inference remains local; Colab is optional
training infrastructure, not a service required for speech recognition.
The lifecycle smoke verified one CPU session, eight synthetic optimizer
steps and cleanup. The T4 creation attempt returned operation code 9 before
execution; a subsequent read-only inventory was empty. Eligibility is not
a GPU reservation or a guarantee of availability.

## Why the next experiments are different

The completed manual CPU dev evaluation (266 matched Common Voice
Rioplatense recordings, two threads, streaming first-final after clip p95)
gave the following research evidence. These are not end-to-end translation
latencies and the held-out test is not used for tuning.

| Model and train subset | WER | First-final p95 |
| --- | ---: | ---: |
| Small original | 6.98% | 1283 ms |
| Small 1h | 6.90% | 1380 ms |
| Small 4h | 7.09% | 1422 ms |
| Small 8h | 6.86% | 1339 ms |
| Small full (15.3h) | 6.94% | 1562 ms |
| Tiny original | 8.11% | 373 ms |
| Tiny 1h | 8.37% | 382 ms |
| Scratch 1h / 20 epochs | 100% | no final output |

More hours alone did not establish improvement. None passed the existing
paired dev promotion gate. Scratch's low compute time with empty text is
not an ASR speed win. Keep pretrained baselines unchanged.

1. **Tiny priority:** independent 1h encoder-only LoRA, rank 4, batch 8,
   one epoch and immutable base revision; compare with the matching original
   in the same CPU evaluation. Try decoder/both, rank 8 and larger stages
   only as separate campaigns, not by silently changing existing settings.
2. **Small control:** the same small rank/site experiment, independent
   matched baseline; compare accuracy/latency trade-off on the target PC.
3. **Scratch:** one resumable epoch per explicit turn, monitor dev WER,
   nonempty coverage, CTC loss and wall-clock cost. Diagnose blank collapse
   before scaling dataset or architecture. Stop/inspect if three successive
   evaluated slices fail to improve. Kaggle's existing private continuation
   remains a separate lineage; never run two writers against one lineage.
4. **Promotion:** target WER below 5% with no critical-word regressions,
   valid nonempty output and a first-final/RTF improvement on matched CPU.
   Report time spent, audio hours, WER, p50/p95, RTF, coverage. Existing
   `rioplatense_free.comparison` gate remains an initial dev screen (not
   deployment approval); one final sealed holdout and paced Windows
   microphone → translation → TTS benchmarks are still mandatory.
   Never extrapolate from dev WER to required training hours.

## Transport and persistence

The HTTP runtime proxy documented by Google is used for bounded chunked
transfers; the short-lived proxy token is sent only to the returned HTTPS
Google origin, without redirects. The Colab MCP execution call sends code
and aggregate result only. We verify byte identities after every copy.
The smoke uses a deterministic 2 MiB synthetic file, actual PyTorch model
and optimizer state, downloads it to the runner and reloads it in another
kernel session. This proves transfer/reload, **not** persistence across
different runtime allocations.

Real persistence uses a separate dedicated **My Drive** folder created by
a desktop OAuth authorization with the narrow `drive.file` scope. The
controller rejects a shared folder or shared drive and verifies owner-only
permissions for every bundle. The private root and immutable bundle names
are scoped; the runner verifies SHA-256 and downloads the upload back for
confirmation. No raw dataset, transcript, checkpoint, credential or private
Drive ID enters a public GitHub artifact or is committed to the repository.
Do not share the dedicated folder. Existing VoxBridge/experiments in Drive
are not modified. The original Common Voice and sealed benchmark archives
are verified during input preparation on the runner; only selected
train/dev WAVs/manifests and checksum receipt leave that runner. The original
benchmark and test data are never transferred to Colab.

### One-time owner setup

- Keep existing `COLAB_OAUTH_JSON` and `COLAB_EXEC_OAUTH_JSON` unchanged.
- Enable Google Drive API in the same Google Cloud project (no paid compute
  or billing), add OAuth data access scope
  `https://www.googleapis.com/auth/drive.file`; use a separate Desktop
  OAuth client. Choose only the Drive-file scope, not full Drive access.
- In a checkout of the PR branch, using a temporary directory outside the
  repo for secrets, authorize locally:

```powershell
py -m pip install google-auth-oauthlib google-api-python-client
py scripts/colab_private_store.py --client "$HOME\Downloads\drive_client.json" --output "$HOME\Downloads\colab_storage_oauth.json"
```

- Save the generated JSON as Actions secret `COLAB_STORAGE_OAUTH_JSON`.
  Do not paste it in an issue, PR, chat or notebook. The app creates a new
  owner-only folder; it cannot read arbitrary existing Drive files.
  External testing OAuth refresh tokens may expire after seven days.
  Reauthorization creates a new folder; do not silently switch a live
  campaign to it. Recover existing storage using an explicit migration.
- Keep `COLAB_FREE_CONFIRMED=true` only when no paid plan, prepaid units or
  project billing has been enabled. Apply `colab-transfer-smoke` once to PR
  #4 (CPU, no real data) and `colab-remote-storage` (no runtime, synthetic
  ZIP stored/retrieved) once. Inspect both results. Neither proves GPU access.
- Apply `colab-remote-bootstrap` once for each desired stage, after accepting
  the Common Voice conditions; requires existing `MDC_API_KEY` and original
  benchmark artifact to remain available. If the artifact expired, prepare
  the exact original archive locally with `kaggle_rioplatense_data.py` and
  invoke `colab_remote_training.py --mode publish-input --input-dir ...`
  using the scoped secret environment, never regenerate the holdout.
- Only after successful transfer and private storage smoke and permission
  review set repository variable `COLAB_REAL_TRAINING_CONFIRMED=true`.
  Leave `COLAB_T4_VALIDATED` unset/false until a real T4 lifecycle succeeds.

## Run a bounded research campaign

Actions repository variables (defaults, no automatic schedule):

| Variable | Default | Meaning |
|---|---|---|
| COLAB_REMOTE_MODEL | scratch | scratch, tiny, small |
| COLAB_REMOTE_STAGE | 1h | 1h, 4h, 8h, full |
| COLAB_REMOTE_DEVICE | cpu | cpu or t4; Moonshine training requires T4 |
| COLAB_REMOTE_CAMPAIGN | rioplatense-v2 | unique slug per settings/lineage |
| COLAB_REMOTE_SEQUENCE | 1 | scratch epoch number; one for Moonshine |
| COLAB_REMOTE_REVISION | unset | exact public HF 40-hex commit, required for Moonshine |
| COLAB_REMOTE_SITES | encoder | encoder, decoder, both |
| COLAB_REMOTE_RANK | 4 | 4 or 8 |
| COLAB_REMOTE_BATCH | 8 | 4, 8, 16 (Moonshine only; Scratch is fixed at 16) |

Use the owner label `colab-remote-train`; remove/reapply only after reviewing
the previous execution. The controller fetches the exact private input
before requesting one runtime. A single scratch epoch can resume the
previous verified checkpoint in the **same campaign and stage**. An
independent Moonshine arm is eligible only after a complete training
process; upstream does not resume optimizer state mid-arm. When a slice is
too slow for the bounded synchronous Colab MCP call (10-minute server limit),
the controller stops and keeps the previous durable output. Do not use
background keep-alive, auto-reconnect, quota bypass or paid fallback. For
longer Moonshine arms use the existing interactive notebook with Drive
checkpoints or another provider's authorized free campaign.

After a completed slice apply `colab-remote-evaluate`. This uses the GitHub
CPU runner, not Colab GPU time. It reads only verified private input and
the completed checkpoint, evaluates the matching dev, and persists an
aggregate report. Timing on this CPU is not comparable to timings from
another environment; always compare baseline/candidate in the same run.
Scratch stays research-only. For Scratch, increment sequence only after
evaluating the prior epoch; the controller requires prior evaluation, stops
at dev WER below 5% with complete output, and pauses after three
consecutive slices without a 0.1 percentage-point improvement. For a new LoRA
configuration use a new campaign. No public checkpoint upload, release,
version increment or deployment is triggered.

**Fail closed:** active runtimes, missing/ambiguous input, unverified GPU,
shared storage, missing prior checkpoint, changed data, duplicate bundle
name, failed/ambiguous allocation, timeouts and checksum failures stop the
phase. The controller only cleans up its own unique runtime. If a cleanup
is ambiguous inspect manually before retrying. The private Drive store
does not overwrite bundles or mutate existing notebooks. No scheduling
until transport, storage, real training, resumed training and paired
evaluation have all actually passed. A workflow_dispatch entry is ready
after merge; PR runs are owner label-triggered only.

References: [Colab runtime proxy](https://developers.google.com/colab/api/reference/mcp/tools_list/get_runtime),
[Colab synchronous execution](https://developers.google.com/colab/api/reference/mcp/tools_list/execute_code),
[Drive API scopes](https://developers.google.com/workspace/drive/api/guides/api-specific-auth).


See [Federated training](FEDERATED_TRAINING.md) for the bounded two-worker FedAvg pilot.
