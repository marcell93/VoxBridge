# Free-plan continual training with Kaggle

VoxBridge remains offline at inference time. Kaggle is an optional **training
backend**, not a speech API or a runtime dependency. Free GPU access and quotas
are provider-managed and variable; no account rotation, limit bypass, paid
runner, auto-reconnect to Colab, or guaranteed 24/7 compute is used.

## Initial campaign and budget

The first automated campaign is the randomly initialized Spanish
VoxBridge Scratch CTC model, separate from the existing Colab experiment.
Colab can finish its current run without changes; for subsequent sessions
choose `MODEL_SIZE=both` (Tiny and Small) if Scratch is being developed on
Kaggle. Existing Drive files are never modified by the Kaggle workflow.
Do not run another worker against the same Kaggle campaign or edit its private
notebooks/inputs concurrently.

The dispatcher makes **at most one new GPU submission per UTC day** on a
single campaign, with a four-hour provider timeout and a three-hour soft
training budget (preparation, replay and output saving need time too).
Seven new scheduled submissions therefore request at most 28 hours of GPU
session time per week; this is a local ceiling, **not** a reservation or
measurement of remaining Kaggle quota. Kaggle may refuse or end a run earlier.
Kaggle's own limits always apply. The scheduler will not retry a failed or
ambiguous request, or start while either of its notebook slots is running.
The default maximum is 60 epochs on the 1h subset; it stops at the target
or three successive slices without a dev-WER improvement of 0.1 percentage
points. Increase the epoch target deliberately or prepare a new stage after
reviewing the evidence. No training on reserved test/benchmark transcripts.

## Owner setup

1. Create a Kaggle token at <https://www.kaggle.com/settings/api>, save it
   as the GitHub Actions secret `KAGGLE_API_TOKEN`. Do not commit tokens.
   Verify the Kaggle account and GPU access if Kaggle asks.
2. Accept the terms of the Common Voice 26 Rioplatense dataset, and save the
   Mozilla Data Collective key as the GitHub Actions secret `MDC_API_KEY`.
   The existing Colab secret is independent.
3. The configured account is `marcellcalero`. Override with repository
   Actions variable `KAGGLE_OWNER` only for your own authorized account.
   The default training stage is `1h`. The optional variables
   `KAGGLE_STAGE` (`1h`, `4h`, `8h`, `full`) and
   `KAGGLE_MAX_EPOCHS` (1–200) choose the campaign and target. Do not change
   stages concurrently or use them to exceed quota.
4. On this same-repository PR, the repository owner can apply the label
   `kaggle-bootstrap` once. After merge, the workflow can instead be
   dispatched with `bootstrap=true` and `initialize=true`.
   This downloads the **original** archives, checks their SHA-256 and
   prepares the deterministic train/dev splits on a GitHub CPU runner.
   Only a private Kaggle dataset containing the selected train rows and dev
   rows (content-addressed WAVs, manifests and checksum receipt) is created.
   The original held-out 1,000-clip artifact, test audio/transcripts, speaker
   identifiers, private conversation recordings, and secrets never go to
   Kaggle. No public dataset or public notebook is created. The Kaggle
   worker runs offline with embedded allowlisted repository source.
   If the original Actions artifact expires, use its saved original ZIP
   from Drive, not a regenerated corpus. The CLI
   `python scripts/kaggle_rioplatense_data.py --cv ORIGINAL.tar.gz --benchmark ORIGINAL.zip --output PRIVATE_UPLOAD --stage 1h --owner YOUR_KAGGLE_NAME`
   produces the identical input; use `kaggle datasets create -p PRIVATE_UPLOAD`
   (no public flag), then initialize the workflow without bootstrap.
5. The first successful bootstrap starts a private GPU kernel.
   If dataset processing is delayed, wait for it to be ready and apply
   `kaggle-next` as owner (before merge), or manually dispatch with
   `bootstrap=false, initialize=true` (after merge).
   To repeat a PR label trigger, remove the label first and reapply it.
   The label is not a perpetual schedule. Ordinary PR updates, forks and
   benchmark CI do not access either credential.

After this workflow is on the default branch, GitHub checks daily at 03:17 UTC
(00:17 Uruguay). Set repository variable `KAGGLE_TRAINING_ENABLED=true` to
enable the schedule. Set it to `false` to pause future scheduled submissions.
This is deliberately independent of a manually running Colab notebook.
GitHub scheduling may be delayed or disabled by GitHub after inactivity;
a scheduled run cannot originate solely on an unmerged PR branch.

## Checkpoint turns and safety

Two **private** notebook slots alternate:
`voxbridge-scratch-rioplatense-1h-a` and
`voxbridge-scratch-rioplatense-1h-b`. The completed slot remains untouched
when the other starts. Only the prior successful notebook's output is
attached as a private input. The dispatcher reads only the small aggregate
handoff JSON, checks epoch order, parent checkpoint hash, dev identity,
daily cap and status. The next notebook checks the input archive and file
hashes and the actual previous checkpoint hash; the existing trainer checks
its data and optimizer/settings identity. It trains and evaluates on the
same prepared dev data. Only a completed provider run plus a valid
`handoff.json` is a resumable result. If a session is terminated before
Kaggle commits its output, that slice's progress can be lost, but the other
slot's last committed weights remain safe. The scheduled job stops on
provider errors, missing/malformed output or changed data, rather than
blindly overwriting or retrying. Inspect the private Kaggle run before
a deliberate recovery. Never delete the good slot.

The following private files are the only model outputs:

- `training.pt` (current/best weights and optimizer)
- `training-summary.json` (actual epochs, hardware and training time)
- `dev.json` (aggregate dev metrics, no individual transcripts)
- `handoff.json` (checkpoint and dataset identity plus cumulative progress)

Use the same portable input and unchanged trainer to resume on another
authorized machine. Cross-provider checkpoint import is manual for now:
download the last signed-in private output, validate its SHA-256 against
the handoff, use a distinct local output directory, and pause this campaign
before resuming the same lineage. CPU timings from a Kaggle VM are not
directly comparable to Windows or Colab timing. Evaluate the candidates on
one common CPU and compare real streaming latency on the target PC.
Kaggle's own notebook outputs are not automatically pushed to GitHub;
the existing release gates, one-time reserved benchmark and human approval
remain required. Scratch is still research-only and cannot be promoted as a
production model through this workflow.

The regular GitHub CI runs mock quota/status/turn logic and a small real
two-slice CPU checkpoint handoff. It uses no external account keys.
