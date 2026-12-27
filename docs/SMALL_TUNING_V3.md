# Small adaptation and streaming latency v3

## Evidence and motivation

The previous [PR #5](https://github.com/marcell93/VoxBridge/pull/5)
was merged. The finished [4h/8h workflow](https://github.com/marcell93/VoxBridge/actions/runs/51977910427)
and [aggregate report](https://github.com/marcell93/VoxBridge/pull/5#issuecomment-8100187989)
show diminishing gains from audio budget alone. The earlier 1h matched
Small candidate had 6.83% WER versus 7.16% base. The later matched
measurements on 266 Common Voice Rioplatense dev clips were:

| Budget | Train time | Repeat base WER | 1h incumbent WER | Candidate WER | Candidate first-final p95 |
|---|---:|---:|---:|---:|---:|
| 4h, repeat 1 | 43.93 min | 7.13% | 7.01% | 6.79% | 445.22 ms |
| 4h, repeat 2 | same checkpoint | 6.94% | 7.01% | 6.86% | 464.46 ms |
| 8h, repeat 1 | 58.84 min | 6.86% | 6.90% | 6.79% | 386.13 ms |
| 8h, repeat 2 | same checkpoint | 6.86% | 6.90% | 6.79% | 381.37 ms |

Both completed one epoch (327/327 and 656/656 steps; best checkpoint
at the final step). Neither passed the strict matched gate. The 8h
gain versus the original base was only 0.07 pp, clip-bootstrap 95%
interval [-0.53, 0.67] pp. Both full checkpoint uploads failed with
BrokenPipeError; candidate bytes could not be verified in Drive.
The previous 1h checkpoint is therefore still the only verified
research incumbent. Do not compare latency across different runners.

## Owner-gated private checkpoint protocol

The `small-tuning-run-v3` label on the in-repo research branch authorizes
one bounded run using standard public-repository GitHub CPU runners.
Previously confirmed free-only vars and the dedicated private storage
credential are required; no paid service or automatic deployment.
Before any real training, verify the existing 8h private input and
1h incumbent exist and exercise an actual synthetic adapter upload,
three sharded ZIP objects, reassembly, checksum and index readback
from owner-only Drive. This is not a synthetic accuracy test.

On each real arm, storage credentials and a **fresh** transport are
initialized only after training. Persist the compact adapter with the
pinned base revision, training receipt, exact file hashes and settings
first; verify independent byte-for-byte readback. The merged checkpoint
is stored as an immutable ZIP split into 16 MiB maximally sized
parts (each is a ZIP), with a bounded count and SHA-256 for each.
Download all remote parts, reconstruct the exact full ZIP, verify size
and digest, commit the private index, read back the index, then unpack
and verify lineage and all weight files. No retries may blindly create
a second object after an ambiguous response; use a fresh read-only
lookup and accept only exact existing content. No raw speech, weights,
credentials or private paths enter public CI artifacts.
An adapter readback is not proof of a native runtime. Full verification
is required for the strict gate; if either fails, still evaluate locally
when possible and report failed persistence. Partial private bundles
may remain; no automatic deletion. This transport is tested with real
small bytes but large-model robustness is only demonstrated once the
actual full checkpoint passes readback.

## Controlled 8h experiment matrix

Start each arm independently from the exact original public ES Small
revision `8cb0974f29ca24d6b645518c430efc8c57cd0073`. Fixed 5,244
training clips, 266 dev clips, batch 8, two CPU threads, seed, 200-step
evaluation cadence and pinned export stack. Patience covers the
requested budget; report actual steps and best step; incomplete budget
cannot pass the strict gate. The comparison B is the four-epoch
encoder/rank-4 control. Upstream default LR depends on chosen sites,
so E is a combined placement/default-LR change, not a pure sites
isolation unless the upstream defaults coincide.

| Arm | Epochs | Sites | Rank | LR vs upstream default | Augment train |
|---|---:|---|---:|---:|---|
| A | 2 | encoder | 4 | 1× | no |
| B | 4 | encoder | 4 | 1× | no |
| C | 4 | encoder | 8 | 1× | no |
| D | 4 | encoder | 16 | 1× | no |
| E | 4 | both | 4 | 1× | no |
| F | 4 | encoder | 4 | 1× | yes |
| G | 4 | encoder | 4 | 0.5× | no |

F uses deterministic gain, channel smoothing and low-level noise
on approximately 40% of verified train clips, with unchanged sample
count/text. Dev is never augmented. Record the exact augmented count.
It is not real conversational audio; acquire a speaker-disjoint,
license-cleared spontaneous Rioplatense corpus separately before
claiming conversational improvement. No YouTube scraping, external
paid transcription or sealed test examples used in this experiment.

Match base, private 1h incumbent and candidate after native INT8 export.
Two replays, reversing model order, report raw numeric aggregate WER,
clip-level paired bootstrap, first-final p95, compute p95, coverage,
critical lexical mismatch and RTF. The same strict gate from v2 must
pass against both comparators in both repeats, with completed budget
and both private receipts. Select only for further testing, not release;
the development set has already been used for repeated selection.
Reported 6.79% from the previous 8h run is not a verified checkpoint.

At most three training jobs run concurrently. A has a 240-minute cap;
B–G have 350-minute caps below the standard runner six-hour limit.
Based on the observed 8h epoch (58.84 min), nominal training times
are ~118 and ~235 minutes, but runner speeds vary significantly;
exports, storage and replay add wall time. An eight-epoch full 8h arm
may exceed a standard runner's runtime, and official trainer cannot
resume an interrupted optimizer. Defer that arm, full parameter
fine-tuning and further LR sweeps until the results justify them;
no hidden automatic retries or runtime-limit evasion.

## Independent latency experiment

Use the verified 1h incumbent, not a still-training candidate.
Deterministically choose 100 dev clips (not by reference quality).
Matched replay with fixed 600 ms tail and two CPU threads, in forward
and reversed configuration order:

| Configuration | Audio capture chunk | Native update interval |
|---|---:|---:|
| Default | 100 ms | 200 ms |
| chunk50-update100 | 50 ms | 100 ms |
| chunk100-update100 | 100 ms | 100 ms |
| chunk200-update200 | 200 ms | 200 ms |

Record WER, critical errors, nonempty outputs, final coverage, first
partial and final timing, total-text timing, revision count, RTF.
Candidate must improve first-final p95 by at least 10% without WER
regression over 0.15 pp, critical/coverage regression, appreciably
worse all-text timing or excessive RTF; both repeats must pass.
If eligible, confirm the best candidate versus default with paced
replay on 20 clips twice (opposite orders). This is exploratory
validation, not live call latency. No production settings change.
Existing ASR lab CLI exposes `--chunk-ms` and `--update-ms` for
explicit local research, with unchanged 100/200 defaults; do not use
the reserved test corpus during parameter selection.

Future work: matched local Windows CPU thread-count and native
quantization sweeps; legitimate spontaneous Spanish/English data;
stable-clause translation and TTS overlap, tested for lost or revised
meaning; measure complete capture-to-synthesized-audio p50/p95 with
actual audio device timing. The 700 ms first-final gate is not a
one-second end-to-end conversation guarantee. Do not change model
defaults or increment a release until the independent release checks
pass. Scratch remains paused in this round.

## CI and results

The workflow publishes numeric aggregate JSON only and automatically
comments on the PR once the bounded jobs conclude. A smoke failure
blocks all real training. An interrupted or failed job without report
is explicitly missing—not a successful training outcome. Unit tests
check synthetic shard readback/corruption, ambiguous upload behavior,
training-arm independence, augmentation determinism, chunk boundaries,
and speed-gate regression checks.
