# Managed Speech and Transcribe GPU concurrency research

## Question and research bound

What prevents Speech Qwen TTS and Transcribe Audio ASR/diarization from making progress concurrently on the existing single GPU, and what is the smallest safe next change? Sources are deployed/local scheduler source, retained normal-use receipts, and NVIDIA/PyTorch first-party documentation. Stop after identifying admission blockers, distinguishing service concurrency from kernel overlap, and recommending one bounded implementation/acceptance slice. No GPU runs, model changes, policy edits, MPS installation, resource increases or historical retries are part of this research.

This advances VISION.md's durable transcription/diarization outcome by keeping background processing useful while interactive services remain responsive. Current maturity: automatic managed priority switching and resumption observed; concurrent service execution unproven. Target: two enrolled services admitted together and both making progress, with preserved interactive latency and memory safeguards. Native kernel overlap and a broad model qualification matrix are separate objectives.

## Findings

### 1. Historical work is blocked by policy before capacity is considered

The deployed service's `_protected_demand` returns true for any nonterminal interactive job, including queued work. `_blocks_historical` combines that with `_foreground_run < 3`. Both the service admission loop and manager dispatch policy exclude historical jobs while that predicate is true. The three-interactive-start fairness counter is an exception, so this is not an absolute permanent ban on overlap. It is nevertheless a concrete cause of serialization in the recent normal-use pair. Already executing bounded units are allowed to complete; protection does not mean immediate cancellation of an in-flight generation. [Shared service source](../../../../localai-speech-managed-20261117/qualification/inference_manager/shared_service.py), symbols `_DispatchPolicy.choose`, `_blocks_historical`, `_protected_demand`, `_prepare_scheduling`, `tick`.

Transcribe's recording processor currently writes `workload_class='historical'` into stage requests. Consequently the short generated recording exercised the historical lane, rather than recent-voice/live transcription. Increasing the consumer worker count does not remove the historical admission predicate. Do not mislabel historical work as interactive just to force overlap. [Recording processor](../../../managed_recording.py), stage-request construction.

The normal-use packet observed ASR loading, live TTS waiting, historical ASR queued as `protected_demand`, TTS completing, then ASR and diarization completing. This proves automatic priority switching/resumption; it did not establish simultaneous inference. The primary packet is private and is not copied into Git: `~/.local/state/localai/two-services-normal-20261119/{closeout.md,manager-observations.jsonl,completed.json}`. Both child exit codes were zero and transcript receipt hashes were verified.

### 2. Capacity accounting is a separate conservative constraint

`Manager._available(required)` checks both `reserved + required <= budget` and `sample.free_bytes >= reserved + required`, with fresh evidence required. The pilot capacity callback is physical Windows GPU free bytes minus configured desktop headroom; the telemetry wrapper does not add resident managed allocations back. The dashboard management-settings wrapper adjusts the declared headroom difference; it does not restore managed occupancy either. Thus an existing worker's materialized memory is already absent from physical free bytes while its full reservation is still required again by the free-space inequality. This is conservative accounting, not evidence of a GPU hardware limit. [Manager](../../../../localai-speech-managed-20261117/qualification/inference_manager/manager.py), `_available`; [pilot](../../../../localai-speech-managed-20261117/qualification/inference_manager/pilot_runtime.py), `capacity_with_headroom` and `build_pilot`; [telemetry](../../../../localai-speech-managed-20261117/qualification/inference_manager/windows_telemetry.py), `__call__` and `_validate`; [management settings](../../../../localai-speech-managed-20261117/qualification/inference_manager/management_settings.py), `apply`.

Illustration only: if physical free F=8GiB, desktop headroom H=2GiB, existing reservation R=6GiB and next reservation N=3.5GiB, the current test compares F-H=6 with R+N=9.5 and rejects. This is not a live capacity readback. Replacing the test with F-H >= N alone would ignore existing workers' unmaterialized reservation commitments, loading races and later peaks. A repair needs a documented accounting contract: committed budget, actual managed occupancy when trustworthy, pending allocation commitments, external occupancy, and fresh device-wide free space. Unknown attribution must receive no speculative credit.

Reservation arithmetic suggests candidate pairs, not proven fit: Qwen6GiB + ASR3.5GiB =9.5GiB; Qwen6GiB + diarization1.5GiB =7.5GiB. Retaining all three uses11GiB of reservations before desktop/external effects, within a12GiB manager budget but not guaranteed physically admissible. Existing2GiB desktop headroom and12GiB system-RAM limit remain independent controls. These are the reviewed packet's frozen reservations, not new measurements or proposed increases. [Private packet](#1-historical-work-is-blocked-by-policy-before-capacity-is-considered); reservation semantics in the manager source above.

### 3. Service concurrency is achievable without first proving simultaneous kernels

NVIDIA documents separate CUDA contexts as normally time-sliced, even when their memory is resident together. Therefore overlapping LocalAI running states plus progress from both services establish managed service concurrency, not simultaneous kernels. Hardware-kernel overlap requires separate timeline evidence. [NVIDIA CUDA multiple contexts](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/#multiple-contexts).

MPS enables multi-process kernel overlap and can help workloads that leave GPU execution capacity unused. It is not required merely to admit two services or interleave progress, and it does not promise a gain for saturated workloads. NVIDIA's Linux/QNX support statement does not establish MPS compatibility on this specific WSL/driver/GPU combination. Keep MPS outside the next slice. [NVIDIA MPS](https://docs.nvidia.com/deploy/mps/latest/when-to-use-mps.html).

CUDA stream priority is a scheduling hint for pending work, not an interruption/deadline guarantee. Inference: stream priorities cannot replace manager admission, bounded transcription units or measured interactive latency protection. [NVIDIA stream prioritization](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html#stream-prioritization).

### 4. Memory and observability need the right evidence

PyTorch distinguishes live tensor allocations from allocator-reserved memory. CUDA graph-private pools remain alive with graphs and captured tensors; clearing unused cache does not free live graph/model state. Pool sharing has ordering and nonconcurrent replay constraints. Inference: warm model memory must remain accounted for; do not solve concurrency by assuming `empty_cache` frees residency or by sharing independent models' graph pools. [PyTorch2.11 CUDA semantics](https://docs.pytorch.org/docs/2.11/notes/cuda.html#memory-management), including Graph memory management.

WSL's documented NVML limitations include utilization/process queries and compute-mode changes. Missing process listings are not evidence of no GPU work. Retain the supported authenticated Windows telemetry path and qualified StableTime measurement instants/freshness; distinguish telemetry failure from model failure. [NVIDIA WSL limitations](https://docs.nvidia.com/cuda/wsl-user-guide/index.html#wsl-system-requirements-and-limitations); local telemetry validation source above.

## Recommended next slice

Implement capacity-aware opportunistic admission for one TTS worker plus one transcription stage, while preserving live-first ordering, bounded work, ownership, idempotency and uncertain-outcome holds. Repair/clarify the capacity contract before removing the policy veto; otherwise removing one barrier merely exposes the other. Apply the same coexistence decision in both service and manager dispatch paths. Preserve fairness without using the three-start exception as the concurrency mechanism.

Expose workload class and structured admission evidence: protected demand, current reservations, pending commitments, headroom, sample age, and the precise denied predicate. Treat recent-voice routing as a separate explicit semantic correction; do not silently change historical checkpoints or their immutable requests.

Start with a single selected pair (Qwen + one ASR stage, or the smaller Qwen + diarization pair if current telemetry only supports that). Keep caps and default live protection unchanged; allow coexistence only when the corrected capacity decision and a frozen interactive-latency budget permit it. Stop admitting new background units when protection would be breached; let an already running bounded unit reach its checkpoint. Do not promise instantaneous preemption.

## Minimal acceptance and stop rule

1. CPU scheduler checks cover both dispatch paths, pending-load reservations, resident occupancy, stale/unknown telemetry, budget/headroom rejection, fairness, pause and unknown custody. No broad fixture program.
2. One bounded real pair through ordinary service APIs records overlapping admitted execution and independent progress, correct results, no OOM, and unchanged resource caps. Resident workers alone are insufficient proof.
3. Compare interactive queue/startup/warm completion against a comparable baseline and an explicitly frozen acceptable regression bound. Distinguish cold graph preparation, output frame count and observation/polling delay. Use StableTime service observations, not WSL elapsed-clock extrapolation.
4. Confirm background resumption after interactive completion and service health. No manual unload/reload, uncertain replay or automatic repeat of failed fixed-profile requests.

Stop after that pair. If it fails, retain the exact denial/failure evidence and address that cause. No MPS/driver migration, kernel profiling or expanded qualification is needed to close managed service concurrency.

## Source custody and limitations

Research readback used LocalAI checkout HEAD `368926c0cdf1a68269880b23de276253cad3f2bb` plus existing uncommitted integration changes. `shared_service.py`, `manager.py`, `pilot_runtime.py` and `windows_telemetry.py` bytes matched the installed qualified-holdover release by SHA256. The checkout commit alone is not the deployed identity. CodeGraph initialization reported a database-lock failure after indexing became queryable; returned code was verified against the installed file hashes. No index repair or code changes were made.

The packet did not retain per-observation physical free-memory readings, so it cannot establish how much serialization came from physical shortage versus conservative accounting. Policy serialization is source-confirmed; the amount of recoverable capacity and acceptable latency under coexistence remain acceptance questions. This note is research and a recommendation, not deployed concurrency or a completed implementation.
