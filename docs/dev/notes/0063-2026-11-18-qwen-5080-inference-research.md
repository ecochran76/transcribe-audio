# Qwen TTS speed on RTX 5080

Research date: 2026-11-18. Research only; no runtime changes or GPU experiments.

## Question and bound

Is the measured slow Qwen3-TTS-12Hz-0.6B-CustomVoice generation an expected
RTX 5080 hardware limit? Which concrete inference changes have primary evidence?
Allowed sources: model authors' documentation, implementation authors' code and
benchmark documentation, and firsthand experiment reports (explicitly weaker
than controlled benchmarks). Stop after locating a same-GPU report, a documented
optimization mechanism, and the limits of comparison to our measurements.

This supports dependable shared GPU processing for the conversation pipeline.
It improves the evidence for the operational prerequisite, without advancing
or claiming transcript contextualization maturity or production acceptance.

## Finding

Do not accept our current speed as an established hardware limit. There is
firsthand evidence of substantially faster Qwen generation on a 5080, and
implementation-author evidence that changing the inference path can materially
improve throughput. Neither establishes the cause of our specific slowdown.

## Evidence

### Same GPU: useful counterexample, not a matched benchmark

Egor4More reports RTX 5080, FlashAttention 2, Docker inside Ubuntu WSL:

| Path | Synthesis seconds | Audio seconds | Synthesis/audio |
| --- | ---: | ---: | ---: |
| Standard | 8.39 | 6.15 | 1.36 |
| Optimized streaming | 2.89 | 6.40 | 0.45 |

The report does not pin our exact checkpoint, seed, input, caps or timing
authority. It supports feasibility, not a promised local target or an exact
speedup over our short utterance. Firsthand community experiment, not a Qwen
maintainer-certified benchmark. [Original report, January 30](https://github.com/QwenLM/Qwen3-TTS/issues/89?timeline_page=1).

### Optimization has a concrete implementation

The faster-qwen3-tts authors implement static-cache CUDA-graph decoding.
Their 0.6B RTX 4090 table reports throughput rising from 0.82 to 4.78 audio
seconds per processing second, with streaming first audio falling from 800 to
156 ms. Their metric called RTF is the **inverse** of ours; do not compare the
numbers without conversion. These are author-reported results on another GPU,
not exact 0.6B CustomVoice/5080 acceptance.

Their documentation warns that static and dynamic cache kernels can produce
different numerical outputs; exact equality is tested separately in a slower
parity mode. It also calls for CUDA 12.8 PyTorch wheels on Blackwell. This is an
alternative implementation, not a Qwen-supported drop-in production guarantee.
[Backend documentation and benchmarks](https://github.com/andimarafioti/faster-qwen3-tts).

The streaming fork exposes decoder/code-predictor compilation and CUDA graphs,
supporting a broader launch-overhead hypothesis than changing one stop check.
[Optimization configuration](https://github.com/rekuenkdr/Qwen3-TTS-streaming#optimizations).

### What the model authors actually recommend

Qwen recommends FlashAttention 2 principally to reduce memory, with FP16/BF16;
this does not promise a particular throughput gain. The README also directs
users to vLLM-Omni. [Official Qwen README](https://github.com/QwenLM/Qwen3-TTS).

The current vLLM-Omni supported-model table lists Qwen 1.7B CustomVoice, Base
and VoiceDesign. That table alone does not establish support for our exact
0.6B CustomVoice checkpoint. Do not silently substitute a larger model or infer
serving capability from an older Qwen README.
[Current supported-model table](https://docs.vllm.ai/projects/vllm-omni/en/latest/models/supported_models/).

## Local evidence and interpretation

The retained local diagnostic `qwen-warm-qualified-20261118/qualification.json`
records one load, same Python PID, warm Hello synthesis 28.696 seconds for
1.84 seconds of audio (synthesis/audio 15.60). Token generation accounts for
27.929 seconds; decoding 0.677 seconds. This rules out loading alone as the
explanation for that warm sample, not runtime/driver overhead.

The matched fixed-length stop-check experiment preserved code and WAV bytes
but changed 56.345 seconds to 54.036 seconds: rejected as insufficient.
The subsequent profiler produced audio but timed out during finalization;
there is no usable device-kernel report. Python sample counts do not establish
GPU kernel costs. These are local private evidence locators, not public claims.

The historical standalone REMEDIATION.md also reports Qwen performance failure
with FlashAttention (warm synthesis/audio 3.8–4.8). Repeating FlashAttention
installation is therefore not the next justified experiment.

## Recommended bounded next action

Evaluate one pinned CUDA-graph/static-cache backend with the **existing exact
0.6B CustomVoice assets**, first checking API compatibility without CUDA.
Then compare its warm path with the unmodified baseline under the same LocalAI
manager, caps, input, seed and StableTime timing. Record load separately,
generation codes/audio duration, wall synthesis, output validity and quality;
do not require byte equality where documented numerical differences apply.
Keep normal binding/restoration and cancellation safeguards. A managed
baseline-versus-standalone control remains necessary to quantify manager
overhead; this research does not attribute it.

This note authorizes no dependency installation, model substitution, capacity
increase or further GPU run. The conclusion is an implementation lead, not a
performance fix or completed qualification.

## Authorized comparison attempt

After the operator authorized proceeding, pinned alternative release 0.2.6
(commit 5ae964a; full hash in the private trial plan) to avoid the latest release's
dependency migration. Actual-backend import/API preflight passed with CUDA calls
forbidden. The isolated stub protocol verified four calls and one model load;
it does not establish numerical correctness or performance.

One managed comparison job failed after imports and before the model-load phase.
The native receipt contains exit code 1, without the underlying exception.
A subsequent no-model PyTorch readiness check detected SM120 and free GPU memory;
this does not prove readiness at the failed worker's instant. No candidate
performance or quality verdict is available. No synthesis retry was launched.

Normal binding was restored; four services active, StableTime timing source,
no active jobs or unknown workers. Completion wake cancelled. The private
`qwen-cudagraph-comparison-20261118/diagnosis-closeout.json` records evidence and
the prepared, unexecuted sanitized startup-exception receipt mechanism. The
remaining gate is observing the actual managed startup exception before another
performance attempt, rather than assuming a CUDA or capacity cause.

## Instrumented reproduction and completed comparison

The operator requested further diagnosis. A separate one-attempt instrumented
intent preserved the original profile and request. A real-worker CPU failure
injection verified that exception type and stack locations are retained without
exception messages. The original startup failure did not reproduce: all thread,
CUDA, capacity and allocator boundaries passed. Its cause remains unproven.

The single managed job then completed all four calls with the same loaded model
and Python PID, seed 42 reset per call, unchanged resource caps. StableTime phase
observations measured:

| Call | Synthesis seconds | Audio seconds | Synthesis/audio |
| --- | ---: | ---: | ---: |
| Baseline cold | 155.462 | 4.00 | 38.866 |
| Baseline warm | 55.766 | 4.00 | 13.941 |
| Candidate first, including capture | 120.172 | 2.00 | 60.086 |
| Candidate warm | 11.371 | 3.04 | 3.741 |

Graph capture consumed 84.635 seconds. Warm throughput improved **3.727x**;
wall-time improvement alone is misleading because generated durations differ.
Peak Torch reserved memory across the experiment was 2,650,800,128 bytes;
this is not total driver/process VRAM. Numerical/audio differences were allowed
by the recorded plan. There is no listened quality pass, p95 claim, or proof
that the startup cause or the full slow-inference problem is fixed.

The manager job succeeded. The runner initially compared its fourth-call result
with the third-call WAV, causing a harness assertion failure. Saved-output
validation corrected that index without replay: all four nonempty 24kHz mono
PCM16 WAVs validated and manager PCM matched the fourth output exactly. The
original runner and failed validation evidence are retained; the runner's final
output index was corrected for future use, without resubmitting this request.
Private evidence: `qwen-cudagraph-instrumented-20261118/comparison.json` and
`output-validation.json`.

Conclusion: the inference implementation materially affects throughput on this
host; measured speed is not a fixed hardware ceiling. This experiment changes
the complete generation path, so it does not isolate kernel launch overhead as
the sole cause. The candidate still misses real-time synthesis. Production
remains unchanged. Repeated graph capture in the normal process-per-request
adapter would also impose a substantial startup cost; any eventual integration
must address manager-owned warm reuse, cancellation and release of resources,
as well as speed and quality. No residency bypass is justified by this result.

## Codec embedding graph experiment

The operator authorized continuing to the next bottleneck. The pinned backend
still issued 15 separate embedding operations plus concatenation/reduction in
Python for every audio-frame step. A separate bounded experiment captured that
exact block, retaining original weights, sampling, reduction order, backend,
caps and seed. CPU FP32/BF16 reference equivalence and actual candidate import
passed with CUDA forbidden. Native acceptance required identical codes and PCM,
plus at least 20% improvement in warm synthesis time.

| Warm path | Synthesis seconds | Audio seconds | Synthesis/audio |
| --- | ---: | ---: | ---: |
| Existing CUDA-graph backend | 12.263 | 3.04 | 4.034 |
| Additional codec embedding graph | 7.049 | 3.04 | 2.319 |

The candidate reduced matched processing time by **42.52%**, or **1.740x**
throughput. Additional graph capture cost 0.533 seconds. Baseline call 2 and
candidate calls 3/4 produced exactly equal codes and PCM; the manager-returned
PCM matched call 4. This isolates a material cost in the eager embedding block
for this paired workload. It does not isolate all remaining GPU/runtime cost,
establish p95, or pass the real-time target.

A leftover runner assertion expected the old backend's
`token_generation_complete` phase. It failed after manager success, without
invalidating saved audio. A corrected offline validator uses code hashes at
`audio_decode_started`, validates all four WAVs and compares the final manager
output with call 4. It passed without any GPU replay. The original assertion
failure and runner are retained. Private evidence is
`qwen-codec-graph-20261118/comparison.json`, `fidelity.json`, and `validate.py`.
Experimental source remains in that private debug directory; no production
performance change is deployed. Future comparisons must use the validated
four-call validator, not copy legacy runner assumptions.
