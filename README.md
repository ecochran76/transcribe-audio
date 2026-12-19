# AssemblyAI Transcription Toolkit

This repository contains two lightweight transcription CLIs and a directory watcher:

- `assembly_transcribe.py` uploads audio to AssemblyAI (extracting audio from videos first), waits for the transcript, and exports DOCX, plain text, or subtitles.
- `faster_whisper_transcribe.py` runs the same export/calendar workflow locally with `faster-whisper`, which is a good fit for an NVIDIA GPU such as an RTX 5080.
- `watch_transcriptions.py` scans one or more directories, waits for files to stop changing, and then invokes either transcription backend automatically.

Every successful transcription now also writes a machine-readable `*.transcript.json` sidecar next to the human-facing transcript outputs. The sidecar records the source media path, final media path after calendar rename, backend, recording window, event metadata when available, emitted output paths, transcript window, transcript text, and structured utterances. Calendar metadata includes `matching_calendars` so downstream readouts can see which accessible calendars overlapped the recording. The watcher stores these artifact paths in `.openclaw/watch_transcriptions_state.json` for downstream summarization, routing, and deposition.

Optional Google Calendar integration can rename files and embed event metadata. The shared calendar lookup uses an explicit provider order and, when `--use-calendar` is set, also resolves user-scoped provenance sources from `~/.local/state/transcribe-audio/provenance.config.json`. ffmpeg support enables subtitle embedding.

AssemblyAI video inputs (`.avi`, `.m4v`, `.mkv`, `.mov`, `.mp4`, `.mpeg`, `.mpg`,
and `.webm`, case-insensitive) are prepared locally as temporary FLAC audio.
Only the first audio stream is uploaded; video is omitted, with no additional
lossy encoding or forced resampling/downmixing. Temporary audio is streamed from
disk and removed after upload or failure. The original recording remains the
source for calendar timing, existing calendar renaming, and transcript outputs.
Audio-only inputs continue to upload directly. Extraction requires ffmpeg and
has a one-hour execution timeout. Missing audio, missing ffmpeg, or failed
extraction fails the AssemblyAI attempt without uploading the original video;
the watcher can then try its configured local fallback. Temporary disk space
must accommodate the decoded, losslessly compressed audio, which can exceed the
size of the original compressed audio track.

Both transcription CLIs treat an existing input path literally, including names
such as `meeting [raw recording].mp4`. When no exact path exists, they expand
wildcard patterns (including character classes and recursive patterns). This
also applies to paths passed automatically by the watcher.

The former Whisper-based automation lives in the `legacy-whisper-pipeline` tag.

## Prerequisites

- **Python 3.9+** – required for postponed annotations and the Google client libraries.
- **ffmpeg** – required for AssemblyAI video inputs, `--embed-subtitles`, and burning subtitles; optional for audio-only AssemblyAI inputs.
- **AssemblyAI account** – required to generate an API key.
- **CUDA libraries (local GPU path only)** – required when running `faster_whisper_transcribe.py` on NVIDIA hardware.

## Install Dependencies

```bash
git clone https://github.com/ecochran76/transcribe-audio.git
cd transcribe-audio
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` includes `requests`, `python-docx`, the Google Calendar client libraries, `faster-whisper`, and `pyannote.audio` for local speaker diarization.

If you plan to use `faster_whisper_transcribe.py` on Linux with NVIDIA CUDA userspace libraries managed by Python packages, install the CUDA 12/cuDNN 9 runtime packages before running the script:

```bash
pip install nvidia-cublas-cu12 nvidia-cudnn-cu12==9.*
export LD_LIBRARY_PATH="$(python -c 'import os, nvidia.cublas.lib, nvidia.cudnn.lib; print(os.path.dirname(nvidia.cublas.lib.__file__) + ":" + os.path.dirname(nvidia.cudnn.lib.__file__))')"
```

## Get an AssemblyAI API Key

1. Sign in or create an account at [AssemblyAI](https://www.assemblyai.com/).
2. Navigate to the dashboard’s API section and copy your **live** API key (the CLI does not use temporary tokens).
3. Keep the key private; it grants access to your AssemblyAI quota and billing.

## Configure Secrets

`assembly_transcribe.py` checks for AssemblyAI credentials in this order:

1. `--api-key` command-line flag.
   - Use `--api-key-prompt` (hidden input) or `--api-key-stdin` to avoid storing keys on disk.
2. `assemblyai_api_key` entry inside `api_keys.json` (searches alongside `assembly_transcribe.py` first, then the current working directory).
3. `ASSEMBLYAI_API_KEY` environment variable.

Tip: add `--print-key-sources` to see which source was used (without printing the keys).

To store the key in a file, copy the sample template and fill it in:

```bash
cp api_keys.json.sample api_keys.json
# edit api_keys.json and add your AssemblyAI (and optional OpenAI/Grok) keys
```

Optional language configuration:

- `assemblyai_language_code` defaults to `en_us` (English).
- Set it to `pt` for Portuguese transcription.

`faster_whisper_transcribe.py` reuses the same `api_keys.json` for:

- `assemblyai_language_code` as the default transcription language selection.
- `huggingface_token` for speaker diarization.
- `openai_api_key` when `--translate-to` is used.
- `openai_base_url` when using an OpenAI-compatible API for translation or readout generation.

Local diarization also requires:

- a Hugging Face token (`--hf-token`, `HF_TOKEN`, `HUGGING_FACE_TOKEN`, cached `~/.cache/huggingface/token`, or `huggingface_token` in `api_keys.json`)
- acceptance of the model agreements for `pyannote/speaker-diarization-3.1`
- on newer `pyannote.audio` releases, acceptance of `pyannote/speaker-diarization-community-1` may also be required

`api_keys.json` is already ignored by git. Use whichever option—flag, env var, or file—works best for your workflow.

## Run the CLI

Once dependencies and credentials are in place, invoke either script with one or more audio/video files. Run `python assembly_transcribe.py --help` or `python faster_whisper_transcribe.py --help` to see every option.

### Common commands

```bash
# 1. Basic DOCX transcript in-place
python assembly_transcribe.py meeting.m4a

# 2. Basic local GPU transcript in-place (skip diarization)
python faster_whisper_transcribe.py meeting.m4a --no-speaker-labels

# 3. DOCX + plain-text output in a custom folder
python assembly_transcribe.py meeting.m4a --text-output --output-dir transcripts

# 4. DOCX + plain-text output with faster-whisper
python faster_whisper_transcribe.py meeting.m4a --text-output --output-dir transcripts --no-speaker-labels

# 5. Standalone subtitles (SRT)
python assembly_transcribe.py webinar.mp4 --srt-output

# 6. Embed subtitles back into the media (requires ffmpeg)
python assembly_transcribe.py webinar.mp4 --embed-subtitles

# 7. Add Google Calendar metadata and diarization
python assembly_transcribe.py board_call.wav --use-calendar --speaker-labels

# 8. Local batch processing and diarization
python faster_whisper_transcribe.py board_call.wav --hf-token "$HUGGING_FACE_TOKEN" --speaker-labels

# 9. Local batch processing and glob expansion
python faster_whisper_transcribe.py "~/Downloads/*.mp3" --model large-v3 --compute-type float16 --no-speaker-labels

# 10. AssemblyAI batch processing and glob expansion
python assembly_transcribe.py "~/Downloads/*.mp3" --model universal-2
python assembly_transcribe.py "C:\\Calls\\*.m4a" --text-output
```

Key options:

- `--model`: Choose the AssemblyAI model (`universal` by default).
- `--language`: Set the transcription language (e.g. `pt` for Portuguese, or `auto` for detection).
- `--text-output`: Write a `.txt` transcript alongside the DOCX.
- `--srt-output`: Produce subtitles instead of DOCX (use `--docx-output` to emit both).
- `--docx-output`: Also emit DOCX when `--srt-output` is set.
- `--embed-subtitles`: Embed subtitles as a subtitle track in the source media (creates `<original> subtitled.<ext>`).
- `--translate-to`: Translate transcript + subtitles to a target language (e.g. `en`). Requires an OpenAI key (`OPENAI_API_KEY` or `openai_api_key` in `api_keys.json`).
- `--poll-interval`: Control how often the script checks AssemblyAI for job status.
- `--speaker-labels` / `--no-speaker-labels`: Toggle diarization.
- `--output-dir`: Override where outputs are saved.
- `--use-calendar`: Look up a nearby Google Calendar event and rename/add metadata.
- `--calendar-providers`: Comma-separated provider order. Supported values are `gog`, `gws`, and `google-api`; default is `gog,gws,google-api`.
- `--calendar-gog-account` / `--calendar-gog-client`: Pass explicit tenant/client selectors through to `gog`.
- `--calendar-gws-config-dir`: Set `GOOGLE_WORKSPACE_CLI_CONFIG_DIR` for `gws`.
- `--provenance-config` / `--provenance-profile`: Override the shared user-scoped provenance config or active profile used for calendar, contact, and context-source resolution.

Output contract:

- DOCX/TXT/SRT files remain the human-facing transcript outputs.
- `*.transcript.json` is the durable automation handoff for future readout, routing, and deposition stages.
- `*.readout.json` and `*.readout.md` are the AI-generated summary/readout outputs produced by `summarize_transcript.py`.
- Backend CLIs print `TRANSCRIPT_ARTIFACT_JSON=<path>` for each sidecar so service wrappers can record artifact paths without guessing filenames.

### Shared provenance config

Calendar metadata, participant identity, context workbench, route/context CLI, the watcher, and the web API share one user-scoped config:

```text
~/.local/state/transcribe-audio/provenance.config.json
```

The tracked `provenance.config.json.sample` documents the schema without real secrets. Runtime config supports `gog`, `gws`, `msgcli`, multiple `odollo` tenant profiles, and arbitrary `ical_calendar` feeds. Private iCalendar URLs may be stored as user-scoped literal `url` values or `url_ref` environment references; API responses and run manifests redact them.

Inspect and mutate the config through the shared CLI:

```bash
python provenance_config.py show
python provenance_config.py doctor
python provenance_config.py init-sample
python provenance_config.py preview-update --update-file update.json
python provenance_config.py apply-update --update-file update.json --approval-token APPLY_PROVENANCE_CONFIG_UPDATE
```

Calendar-attendee contacts can be previewed across the stored transcript corpus
and enriched through configured read-only GWS/Odollo sources. Exact email is a
source join only; it never creates a canonical person or speaker link. Apply is
explicit and writes a private, reversal-capable receipt under
`~/.local/state/transcribe-audio/contact-ingest/`:

```bash
python calendar_contact_ingest.py
python calendar_contact_ingest.py --apply \
  --approval-token INGEST_CALENDAR_ATTENDEE_CONTACTS
python calendar_contact_ingest.py --undo-receipt /path/to/receipt.json \
  --approval-token UNDO_CALENDAR_ATTENDEE_CONTACTS
```

With this config in place, direct simple CLI mode picks up configured shared calendars and iCal feeds without watcher-only flags:

```bash
python assembly_transcribe.py meeting.m4a --use-calendar --provenance-profile default
python repair_calendar_metadata.py --artifact-glob "meeting Transcript.transcript.json" --provenance-profile default --refresh-matching-calendars --apply
```

When an authoritative recording directory moves, repair dry runs can rebase
only artifact media/output path fields before calendar planning; transcript
content is never rewritten by the remap:

```bash
python repair_calendar_metadata.py \
  --artifact-glob "/new/root/* Transcript.transcript.json" \
  --path-prefix-remap "/old/root=/new/root"
```

### Clean historical calendar filenames

If older calendar-mode runs created duplicated date/title prefixes, use
`cleanup_transcript_filenames.py` from the virtual environment. It defaults to a
dry-run and refuses to apply while the watcher is active unless it is allowed to
stop and restart the service.

```bash
.venv/bin/python cleanup_transcript_filenames.py ~/Downloads ~/SyncThing/Documents/"Sound Recordings" --recursive
.venv/bin/python cleanup_transcript_filenames.py ~/Downloads ~/SyncThing/Documents/"Sound Recordings" --recursive --apply --manage-service --refresh-store
.venv/bin/python cleanup_transcript_filenames.py ~/Downloads ~/SyncThing/Documents/"Sound Recordings" --recursive --export-review ~/.local/state/transcribe-audio/filename-cleanup-review.json --include-diff-summary
.venv/bin/python transcript_filename_conflict_review.py ~/.local/state/transcribe-audio/filename-cleanup-review.json
.venv/bin/python transcript_filename_conflict_review.py --investigate-review ~/.local/state/transcribe-audio/filename-conflict-reviews/filename-conflict-review.json
.venv/bin/python transcript_filename_conflict_review.py --apply-review ~/.local/state/transcribe-audio/filename-conflict-reviews/filename-conflict-review.json --audit-output ~/.local/state/transcribe-audio/filename-conflict-reviews/filename-conflict-review-audit.json
.venv/bin/python transcript_filename_conflict_review.py --apply-review ~/.local/state/transcribe-audio/filename-conflict-reviews/filename-conflict-review.json --apply --approval-token APPLY_FILENAME_CONFLICT_REVIEW --manage-service --refresh-store
.venv/bin/python cleanup_transcript_filenames.py ~/Downloads ~/SyncThing/Documents/"Sound Recordings" --recursive --resolve-reviewed-conflicts
.venv/bin/python cleanup_transcript_filenames.py ~/Downloads ~/SyncThing/Documents/"Sound Recordings" --recursive --apply --manage-service --refresh-store --resolve-reviewed-conflicts
.venv/bin/python cleanup_transcript_filenames.py ~/Downloads ~/SyncThing/Documents/"Sound Recordings" --recursive --apply --manage-service --refresh-store --resolve-identical-conflicts
```

The cleanup derives canonical names from each transcript sidecar's calendar
event, renames only non-conflicting files, rewrites sidecar path fields, updates
watcher state, and can refresh `~/.transcripts` rows for changed sidecars.
Use `--export-review` when dry-run reports skipped conflicts; the review file
lists the event metadata, proposed operations, existing targets, and suggested
manual action for each ambiguous artifact. Add `--include-diff-summary` to
include privacy-conscious line counts, similarity ratios, and conflict
classifications without embedding transcript excerpts. Use
`transcript_filename_conflict_review.py` to turn that export into a local
operator decision template and Markdown report with explicit choices:
`preserve_both`, `quarantine_old`, `keep_target`, or `needs_investigation`. Use
`--investigate-review` to generate a private local report with bounded diff
snippets for pending items; do not commit those generated reports because they
can contain transcript text. Use
`--apply-review` as a dry-run over an edited decision template; live mutation
requires `--apply --approval-token APPLY_FILENAME_CONFLICT_REVIEW`. Only
`quarantine_old` moves files; `preserve_both` and `keep_target` are recorded
no-op decisions, while `pending` and `needs_investigation` are skipped. Use
`--resolve-reviewed-conflicts` first as a dry-run to report conflicts classified
as `metadata_or_format_only_candidate`; in apply mode it quarantines the old
conflict files, moves non-conflicting outputs, and rewrites sidecar pointers.
Use
`--resolve-identical-conflicts` only after review; it compares transcript JSON
text, TXT text, and DOCX paragraph text, then moves redundant old conflict files
to `~/.local/state/transcribe-audio/filename-cleanup-quarantine/` instead of
deleting them.

Local faster-whisper options:

- `--device`: `auto`, `cuda`, or `cpu` (`auto` prefers CUDA).
- `--compute-type`: CTranslate2 precision/quantization (`float16` is a good RTX default).
- `--batch-size` / `--no-batch`: Control batched inference.
- `--vad-filter` / `--no-vad-filter`: Toggle silence filtering before transcription.
- `--hf-token`: Provide the Hugging Face token used to load the pyannote diarization pipeline.
- `--min-speakers` / `--max-speakers`: Hint the expected speaker count to the diarization model.

Note: `faster_whisper_transcribe.py` now performs local speaker diarization via `pyannote.audio` when `--speaker-labels` is enabled. If you want the fastest local transcript without diarization overhead, use `--no-speaker-labels`.

## Automatic Watcher Service

`watch_transcriptions.py` is the missing glue for the mobile-recording workflow: it scans a directory, waits for files to become stable, remembers what it has already processed, and then launches either `assembly_transcribe.py` or `faster_whisper_transcribe.py` with the CLI flags you choose.

Typical flow:

- SyncThing drops a half-written `My Recording*.m4a` into `~/Downloads`
- the watcher notices the file but does nothing while size/mtime are still moving
- once the file has been unchanged for the configured settle window, the watcher transcribes it
- `--use-calendar` still works, so the final outputs can be renamed around the matching meeting

### Configure the watcher

Start from the sample config:

```bash
cp watch_transcriptions.json.sample watch_transcriptions.json
```

Example job:

```json
{
  "name": "downloads-assembly",
  "watch_dir": "~/Downloads",
  "glob": "My Recording*.m4a",
  "backend": "assembly",
  "settle_seconds": 120,
  "scan_interval": 30,
  "calendar": {
    "enabled": true,
    "providers": ["gog", "gws", "google-api"],
    "calendar_id": "primary",
    "provenance_profile": "default",
    "gog": {
      "account": "me@example.com",
      "client": "work"
    },
    "gws": {
      "config_dir": "~/.config/gws-work"
    }
  },
  "readout": {
    "enabled": true,
    "provider": "openai-compatible",
    "model": "gpt-4o-mini"
  },
  "store": {
    "enabled": true,
    "store_dir": "~/.transcripts",
    "embedding_provider": "ollama",
    "embedding_model": "ollama/nomic-embed-text"
  },
  "cli_args": ["--text-output"]
}
```

Important fields:

- `watch_dir`: directory to scan
- `glob`: filename pattern matched against the basename, for example `My Recording*.m4a`
- `backend`: `assembly` or `faster_whisper`
- `settle_seconds`: how long the file must remain unchanged before processing
- `scan_interval`: how often the watcher scans
- `failure_retry_seconds`: how long to wait before retrying a failed file
- `cli_args`: flags forwarded to the chosen transcription script
- `readout`: optional post-processing config; when enabled, the watcher runs `summarize_transcript.py` for each emitted transcript artifact
- `store`: optional transcript-store config; when enabled, the watcher ingests emitted transcript artifacts and generated readouts into `~/.transcripts`
- `enabled`: optional boolean to turn jobs on/off without deleting them
- `calendar.provenance_profile`: optional shared provenance profile; private feeds and shared-calendar source lists should live in `~/.local/state/transcribe-audio/provenance.config.json`, not in watcher config

## Intelligence Readouts

Generate a structured readout from an existing transcript artifact:

```bash
python summarize_transcript.py "meeting Transcript.transcript.json" \
  --provider openai-compatible \
  --model gpt-4o-mini
```

The OpenAI-compatible provider resolves credentials from `--openai-api-key`, `OPENAI_API_KEY`, or `openai_api_key` in `api_keys.json`. It resolves the API base URL from `--base-url`, `OPENAI_BASE_URL`, or `openai_base_url` in `api_keys.json`.

Readouts include:

- summary, participants, topics, key decisions, action items, unresolved questions
- matter candidates and memory candidates for later routing/review stages
- risks and next steps

When the transcript artifact has `event.matching_calendars`, `summarize_transcript.py` passes it in a dedicated `calendar_context` block. The readout prompt tells the provider to treat calendar names and overlapping event summaries as evidence for meeting type, likely matter candidates, and memory candidates without treating them as proof.

The `openai-compatible` and `codex-exec` providers are implemented. The `codex-exec` provider runs `codex exec` with read-only sandboxing and no approvals, captures the final message, and validates it as the same readout JSON shape. Provider seams remain for `auracall` and `openclaw`. Watcher readout failures are logged and do not mark transcription itself as failed.

## Matter Routing Dry Run

Create an auditable route decision from an existing transcript artifact and readout:

```bash
python route_transcript.py "meeting Transcript.transcript.json" "meeting Transcript.readout.json"
```

This writes a `*.route.json` decision containing route candidates, confidence, evidence, rejected alternatives, fallback behavior, and a `provenance_pack`. Current provenance comes from calendar metadata already stored in the transcript artifact, including `event.matching_calendars`. Low-confidence decisions write a local review queue item under `~/.local/state/transcribe-audio/review-queue/` unless `--no-review-queue` is passed.

Archive stale local review queue items whose referenced route-decision files no
longer exist:

```bash
python review_queue_maintenance.py --audit-output /tmp/stale-route-review-audit.json
python review_queue_maintenance.py --apply --approval-token ARCHIVE_STALE_ROUTE_REVIEWS \
  --audit-output ~/.local/state/transcribe-audio/review-queue-archive/stale-route-review-archive-audit.json
```

The command is dry-run by default. Apply mode moves only stale
`*.route-review.json` files into
`~/.local/state/transcribe-audio/review-queue-archive/<run-id>/`.

Add live read-only Google Workspace provenance with `gws`:

```bash
python route_transcript.py "meeting Transcript.transcript.json" "meeting Transcript.readout.json" \
  --gws-provenance
```

The `gws` adapter can refresh Calendar event details and search Drive file metadata into the same `provenance_pack`. Generated Drive queries default to precise filename intersections to avoid noisy full-text matches; pass `--gws-drive-query` when you want a broader or hand-tuned Drive search. Use `--gws-config-dir` for a non-default `gws` tenant/profile.

Add read-only Graphiti/OpenClaw advisory provenance:

```bash
python route_transcript.py "meeting Transcript.transcript.json" "meeting Transcript.readout.json" \
  --graphiti-provenance \
  --graphiti-group transcribe_audio_main \
  --graphiti-group openclaw_ec_main
```

The Graphiti adapter queries compact calendar/readout terms, not raw transcript text. Graphiti facts and episodes are stored as provenance; Graphiti nodes may add low-confidence advisory route candidates. These candidates are evidence for review, not deposition authority, and can be disabled with `--no-graphiti-candidates`.

Add read-only Odollo/Odoo provenance from configured contacts and log notes:

```bash
python route_transcript.py "meeting Transcript.transcript.json" "meeting Transcript.readout.json" \
  --odollo-provenance
```

The Odollo adapter queries compact meeting, attendee, and readout terms against the configured production profiles `soylei-prod` and `saber-prod` by default. It adds `odollo_contact` and `odollo_log_note` sources to the route provenance pack, using Odoo record identifiers and subjects/dates without storing raw log-note bodies. Use repeated `--odollo-profile` flags to narrow or change tenants.

Use the shared provenance config for GWS/Odollo context sources:

```bash
python route_transcript.py "meeting Transcript.transcript.json" "meeting Transcript.readout.json" \
  --configured-provenance --provenance-profile default
```

This resolves the `context_workbench` workflow source list from `provenance.config.json` while preserving the existing explicit `--gws-provenance` and `--odollo-provenance` flags for one-off diagnostics.

Non-calendar provenance is quality-filtered before it can support a selected route or contextual reread. The filter scores source-specific identity fields against compact meeting/readout/participant terms: Drive file names/snippets, Odollo contact identity, Odollo note subjects, and Graphiti labels/previews. It ignores retrieval-control metadata such as Graphiti queries and Odollo matched-term lists. Weak sources are written to `provenance_pack.excluded_sources` with `quality_status`, `quality_score`, and `quality_reason`. Route warnings record exclusion counts and are copied into contextual reread metadata and deposition previews. Use `--provenance-quality-threshold` to tune the required match count or `--no-provenance-quality-filter` for diagnostic runs only.

Generate an upgraded contextual reread from the selected route:

```bash
python contextual_reread.py \
  "meeting Transcript.transcript.json" \
  "meeting Transcript.readout.json" \
  "meeting Transcript.route.json" \
  --provider codex-exec
```

This writes `*.contextual.readout.json` and `*.contextual.readout.md`. The reread prompt includes the prior readout, selected route candidate, and a compact supporting-context packet from cited route provenance sources. The output JSON records the exact supporting source list under `contextualization.supporting_context_sources`.

## Deposition And Memory-Harvest Preview

Create a no-write preview plan from a contextual readout:

```bash
python deposition_preview.py \
  "meeting Transcript.contextual.readout.json" \
  --route "meeting Transcript.route.json" \
  --local-root ~/Transcripts/Reviewed \
  --graphiti-group transcribe_audio_main
```

The preview writes `*.deposit-preview.json`. It can describe proposed local, Google Drive, and Odoo deposition actions, but every action is `status: preview` and records `writes_enabled: false`. Memory harvest candidates are taken only from structured `memory_candidates` fields in the readout; raw transcript text is not harvested.

Apply only the local filesystem actions from a reviewed preview:

```bash
python deposition_apply.py "meeting Transcript.deposit-preview.json"
```

This writes `*.deposit-apply.json`. Only `local_filesystem` actions are applied; Google Drive, Odoo, and Graphiti-related actions are skipped. Existing destination files with the same hash are skipped idempotently, while conflicting filenames are versioned.

Preview reviewed Graphiti memory-harvest candidates without writing:

```bash
python memory_harvest_apply.py "meeting Transcript.deposit-preview.json"
```

This writes `*.memory-harvest-apply.json` with planned `graphiti-runtime benchmark-write` commands. It refuses previews that require review or carry warnings unless the operator passes `--allow-review-required` or `--allow-warnings` after review. No temporary memory body files are written in dry-run mode.

Create an operator review template:

```bash
python memory_harvest_apply.py "meeting Transcript.deposit-preview.json" --init-review
```

This writes `*.memory-harvest-review.json` with one entry per structured memory candidate. Set each candidate `decision` to `approved`, `rejected`, or `pending`; rejected and pending candidates are carried into the apply audit as non-written statuses.

Apply approved memory candidates to Graphiti only with an explicit approval token:

```bash
python memory_harvest_apply.py "meeting Transcript.deposit-preview.json" \
  --review-file "meeting Transcript.memory-harvest-review.json" \
  --apply \
  --approval-token APPROVE_GRAPHITI_MEMORY_HARVEST
```

The apply path writes only approved structured `memory_candidates` from the readout-derived preview. It does not harvest raw transcript text. Use repeated `--candidate-id` flags to narrow the reviewed subset further. By default, each approved candidate gets a Graphiti discovery duplicate preflight before write; exact same-candidate replays are skipped as `duplicate_skipped`, and failed duplicate checks stop the candidate as `duplicate_check_failed`. The Graphiti runtime still performs its own queue/write/readback verification; the apply result records compact review, duplicate-check, and write status fields without storing raw Graphiti stdout/stderr.

## User-Scoped Transcript Store

Initialize and search the local store:

```bash
python transcript_store.py init
python transcript_store.py ingest "meeting Transcript.transcript.json" "meeting Transcript.readout.json"
python transcript_store.py search "Tempo Chemical concrete sealer"
python transcript_store.py search "Tempo Chemical concrete sealer" --kind transcript --context
python transcript_store.py search "Tempo Chemical concrete sealer" --kind transcript --context --context-format compact-json
python transcript_store.py context "<document-id-from-search>" --chunk-index 5
```

The store lives under `~/.transcripts`: `transcripts.sqlite3` holds metadata, text, FTS indexes, document vectors, and chunk vectors, while copied JSON artifacts live under `~/.transcripts/artifacts/`. Search combines SQLite FTS5 lexical results with local Ollama embeddings by default (`ollama/nomic-embed-text`), chunks long documents before embedding, and returns a `best_chunk` snippet/score for precise segment hits. Transcript chunks also carry character offsets, utterance time ranges, speaker lists, and utterance counts when the source artifact has structured utterances. Use `search --context` to open the top hit directly, or `context` with a search result `id` and `best_chunk.chunk_index` to print nearby transcript chunks plus a media seek hint when the artifact records `working_media_path` or `source_media_path`. `context --format compact-json` and `search --context --context-format compact-json` emit pure single-line JSON for `jq` and other machine consumers. `openai-compatible` embeddings are also supported with `OPENAI_API_KEY` and optional `OPENAI_BASE_URL`; `debug-hash` is reserved for tests and offline debugging, not production semantic search.

Preview the oldest-forward speaker identity evaluation corpus without writing
campaign state or executing App Intelligence:

```bash
python speaker_evaluation_campaign.py preview \
  --store-root ~/.transcripts \
  --runtime-root ~/.local/state/transcribe-audio/speaker-evaluation-campaigns \
  --batch-size 10
```

The deterministic JSON manifest accounts for every transcript row, reports
source-versus-stored artifact availability, identifies exact normalized-text
duplicate clusters, and reserves the first `K` reviewable rows plus the next
`K` blind holdout candidates. It records commit, model-route, rubric, schema,
and redacted provenance-config fingerprints without emitting transcript text
or creating the runtime directory. Candidate roles are not ground truth;
operator-reviewed gold records remain private and are added only by the later
review workflow.

Apply the reviewed manifest through the local API with
`APPLY_SPEAKER_EVALUATION_CAMPAIGN_MANIFEST`. Applied campaign directories and
files are private (`0700`/`0600`) under
`~/.local/state/transcribe-audio/speaker-evaluation-campaigns/`. The campaign
API provides status and private case-review packets without reading gold:

```text
POST /api/speaker-evaluation-campaigns/apply
GET  /api/speaker-evaluation-campaigns/<campaign_id>
GET  /api/speaker-evaluation-campaigns/<campaign_id>/cases/<document_id>/review-packet
POST /api/speaker-evaluation-campaigns/<campaign_id>/cases/<document_id>/gold
POST /api/speaker-evaluation-campaigns/<campaign_id>/freeze
```

Gold writes require `RECORD_SPEAKER_EVALUATION_GOLD`, validate calendar,
speaker, mixed/non-person/unknown, cross-label grouping, person-reference, and
reviewer fields, and append corrections with an explicit superseded gold ID.
They never alter a prior record. Freezing requires
`FREEZE_SPEAKER_EVALUATION_GOLD_BATCH` and exactly `K` current
`eligible_known` cases. Gold and freeze records explicitly declare prediction
visibility as excluded; later baseline prompts must not read these paths.

Use the compact packet recipe helper when you want the next downstream commands without manually copying paths:

```bash
python transcript_store.py search "Tempo Chemical concrete sealer" --kind transcript --context --context-format compact-json \
  | python scripts/context_packet_recipe.py --store --with-provenance
```

The helper is non-mutating. It reads the compact context packet, extracts `context.document.source_path`, and prints shell commands for `summarize_transcript.py`, `route_transcript.py`, and `contextual_reread.py`. Pass `--readout` and `--route` when those artifact paths already exist.

To preview or explicitly execute the same steps, use `context_packet_apply.py`. Preview is the default; nothing runs unless `--apply` is present:

```bash
python transcript_store.py search "Tempo Chemical concrete sealer" --kind transcript --context --context-format compact-json \
  | python scripts/context_packet_apply.py --store --with-provenance

python transcript_store.py search "Tempo Chemical concrete sealer" --kind transcript --context --context-format compact-json \
  | python scripts/context_packet_apply.py --apply --store --with-provenance --provider-timeout 600 --timeout 900
```

When executing, the helper captures `READOUT_JSON=...` and `ROUTE_DECISION_JSON=...` from stdout and passes those generated artifact paths into the later steps. Passing `--readout` or `--route` skips that generation step and uses the existing artifact.

Child commands default to the repo-local `.venv/bin/python` when present so they inherit installed runtime dependencies. Use `--python` to override the child interpreter. `--timeout` guards each child process, while `--provider-timeout` is passed through to `summarize_transcript.py` and `contextual_reread.py` for slower LLM providers such as `codex-exec`.

Completed `--apply` runs write a manifest under `~/.local/state/transcribe-audio/context-packet-runs/` by default. The manifest records the transcript path, selected store document/chunk, generated readout/route/contextual-readout paths, and sanitized step metadata without raw stdout/stderr. Use `--manifest-dir` to override the runtime location or `--no-manifest` to suppress the manifest.

Inspect recent manifests without browsing the runtime directory:

```bash
python scripts/context_packet_apply.py --list-manifests
python scripts/context_packet_apply.py --list-manifests --format json --limit 20
```

Generated readouts can be ingested automatically with `--store`, and watcher jobs can set `"store": {"enabled": true}` to ingest emitted transcript sidecars plus generated readouts after each successful transcription:

```bash
python summarize_transcript.py "meeting Transcript.transcript.json" --provider codex-exec --store
python contextual_reread.py "meeting Transcript.transcript.json" "meeting Transcript.readout.json" "meeting Transcript.route.json" --provider codex-exec --store
```

Set `TRANSCRIPTS_STORE=true` for transcription runs to ingest emitted transcript sidecars into `~/.transcripts`. Override the runtime home with `--store-dir` on readout commands or `TRANSCRIPTS_STORE_DIR` for transcription.

Backfill existing artifact files deterministically:

```bash
# Review what would be selected and whether each file would insert, update, or skip.
python transcript_store.py backfill ~/Downloads --modified-within-days 14 --dry-run

# Apply the same backfill. Already-current artifacts are skipped without re-embedding.
python transcript_store.py backfill ~/Downloads --modified-within-days 14
```

Useful filters include `--kind transcript`, `--kind readout`, repeated `--pattern`, `--recursive`, `--limit`, `--exclude`, and `--force` when you intentionally want to re-ingest current artifacts. Default excludes skip copied store internals such as `*/store/artifacts/*` and `*/transcripts-store-*/*`; add `--exclude '*/pytest-of-*/*'` for broad `/tmp` scans.

Import older transcript outputs that predate `*.transcript.json` sidecars:

```bash
# Dry-run by default: discovers legacy TXT/DOCX transcript outputs.
python legacy_transcript_import.py ~/HistoricalTranscripts --recursive --media-root ~/HistoricalRecordings

# Apply: synthesize sidecars under ~/.transcripts/legacy-artifacts and ingest them.
python legacy_transcript_import.py ~/HistoricalTranscripts --recursive --media-root ~/HistoricalRecordings --apply
```

For mounted folders where Python directory walks are slow, generate media paths with `find` and pass a newline-delimited index:

```bash
find ~/HistoricalRecordings -type f \( -iname '*.m4a' -o -iname '*.mp3' -o -iname '*.wav' \) -print > /tmp/media-index.txt
python legacy_transcript_import.py ~/HistoricalTranscripts --recursive --media-index-file /tmp/media-index.txt --apply
```

The legacy importer supports `*Transcript.txt` and `*Transcript.docx` by default. It extracts transcript text, attempts to match nearby source recordings by basename, writes synthesized private sidecars only under `~/.transcripts/legacy-artifacts/`, marks them with `legacy_import.needs_enrichment=true`, and then sends them through the normal store ingestion path. Use `--embedding-provider ollama` for production semantic indexing, or `--embedding-provider debug-hash` only for tests/offline validation.

Filename matching prefers a unique exact basename, then one unambiguous whole-word partial match. Generic stems such as `Recording`, `audio`, and `zoom_0` are usable only for a unique exact match. Weak or tied candidates remain unbound; source provenance still needs independent verification. These rules also apply to the later legacy media-link pass.

Duplicate protection is enabled by default. The importer skips candidates with the same source transcript hash or the same normalized title as an existing stored transcript, and also skips duplicate hashes/titles within the same batch. Use `--no-dedupe` only for diagnostic runs where you intentionally want duplicate rows. Use `--no-media-match` when importing from large mounted Shared Drives and you want transcript indexing first, with recording/blob matching deferred to a later targeted pass.

List stored transcripts that still need first-pass readouts:

```bash
python transcript_store.py first-pass-summary-queue --format text
python transcript_store.py first-pass-summary-queue --format commands --provider openai-compatible --limit 10
```

The queue de-dupes same-hash or same-title rows by default so batch preparation does not waste provider calls. Use `--no-dedupe` only when you are auditing duplicate rows.

For AuraCall-backed burst processing, use the project-bound `Transcripts`
client env. Single-agent runs may set `AURACALL_AGENT_ID=<agent_id>` to produce
the stable `agent:<agent_id>` model without copying browser/runtime details
into this repo. When `AURACALL_DISPATCH_TEAM` is present, the batch script
submits a single AuraCall response batch with top-level dispatch-pool routing
and AuraCall assigns each child request to the next available tenant agent:

```bash
python scripts/auracall_legacy_enrichment_batch.py \
  --env-file ~/.local/state/transcribe-audio/auracall-transcripts.env \
  prepare --limit 5 --store \
  --manifest ~/.local/state/transcribe-audio/first-pass-summary-batches/first-pass-summary-prepare.json

python scripts/auracall_legacy_enrichment_batch.py \
  --env-file ~/.local/state/transcribe-audio/auracall-transcripts.env \
  enqueue --limit 25 --store

python scripts/auracall_legacy_enrichment_batch.py \
  --env-file ~/.local/state/transcribe-audio/auracall-transcripts.env \
  status ~/.local/state/transcribe-audio/auracall-batches/<manifest>.json --materialize --store

python scripts/check_readout_quality.py \
  --manifest ~/.local/state/transcribe-audio/first-pass-summary-batches/<manifest>.json \
  --format text
```

The `prepare` command writes a dry-run manifest and never submits provider work. The `enqueue` command submits all selected readout requests to AuraCall in one response batch. AuraCall owns browser concurrency and interaction rate limits; this repo keeps the transcript payloads complete and later materializes completed responses into `*.readout.json` and `*.readout.md`.
Prepare/enqueue manifests include redacted `auracall_readiness` readback from
AuraCall `GET /v1/config/agent-choices`: selected agent/team ids, ready browser
bindings, dispatch-pool members, project binding summary, counts, and API
route links. The readiness block records only whether an API key is configured;
it does not store or return the secret. `GET /api/intelligence/config` exposes
the same redacted readiness for the review console.
Run `check_readout_quality.py` after materialization and before scaling batch size; it verifies readout JSON shape, paired Markdown artifacts, source-artifact links, and core routing/memory fields without reading raw transcript text into the report.
The current dispatch-pool team is `transcribe-audio-chatgpt-pro-pool`, bound to
the `Transcripts` project across the ChatGPT Pro runtime profiles. Project sync
is intentionally disabled, so differences in existing project instructions,
files, or settings remain operator-visible rather than an execution error.

Link already-imported legacy transcripts to recordings later, using an explicit media index instead of rescanning mounted drives:

```bash
find ~/HistoricalRecordings -type f \( -iname '*.m4a' -o -iname '*.mp3' -o -iname '*.wav' \) -print > /tmp/media-index.txt
python legacy_media_link.py --media-index-file /tmp/media-index.txt
python legacy_media_link.py --media-index-file /tmp/media-index.txt --apply
```

`legacy_media_link.py` updates only matched legacy sidecars, re-ingests them through the store, and registers copied blobs under `~/.transcripts/blobs/`.

## Transcript Review API

Start the local read API for the planned React review console:

```bash
python transcript_api.py --store-dir ~/.transcripts --host 127.0.0.1 --port 18876
```

The API exposes `/api/library`, `/api/conversations`, `/api/review-queue`, `/api/intelligence/providers`, `/api/intelligence/smokes`, `/api/intelligence/smoke-jobs`, `/api/intelligence/config`, `/api/automation/config`, `/api/provenance/config`, `/api/provenance/config/doctor`, `/api/provenance/config/preview`, `/api/provenance/config/apply`, prepared App Intelligence run ledgers under `/api/intelligence/runs`, App Intelligence session-start preflight/control-plane start/model-turn preflight, prompt-packet review, registered run artifact reads, replay manifests, send-preflight, gated model-turn send, turn-status capture, structured-decision validation, ledger-only structured-decision apply, local human-review annotation/resolution, fork-branch preflight, and rollback preflight under `/api/intelligence/runs/<run_id>/...`, first-pass summary batch actions under `/api/review-queue/first-pass-summaries/`, `/api/search`, `/api/documents/<id>`, `/api/documents/<id>/related`, `/api/documents/<id>/context`, and range-capable `/api/blobs/<blob_id>` routes over the user-scoped store and runtime state. `GET /api/conversations` groups transcript, first-pass readout, and contextual readout artifacts by source transcript, supports `kind` and `query` filters for server-backed Library search, and returns workflow/media metadata without returning artifact text or reading artifact files. `GET /api/provenance/config` returns the redacted shared provenance config plus resolved calendar/contact settings; preview/apply endpoints deep-merge local config updates and apply requires `approval_token=APPLY_PROVENANCE_CONFIG_UPDATE`. `GET /api/automation/config` returns user-scoped stage automation policy for ingestion, transcription, initial summary, speaker identity, context collection, and final readout; preview/apply endpoints mutate only `~/.local/state/transcribe-audio/automation.config.json` or `TRANSCRIPTS_AUTOMATION_CONFIG`, apply requires `approval_token=APPLY_AUTOMATION_CONFIG_UPDATE`, and config inspection never runs workflow stages. `GET /api/conversations/<document_id>` returns one conversation workspace payload with selected/source/summary/contextual documents, extracted participants, and linked media from the store. `GET /api/documents/<id>/related` resolves readout `source_artifact_path` links back to stored source transcripts and lists readouts/contextual readouts derived from a selected transcript. `GET /api/intelligence/smokes` reports latest smoke evidence metadata without reading screenshot or artifact contents. `POST /api/intelligence/smoke-jobs` queues only allowlisted smoke/cleanup commands with explicit approval tokens and writes job records under the user-scoped state directory; it does not accept arbitrary shell input. `GET /api/intelligence/smoke-jobs/<job_id>/tail` reads only bounded stdout/stderr tails for a recorded smoke job and confines output paths to the smoke-job directory. `GET /api/intelligence/runs/<run_id>` includes structured decision history, prompt/status artifact paths, and event-log preflight artifact records for read-only replay inspection in the console, `GET /api/intelligence/runs/<run_id>/replay-manifest` returns ordered artifact metadata without reading content, and `GET /api/intelligence/runs/<run_id>/artifacts?path=<path>` serves only artifacts already recorded in that run ledger or event log. `intelligence_config.py` centralizes task-level provider/model/timeout routing and resolves from built-in defaults, `~/.local/state/transcribe-audio/intelligence.config.json`, `TRANSCRIPTS_INTELLIGENCE_CONFIG`, per-task environment overrides, and explicit CLI/API overrides. `automation_config.py` centralizes workflow stage automation policy and is surfaced in the React console's Settings tab. `provenance_config.py` centralizes user-scoped calendar, contact, and context-source routing and is surfaced in the React console's Provenance tab. The review queue includes route reviews, App Intelligence `ask_for_human_review` decisions, filename conflicts, and first-pass summary counts. The first-pass prepare endpoint writes a dry-run manifest only; submit requires that prepared manifest and an approval token. The selected-conversation one-click initial summary endpoint prepares that scoped manifest and submits it in one reviewed call using the same `SUBMIT_FIRST_PASS_SUMMARY_BATCH` approval token. The App Intelligence prepare endpoint creates only a local run ledger; it does not start app-server sessions or provider work. The session-start preflight endpoint validates readiness and can optionally append a preflight event, but it never starts app-server sessions or provider work. The session-start endpoint starts only the managed Codex app-server control-plane daemon for a prepared ledger and records events before any model turn. The model-turn preflight endpoint writes reviewable prompt artifacts only and does not send prompts; `GET /api/intelligence/runs/<run_id>/prompt-packets/<packet_id>` reads packet JSON/text for inspection and surfaces the future `SEND_APP_SERVER_MODEL_TURN` token without using it. `POST /api/intelligence/runs/<run_id>/prompt-packets/<packet_id>/send-preflight` requires that token and validates packet eligibility while still returning `will_send_prompt=false` and `will_write_event=false`. `POST /api/intelligence/runs/<run_id>/prompt-packets/<packet_id>/send` uses the same token to start one Codex app-server turn, records thread/turn ids and captured app-server events, and still returns `will_execute_downstream_action=false`. `POST /api/intelligence/runs/<run_id>/turn-status` requires `CAPTURE_MODEL_TURN_STATUS`, captures output to a run artifact, and still returns `will_execute_structured_decision=false`. `POST /api/intelligence/runs/<run_id>/structured-decision/validate` requires `VALIDATE_STRUCTURED_DECISION`, validates and records accepted/rejected decision metadata, and still returns `will_execute_host_action=false`. `POST /api/intelligence/runs/<run_id>/structured-decisions/<decision_id>/apply` requires `APPLY_STRUCTURED_DECISION`, currently records validated `continue_current_branch`, `stop`, and `ask_for_human_review` decisions in the local ledger, and still returns no external action, write-bearing action, fork, or rollback. `continue_current_branch` leaves the run open as `current_branch_continued`. `POST /api/intelligence/runs/<run_id>/structured-decisions/<decision_id>/human-review` requires `RECORD_HUMAN_REVIEW_DECISION` and only annotates, resolves, or reopens the local ledger review state. `POST /api/intelligence/runs/<run_id>/structured-decisions/<decision_id>/fork-preflight` requires `PREVIEW_FORK_BRANCHES` and writes a preview artifact without creating threads, modifying branches, or running provider work. `POST /api/intelligence/runs/<run_id>/structured-decisions/<decision_id>/rollback-preflight` requires `PREVIEW_ROLLBACK` and writes a preview artifact without modifying branches, reverting artifacts, creating threads, or running provider work. When `frontend/dist/` exists, the same server serves the built React console at `/`. Transcript ingestion registers existing source recordings as copied blobs under `~/.transcripts/blobs/` and links them to documents through SQLite pointers, so the UI can play recordings without streaming arbitrary original filesystem paths. If the service environment cannot find `codex` on `PATH`, set `TRANSCRIPTS_CODEX_BIN` or pass `--codex-bin /absolute/path/to/codex` so `codex-app-server` readiness can be reported. See `docs/dev/transcript-review-api.md` for the endpoint contract.

### Contacts Receipts identity lookup

Configure the transcript API process with `TRANSCRIBE_CONTACTS_URL` (provider
origin), `TRANSCRIBE_CONTACTS_TOKEN` (read-only provider bearer restricted to the
target perspective), `TRANSCRIBE_CONTACTS_PERSPECTIVE`, and a distinct
`TRANSCRIBE_CONTACTS_ACCESS_TOKEN` for trusted connector callers. Supply the
caller token as a bearer on both endpoints. Keep both tokens in private service
environment files.

- `GET /api/contacts-receipts/identities?query=<text>` returns candidates in the
  configured perspective, including provisional identities visible there.
- `GET /api/contacts-receipts/identities/<native-UUID>?revision=<revision>`
  returns the selected reference and provider qualification. The optional
  revision pins the lookup to the reference the operator reviewed and a stale
  revision returns 409. Accepted, current provider references qualify as exact.

### Assign a reviewed speaker to a Contacts Receipts person

Start with the conversation identity review and the accepted Contacts Receipts
person reference. If no person matches, complete deduplication and create the
person in Contacts Receipts first. An accepted individual can be assigned
before enrichment is complete. The contact remains available if the separate
speaker assignment fails.

Send confirmed references through the conversation speaker assignment API or
the local stdio MCP adapter. Install the optional adapter dependencies with
`python -m pip install -r requirements-mcp.txt`, then start it from an MCP
client with `python transcript_mcp.py --api-origin http://127.0.0.1:18876`.
Set `TRANSCRIBE_CONTACTS_ACCESS_TOKEN` in the client's private environment.
See [the assignment contract](docs/dev/transcript-review-api.md#reviewed-speaker-assignments)
for fields, tool names, and recovery from conflicts.


`POST /api/documents/<id>/retranscription/preflight` is the first conversation-workflow action contract: it resolves the source recording blob, backend, planned outputs, and command preview while reporting `will_queue=false`, `will_run_transcription=false`, and `will_write_files=false`. `POST /api/documents/<id>/retranscription/queue` requires `approval_token=QUEUE_RETRANSCRIPTION_JOB` and writes a durable manifest under `~/.local/state/transcribe-audio/retranscription-jobs/` without starting a backend or writing transcript outputs.

The M1/M2/P09 conversation workspace also exposes local-only review-loop actions. `GET /api/conversations/<id>/first-pass-summary`, `/identity-review`, `/context-workbench`, and `/final-preview` return selected-summary state, speaker/contact review state, provenance context, participant identity state, and deposition/memory preview summaries for the selected conversation. `POST /api/conversations/<id>/first-pass-summary/prepare` writes a one-request dry-run manifest scoped to the conversation source transcript and includes the participant identity bundle for the readout provider; `/submit` still requires `approval_token=SUBMIT_FIRST_PASS_SUMMARY_BATCH`, `/run` prepares and submits that selected initial-summary request in one reviewed call using the same token, and `/status` can materialize completed readouts back into the store. `POST /api/conversations/<id>/identity-review` records legacy defer or readout delegation for labels without canonical history and queues deferred speaker work under `~/.local/state/transcribe-audio/review-queue/`. `POST /api/conversations/<id>/context-workbench/preview` and `/queue` write local context-run manifests with the participant identity bundle and any reviewed contact selections; the queue path requires `approval_token=QUEUE_CONTEXT_WORKBENCH_RUN` and does not run providers. Contact workbench selection is local-first: `POST /api/conversations/<id>/context-workbench/contact-selection-batch` persists staged select/exclude/clear/manual actions in one batch, `GET /context-workbench/contact-search` is cache-only by default, `POST /context-workbench/contact-refresh/preview` and `/contact-refresh` explicitly refresh configured read-only sources into user-scoped cache/job records, `/contact-affinity` and `/contact-affinity/refresh` expose cached relationship recency/frequency ranking facts, and `/contact-merge-batch` records reviewed merge/split decisions. These endpoints accept `actor_type=operator` or `actor_type=app_intelligence` where decisions are supported and perform no provider, CRM, memory, or external write unless an explicit read-only refresh is requested. `POST /api/conversations/<id>/final-preview/queue` requires `approval_token=QUEUE_DEPOSITION_MEMORY_PREVIEW`, creates a no-write deposition/memory preview only when identity/context warnings are resolved, and queues it for human review without Drive, Odoo, Graphiti, or filesystem apply.

### Plan 0057 acoustic shadow review

The bounded Plan 0057 batch is reviewed from an exact private answer file. Each
nonblank line must use the card ID shown in the published review session:

```text
<document-id>::SPEAKER_1 = subject-7c24e8f41409c6f517291fe7
<document-id>::SPEAKER_2 = subject-df34bc192c07bd86566fff12
<document-id>::SPEAKER_3 = neither_enrolled
<document-id>::SPEAKER_4 = unknown
```

`Chris Williams`, `Eric Cochran`, `Neither enrolled person`, and `UNKNOWN` are
also accepted as exact display values. A private label may accompany only a
non-enrolled decision, for example
`Neither enrolled person (review-only label)`. Missing, duplicated, unknown,
or title-derived values fail closed.

After the review and audit modules are committed on a clean upstream-even
branch, preview and freeze the complete review, then independently recompute
and freeze the terminal decision:

```bash
python acoustic_plan0057_review.py preview --answers-file /private/plan0057-answers.txt
python acoustic_plan0057_review.py freeze \
  --answers-file /private/plan0057-answers.txt \
  --expected-content-sha256 <review-preview-hash>
python acoustic_plan0057_review.py replay \
  --review-content-sha256 <review-preview-hash>

python acoustic_plan0057_audit.py preview \
  --review-content-sha256 <review-preview-hash>
python acoustic_plan0057_audit.py freeze \
  --review-content-sha256 <review-preview-hash> \
  --expected-content-sha256 <terminal-preview-hash>
python acoustic_plan0057_audit.py replay \
  --audit-content-sha256 <terminal-preview-hash>
```

These commands write only private review and audit receipts. They do not apply
speaker assignments or mutate identities, contacts, profiles, references,
providers, defaults, or historical transcripts.

### Speaker identity preprocessing

The Speakers workspace provides a reviewed two-pass App Intelligence flow.
`POST /api/conversations/<id>/speaker-preprocessing/prepare-discovery` prepares
a transcript-only Clue Discovery packet. After its model turn is captured,
`prepare-evaluation` validates those clues, performs bounded host-owned
GWS/Odollo retrieval, groups duplicate person records, and prepares Identity
Evaluation. `capture-evaluation` strictly validates the captured model output
and writes an immutable evaluation to the transcript-adjacent
`.processing.json` sidecar. `GET /speaker-preprocessing` returns the current
evaluation and review state; `/decisions` records attributable
confirm/reject/defer actions; `/confirm-ready` confirms only proposals with
host-derived scores of at least 85 and no review flags.

`prepare-evaluation` defaults to `evidence_mode=retrieval`. The host freezes an
exact-first query plan (at most 24 terms), projects the selected transcript
into the private sidecar-authoritative shadow store, and persists an immutable
retrieval request, evidence bundle, and `0600` receipt before preparing the
model packet. Partial provider results remain the canonical bundle and never
fall back automatically. The receipt records request/query-plan and bundle
hashes, bounded failures and warnings, included/excluded reasons, freshness,
temporal class, and independence groups without raw provider bodies.

The old collector is available only as an operator rollback:

```json
{
  "evidence_mode": "legacy_rollback",
  "legacy_approval_token": "USE_LEGACY_SPEAKER_EVIDENCE",
  "operator": "operator-id"
}
```

That action writes a warning-bearing private rollback receipt and still
performs no provider, CRM, model, or other external write. An absent or invalid
token fails closed.

Speaker preprocessing resolves the indexed original transcript first. If that
path is unavailable, it accepts only the exact DB-recorded copied artifact
under `~/.transcripts/artifacts/` whose SHA-256 matches the indexed hash.
Store escapes and modified copies fail closed. Read-only state inspection does
not mutate artifacts; preparation and reviewed write flows may lazily add
durable conversation/recording IDs, then synchronize the copied artifact,
SQLite JSON payload, hash, and original provenance path as one local update.
Prepare responses report whether `source` or `stored` was selected.

Calendar association, cross-source person links, and speaker identity are
scored independently under named rubrics. Each score includes a numeric
`0..100` value and a plain-English band: Low, Medium, High, or Very High. The
score is evidence strength, not probability. High scores never override mixed
speaker, conflicting, unlisted, or other review flags. The workflow preserves
original diarization labels and can represent multiple labels for one person
or selected utterances belonging to different people.

Eligible provenance sources must declare Source Context: owning person or
organization, relationship scope, account/tenant label, evidence
capabilities, and authoritative identifiers. Invalid declarations are excluded
from speaker preprocessing with a visible warning and do not disable the
source elsewhere. Model turns resolve through Codex App Server and default to
`gpt-5.6-sol` unless a user-scoped route override is configured.

Speaker deanonymization uses deterministic evidence before LLM reasoning. Calendar `event.participants` and `event.matching_calendars` attendees are normalized as matching evidence, while contact records come from configured user-scoped provenance sources and reviewed local contacts. The primary runtime config now lives at `~/.local/state/transcribe-audio/provenance.config.json`; `participant_identity.py` falls back to the older `contact-provenance.config.json` only when the shared config is missing. The legacy fallback shape is:

```json
{
  "gws": {
    "profiles": [
      {
        "label": "default",
        "config_dir": "~/.config/gws",
        "surfaces": ["contacts", "other_contacts"],
        "limit": 5,
        "query_limit": 8,
        "timeout": 30
      }
    ]
  },
  "odollo": {
    "profiles": [
      {
        "label": "soylei-prod",
        "config_path": "~/.odollo/odollo.yml",
        "repo_root": "~/workspace.local/odollo",
        "limit": 5,
        "timeout": 30
      }
    ]
  }
}
```

The `gws` adapter uses read-only People API surfaces exposed by `gws people`: grouped contacts, Other Contacts, and optional directory people when `directory` is added to `surfaces`. The Odollo adapter uses read-only `res.partner` contact lookups against configured tenant profiles. Identity bundles expose compact candidate labels, emails, source types, profile labels, evidence, warnings, and operator decisions; raw contact exports, credentials, and tenant config stay in user-scoped runtime paths.

The Contacts workspace also derives deterministic shadow graph leads from that
local evidence. Provider-declared titles become contextual role hypotheses,
provider-declared organizations become affiliation hypotheses, and contacts
co-invited to at least two recording-associated calendar events receive a
symmetric recurring co-invitation hypothesis. These compact rows are marked
`Needs review`; they can inform later speaker deduction and conversation
contextualization, but they do not assert employment, attendance, speech,
person identity, speaker identity, or an accepted relationship.

Plan 0025 adds the post-transcription speaker-clue preprocessing foundation in `speaker_identity_preprocess.py`. It builds a bounded `transcribe-audio.speaker-clue-packet.v1` with separate utterance clues for each anonymous speaker, orders exact calendar-attendee email matches first, and gathers configured read-only Calendar, Drive, Gmail, Google People, Odollo contact, `crm.lead`, and log-note provenance. Gmail collection uses message metadata plus a bounded API snippet only; it does not fetch or retain full message bodies. Odollo leads can become review candidates, while log notes remain cited evidence. The packet renders a JSON-only App Intelligence prompt for the `speaker_disambiguation` task, and `transcribe-audio.speaker-identity-readout.v1` validation rejects speaker, contact, utterance, or source references that were not prepared by the host. Every result remains human-review-only and the later full-conversation contextual pass is explicitly outside this stage.

The built-in `codex_supervisor` profile and `speaker_disambiguation` task now default to `codex-app-server` with `gpt-5.6-sol`, matching the current workstation Codex runtime. User-scoped intelligence profile overrides still take precedence.

When `transcript_api.py` runs under `transcripts.service`, Odollo contact provenance inherits only the service environment, not the interactive shell. Put required Odoo API-key variables in a user-scoped environment file such as `~/.local/state/transcribe-audio/odollo.env` with mode `0600`, and load it from a systemd drop-in:

```ini
[Service]
EnvironmentFile=/home/ecochran76/.local/state/transcribe-audio/odollo.env
```

Restart the service after changing that file. Missing `ODOO_*_API_KEY` variables surface as Odollo `401 Unauthorized` warnings in the participant identity bundle.

The production GWS evidence adapter also runs inside
`transcripts.service`. If `gws` is installed under
`~/.cargo/bin`, add that directory to the service PATH with a separate
non-secret drop-in so the service does not depend on an interactive-shell
PATH:

```ini
[Service]
Environment="PATH=/home/ecochran76/.cargo/bin:/home/ecochran76/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
```

The bounded GWS adapter shares its global record budget adaptively across the
configured Calendar, Drive, People, and Gmail capabilities. A high-yield
earlier capability is truncated to a fair share so later capabilities are
still queried; unused share remains available to later capabilities. The
global record and character caps, explicit scope, temporal policy, and
read-only behavior remain unchanged.

Smoke the replay-manifest and registered artifact reader against the live API:

```bash
python scripts/smoke_app_replay_manifest.py --cleanup
python scripts/smoke_app_replay_manifest_ui.py --cleanup
python scripts/smoke_library_deeplink_share_ui.py
python scripts/smoke_conversation_review_loop_ui.py
python scripts/cleanup_app_smokes.py
```

Omit `--cleanup` to leave a disposable run selectable in the Intelligence panel.
The UI smoke writes JSON and screenshot evidence under
`~/.local/state/transcribe-audio/browser-smokes/`.
The Library deep-link/share smoke verifies `kind`, `q`, `conversation`, and
`workflow` URL state, then clicks `Copy workspace link` and requires either a
successful clipboard status or the non-blocking manual-copy URL field.
The conversation review-loop smoke opens a contextual conversation deep link and
checks source audio, transcript turns, first-pass summary, speaker review,
manual contact entry controls, participant identity bundles, context
provenance, final preview gating, memory candidates, and URL restoration.
If the service environment cannot find `agent-browser`, set `AGENT_BROWSER_BIN`
or install the shim at `~/.local/bin/agent-browser`.
`cleanup_app_smokes.py` is dry-run by default; add `--apply` to delete matching
disposable run directories and expired browser-smoke evidence.

Task routing can be inspected or initialized from the CLI:

```bash
python intelligence_config.py show
python intelligence_config.py init-sample
python intelligence_config.py preview-update --task first_pass_summary --provider codex-exec
python intelligence_config.py apply-update --task first_pass_summary --provider codex-exec --approval-token APPLY_INTELLIGENCE_CONFIG_UPDATE
python automation_config.py show
python automation_config.py preview-update --stage initial_summary --enabled true --mode one_click
python automation_config.py apply-update --stage initial_summary --enabled true --mode one_click --approval-token APPLY_AUTOMATION_CONFIG_UPDATE
```

### Run the watcher

```bash
# Check service readiness without scanning or transcribing
python watch_transcriptions.py --check
python watch_transcriptions.py --check --check-json

# One scan pass, useful for testing
python watch_transcriptions.py --run-once --verbose

# Continuous service loop
python watch_transcriptions.py --verbose
```

Videos without an audio stream are blocked as `no_audio_stream` before a
transcription backend is called. Source files remain untouched; replacing a
file with a version containing audio allows normal readiness checks to resume.

The watcher stores its memory in `.openclaw/watch_transcriptions_state.json` so it can avoid reprocessing the same finished file every time it scans. Candidate entries include `blocked_kind`, `blocked_reason`, and `blocked_since` when a file is waiting on minimum age, stability, media readiness, missing tools, or retry backoff. Successful records also retain `warning_kind` and `warning_reason` when transcription succeeds after calendar metadata lookup fails. Heartbeats summarize blocked reasons as `blocked=kind=count` so a service can be active without hiding why work is queued. If one configured watch directory is temporarily unavailable while another remains usable, readiness reports that job as a warning and the service continues; readiness remains fatal when every watch directory is unavailable.

### Recommended config for the current Downloads workflow

For mobile meeting recordings synced into `~/Downloads`, start with:

- `watch_dir`: `~/Downloads`
- `glob`: `My Recording*.m4a`
- `backend`: `assembly`
- `settle_seconds`: `120`
- `calendar`: `{ "enabled": true, "providers": ["gog", "gws", "google-api"] }`
- `cli_args`: `["--text-output"]`

That is intentionally conservative. Two minutes of stability is usually better than accidentally transcribing the broken partial sync artifact.

### Running it as a user service (systemd)

Create `~/.config/systemd/user/transcribe-watch.service`:

```ini
[Unit]
Description=Watch Downloads for stable meeting recordings and transcribe them
After=network-online.target

[Service]
Type=simple
WorkingDirectory=%h/workspace.local/transcribe-audio
ExecStartPre=%h/workspace.local/transcribe-audio/.venv/bin/python %h/workspace.local/transcribe-audio/watch_transcriptions.py --check
ExecStart=%h/workspace.local/transcribe-audio/.venv/bin/python %h/workspace.local/transcribe-audio/watch_transcriptions.py
Restart=on-failure
RestartSec=15

[Install]
WantedBy=default.target
```

Then enable it:

```bash
systemctl --user daemon-reload
systemctl --user enable --now transcribe-watch.service
journalctl --user -u transcribe-watch.service -f
```

Useful service checks:

```bash
python watch_transcriptions.py --check
systemctl --user status transcribe-watch.service --no-pager
journalctl --user -u transcribe-watch.service -n 80 --no-pager
```

If the service is active but files are not moving, check the latest heartbeat for `blocked=`. `missing_tool` usually means the systemd `PATH` cannot find `ffprobe` or another configured command. `retry_backoff` points to the last backend failure and retry time in the watcher state. `minimum_age`, `settling`, and `incomplete_media` usually mean a recording is still syncing or has not become readable media yet. `unavailable_watch_dir` means one job's configured root is temporarily inaccessible; other healthy jobs continue running.

If you prefer cron or another scheduler, `--run-once` also works for a periodic scan model, but a long-running user service is cleaner and catches files sooner.

## Subtitle Outputs

`--srt-output` generates sentence-length cues. When only one speaker is detected, speaker labels are omitted automatically. `--embed-subtitles` muxes subtitles into MP4/M4V/MOV (text subtitles) or MKV (SRT subtitles) as a selectable track. You can enable both flags to keep the `.srt` file while also embedding it.

### Embed an existing SRT (soft subtitles)

If you already have an `.srt` (for example, a manually repaired translation), you can mux it into a copy of an MP4 without re-encoding video/audio:

```bash
ffmpeg -y \
  -i Petrobras.mp4 \
  -sub_charenc UTF-8 -i "outputs_pt/Petrobras Transcript ENG.srt" \
  -map 0:v -map "0:a?" -map 1:0 \
  -c:v copy -c:a copy -c:s mov_text \
  -metadata:s:s:0 language=eng -metadata:s:s:0 title="English" \
  -movflags +faststart \
  "Petrobras subtitled ENG.mp4"
```

### Burn subtitles (hard subtitles)

Burning subtitles re-encodes the video (the text becomes part of the pixels):

```bash
ffmpeg -y \
  -i Petrobras.mp4 \
  -vf "subtitles=outputs_pt/Petrobras\\ Transcript\\ ENG.srt:charenc=UTF-8" \
  -c:v libx264 -crf 20 -preset medium -pix_fmt yuv420p \
  -c:a copy \
  -movflags +faststart \
  "Petrobras burned ENG.mp4"
```

## Calendar-Aware Renaming (Optional)

1. Create a Google OAuth client (Desktop or Web app) in the [Google Cloud Console](https://console.cloud.google.com/) and download the secrets file (e.g., `credentials.json`).
2. Place `credentials.json` or `client_secrets.json` next to `assembly_transcribe.py`.
3. Invoke the CLI with `--use-calendar`; the first run launches a browser window to authorize access and writes `token.json` for reuse.
4. Additional flags:
   - `--calendar-id` for the primary event-selection calendar.
   - `--calendar-provenance-calendar-id` for additional shared calendars that
     should contribute overlap/attendee provenance without changing the primary
     event used for filenames. Repeat the flag for a one-off run, or store the
     calendar IDs in the shared provenance config for normal CLI/watcher use.
   - `--calendar-provenance-ical-url` for private iCalendar feed URLs such as
     Zoho exports that should contribute overlap/attendee provenance. Repeat
     the flag for a one-off run, or store the feed as an `ical_calendar` source
     in the shared user-scoped provenance config. Keep private feed URLs in
     user-scoped runtime config, not committed docs or watcher config.
   - `--calendar-credentials`, `--calendar-token`, and `--calendar-client-secrets` to override file locations.
   - `--calendar-window` (hours on either side of the file timestamp) to tighten or widen the search.
   - `--calendar-providers gog,gws,google-api` to choose provider order.
   - `--calendar-gog-account` and `--calendar-gog-client` for `gog` tenant selection.
   - `--calendar-gws-config-dir` for a non-default `gws` config directory.
   - `--provenance-config` and `--provenance-profile` to select the shared
     provenance registry used by direct CLI mode.

Lookup order is:

1. `gog calendar events` if `gog` is installed on `PATH`.
2. `gws calendar events list` if `gws` is installed on `PATH`.
3. Direct Google Calendar API access via `credentials.json` / `token.json`.

If an event is found, outputs are renamed to `YYYY-mm-dd HH-MM <event name> <original base>` (colons replaced with dashes) and the transcript is annotated with event metadata, including participants when available. If no provider returns a matching event, transcription continues without renaming.

When accessible or configured provenance calendars contain overlapping events for the same recording window, the transcript sidecar stores `event.matching_calendars`. Each entry includes the calendar ID, calendar summary, access role when available, event ID/summary, event start/end, overlap seconds, coverage, and attendee emails when the calendar provider returns them. Private iCalendar feeds are recorded only as stable hashed calendar IDs such as `ical:<hash>`. This is intended for readout/routing and deterministic speaker-identity context; it does not change the primary event selected for filenames.

## Development Notes

- Keep sample secrets in `api_keys.json.sample`; real keys belong in the ignored `api_keys.json`.
- Manual smoke tests are encouraged: run the CLI on a short clip after changes to confirm DOCX/TXT/SRT outputs.
- For automated tests, create `tests/` powered by `pytest` and mock AssemblyAI calls with `responses` or similar.

## Legacy Pipeline

Need the old Whisper + local summarizer workflow? Fetch the archived tag:

```bash
git fetch origin --tags
git checkout legacy-whisper-pipeline
```

That tag preserves the diarization + LLM summarization tooling that previously lived in this repository.

### Reviewed speaker enrollment integration

The optional [scoped speaker enrollment process](docs/speaker-enrollment-process.md)
accepts explicitly reviewed new samples in a dedicated tenant custody directory.
It reuses pinned verification adapters and private immutable biometric custody;
process readiness and structural profile checks do not establish calibrated
recognition quality or installed enrollment authority. Existing campaign grants
and private corpora are never inherited by this integration.

## Managed local GPU transcription pilot

`faster_whisper_transcribe.py --managed-config /private/managed.json` explicitly
routes ASR to the shared LocalAI manager while retaining this application's
original utterance conversion, DOCX/TXT/SRT/artifact exports, calendar handling and
watcher readout/store flow. It does not initialize a local Whisper model. Direct
mode is unchanged when the flag is absent. The pilot requires
`--no-speaker-labels`; managed diarization is outside its selected scope.

Copy `managed_transcription.json.sample` to the private user tenant configuration
and replace the exact profile fingerprint, endpoint and existing asset selectors.
Keep the config and token files mode0600 and spool/state directories mode0700.
Install the shared service's Python client package into this application's runtime
(or explicitly put its `qualification/` directory on `PYTHONPATH`). Credentials
are read only from the configured private token file and never passed in URLs or
arguments. Normal endpoints use verified TLS; `allow_insecure_loopback=true` is
only for explicit disposable literal-loopback development.

```sh
python faster_whisper_transcribe.py recording.wav \
  --managed-config /private/managed.json --no-speaker-labels --text-output
```

The config's model/compute/batching must match the CLI settings; the profile binds
the actual existing model assets and CUDA device. Original beam/VAD/context,
optional language and batch controls pass unchanged to the serving worker. Input
is a complete recording, normalized to PCM16 mono16kHz (already matching WAV is
preserved byte-for-byte), privately staged as a SHA256-named immutable artifact.
No caller path is sent to the service. Longer-than-configured pilot files fail
explicitly and remain pending; they are never clipped or silently split. Non-WAV
conversion requires ffmpeg on PATH or an explicit `ffmpeg` executable in settings.

A selected watcher job must use only `backends: ["faster_whisper"]` and include
`--managed-config` and `--no-speaker-labels` in `cli_args_by_backend.faster_whisper`.
Mixed fallback configurations are rejected before processing. Managed errors do
not launch cloud/CPU inference; ordinary busy responses retry the same stable ID.
Uncertain submissions/worker outcomes are observed, never blindly replayed.

The application persists request intent and completed inference outside Git.
Canonical export is guarded separately: a pre-export marker prevents duplicate
side effects after a crash. Completed retries reuse the original receipt; an
interrupted or failed export remains explicitly unknown and needs reconciliation
rather than replaying calendar rename/export/store effects. The existing watcher
still owns its durable completed-file record, readout and store ingestion. No
change to installed routing or private recordings is implied by source tests.

### AssemblyAI primary with diarized CUDA fallback

Use `backends: ["assembly", "parakeet"]` in a watcher job. Set its
`cli_args_by_backend.assembly` to `["--speaker-labels", "--api-key-env",
"GROUP_ASSEMBLYAI_KEY"]` to select an exact environment variable. The service
must load that variable from its private environment file. An absent selected
variable fails closed; JSON credentials and other account variables cannot
silently override this selection. Existing key resolution remains unchanged
when `--api-key-env` is omitted.

Set `cli_args_by_backend.parakeet` to `["--speaker-labels", "--gpu-config",
"/absolute/private/path/parakeet.config.json"]`. Copy
`parakeet.config.json.sample` outside the repository and fill in the existing
NeMo interpreter, checkpoint path and SHA-256, reviewed diarization revision,
and a shared writable lock path. The NeMo interpreter needs `nemo_toolkit[asr]`,
CUDA PyTorch and soundfile. The main interpreter needs CUDA PyTorch,
`pyannote.audio` 4 and soundfile. Accept the Pyannote Community-1 model terms
and provide its Hugging Face token through the named environment variable.

The following command uses Parakeet TDT 0.6B v3 word timestamps and
Pyannote Community-1 speaker turns:

```bash
python parakeet_transcribe.py recording.wav \
  --gpu-config /path/to/config.json --speaker-labels --text-output
```

It runs through the existing calendar/export pipeline. Both stages require CUDA.

ASR uses padded 45-second windows; the ASR process
exits before diarization loads. A shared lock serializes fallback jobs, waiting
at most 120 seconds before returning failure for the watcher's normal retry.
An ASR child exits if its owner dies. Missing diarization or missing word timing
fails the job instead of exporting a plain transcript. Words outside detected
speaker turns remain `UNKNOWN`; labels do not establish personal identity.
Existing successful watcher records are retained and are not automatically
reprocessed by this configuration change.

## Local validation for qualification changes

Run the repository-local guardrail with Python 3.12+:

```sh
python scripts/check_local.py --fast
python scripts/check_local.py --full --qualification-root /existing/localai/qualification --receipt /private/new-validation.json
python scripts/check_local.py --install-hook
```

`--fast` checks pinned Ruff 0.17.3, repository policy pointers and fast local
regressions. `--full` runs the existing pytest suite; provider/live acceptance
remains separate. Use the existing venv and `LOCAL_CHECK_PYTHON` for the hook.
Ruff resolves from PATH or an already cached `uvx --offline`; it never downloads
CI capacity or starts model qualification. Missing tools fail explicitly.
The hook installer refuses to replace an existing hook or change hooksPath.

`local-check-baseline.json` lists exact pre-existing Ruff diagnostics found when
adopting the guardrail. New diagnostics fail; resolved entries are reported as
unused and should be removed when touched. This baseline is not a clean-lint
claim. Validation receipts include command, commit, interpreter and material
local/hosted differences. Hosted Actions are not required or purchased.

Full application tests need the existing LocalAI qualification checkout via
`--qualification-root` or `LOCALAI_QUALIFICATION_ROOT`; the conventional sibling
checkout is detected when present. Hooks capture the selected interpreter and
honor `LOCAL_CHECK_PYTHON`. Their dispatcher skips checkouts where this runner
is absent, since linked worktrees share the Git hook directory.

### Managed diarized recording checkpoints

The [managed recording CLI](docs/managed-recording-cli.md) supports
`--max-stage-results 1` to return an explicitly unpublished, resumable checkpoint
after one new durable unit-stage result. Resume with the same source/configuration
and IDs; completed work is retained and final reconciliation/publication completes
when all stages exist. The optional execution budget is outside immutable config
and does not change model/profile identity or external resource limits.

### Diarized recordings through the existing managed pilot

Use the opt-in `managed_recording` watcher backend to send Parakeet ASR and
Pyannote diarization to the existing LocalAI shared manager. The watcher and CLI
prepare bounded PCM units and transcript artifacts; the manager owns model
admission, residency, automatic eviction and retirement. Operators do not load
or unload models between stages. Normal AssemblyAI voice jobs retain their
existing backend; enable a separate pilot job rather than changing that routing
or releasing a historical bulk queue.

Create a private client config using the complete
[managed recording configuration template](docs/managed-recording-cli.md).
Set the existing manager endpoint, token file and CA file, its actual registered
ASR/diarization profile fingerprints, and private state/spool/output directories.
The spool must be inside the manager's authorized input root. Keep the endpoint,
profile identities, source and processor settings stable when resuming; example
speaker thresholds and unit sizes are not automatic production defaults.

A private watcher config can contain this separate job:

```json
{
  "jobs": [{
    "name": "managed-recording-pilot",
    "watch_dir": "/PRIVATE/pilot-dropfolder",
    "glob": "*.wav",
    "backend": "managed_recording",
    "settle_seconds": 120,
    "scan_interval": 30,
    "cli_args": ["--config", "/PRIVATE/managed-recording.json"],
    "readout": false,
    "store": false
  }]
}
```

Run the existing watcher with that config, or process one explicit file:

```bash
python watch_transcriptions.py --config /PRIVATE/pilot-watch.json
python managed_recording_transcribe.py /PRIVATE/pilot-dropfolder/recording.wav \
  --config /PRIVATE/managed-recording.json
```

The watcher persists recording/conversation IDs before requests and accepts
success only after DOCX, TXT and transcript JSON publication. Repeat the same
file/config to resume its checkpoint or retrieve its completed receipt; do not
delete state to retry uncertain work. Versioned exports retain earlier artifacts
and the original source is not renamed. A managed job cannot silently fall back
to an unmanaged GPU or paid-provider backend.

Recording stages currently request `historical` work (priority 3), below
protected foreground work (priority 1); `recent-voice` is separately authorized
at priority 2. They share the existing manager budget and configured desktop
headroom. An unavailable capacity observer or uncertain owned-process exit
blocks admission or retains reservation; it is not permission to bypass the
manager. The pilot's optional startup reconciliation releases only ownership
proven exited. The optional existing-observer bootstrap preserves a running
observer and refuses uncertain same-boot records.

Managed recording processor settings may explicitly set `max_workers: 2` to
request two concurrent manager workers. The setting is frozen into new recording
generations and their requests. Omit it to preserve existing request bytes and
single-worker behavior. The manager still enforces its historical ceiling,
consumer limits, model reservations, GPU headroom and foreground priorities.


### Recording storage lifecycle

See [storage operations](docs/storage-operations.md) for HDD migration, retention,
backups and installed qualification. Catalog-enabled producers use the explicit
`--storage-root` selector or `TRANSCRIBE_STORAGE_ROOT`; the CLI flag takes precedence.
Storage paths and device identity belong in private operator configuration.
