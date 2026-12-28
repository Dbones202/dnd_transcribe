# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.5.2] - 2026-12-28

### Fixed
- **Alignment progress counter overflow & log flood (`dnd_transcribe.py` `TqdmList`):**
  - `whisperx.align()` iterates the segment list twice (fast text preprocessing pass, then GPU forced-alignment pass). `TqdmList.__iter__()` now resets its per-iteration counter on each pass (labeling subsequent passes `(pass 2)`) so progress stays within `0%–100%` (`1/N` to `N/N`) instead of overflowing past `N/N` (e.g., `888/652`), throttles `report_progress` to integer-percent changes to avoid emitting 1,300+ redundant IPC log lines on long sessions, and closes its `tqdm` bar inside `try...finally`.

### Testing
- Expanded offline `pytest` suite to **154 passed, 0 failed**, adding `test_v152_tqdm_list_resets_across_alignment_passes_and_throttles`.

## [1.5.1] - 2026-12-28

### Fixed
- **Diarization `CUDA error: unknown error` (`fatal : Memory allocation failure`) on 8 GB GPUs (`dnd_transcribe.py`):**
  - Replaced aggressive static `segmentation=64, embedding=32` CUDA defaults (which spiked reserved VRAM to `4.14 GiB` at the 50% `segmentation -> embeddings` transition and triggered Windows WDDM thrashing / `cudaErrorUnknown` on RTX 5060 Ti 8 GB) with adaptive VRAM-aware `_select_diarize_batch_sizes()` defaulting to **`segmentation=32, embedding=16`** (`1.46–1.97 GiB` peak reserved VRAM, measured **2.26× faster** on RTX 5060 Ti) and automatically scaling down to `(16, 8)` below `3.5 GiB` free VRAM or `(8, 4)` below `2.0 GiB` (while honoring explicit `DIARIZE_SEGMENTATION_BATCH_SIZE` / `DIARIZE_EMBEDDING_BATCH_SIZE` overrides).
  - Flushes PyTorch's CUDA caching allocator once at the 50% `segmentation -> embeddings` stage boundary via `_safe_cuda_empty_cache()`, freeing cached segmentation buffers before WeSpeaker embeddings allocate.
  - Added `_is_cuda_fatal_error()` detecting `cudaErrorUnknown` / `AcceleratorError` / `memory allocation failure` / cuDNN driver faults so poisoned CUDA contexts bypass doomed GPU retries, survive `empty_cache()` cleanup errors via `_safe_cuda_empty_cache()`, fall back directly to CPU diarization, and keep fallback WeSpeaker embedding inference on CPU.
  - Throttled duplicate integer-percent diarization progress updates to prevent thousands of redundant log lines during long sessions.
- **Tool Bench `[STATUS] Execution undefined` (`main.py`):**
  - Updated `status()` IPC payloads to emit both `"status"` and `"value"` fields so Tool Bench's live execution monitor displays `running` / `completed` / `failed` / `cancelled` cleanly while preserving backward compatibility.

### Testing
- Expanded offline `pytest` suite to **153 passed, 0 failed**, adding regression tests for VRAM-adaptive diarization batch sizing, 50% stage cache flushing + progress throttling, fatal `cudaErrorUnknown` CPU recovery with poisoned `empty_cache()`, and Tool Bench `status` payload fields.

## [1.5.0] - 2026-12-25

### Added
- **Google Gemini Transcript Refinement & Concurrent Batching**:
  - Added REST-based Google Gemini post-processing (`_refine_with_gemini`, `_send_gemini_batch_request`, `_process_gemini_chunk_adaptive`, `_split_transcript_line`) with structured JSON output keyed by strict 0-based line IDs (`type(id) is int`, rejecting `bool`, duplicates, and out-of-range IDs) so timestamps, speakers, and line alignment cannot drift.
  - Dispatches Gemini batches concurrently via `ThreadPoolExecutor` (`GEMINI_CONCURRENCY`, default `4`, `GEMINI_BATCH_SIZE=250`, default model `gemini-4-hydrogen`), preserving deterministic input line order, retrying transient HTTP `429`/`500`/`502`/`503`/`504` and dropped connections (`OSError`/`HTTPException`) with numeric and RFC 7231 `Retry-After` backoff, and tripping an immediate shared abort event on fatal/exhausted errors without request amplification.
  - Captures `promptTokenCount`, `candidatesTokenCount`, and `thoughtsTokenCount` into AI Diff reports (`generate_ai_diff`) alongside active provider, glossary status, dry-run, and skip/abort metadata.
- **Explicit Paid-API Safety Guard & Dry-Run Mode**:
  - Default LLM provider is now `lmstudio` (local/free) even when `GEMINI_API_KEY` is configured in `.env`.
  - Paid Gemini calls require explicit opt-in (`--allow-paid-api`, `DND_ALLOW_PAID_API=1`, interactive TTY `[y/N]`, or GUI confirmation modal) and are blocked safely in non-interactive runs (`paid_api_guard`).
  - Added `--dry-run-llm` / `dry_run` preview mode estimating batches and per-batch system+glossary prompt tokens with zero HTTP requests and zero file overwrites.
- **Campaign Glossary Context Injection**:
  - Added `_load_campaign_glossary` (`--glossary`, `DND_GLOSSARY_PATH`, `glossary.txt`, `glossary.md`) injected into both Gemini and LM Studio refinement prompts.
  - Added starter template [`glossary.example.md`](glossary.example.md) and ignored personal `glossary.md`/`glossary.txt` in `.gitignore`.
- **Pipeline Hot-Path Speedups (Estimated ~50–60% End-to-End Runtime Cut)**:
  - **cuDNN Startup Self-Test (`configure_cudnn_safely`)**: Replaced hardcoded `torch.backends.cudnn.enabled = False` with a lazy 1-tensor `Conv1d`/`Conv2d`/`LSTM` CUDA probe (enabling cuDNN + TF32 when verified, auto-falling back to disabled cuDNN on error, overridable via `DND_DISABLE_CUDNN=1`). Verified passing on RTX 5060 Ti (`sm_120`, cuDNN `92000`).
  - **Single-Pass FFmpeg Pipe (`load_and_normalize_audio`)**: Streams `dynaudnorm=f=150:g=15` directly into 16 kHz mono float32 PCM via `np.frombuffer` without `shell=True`, eliminating the ~1 GB intermediate WAV write and second FFmpeg decode.
  - **Optimized WhisperX & Diarization Tuning**: Updated defaults to `compute_type="int8_float16"`, `BATCH_SIZE=16`, `beam_size=2`, `DIARIZE_SEGMENTATION_BATCH_SIZE=64`, and `DIARIZE_EMBEDDING_BATCH_SIZE=32` (with automatic CUDA OOM retry ladder `(16, 16) -> CPU` handling PyAnnote 4.0.4 `MemoryError` and `torch.cuda.OutOfMemoryError`).
  - **Diarization Embedding Reuse & Calibrated Matching (`match_speaker_embedding`)**: Passes `return_embeddings=True`, `min_speakers`, `max_speakers`, and live `progress_callback` to PyAnnote diarization, reusing 256-dim WeSpeaker centroids directly for Voice Library cosine matching without reloading a separate WeSpeaker model (lazy fallback only if missing), and calibrates auto-matching to `threshold=0.62` with a `margin=0.08` top-1 vs top-2 ambiguity guard.
- **Data-Loss Prevention, Atomic Writes & Cancellation**:
  - Added `_atomic_write_text` with `WinError 5` retry + non-clobbering `_saved_<timestamp>` fallback.
  - Dry-run, blocked, offline, failed, or cancelled refinements never overwrite existing refined/diff files; aborted partial refinements (Gemini or LM Studio) preserve existing complete files and write to `*_session_log_refined_partial.md` / `*_ai_diff_partial.md`.
  - Pre-diarization checkpoint writes to a separate `*_session_log_checkpoint.md` (cleaned up on normal completion) so diarization crashes or speaker-ID cancellation never overwrite an existing labelled `*_session_log_raw.md` or `*_session_log.md`.
  - Re-refining a refined file (case-insensitively including `.MD`) outputs to `*_session_log_re_refined.md` and `*_ai_diff_re_refined.md`.
  - Wired `cancellation_token` across all pipeline phases, Gemini/LM Studio batches, and both GUI tabs.
- **GUI (`dnd_gui.py`) & Tool Bench (`main.py`) Parity**:
  - Added LLM Provider selector (`LM Studio` / `Google Gemini` / `Auto`), Campaign Glossary picker, Dry-Run toggle, Min/Max Speakers fields, Tab 2 Stop button (separate `refine_cancellation_event`), Paid-API confirmation dialogs, `Gemini: Key Ready` header badge, and `cuDNN Acceleration` / `Google Gemini API Key` diagnostics rows.
  - Added full v1.5.0 parameter support in `main.py`, strict `_parse_bool` (preventing `"false"` from authorizing paid calls and fail-safing unrecognized `dry_run` values to dry run), thread-safe stdout JSON isolation, and partial/fallback-batch reporting.
- **Offline Automated Test Suite**:
  - Added `pytest.ini` and 149 strictly offline unit & regression tests under `tests/` with hard network blocking and environment/filesystem isolation.

### Fixed
- **GUI Diagnostics Thread-Safety Bug (`dnd_gui.py`)**: Routed all header badge updates and dialogs from background threads through `pipeline_queue` / `after(0, ...)`, fixing `RuntimeError: main thread is not in main loop` on Tab 4.
- **Tool Bench Parameter & Hygiene Bugs (`main.py`)**: Fixed `transcribe_session` LLM `batch_size` default (`8` -> `25`), removed `HF_TOKEN` prefix/suffix `preview` from diagnostics output, fixed `_prog_cb` scaling bug (`0.5%` -> `50%`), and returned `""` on EOF/empty stdin in `_speaker_identify_cb` so closed stdin can never poison `voice_library/`.
- **CLI & Token Accounting Fixes (`dnd_transcribe.py`)**: Fixed missing `api_url` forwarding in CLI `run_dnd_session`, fixed adaptive Gemini token summation across split sub-batches, isolated per-speaker fallback errors so already-identified speaker labels are never lost, and added `graphify-out/` to `.gitignore`.

## [1.4.0] - 2026-10-14

### Added
- **Roleplay Voice / Sub-Persona Profiles**:
  - Support for multi-persona voice prints per player (e.g., `Player (Persona)` or `Player__Persona` file stems), enabling distinct character voices for players and DMs without polluting base identities.
  - Added dedicated Roleplay Voice / Persona input field in the GUI `SpeakerIdentifyModal`.
  - Added `model_key_to_display` and `parse_speaker_choice` to seamlessly normalize and convert between display names and filenames.
- **Best Guess (`bg`) Speaker Tagging**:
  - Added "🟡 Best Guess (Don't Train)" option in the GUI modal and CLI (`bg` / `(bg)` flag) to assign speculative speaker names to segments while keeping them out of voice training.
  - Voice harvesting routines in both `dnd_transcribe.py` and `extract_voices.py` automatically ignore best-guess annotations to maintain voice library purity.
- **L2-Normalized Embedding & Weighted Profile Blending**:
  - L2 unit-sphere vector normalization (`normalize_embedding`) prevents vector magnitude drift across PyAnnote extraction passes.
  - Implemented 70/30 weighted historical blend (`0.7 * old + 0.3 * new`) for incremental profile refinement over successive sessions.
- **Base64 Inline Audio Preview in Tool Bench (`main.py`)**:
  - Encodes audio snippet previews to `data:audio/wav;base64,...` in speaker prompt payloads for reliable zero-configuration playback in web dashboards.
- **Configurable Output Directory**:
  - Added `-o` / `--output-dir` CLI parameter (with fallback to `TRANSCRIPTS_DIR` env variable) to route generated transcript files to custom destinations.

### Changed
- Improved Voice Library profile renaming in GUI to accept underscores (`_`) alongside alphanumeric characters.
- Safeguarded file copy/move operations in `main.py` using `os.path.samefile` to avoid accidental self-overwrites.

## [1.3.0] - 2026-10-02

### Added
- **Donovan's Tool Bench Integration (`main.py`)**: Added standard module entry point adhering to `MODULE_DEVELOPER_GUIDE.md` for seamless process supervision, parameter passing, and dashboard execution.
- **Line-Delimited JSON IPC**: Emits structured `status`, `progress` (dual-reporting `percent` [0-100] and `value` [0.0-1.0]), `log`, `result`, and `error` payloads with real-time stdout flushing.
- **Interactive Speaker Identification Modal Support**: Implemented `prompt` IPC events and non-blocking `stdin` response parsing, allowing the Tool Bench web dashboard to prompt the user for unknown speaker names with audio clip previews.
- **Standardized Task Dispatcher**:
  - `transcribe-session`: Full pipeline execution with live stage progress, diarization, and optional LLM refinement.
  - `refine-transcript`: Standalone markdown transcript refinement pass with side-by-side diff report generation.
  - `voice-training`: Speaker embedding extraction and profile harvesting directly into `voice_library/`.
  - `system-diagnostics`: Hardware and software environment verification (CUDA, PyTorch, FFmpeg, Hugging Face Token, voice profiles count, and LM Studio server/model connectivity).
- **Cross-Module Task Compatibility Layer**: Provided friendly fallback dispatchers for sister-module task identifiers (e.g. `story-grabber`, `scene-reviewer`) to gracefully handle test harness invocations.

## [1.2.0] - 2026-08-20

### Added
- **Graphical User Interface (GUI)**: Added a rich, multi-tabbed desktop GUI (`dnd_gui.py` & `run_gui.py`) with a custom modern dark theme, High-DPI scaling, and responsive layout.
- **🎙️ Transcription Studio Tab**: File browser, quick-select recent audio dropdown, hardware configuration (CUDA vs CPU Diarization), dynamic audio normalization toggle, WhisperX and LLM batch size selectors, LM Studio connection tester, multi-stage pipeline status stepper, determinate progress bar, live colorized terminal output, and direct output file opening buttons.
- **Interactive Unknown Speaker Modal**: Audio playback dialog (`winsound`) with replay controls, enrolled voice profile dropdown, new speaker name assignment, and skip options.
- **🤖 AI Refinement & Diff Reports Tab**: Standalone markdown transcript refinement tool and two-transcript diff comparison tool with an interactive line-by-line changes table.
- **🎓 Voice Library & Training Tab**: Enrolled voice profile manager (search, delete, rename, open directory) and Voice Harvester trainer from edited markdown transcripts.
- **⚙️ System Diagnostics Tab**: Real-time hardware and environment inspector (NVIDIA GPU, CUDA, VRAM, PyTorch, WhisperX, FFmpeg, Hugging Face Token viewer/editor, and LM Studio server health).
- **Backend Hooks & Callbacks**: Extended `dnd_transcribe.py` with `progress_callback`, `log_callback`, `speaker_identify_callback`, and parameter overrides while maintaining 100% backward compatibility with CLI execution.

## [1.1.0] - 2026-08-16

### Added
- **Dual Transcript Output**: Automatically saves the unedited transcript immediately upon completing diarization to `transcripts/<session>_session_log_raw.md`.
- **Refined Transcript Output**: Writes LLM-refined transcripts to `transcripts/<session>_session_log_refined.md`.
- **AI Evaluation & Diff Report**: Generates `transcripts/<session>_ai_diff.md` containing line-by-line before/after diffs, modification percentages, duration, and batch integrity statistics.
- **Adaptive LLM Batch Splitting**: Sets default batch size to 25 lines with automatic binary fallback to 13 and 12 lines if a batch fails or mismatches, plus extended 360s timeout and output sanitization.
- **Cross-Talk Resilient Voice Matching**: Sub-segments long audio blocks into 2s sliding windows with consensus voting to eliminate multi-speaker contamination from voice embeddings.
- **Standalone AI Refinement CLI**: Added `--refine <raw_transcript.md>` flag to run or benchmark LLM refinement on existing markdown transcripts without re-running audio transcription.
- **Transcript Diff CLI**: Added `--diff <raw_transcript.md> <refined_transcript.md>` flag to generate an AI evaluation diff between any two transcripts.
- **Custom Batch Sizing & Endpoint**: Added `--batch-size` (default: 25 lines) and `--api-url` to tune LLM throughput and connect to custom endpoints.
- **Graphify Integration**: Added `.agents/rules/graphify.md`, `.agents/workflows/graphify.md`, and automated git commit/checkout hooks.
- **Version Tracking**: Added `VERSION` file and `CHANGELOG.md`.

### Changed
- Presets language to `en` in `whisperx.load_model` to eliminate language detection initialization overhead.
- Updated `README.md` with comprehensive documentation for all new output files and CLI flags.

### Fixed
- Addressed 3-hour bottleneck in AI review by decoupling raw transcription from LLM refinement and optimizing batch size.
- Resolved silent batch discard issue by implementing automatic adaptive sub-batch splitting and recording stats in the AI Diff report.
