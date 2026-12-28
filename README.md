# D&D Session Transcriber & Voice Harvester

A specialized Python utility designed to transcribe large D&D session audio recordings, perform speaker diarization (separating who speaks when), and mathematically recognize/train player voices using a custom local **Voice Library**.

This software runs locally on your machine and is optimized to utilize **NVIDIA CUDA** acceleration (e.g., RTX 5060 Ti) for WhisperX.

---

## 🛠️ Step 1: Open the Virtual Environment (venv)

Before running any script, you **must** activate the Python virtual environment (`venv`) to ensure all dependencies (PyTorch, WhisperX, etc.) are available.

Depending on your shell, run **one** of the following commands in the project root folder:

### 🔹 For PowerShell (Recommended on Windows)
```powershell
.\venv\Scripts\Activate.ps1
```
> [!TIP]
> If you encounter an execution policy error (e.g., *"script execution is disabled on this system"*), temporarily allow execution in your current session by running:
> ```powershell
> Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
> ```
> Then try running `.\venv\Scripts\Activate.ps1` again.

### 🔹 For Command Prompt (cmd)
```cmd
venv\Scripts\activate.bat
```

### 🔹 For Git Bash / WSL
```bash
source venv/Scripts/activate
```

*You will know the venv is active when you see `(venv)` prepended to your command prompt line.*

---

## 🖥️ Graphical User Interface (GUI App)

You can run the full transcription suite with a modern desktop GUI:

```powershell
python run_gui.py
```

### 🌟 GUI Features:
- **🎙️ Transcription Studio**: Visual pipeline stepper, audio file browser, GPU/CPU toggles, dynamic normalization toggle, WhisperX & LLM batch controls, optional **Min/Max Speakers** hints, **LLM Provider** selector (`LM Studio`, `Google Gemini`, `Auto`), **Campaign Glossary** file picker, working **Stop Pipeline** cancellation, and live colored terminal console.
- **Interactive Speaker Identification Modal**: Pops up an audio playback modal with replay controls, enrolled speaker dropdown, new speaker name input, optional **Roleplay Voice / Persona** field, **"Confirm & Train"**, and **"Best Guess (Don't Train)"** actions.
- **🤖 AI Refinement & Diff Viewer**: Standalone transcript refinement supporting LM Studio or Google Gemini, **Dry Run (estimate tokens only)** preview, Campaign Glossary selection, cancellation Stop button, and side-by-side / line-by-line diff inspection table.
- **🎓 Voice Library Manager**: Search, rename (with alphanumeric and underscore support), or delete `.npy` voice models, and harvest voices from edited transcripts.
- **⚙️ System Diagnostics**: Thread-safe real-time inspection of CUDA GPU acceleration, **cuDNN version**, VRAM, WhisperX, FFmpeg, Hugging Face Token, **Google Gemini API Key** status badge, and LM Studio server health.

---

## 🧰 Donovan's Tool Bench Integration (`main.py`)

This repository includes a standardized `main.py` entry point implementing the [Tool Bench Module Specification](MODULE_DEVELOPER_GUIDE.md). Donovan's Tool Bench supervises processes, passes parameters via CLI flags or `stdin`, and captures real-time progress, logs, interactive prompts (with base64 inline audio streaming for zero-config browser playback), and results via thread-safe line-delimited JSON IPC.

### Running via Tool Bench Entry Point

```powershell
# Run system diagnostics (GPU, cuDNN, FFmpeg, HF/Gemini readiness, glossary, LM Studio)
python main.py system-diagnostics

# Run full session transcription with JSON parameters (LM Studio default; Gemini requires explicit opt-in)
python main.py transcribe-session --params '{"audio_path": "audio_files/session_1.wav", "skip_llm": false, "device_diarize": "cuda", "min_speakers": 4, "max_speakers": 7}'

# Preview Gemini token usage without spending tokens (dry run)
'{"transcript_path": "transcripts/session_raw.md", "provider": "gemini", "dry_run": true}' | python main.py refine-transcript

# Refine with LM Studio (local/free) or Google Gemini (requires allow_paid_api: true)
'{"transcript_path": "transcripts/session_raw.md", "provider": "lmstudio", "batch_size": 25}' | python main.py refine-transcript

# Extract and harvest voice models from an annotated transcript
'{"transcript_path": "transcripts/session_refined.md", "audio_path": "audio_files/session_1.wav"}' | python main.py voice-training
```

### Supported Tool Bench Tasks

| Task ID | Description | Key Parameters |
|---|---|---|
| `transcribe-session` | Single-pass FFmpeg normalization, WhisperX transcription, PyAnnote diarization (with embedding reuse & OOM recovery), interactive speaker prompts, and optional AI refinement. | `audio_path`, `skip_llm`, `provider`, `allow_paid_api`, `dry_run`, `glossary_path`, `device_diarize`, `batch_size` (default `25`), `whisper_batch_size` (default `16`), `min_speakers`, `max_speakers`, `output_dir` |
| `refine-transcript` | Standalone AI refinement (LM Studio or Gemini) of an existing markdown transcript, with dry-run estimation, partial-save protection, and AI diff report. | `transcript_path`, `provider`, `allow_paid_api`, `dry_run`, `glossary_path`, `api_url`, `batch_size`, `gemini_model`, `gemini_batch_size`, `gemini_concurrency`, `generate_diff` |
| `voice-training` | Extract speaker voice prints from edited transcript and audio waveform into `voice_library/`. | `transcript_path`, `audio_path`, `voice_library_dir` |
| `system-diagnostics` | Probe PyTorch CUDA, cuDNN version, GPU VRAM, FFmpeg PATH resolution, Hugging Face & Gemini key readiness (redacted), campaign glossary detection, voice profiles, and LM Studio server health. | `api_url`, `glossary_path` |

---

## 🚀 Step 2: How to Run via CLI (Terminal)

To start transcribing a D&D session recording from the command line:

1. **Place your recording** (e.g., `.wav`, `.mp3`) in the `audio_files/` directory.
2. Run the main script with the `-a` / `--audio` flag (allows **Tab auto-completion** in PowerShell/Terminal):
   ```powershell
   python dnd_transcribe.py -a audio_files/session_1.wav
   ```
   *(If omitted, the script will prompt you interactively for the recording path).*
3. **Interactive Prompts**:
   - **CPU vs GPU Diarization**: You'll be asked if you want to run speaker diarization on CPU instead of GPU. Press `Enter` (default is GPU) unless you run out of GPU VRAM (CUDA errors).
   - **Interactive Speaker Identification**: During transcription, the tool reuses PyAnnote's 256-dim WeSpeaker diarization embeddings directly against `voice_library/` using L2-normalized cosine similarity (calibrated threshold `>= 62%` with a `>= 8%` margin between top-1 and top-2 candidates to prevent ambiguous cross-matches). If a speaker needs confirmation, it plays an audio snippet (`winsound`) and prompts you:
     - **Standard Player**: Enter the player name (e.g. `Shaun`).
     - **Roleplay Voice / Persona**: Enter `Shaun (goblin)` or `Shaun/goblin` to save a dedicated persona profile (`Shaun__goblin.npy`) while cleanly mapping to `Shaun (goblin)` in the transcript.
     - **Best Guess (`bg`)**: Append `bg` or `(bg)` (e.g. `Shaun bg` or `Shaun (goblin) (bg)`), or click **"Best Guess (Don't Train)"** in the GUI. The name is assigned to the transcript, but voice training is bypassed so uncertain guesses never corrupt your voice models.
     - **Profile Refinement**: When enrolling an existing speaker or persona, the system blends 70% of the historical profile with 30% of the new normalized embedding (`0.7 * old + 0.3 * new`) for progressive accuracy without drift.

### 📄 Output Files Generated

When transcription finishes, the following files are automatically produced in `transcripts/` (or the folder passed via `-o` / `--output-dir`):
- **`transcripts/<name>_session_log_raw.md`**: The complete, unedited WhisperX + PyAnnote transcript (available immediately in ~15 mins).
- **`transcripts/<name>_session_log_refined.md`**: The post-LLM refined transcript (if AI refinement is active).
- **`transcripts/<name>_ai_diff.md`**: A detailed **AI Evaluation & Diff Report** listing exact before-and-after line modifications, percentage of lines altered, and processing duration.
- **`transcripts/<name>_session_log.md`**: The active session log (used for reading and voice training).

---

## 🎓 Step 3: How to Train the Software (Refining Voice Profiles)

If the system failed to identify a speaker, or if you want to make a player's mathematical voice profile more precise, you can train it using an edited transcript.

### 1. Edit the Transcript
Open the output markdown file in `transcripts/` and replace the generic speaker placeholders (e.g., `SPEAKER_00`) with actual player or persona names (e.g., `Donovan` or `Shaun (goblin)`), leaving timestamps intact:
```markdown
<!-- BEFORE -->
[0:01:23 - 0:01:45] **SPEAKER_00**: Roll for initiative!

<!-- AFTER (Standard Player) -->
[0:01:23 - 0:01:45] **Donovan**: Roll for initiative!

<!-- AFTER (Roleplay Voice Persona) -->
[0:01:48 - 0:02:10] **Shaun (goblin)**: We attack from the shadows!

<!-- AFTER (Uncertain Guess - Ignored by Trainer) -->
[0:02:15 - 0:02:30] **Matt (bg)**: Did anyone hear that?
```

> [!NOTE]
> Any line marked with `(bg)` or `bg` will be **automatically skipped** during voice training so that unconfirmed speaker lines do not degrade voice model accuracy.

### 2. Run Training (Voice Harvesting)
Use **either** of the following methods to extract voice profiles from your edited transcript:

#### Option A: Via Main Script (Recommended)
```powershell
python dnd_transcribe.py --train --md "transcripts/your_edited_transcript.md" --audio "audio_files/your_game_recording.wav"
```

#### Option B: Via Extraction Script (Alternative)
```powershell
python extract_voices.py "transcripts/your_edited_transcript.md" "audio_files/your_game_recording.wav"
```

The script scans the markdown file, extracts audio segments where named speakers spoke, generates PyAnnote embeddings, and saves/refines the mathematical voice print (`.npy` files) in:
`voice_library/<name>.npy` (or `voice_library/<Player>__<Persona>.npy`)

---

## 🤖 AI Transcript Refinement (LM Studio & Google Gemini), Campaign Glossary & Safety Guard

`dnd_transcribe.py` supports post-processing via **LM Studio** (local/free, **default**) or **Google Gemini** (concurrent structured-JSON REST batching, explicit paid opt-in).

### Paid-API Safety Guard (Default Safe)
* Even if `GEMINI_API_KEY` is present in `.env`, the default provider is **`lmstudio`** (local & free) — paid Gemini calls **never** fire automatically without your consent.
* To run Gemini refinement, pass `--provider gemini` and either confirm interactively at the `[y/N]` prompt, pass `--allow-paid-api`, or set `DND_ALLOW_PAID_API=1`. Non-interactive runs without opt-in are blocked safely (`paid_api_guard`) and never overwrite existing refined files.
* Use `--dry-run-llm` to preview batch count, glossary status, and estimated prompt tokens with zero HTTP requests.

### Campaign Glossary (`glossary.md`)
* Copy [`glossary.example.md`](glossary.example.md) to `glossary.md` (or `glossary.txt`) in the project root — both personal files are gitignored — or pass `--glossary path/to/glossary.md` / set `DND_GLOSSARY_PATH`.
* When present, the glossary is automatically injected into **both** Gemini and LM Studio prompts so campaign-specific character names, NPCs, locations, and spells are spelled consistently.

### Performance & Pipeline Speedups (v1.5.0)
* **Concurrent Gemini Batching**: Dispatches up to `4` parallel structured-JSON batches (`GEMINI_CONCURRENCY`, `GEMINI_BATCH_SIZE=250`) while preserving exact deterministic line order, retrying transient `429`/`500`/`502`/`503`/`504` and connection drops, and saving partial progress safely (`*_refined_partial.md`) without overwriting complete files on mid-run aborts.
* **cuDNN Self-Test**: Replaces the hardcoded cuDNN disable with a lazy startup `Conv1d`/`Conv2d`/`LSTM` probe (verified passing on RTX 5060 Ti `sm_120` with cuDNN 9.20; override with `DND_DISABLE_CUDNN=1`).
* **Single-Pass FFmpeg Pipe**: Streams `dynaudnorm` directly into 16 kHz mono PCM memory (`np.frombuffer`) with zero intermediate 1 GB temp WAV.
* **WhisperX & Diarization Defaults**: Uses `int8_float16` (`WHISPER_COMPUTE_TYPE`), `batch_size=16` (`WHISPER_BATCH_SIZE`), `beam_size=2` (`WHISPER_BEAM_SIZE`), VRAM-adaptive diarization batch sizes (`segmentation=32` / `embedding=16` with >=3.5 GiB free VRAM, auto-scaling to `16/8` or `8/4` under tight VRAM, flushing CUDA cache at the 50% stage transition, and automatic OOM / fatal CUDA error recovery to CPU), and reuses diarization WeSpeaker embeddings directly.

### Commands & Options
* **Standard Transcription (Local LM Studio by default)**:
  ```powershell
  python dnd_transcribe.py -a audio_files/session_1.wav
  ```
* **Transcription with Speaker Hints & Custom Glossary**:
  ```powershell
  python dnd_transcribe.py -a audio_files/session_1.wav --min-speakers 4 --max-speakers 7 --glossary glossary.md
  ```
* **Fast Transcription (Skip LLM Post-Processing)**:
  ```powershell
  python dnd_transcribe.py -a audio_files/session_1.wav --no-llm
  ```
* **Dry-Run Gemini Token Estimate (Zero Cost / Zero Writes)**:
  ```powershell
  python dnd_transcribe.py --refine "transcripts/my_session_session_log_raw.md" --provider gemini --dry-run-llm
  ```
* **Standalone Gemini Refinement (Explicit Paid Opt-In)**:
  ```powershell
  python dnd_transcribe.py --refine "transcripts/my_session_session_log_raw.md" --provider gemini --allow-paid-api --glossary glossary.md
  ```
* **Compare Any Two Transcripts** (Generate an AI Diff Report between raw and refined files):
  ```powershell
  python dnd_transcribe.py --diff "transcripts/session_raw.md" "transcripts/session_refined.md"
  ```
* **Custom Batch Size, API Endpoint & Output Directory**:
  ```powershell
  python dnd_transcribe.py --refine "transcripts/session_raw.md" --batch-size 25 --api-url "http://localhost:1234/v1"
  python dnd_transcribe.py -a audio_files/session_1.wav -o "D:/MyDnDTranscripts"
  ```

---

## 🧪 Running Automated Tests (Offline)

The repository includes an offline `pytest` suite (`tests/`, configured via `pytest.ini`) that blocks live network requests and tests Gemini concurrency, retry/abort guards, paid-API safety, campaign glossary injection, single-pass FFmpeg piping, cuDNN self-test fallback, voice matching, OOM recovery, overwrite protection, GUI callbacks, and Tool Bench IPC:

```powershell
.\venv\Scripts\python.exe -m pytest -v
```

---

## 🎙️ Recommended Audio Preparation (Audacity Workflow)

Before feeding session audio to WhisperX, prepping audio in Audacity ensures maximum transcription accuracy:

1. **Noise Reduction**: Sample 2–3s of room silence $\rightarrow$ *Effect > Noise Removal > Noise Reduction* (Settings: 12dB, Sensitivity 6).
2. **Truncate Silence**: Cut long pauses $\rightarrow$ *Effect > Special > Truncate Silence* (Threshold -35dB to -40dB, Duration 1.0s, Truncate to 0.5s).
3. **Compressor**: Equalize quiet and loud voices $\rightarrow$ *Effect > Volume and Compression > Compressor* (Threshold -18dB, Ratio 3:1).
4. **Filter Curve EQ**: Remove low-end table thumps $\rightarrow$ *Effect > EQ and Filters > Filter Curve EQ > Presets: Low Roll-off for Speech*.
5. **Normalize**: Consistent peak amplitude $\rightarrow$ *Effect > Volume and Compression > Normalize* (Peak -1.0 dB).

> [!IMPORTANT]
> **Audio Consistency Note**: Always use the **exact same prepped/truncated audio file** for both transcription (`python dnd_transcribe.py`) and subsequent voice harvesting (`python dnd_transcribe.py --train`).

---

## 🗂️ Folder Structure

- `audio_files/` — Put your raw or prepped game session recording files here.
- `transcripts/` — Output folder for generated Markdown transcripts.
- `voice_library/` — Contains mathematical voice profiles (`.npy` files) for players.
- `venv/` — Python virtual environment containing WhisperX, PyTorch, and other packages.

---

## ⚙️ Configuration & Prerequisites

- **LM Studio (Default Local LLM)**: Start LM Studio's Local Server on port `1234` with a loaded model for free local transcript refinement.
- **Google Gemini API (Optional Paid Cloud Refinement)**: Add `GEMINI_API_KEY` to `.env` and explicitly opt in via `--provider gemini` + `--allow-paid-api` (or `DND_ALLOW_PAID_API=1`). Optional tuning variables: `GEMINI_MODEL` (default `gemini-4-hydrogen`), `GEMINI_BATCH_SIZE` (`250`), `GEMINI_CONCURRENCY` (`4`), `DND_GLOSSARY_PATH`.
- **Hugging Face Token**: Speaker diarization uses PyAnnote. Ensure you have a `.env` file in the root directory containing your Hugging Face read token:
  ```env
  HF_TOKEN="hf_your_token_here"
  # Optional: Google Gemini refinement (explicit opt-in required at runtime)
  # GEMINI_API_KEY="your_key_here"
  # GEMINI_MODEL="gemini-4-hydrogen"
  # DND_GLOSSARY_PATH="glossary.md"
  ```
- **FFmpeg**: Required for single-pass audio normalization. Ensure FFmpeg is installed on your Windows system and added to your system's `PATH`.
- **GPU Check**: You can verify that Python can access your NVIDIA GPU by running:
  ```powershell
  python verify_gpu.py
  ```
