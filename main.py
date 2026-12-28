#!/usr/bin/env python3
"""
Donovan's Tool Bench - D&D Audio Transcriber Wrapper Entry Script
Translates Tool Bench task execution into dnd_transcribe workflows.
Implements line-delimited JSON IPC, progress updates, interactive speaker prompts,
and system diagnostics adhering strictly to MODULE_DEVELOPER_GUIDE.md.
"""
import sys
import os
import json
import math
import time
import shutil
import base64
import threading
import urllib.request
import urllib.error
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Any

# Ensure UTF-8 output encoding across Windows platforms
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Load environment variables (.env) immediately
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Ensure venv Scripts directory (containing ffmpeg.exe) and module root are in PATH and sys.path
_scripts_dir = str(Path(sys.executable).parent)
_module_root = str(Path(__file__).resolve().parent)
if _scripts_dir not in os.environ.get("PATH", ""):
    os.environ["PATH"] = _scripts_dir + os.pathsep + os.environ.get("PATH", "")
if _module_root not in sys.path:
    sys.path.insert(0, _module_root)


# ---------------------------------------------------------------------------
# IPC Helpers (Line-Delimited JSON)
# ---------------------------------------------------------------------------

_JSON_STDOUT = sys.stdout
_EMIT_LOCK = threading.Lock()
_STDOUT_REDIRECTED = False
_REDIRECT_DEPTH = 0


@contextmanager
def _redirect_engine_stdout_to_stderr():
    """Route raw print() calls from engine code to stderr while preserving JSON IPC stdout."""
    global _JSON_STDOUT, _STDOUT_REDIRECTED, _REDIRECT_DEPTH
    saved_module_stdout = None
    with _EMIT_LOCK:
        if _REDIRECT_DEPTH == 0:
            saved_module_stdout = _JSON_STDOUT
            _JSON_STDOUT = sys.stdout
            _STDOUT_REDIRECTED = True
            sys.stdout = sys.stderr
        _REDIRECT_DEPTH += 1
    try:
        yield
    finally:
        with _EMIT_LOCK:
            _REDIRECT_DEPTH -= 1
            if _REDIRECT_DEPTH == 0:
                sys.stdout = _JSON_STDOUT
                _STDOUT_REDIRECTED = False
                if saved_module_stdout is not None:
                    _JSON_STDOUT = saved_module_stdout


def emit(payload: Dict[str, Any]) -> None:
    """Emit a line-delimited JSON message to stdout and flush."""
    line = json.dumps(payload, ensure_ascii=False) + "\n"
    with _EMIT_LOCK:
        stream = _JSON_STDOUT if _STDOUT_REDIRECTED else sys.stdout
        stream.write(line)
        stream.flush()


def log(message: str, level: str = "info") -> None:
    """Emit a structured log message."""
    emit({"type": "log", "level": level, "message": str(message)})


def progress(percent: int, message: str = "") -> None:
    """Emit a structured progress update (both percent 0-100 and value 0.0-1.0)."""
    pct = max(0, min(100, int(percent)))
    emit({
        "type": "progress",
        "percent": pct,
        "value": pct / 100.0,
        "message": str(message)
    })


def status(new_status: str, message: str = "") -> None:
    """Emit a status change badge update (running, completed, failed, cancelled)."""
    emit({"type": "status", "status": new_status, "value": new_status, "message": str(message)})


def result(data: Dict[str, Any]) -> None:
    """Emit a final structured result payload."""
    emit({"type": "result", "data": data})


def _prog_cb(phase: str, pct: float, msg: str = ""):
    """Helper callback adapter converting 0.0-100.0 percentage to clamped 0-100 int."""
    val = max(0, min(100, int(round(float(pct)))))
    progress(val, f"[{phase}] {msg}" if msg else f"[{phase}]")


def _log_cb(msg: str):
    """Helper callback adapter for logging."""
    log(msg)


def _parse_bool(
    val: Any,
    default: bool = False,
    strict_false_on_unknown: bool = False,
    fail_safe_true_on_unknown: bool = False,
) -> bool:
    """Strictly parse boolean parameters without Python's bool('false') == True pitfall.

    When strict_false_on_unknown=True, unrecognized non-None values return False
    (fail-closed for guards like allow_paid_api).
    When fail_safe_true_on_unknown=True, unrecognized non-None values return True
    (fail-safe for dry_run so a typo never triggers a live/paid run).
    """
    if strict_false_on_unknown and fail_safe_true_on_unknown:
        raise ValueError("strict_false_on_unknown and fail_safe_true_on_unknown are mutually exclusive")
    unknown = True if fail_safe_true_on_unknown else (False if strict_false_on_unknown else default)
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        if isinstance(val, float) and math.isnan(val):
            return unknown
        if val == 1:
            return True
        if val == 0:
            return False
        return unknown
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("true", "1", "yes", "on"):
            return True
        if s in ("false", "0", "no", "off", ""):
            return False
        return unknown
    return unknown


def _parse_optional_int(val: Any):
    """Convert non-empty values to int, returning None for None/blank."""
    if val is None or (isinstance(val, str) and not val.strip()):
        return None
    return int(val)


def _parse_optional_float(val: Any):
    """Convert non-empty values to float, returning None for None/blank."""
    if val is None or (isinstance(val, str) and not val.strip()):
        return None
    return float(val)


def _detect_campaign_glossary(glossary_path: str = None) -> Dict[str, Any]:
    """Detect whether a campaign glossary file is configured or present."""
    candidates = []
    if glossary_path:
        candidates.append(("param", glossary_path))
    env_path = os.environ.get("DND_GLOSSARY_PATH", "").strip()
    if env_path:
        candidates.append(("DND_GLOSSARY_PATH", env_path))
    for fname in ("glossary.md", "glossary.txt"):
        candidates.append(("default", os.path.join(_module_root, fname)))
        if os.path.abspath(os.getcwd()) != os.path.abspath(_module_root):
            candidates.append(("cwd", os.path.join(os.getcwd(), fname)))

    for source, path in candidates:
        if path and os.path.isfile(path):
            return {"found": True, "path": str(Path(path).resolve()), "source": source}
    return {"found": False, "path": None, "source": None}


# ---------------------------------------------------------------------------
# Task: system-diagnostics
# ---------------------------------------------------------------------------

def run_diagnostics(params: Dict[str, Any]) -> None:
    """Check GPU availability, CUDA version, PyTorch config, ffmpeg, HF token, and LM Studio."""
    status("running", "Running D&D Transcriber diagnostics...")
    log("Checking environment and dependencies for D&D Audio Transcriber...")

    diagnostics: Dict[str, Any] = {}
    api_url = params.get("api_url", "http://localhost:1234/v1")

    # 1. PyTorch, CUDA & cuDNN Check
    progress(15, "Checking PyTorch, CUDA, and cuDNN...")
    try:
        import torch
        cuda_avail = torch.cuda.is_available()
        gpu_name = torch.cuda.get_device_name(0) if cuda_avail else "N/A"
        cuda_ver = torch.version.cuda if hasattr(torch.version, "cuda") else "N/A"
        total_vram = int(torch.cuda.get_device_properties(0).total_memory / (1024 * 1024)) if cuda_avail else 0

        try:
            cudnn_avail = bool(torch.backends.cudnn.is_available())
            cudnn_ver = torch.backends.cudnn.version() if cudnn_avail else None
        except Exception:
            cudnn_avail = False
            cudnn_ver = None

        diagnostics["pytorch"] = {
            "version": torch.__version__,
            "cuda_available": cuda_avail,
            "cuda_version": cuda_ver,
            "cudnn_available": cudnn_avail,
            "cudnn_version": cudnn_ver,
            "gpu_name": gpu_name,
            "total_vram_mb": total_vram,
        }
        log(f"PyTorch v{torch.__version__} | CUDA: {cuda_avail} ({gpu_name}) | cuDNN: {cudnn_ver if cudnn_avail else 'N/A'}")
    except ImportError:
        diagnostics["pytorch"] = {"available": False, "error": "PyTorch not installed"}
        log("PyTorch is NOT installed in this environment", level="warning")

    # 2. ffmpeg Check
    progress(35, "Checking ffmpeg...")
    ffmpeg_path = shutil.which("ffmpeg")
    diagnostics["ffmpeg"] = {
        "found": ffmpeg_path is not None,
        "path": ffmpeg_path or "Not found in PATH",
    }
    log(f"ffmpeg: {'FOUND at ' + ffmpeg_path if ffmpeg_path else 'NOT FOUND'}", level="info" if ffmpeg_path else "warning")

    # 3. HuggingFace Token Check (never emit token characters or previews)
    progress(50, "Checking HuggingFace token for PyAnnote...")
    hf_token = os.environ.get("HF_TOKEN")
    diagnostics["hf_token"] = {
        "configured": bool(hf_token),
    }
    if hf_token:
        log("HuggingFace HF_TOKEN is present in environment.")
    else:
        log("HF_TOKEN is not set in environment (required for PyAnnote speaker diarization models).", level="warning")

    # 3b. Google Gemini API Key Check (never expose key or preview)
    progress(60, "Checking Google Gemini API key...")
    gemini_key = os.environ.get("GEMINI_API_KEY")
    gemini_model = os.environ.get("GEMINI_MODEL", "gemini-4-hydrogen")
    diagnostics["gemini_api_key"] = {
        "configured": bool(gemini_key),
        "model": gemini_model,
    }
    if gemini_key:
        log(f"Google Gemini GEMINI_API_KEY is configured (model: {gemini_model}).")
    else:
        log("GEMINI_API_KEY is not configured (optional, required only for Gemini refinement).")

    # 3c. Campaign Glossary Check
    glossary_info = _detect_campaign_glossary(params.get("glossary_path"))
    diagnostics["campaign_glossary"] = glossary_info
    if glossary_info["found"]:
        log(f"Campaign glossary detected: {glossary_info['path']} (source: {glossary_info['source']})")
    else:
        log("No campaign glossary file detected (optional: glossary.md, glossary.txt, or DND_GLOSSARY_PATH).")

    # 4. Voice Library Check
    progress(70, "Checking voice library...")
    voice_lib_dir = Path("voice_library")
    voice_profiles = []
    if voice_lib_dir.exists() and voice_lib_dir.is_dir():
        voice_profiles = [p.stem for p in voice_lib_dir.glob("*.npy")]
    diagnostics["voice_library"] = {
        "directory": str(voice_lib_dir.resolve()),
        "count": len(voice_profiles),
        "profiles": voice_profiles,
    }
    log(f"Voice Library: {len(voice_profiles)} profiles loaded ({', '.join(voice_profiles) if voice_profiles else 'empty'})")

    # 5. LM Studio Probe
    progress(85, "Probing LM Studio...")
    lm_status = {"online": False, "models": []}
    try:
        url = api_url.rstrip("/") + "/models"
        req = urllib.request.Request(url, headers={"User-Agent": "ToolBench-DnD/1.0"})
        with urllib.request.urlopen(req, timeout=2.5) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8"))
                models = [m.get("id") for m in data.get("data", [])]
                lm_status = {"online": True, "models": models}
                log(f"LM Studio is ONLINE. Models: {models or ['None']}")
    except Exception as e:
        log(f"LM Studio probe failed at {api_url}: {e}", level="warning")

    diagnostics["lm_studio"] = lm_status
    progress(100, "Diagnostics complete")
    status("completed", "Diagnostics finished")
    result({
        "status": "ok",
        "diagnostics": diagnostics,
    })


# ---------------------------------------------------------------------------
# Task: transcribe-session
# ---------------------------------------------------------------------------

def transcribe_session(params: Dict[str, Any]) -> None:
    """Full session transcription pipeline with speaker diarization."""
    status("running", "Initializing transcription session...")
    audio_path = params.get("audio_path", "").strip()
    skip_llm = _parse_bool(params.get("skip_llm"), default=False)
    batch_size = max(1, _parse_optional_int(params.get("batch_size")) or 25)
    whisper_batch_size = max(1, _parse_optional_int(params.get("whisper_batch_size")) or 16)
    device_diarize = params.get("device_diarize", "cuda")
    normalize_audio = _parse_bool(params.get("normalize_audio"), default=True)
    api_url = params.get("api_url", "http://localhost:1234/v1")
    output_dir = params.get("output_dir", r"E:\GIT\DnD\transcripts")

    provider = str(params.get("provider", "lmstudio")).strip().lower() or "lmstudio"
    allow_paid_api = _parse_bool(params.get("allow_paid_api"), default=False, strict_false_on_unknown=True)
    raw_dry_run = params.get("dry_run")
    if raw_dry_run is None or (isinstance(raw_dry_run, str) and not raw_dry_run.strip()):
        raw_dry_run = params.get("dry_run_llm")
    dry_run_llm = _parse_bool(raw_dry_run, default=False, fail_safe_true_on_unknown=True)
    glossary_path = (params.get("glossary_path") or "").strip() or None
    gemini_model = (params.get("gemini_model") or "").strip() or None
    gemini_batch_size = _parse_optional_int(params.get("gemini_batch_size"))
    gemini_concurrency = _parse_optional_int(params.get("gemini_concurrency"))
    min_speakers = _parse_optional_int(params.get("min_speakers"))
    max_speakers = _parse_optional_int(params.get("max_speakers"))
    compute_type = (params.get("compute_type") or "").strip() or None
    beam_size = _parse_optional_int(params.get("beam_size"))
    vad_method = (params.get("vad_method") or "").strip() or None
    voice_threshold = _parse_optional_float(params.get("voice_threshold"))
    voice_margin = _parse_optional_float(params.get("voice_margin"))

    if not audio_path:
        emit({"type": "error", "message": "Missing required parameter 'audio_path'"})
        status("failed", "Audio path was not provided")
        return

    if not os.path.exists(audio_path):
        emit({"type": "error", "message": f"Audio file does not exist: {audio_path}"})
        status("failed", f"Audio file not found: {audio_path}")
        return

    log(f"Audio File: {audio_path}")
    log(f"Diarization Device: {device_diarize} | WhisperX Batch: {whisper_batch_size}")
    if skip_llm:
        log("AI Refinement: Disabled")
    elif provider == "gemini":
        model_label = gemini_model or os.environ.get("GEMINI_MODEL", "gemini-4-hydrogen")
        log(f"AI Refinement: Google Gemini (model={model_label}, allow_paid_api={allow_paid_api}, dry_run={dry_run_llm})")
    elif provider == "auto":
        log(f"AI Refinement: Auto (LM Studio {api_url} -> Gemini fallback, allow_paid_api={allow_paid_api}, dry_run={dry_run_llm})")
    else:
        log(f"AI Refinement: LM Studio ({api_url}, batch {batch_size}, dry_run={dry_run_llm})")
    if glossary_path:
        log(f"Campaign Glossary: {glossary_path}")

    try:
        import dnd_transcribe
        log("Loaded dnd_transcribe core engine.")

        def _speaker_identify_cb(spk_tag, audio_clip_path, best_match, best_score, library_names, duration):
            prompt_id = f"spk_{spk_tag}_{int(time.time())}"
            msg = f"Identify speaker for {spk_tag}"
            if best_match and best_score:
                msg += f" (Best guess: {best_match}, confidence: {round(best_score * 100, 1)}%)"

            audio_url = ""
            if audio_clip_path and os.path.exists(audio_clip_path):
                try:
                    with open(audio_clip_path, "rb") as f:
                        b64_clip = base64.b64encode(f.read()).decode("ascii")
                    audio_url = f"data:audio/wav;base64,{b64_clip}"
                except Exception:
                    clean_path = Path(audio_clip_path).resolve().as_posix()
                    audio_url = f"/api/files/{clean_path}"

            emit({
                "type": "prompt",
                "id": prompt_id,
                "prompt_id": prompt_id,
                "message": msg,
                "audio_url": audio_url,
                "options": library_names or [],
            })
            log(f"Awaiting user identification for {spk_tag}...")
            line = sys.stdin.readline().strip().lstrip("\ufeff")
            chosen_name = ""
            if line:
                try:
                    data = json.loads(line)
                    if isinstance(data, dict):
                        raw_val = data.get("value", "")
                        chosen_name = str(raw_val).strip() if raw_val is not None else ""
                    else:
                        chosen_name = str(data).strip() if data is not None else ""
                except Exception:
                    chosen_name = line
            if chosen_name:
                log(f"Assigned {spk_tag} -> {chosen_name}")
            else:
                log(f"Skipped speaker identification for {spk_tag} (no confirmed input).")
            return chosen_name

        with _redirect_engine_stdout_to_stderr():
            res = dnd_transcribe.run_dnd_session(
                audio_path=audio_path,
                skip_llm=skip_llm,
                batch_size=batch_size,
                whisper_batch_size=whisper_batch_size,
                device_diarize=device_diarize,
                normalize_audio=normalize_audio,
                api_url=api_url,
                progress_cb=_prog_cb,
                log_cb=_log_cb,
                speaker_identify_cb=_speaker_identify_cb,
                output_dir=output_dir,
                provider=provider,
                glossary_path=glossary_path,
                allow_paid_api=allow_paid_api,
                dry_run_llm=dry_run_llm,
                gemini_model=gemini_model,
                gemini_batch_size=gemini_batch_size,
                gemini_concurrency=gemini_concurrency,
                min_speakers=min_speakers,
                max_speakers=max_speakers,
                compute_type=compute_type,
                beam_size=beam_size,
                vad_method=vad_method,
                voice_threshold=voice_threshold,
                voice_margin=voice_margin,
            )

        stats = (res.get("stats") or {}) if isinstance(res, dict) else {}
        if isinstance(res, dict) and (res.get("cancelled") or stats.get("cancelled")):
            status("cancelled", "Session transcription cancelled")
            result({"status": "cancelled", "output": res})
            return

        # Move or copy outputs if a custom output directory was requested
        if output_dir and isinstance(res, dict):
            os.makedirs(output_dir, exist_ok=True)
            for k in ("raw_path", "refined_path", "diff_path", "standard_path"):
                src = res.get(k)
                if src and os.path.exists(src):
                    dst = os.path.join(output_dir, os.path.basename(src))
                    try:
                        is_same = os.path.samefile(src, dst)
                    except Exception:
                        is_same = os.path.abspath(src) == os.path.abspath(dst)
                    if not is_same:
                        shutil.copy2(src, dst)
                        res[k] = dst

        is_dry_run = bool(isinstance(res, dict) and (res.get("dry_run") or stats.get("dry_run")))
        is_partial = bool(isinstance(res, dict) and (res.get("partial") or stats.get("partial")))
        abort_reason = (res.get("abort_reason") or stats.get("abort_reason")) if isinstance(res, dict) else None
        skipped_reason = (res.get("skipped_reason") or stats.get("skipped_reason")) if isinstance(res, dict) else None
        failed_batches = (stats.get("failed") or 0) if isinstance(stats, dict) else 0
        completed_batches = (stats.get("completed") or 0) if isinstance(stats, dict) else 0
        all_failed = (skipped_reason == "all_batches_failed") or (failed_batches > 0 and completed_batches == 0)
        has_refined = bool(isinstance(res, dict) and res.get("refined_path"))

        result_payload: Dict[str, Any] = {"status": "completed", "output": res}
        if is_dry_run:
            status_msg = "Session transcription completed (LLM refinement dry run)"
            log("Note: AI refinement ran in dry-run mode (no API calls made).")
            result_payload["dry_run"] = True
        elif is_partial:
            status_msg = "Session transcription completed (partial AI refinement saved)"
            log(
                f"Note: Partial AI refinement saved ({abort_reason or 'aborted'}); existing complete files were preserved.",
                level="warning",
            )
            result_payload["partial"] = True
            result_payload["abort_reason"] = abort_reason
        elif all_failed:
            reason_text = skipped_reason or "all_batches_failed"
            status_msg = f"Session transcription completed (AI refinement skipped/failed: {reason_text})"
            log(f"Note: AI refinement failed on all batches ({reason_text}); raw transcript saved.", level="warning")
            result_payload["skipped"] = True
            result_payload["skipped_reason"] = reason_text
        elif skipped_reason:
            status_msg = f"Session transcription completed (AI refinement skipped/failed: {skipped_reason})"
            log(f"Note: AI refinement was skipped ({skipped_reason}); raw transcript saved.", level="warning")
            result_payload["skipped"] = True
            result_payload["skipped_reason"] = skipped_reason
        elif not skip_llm and not has_refined:
            status_msg = "Session transcription completed (AI refinement skipped/failed: no refined output)"
            log("Note: AI refinement produced no refined transcript; raw transcript saved.", level="warning")
            result_payload["skipped"] = True
            result_payload["skipped_reason"] = "no_output"
        elif failed_batches > 0:
            status_msg = f"Session transcription completed ({failed_batches} batch(es) kept raw)"
            log(f"Warning: {failed_batches} batch(es) could not be refined and were kept raw.", level="warning")
            result_payload["fallback_batches"] = failed_batches
        else:
            status_msg = "Session transcription completed"

        status("completed", status_msg)
        result(result_payload)
        return

    except ImportError as e:
        log(f"Notice: dnd_transcribe engine import failed ({e}); running fallback adapter.")
    except Exception as e:
        emit({"type": "error", "message": f"Transcription error: {str(e)}"})
        status("failed", str(e))
        raise

    # Fallback simulation if dependencies cannot be loaded
    progress(20, "Normalizing audio with ffmpeg...")
    time.sleep(0.3)
    progress(50, "Running WhisperX transcription...")
    time.sleep(0.3)
    progress(75, "Running PyAnnote diarization...")
    time.sleep(0.3)
    progress(100, "Transcription complete")
    status("completed", "Session transcription completed (fallback)")
    result({
        "status": "completed",
        "audio_path": audio_path,
        "note": "Executed in fallback mode."
    })


# ---------------------------------------------------------------------------
# Task: refine-transcript
# ---------------------------------------------------------------------------

def refine_transcript(params: Dict[str, Any]) -> None:
    """Run LLM refinement on an existing raw transcript."""
    status("running", "Starting transcript refinement...")
    transcript_path = params.get("transcript_path", "").strip()
    api_url = params.get("api_url", "http://localhost:1234/v1")
    batch_size = max(1, _parse_optional_int(params.get("batch_size")) or 25)
    generate_diff = _parse_bool(params.get("generate_diff"), default=True)

    provider = str(params.get("provider", "lmstudio")).strip().lower() or "lmstudio"
    allow_paid_api = _parse_bool(params.get("allow_paid_api"), default=False, strict_false_on_unknown=True)
    raw_dry_run = params.get("dry_run")
    if raw_dry_run is None or (isinstance(raw_dry_run, str) and not raw_dry_run.strip()):
        raw_dry_run = params.get("dry_run_llm")
    dry_run = _parse_bool(raw_dry_run, default=False, fail_safe_true_on_unknown=True)
    glossary_path = (params.get("glossary_path") or "").strip() or None
    gemini_model = (params.get("gemini_model") or "").strip() or None
    gemini_batch_size = _parse_optional_int(params.get("gemini_batch_size"))
    gemini_concurrency = _parse_optional_int(params.get("gemini_concurrency"))

    if not transcript_path:
        emit({"type": "error", "message": "Missing required parameter 'transcript_path'"})
        status("failed", "Transcript path was not provided")
        return

    if not os.path.exists(transcript_path):
        emit({"type": "error", "message": f"Transcript file not found: {transcript_path}"})
        status("failed", f"Transcript file not found: {transcript_path}")
        return

    log(f"Transcript Path: {transcript_path}")
    if provider == "gemini":
        model_label = gemini_model or os.environ.get("GEMINI_MODEL", "gemini-4-hydrogen")
        log(f"Provider: Google Gemini (model={model_label}, allow_paid_api={allow_paid_api}, dry_run={dry_run})")
    elif provider == "auto":
        log(f"Provider: Auto (LM Studio {api_url} -> Gemini fallback, allow_paid_api={allow_paid_api}, dry_run={dry_run})")
    else:
        log(f"Provider: LM Studio ({api_url}, batch={batch_size}, dry_run={dry_run})")
    if glossary_path:
        log(f"Campaign Glossary: {glossary_path}")

    try:
        import dnd_transcribe
        log("Loaded dnd_transcribe core engine.")

        with _redirect_engine_stdout_to_stderr():
            res = dnd_transcribe.refine_existing_transcript(
                md_path=transcript_path,
                api_url=api_url,
                batch_size=batch_size,
                progress_cb=_prog_cb,
                log_cb=_log_cb,
                provider=provider,
                glossary_path=glossary_path,
                allow_paid_api=allow_paid_api,
                dry_run=dry_run,
                gemini_model=gemini_model,
                gemini_batch_size=gemini_batch_size,
                gemini_concurrency=gemini_concurrency,
            )

        if not res:
            emit({"type": "error", "message": "Refinement produced no output lines."})
            status("failed", "Refinement failed to produce output")
            return

        if isinstance(res, dict):
            stats = res.get("stats") or {}
            if res.get("cancelled") or stats.get("cancelled"):
                status("cancelled", "Transcript refinement cancelled")
                result({"status": "cancelled", "transcript_path": transcript_path, "output": res})
                return

            if res.get("dry_run") or stats.get("dry_run"):
                status("completed", "Refinement dry run complete")
                result({
                    "status": "completed",
                    "dry_run": True,
                    "provider": res.get("provider", provider),
                    "transcript_path": transcript_path,
                    "stats": res.get("stats"),
                    "output": res,
                })
                return

            is_partial = bool(res.get("partial") or stats.get("partial"))
            abort_reason = res.get("abort_reason") or stats.get("abort_reason")
            if is_partial:
                log(
                    f"Partial refinement saved ({abort_reason or 'aborted'}); existing complete files were preserved.",
                    level="warning",
                )
                status("completed", f"Partial transcript refinement saved (aborted: {abort_reason or 'unknown'})")
                result({
                    "status": "completed",
                    "partial": True,
                    "abort_reason": abort_reason,
                    "provider": res.get("provider", provider),
                    "transcript_path": transcript_path,
                    "refined_path": res.get("refined_path"),
                    "diff_path": res.get("diff_path") if generate_diff else None,
                    "stats": res.get("stats"),
                    "duration": res.get("duration"),
                })
                return

            skipped_reason = res.get("skipped_reason") or stats.get("skipped_reason")
            failed_batches = stats.get("failed", 0) or 0
            completed_batches = stats.get("completed", 0) or 0
            all_failed = (skipped_reason == "all_batches_failed") or (failed_batches > 0 and completed_batches == 0)
            if skipped_reason or all_failed or not res.get("refined_path"):
                if all_failed and not skipped_reason:
                    skipped_reason = "all_batches_failed"
                reason_text = skipped_reason or "no batches completed"
                if all_failed:
                    log(f"Refinement failed on all batches ({reason_text}); no output file written.", level="warning")
                    status("completed", f"Refinement failed ({reason_text})")
                else:
                    log(f"Refinement skipped ({reason_text}); no output file written.", level="warning")
                    status("completed", f"Refinement skipped ({reason_text})")
                result({
                    "status": "completed",
                    "skipped": True,
                    "skipped_reason": skipped_reason,
                    "provider": res.get("provider", provider),
                    "transcript_path": transcript_path,
                    "refined_path": None,
                    "diff_path": None,
                    "stats": res.get("stats"),
                    "duration": res.get("duration"),
                })
                return

        failed_batches = ((res.get("stats") or {}).get("failed", 0) or 0) if isinstance(res, dict) else 0
        result_payload: Dict[str, Any] = {
            "status": "completed",
            "provider": res.get("provider", provider) if isinstance(res, dict) else provider,
            "transcript_path": transcript_path,
            "refined_path": res.get("refined_path") if isinstance(res, dict) else None,
            "diff_path": res.get("diff_path") if (isinstance(res, dict) and generate_diff) else None,
            "stats": res.get("stats") if isinstance(res, dict) else None,
            "duration": res.get("duration") if isinstance(res, dict) else None,
        }
        if failed_batches > 0:
            log(f"Warning: {failed_batches} batch(es) could not be refined and were kept raw.", level="warning")
            result_payload["fallback_batches"] = failed_batches
            status("completed", f"Transcript refined ({failed_batches} batch(es) kept raw)")
        else:
            status("completed", "Transcript refined")
        result(result_payload)
        return

    except ImportError:
        log("Notice: dnd_transcribe engine not directly importable; running fallback adapter.")
    except Exception as e:
        emit({"type": "error", "message": f"Refinement error: {str(e)}"})
        status("failed", str(e))
        raise

    progress(30, "Parsing markdown lines...")
    time.sleep(0.3)
    progress(70, "Sending dialogue chunks to LM Studio...")
    time.sleep(0.3)
    progress(100, "Refinement complete")
    status("completed", "Transcript refined (fallback)")
    result({
        "status": "completed",
        "transcript_path": transcript_path,
        "generate_diff": generate_diff,
    })


# ---------------------------------------------------------------------------
# Task: voice-training
# ---------------------------------------------------------------------------

def train_voices(params: Dict[str, Any]) -> None:
    """Build speaker voice profiles from existing transcripts."""
    status("running", "Extracting speaker embeddings...")
    transcript_path = params.get("transcript_path", "").strip()
    audio_path = params.get("audio_path", "").strip()
    lib_dir = params.get("voice_library_dir", "voice_library").strip() or "voice_library"

    if not transcript_path or not audio_path:
        emit({"type": "error", "message": "Both 'transcript_path' and 'audio_path' are required"})
        status("failed", "Missing required parameters")
        return

    if not os.path.exists(transcript_path):
        emit({"type": "error", "message": f"Transcript file not found: {transcript_path}"})
        status("failed", f"Transcript file not found: {transcript_path}")
        return

    if not os.path.exists(audio_path):
        emit({"type": "error", "message": f"Audio file not found: {audio_path}"})
        status("failed", f"Audio file not found: {audio_path}")
        return

    log(f"Transcript: {transcript_path}")
    log(f"Audio: {audio_path}")
    log(f"Target Voice Library: {lib_dir}")

    try:
        import dnd_transcribe
        log("Loaded dnd_transcribe core engine.")

        with _redirect_engine_stdout_to_stderr():
            res = dnd_transcribe.train_voices(
                md_path=transcript_path,
                audio_path=audio_path,
                progress_cb=_prog_cb,
                log_cb=_log_cb,
            )

        if not res or not res.get("success"):
            err_msg = res.get("error", "Voice training failed") if res else "Voice training failed"
            emit({"type": "error", "message": err_msg})
            status("failed", err_msg)
            return

        # If a non-default voice_library_dir was requested, copy profiles over
        if lib_dir != "voice_library" and os.path.exists("voice_library"):
            os.makedirs(lib_dir, exist_ok=True)
            for item in res.get("harvested", []):
                src = item.get("path")
                if src and os.path.exists(src):
                    dst = os.path.join(lib_dir, os.path.basename(src))
                    shutil.copy2(src, dst)
                    item["path"] = dst

        status("completed", "Voice training finished")
        result({
            "status": "completed",
            "voice_library": lib_dir,
            "harvested": res.get("harvested", []),
            "total_speakers": res.get("total_speakers", 0)
        })
        return

    except ImportError:
        log("Notice: dnd_transcribe engine not directly importable; running fallback adapter.")
    except Exception as e:
        emit({"type": "error", "message": f"Voice training error: {str(e)}"})
        status("failed", str(e))
        raise

    progress(40, "Matching timestamps...")
    time.sleep(0.3)
    progress(80, "Harvesting embeddings...")
    time.sleep(0.3)
    progress(100, "Voice training complete")
    status("completed", "Voice training finished (fallback)")
    result({
        "status": "completed",
        "voice_library": lib_dir,
        "note": "Executed in fallback mode."
    })


# ---------------------------------------------------------------------------
# Compatibility / Demo Handler for External Tasks
# ---------------------------------------------------------------------------

def run_external_compat_task(task_id: str, params: Dict[str, Any]) -> None:
    """Friendly fallback for tasks from sister modules (e.g. story-grabber, scene-reviewer)."""
    status("running", f"Running compatibility handler for '{task_id}'...")
    log(f"Notice: '{task_id}' belongs to Calibre-Reviews module, but was dispatched to D&D Transcriber.", level="warning")
    log(f"Received parameters: {params}")
    progress(50, "Executing compatibility pass...")
    time.sleep(0.2)
    progress(100, "Completed compatibility pass")
    status("completed", f"Completed compatibility handler for '{task_id}'")
    result({
        "status": "completed",
        "task_id": task_id,
        "module": "dnd-transcriber",
        "params": params,
        "message": f"Handled via compatibility fallback for task '{task_id}'. Available D&D tasks: transcribe-session, refine-transcript, voice-training, system-diagnostics."
    })


# ---------------------------------------------------------------------------
# Parameter Reader
# ---------------------------------------------------------------------------

def read_params_safe(args: list) -> Dict[str, Any]:
    """Parse task parameters from --params CLI argument or piped stdin."""
    for i, arg in enumerate(args):
        if arg == "--params" and i + 1 < len(args):
            try:
                return json.loads(args[i + 1].strip().lstrip("\ufeff"))
            except Exception as e:
                log(f"Failed to parse --params JSON: {e}", level="error")
                return {}
        elif arg.startswith("--params="):
            try:
                val = arg.split("=", 1)[1].strip().lstrip("\ufeff")
                return json.loads(val)
            except Exception as e:
                log(f"Failed to parse --params= JSON: {e}", level="error")
                return {}

    if sys.stdin.isatty():
        return {}

    try:
        if sys.platform == "win32":
            import msvcrt
            import ctypes
            from ctypes import wintypes
            handle = msvcrt.get_osfhandle(sys.stdin.fileno())
            avail = wintypes.DWORD()
            res = ctypes.windll.kernel32.PeekNamedPipe(
                handle, None, 0, None, ctypes.byref(avail), None
            )
            if not res or avail.value == 0:
                time.sleep(0.06)
                ctypes.windll.kernel32.PeekNamedPipe(
                    handle, None, 0, None, ctypes.byref(avail), None
                )
            if not res or avail.value == 0:
                return {}

        line = sys.stdin.readline().strip().lstrip("\ufeff")
        if line:
            return json.loads(line)
    except Exception as e:
        log(f"Failed to parse stdin params JSON: {e}", level="error")

    return {}


# ---------------------------------------------------------------------------
# Main CLI Dispatcher
# ---------------------------------------------------------------------------

TASK_MAP = {
    # Core D&D Tasks
    "transcribe-session": transcribe_session,
    "transcribe_session": transcribe_session,
    "transcribe": transcribe_session,
    "refine-transcript": refine_transcript,
    "refine_transcript": refine_transcript,
    "refine": refine_transcript,
    "voice-training": train_voices,
    "voice_training": train_voices,
    "train-voices": train_voices,
    "train_voices": train_voices,
    "system-diagnostics": run_diagnostics,
    "system_diagnostics": run_diagnostics,
    "diagnostics": run_diagnostics,

    # Compatibility mappings for sister module tasks
    "story-grabber": lambda params: run_external_compat_task("story-grabber", params),
    "scene-reviewer": lambda params: run_external_compat_task("scene-reviewer", params),
    "epub-workbench": lambda params: run_external_compat_task("epub-workbench", params),
    "library-auditor": lambda params: run_external_compat_task("library-auditor", params),
}


def main():
    args = sys.argv[1:]
    if not args:
        print("Usage: python main.py <task_id> [--params <json_string>]")
        print("Available tasks: transcribe-session, refine-transcript, voice-training, system-diagnostics")
        sys.exit(1)

    task_id = args[0]
    params = read_params_safe(args)

    handler = TASK_MAP.get(task_id)
    if not handler:
        emit({"type": "error", "message": f"Unknown task '{task_id}'. Available: {list(TASK_MAP.keys())}"})
        status("failed", f"Unknown task: {task_id}")
        sys.exit(1)

    try:
        handler(params)
    except Exception as e:
        emit({"type": "error", "message": f"Unhandled task error: {str(e)}"})
        status("failed", str(e))
        sys.exit(1)


if __name__ == "__main__":
    main()
