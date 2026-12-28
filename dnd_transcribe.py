import os
import sys

# Ensure venv/Scripts (containing ffmpeg) is always present in PATH for subprocess calls
_script_dir = os.path.dirname(os.path.abspath(__file__))
_venv_scripts = os.path.join(_script_dir, "venv", "Scripts")
if os.path.exists(_venv_scripts) and _venv_scripts not in os.environ.get("PATH", ""):
    os.environ["PATH"] = _venv_scripts + os.pathsep + os.environ.get("PATH", "")

import argparse
import concurrent.futures
import ctypes
import email.utils
import http.client
import inspect
import json
import socket
import tempfile
import threading
import urllib.request
import urllib.error
from dotenv import load_dotenv
load_dotenv() # Load the .env file immediately

import gc
# SECURITY PATCH: Tell PyTorch 2.6 to trust the local models you just downloaded
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1" 

import whisperx
import whisperx.asr
import whisperx.diarize
import torch
import time
import datetime
import subprocess
import warnings
import scipy.io.wavfile as wavfile
import winsound

# Suppress annoying pyannote/torchcodec warnings
warnings.filterwarnings("ignore", module="pyannote.audio.core.io")

from tqdm import tqdm
from typing import Optional, Union, List
import numpy as np
from dataclasses import replace
from whisperx.audio import N_SAMPLES, SAMPLE_RATE, load_audio, log_mel_spectrogram
from whisperx.schema import SingleSegment, TranscriptionResult
from whisperx.vads import Vad, Pyannote
from faster_whisper.tokenizer import Tokenizer

def _atomic_write_text(path: str, content: str) -> str:
    """Atomically write UTF-8 text via a temporary file in the same directory and os.replace.

    Retries os.replace up to 3 times on PermissionError/OSError (e.g., Windows WinError 5
    transient file locks). If the target remains locked, writes atomically to a non-clobbering
    `<stem>_saved_<YYYYMMDD_HHMMSS><ext>` fallback path in the same directory.
    Returns the actual path written.
    """
    abs_path = os.path.abspath(path)
    parent_dir = os.path.dirname(abs_path)
    os.makedirs(parent_dir, exist_ok=True)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=parent_dir,
            prefix=".tmp_",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = tmp.name
            tmp.write(content)
            tmp.flush()
            try:
                os.fsync(tmp.fileno())
            except OSError:
                pass

        retry_delays = (0.05, 0.1, 0.2)
        last_err = None
        for attempt in range(len(retry_delays) + 1):
            try:
                os.replace(tmp_path, abs_path)
                tmp_path = None
                return abs_path
            except (PermissionError, OSError) as exc:
                last_err = exc
                if attempt < len(retry_delays):
                    time.sleep(retry_delays[attempt])

        stem, ext = os.path.splitext(os.path.basename(abs_path))
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        fallback_path = os.path.join(parent_dir, f"{stem}_saved_{stamp}{ext}")
        counter = 1
        while os.path.exists(fallback_path):
            fallback_path = os.path.join(parent_dir, f"{stem}_saved_{stamp}_{counter}{ext}")
            counter += 1
        os.replace(tmp_path, fallback_path)
        tmp_path = None
        log_metric(
            f"[Output WARNING] Target '{abs_path}' remained locked after retries ({last_err}). "
            f"Saved atomically to fallback path: {fallback_path}"
        )
        return fallback_path
    finally:
        if tmp_path is not None and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def _paths_refer_to_same_file(p1: str, p2: str) -> bool:
    """Return True if two paths refer to the same file (case-insensitive on Windows)."""
    try:
        if os.path.exists(p1) and os.path.exists(p2):
            return os.path.samefile(p1, p2)
    except OSError:
        pass
    return os.path.normcase(os.path.abspath(p1)) == os.path.normcase(os.path.abspath(p2))


def _safe_cuda_empty_cache(torch_module=None) -> bool:
    """Best-effort torch.cuda.empty_cache() that survives poisoned CUDA contexts."""
    tmod = torch if torch_module is None else torch_module
    try:
        if hasattr(tmod, "cuda") and tmod.cuda.is_available():
            tmod.cuda.empty_cache()
            return True
    except Exception:
        pass
    return False


def _is_cuda_oom(exc: BaseException, torch_module=None) -> bool:
    """Return True for recoverable PyTorch/PyAnnote out-of-memory errors."""
    if isinstance(exc, MemoryError):
        return True
    tmod = torch if torch_module is None else torch_module
    oom_cls = getattr(getattr(tmod, "cuda", None), "OutOfMemoryError", None)
    if oom_cls is not None and isinstance(exc, oom_cls):
        return True
    return "out of memory" in str(exc).lower()


def _is_cuda_fatal_error(exc: BaseException, torch_module=None) -> bool:
    """
    Return True for fatal CUDA/cuDNN driver errors (e.g. cudaErrorUnknown /
    'fatal : Memory allocation failure' / AcceleratorError) that poison the CUDA
    context and require immediate CPU fallback instead of another GPU retry.
    """
    tmod = torch if torch_module is None else torch_module
    accel_cls = getattr(tmod, "AcceleratorError", None)
    if accel_cls is not None and isinstance(exc, accel_cls):
        return True
    if type(exc).__name__ == "AcceleratorError":
        return True
    msg = str(exc).lower()
    fatal_markers = (
        "cuda error",
        "cudaerror",
        "memory allocation failure",
        "device-side assert",
        "illegal memory access",
        "cudnn",
    )
    return any(marker in msg for marker in fatal_markers)


def _select_diarize_batch_sizes(
    free_vram_bytes: Optional[int] = None,
    torch_module=None,
) -> tuple[int, int, Optional[float]]:
    """
    Choose VRAM-safe CUDA diarization batch sizes (segmentation, embedding).

    Benchmarked on RTX 5060 Ti (8 GB WDDM):
      - (64, 32) spikes to 4.14 GiB reserved and thrashes/crashes (cudaErrorUnknown)
        under desktop VRAM pressure.
      - (32, 16) runs ~2.2x faster at 1.46-1.97 GiB reserved with generous headroom.
    Adapts downward automatically when live free VRAM is tight, while honoring
    explicit DIARIZE_SEGMENTATION_BATCH_SIZE / DIARIZE_EMBEDDING_BATCH_SIZE overrides.
    """
    tmod = torch if torch_module is None else torch_module
    free_gib: Optional[float] = None
    if free_vram_bytes is not None:
        try:
            free_gib = max(0.0, float(free_vram_bytes) / (1024 ** 3))
        except Exception:
            free_gib = None
    else:
        try:
            if hasattr(tmod, "cuda") and tmod.cuda.is_available() and hasattr(tmod.cuda, "mem_get_info"):
                free_b, _ = tmod.cuda.mem_get_info()
                free_gib = max(0.0, float(free_b) / (1024 ** 3))
        except Exception:
            free_gib = None

    if free_gib is None or free_gib >= 3.5:
        default_seg, default_emb = 32, 16
    elif free_gib >= 2.0:
        default_seg, default_emb = 16, 8
    else:
        default_seg, default_emb = 8, 4

    seg_bs = _env_int("DIARIZE_SEGMENTATION_BATCH_SIZE", default_seg, min_val=1)
    emb_bs = _env_int("DIARIZE_EMBEDDING_BATCH_SIZE", default_emb, min_val=1)
    return seg_bs, emb_bs, free_gib


def _interruptible_sleep(
    wait_s: float,
    sleep_fn=time.sleep,
    cancellation_token=None,
    abort_event: Optional[threading.Event] = None,
) -> bool:
    """Sleep for wait_s while remaining responsive to cancellation and abort_event.

    Preserves direct calls to mocked sleep functions when sleep_fn is not time.sleep.
    Returns True if interrupted early by cancellation_token or abort_event.
    """
    if sleep_fn is not time.sleep:
        sleep_fn(wait_s)
        return _is_cancelled(cancellation_token) or (abort_event is not None and abort_event.is_set())
    if wait_s <= 0:
        return _is_cancelled(cancellation_token) or (abort_event is not None and abort_event.is_set())

    deadline = time.monotonic() + wait_s
    while True:
        if _is_cancelled(cancellation_token) or (abort_event is not None and abort_event.is_set()):
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        step = min(0.1, remaining)
        if abort_event is not None and hasattr(abort_event, "wait"):
            if abort_event.wait(step):
                return True
        else:
            sleep_fn(step)


def _env_int(name: str, default: int, min_val: Optional[int] = None) -> int:
    """Safely parse an integer environment variable, falling back to default if unset, blank, or invalid."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        val = default
    else:
        try:
            val = int(raw.strip())
        except (ValueError, TypeError):
            val = default
    if min_val is not None:
        val = max(min_val, val)
    return val


def _env_float(name: str, default: float, min_val: Optional[float] = None) -> float:
    """Safely parse a float environment variable, falling back to default if unset, blank, or invalid."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        val = default
    else:
        try:
            val = float(raw.strip())
        except (ValueError, TypeError):
            val = default
    if min_val is not None:
        val = max(min_val, val)
    return val


def _parse_positive_int(value, env_name: str, default: int) -> int:
    """Resolve a positive int from an explicit argument (ignoring None/blank/0) or env var."""
    if value is not None and not (isinstance(value, str) and not value.strip()):
        try:
            parsed = int(value)
            if parsed > 0:
                return parsed
        except (ValueError, TypeError):
            pass
    return _env_int(env_name, default, min_val=1)


_CUDNN_PROBE_RESULT: Optional[tuple[bool, str]] = None


def configure_cudnn_safely(force_probe: bool = False, torch_module=None) -> tuple[bool, str]:
    """
    Lazily test CUDA/cuDNN Conv1d, Conv2d, and LSTM ops once on tiny tensors.
    Avoids slowing down module import, --refine, --diff, or offline tests while
    safely disabling cuDNN if DND_DISABLE_CUDNN is set or the runtime probe fails
    (e.g., older Blackwell/sm_120 builds hitting 'cudnnGetLibConfig Error 127').
    """
    global _CUDNN_PROBE_RESULT
    torch_mod = torch if torch_module is None else torch_module

    # Always honor DND_DISABLE_CUDNN immediately, even if a prior probe was cached.
    if os.getenv("DND_DISABLE_CUDNN", "").strip().lower() in ("1", "true", "yes"):
        torch_mod.backends.cudnn.enabled = False
        return (False, "Disabled via DND_DISABLE_CUDNN")

    use_cache = (torch_module is None and not force_probe)
    if use_cache and _CUDNN_PROBE_RESULT is not None:
        return _CUDNN_PROBE_RESULT

    try:
        cuda_avail = torch_mod.cuda.is_available()
        cudnn_avail = torch_mod.backends.cudnn.is_available()
    except Exception as e:
        result = (False, f"CUDA/cuDNN availability check failed ({type(e).__name__}: {e})")
        if torch_module is None:
            _CUDNN_PROBE_RESULT = result
        return result

    if not cuda_avail or not cudnn_avail:
        result = (False, "CUDA/cuDNN unavailable")
        if torch_module is None:
            _CUDNN_PROBE_RESULT = result
        return result

    try:
        torch_mod.backends.cudnn.enabled = True
        with torch_mod.no_grad():
            conv1d = torch_mod.nn.Conv1d(8, 8, 3, padding=1).cuda()
            x1 = torch_mod.zeros((1, 8, 16), device="cuda")
            _ = conv1d(x1)

            conv2d = torch_mod.nn.Conv2d(8, 8, 3, padding=1).cuda()
            x2 = torch_mod.zeros((1, 8, 8, 8), device="cuda")
            _ = conv2d(x2)

            lstm = torch_mod.nn.LSTM(8, 8, batch_first=True).cuda()
            x3 = torch_mod.zeros((1, 4, 8), device="cuda")
            _ = lstm(x3)

        torch_mod.cuda.synchronize()
        if hasattr(torch_mod.backends.cuda, "matmul") and hasattr(torch_mod.backends.cuda.matmul, "allow_tf32"):
            torch_mod.backends.cuda.matmul.allow_tf32 = True
        if hasattr(torch_mod.backends.cudnn, "allow_tf32"):
            torch_mod.backends.cudnn.allow_tf32 = True

        ver = "unknown"
        if hasattr(torch_mod.backends.cudnn, "version"):
            try:
                ver = torch_mod.backends.cudnn.version()
            except Exception:
                ver = "unknown"
        gpu_name = "CUDA device"
        if hasattr(torch_mod.cuda, "get_device_name"):
            try:
                gpu_name = torch_mod.cuda.get_device_name(0)
            except Exception:
                gpu_name = "CUDA device"
        result = (True, f"cuDNN {ver} probe passed on {gpu_name}")
    except Exception as e:
        torch_mod.backends.cudnn.enabled = False
        result = (False, f"cuDNN probe failed ({type(e).__name__}: {e}); disabled cuDNN fallback")

    if torch_module is None:
        _CUDNN_PROBE_RESULT = result
    return result


def _is_cancelled(cancellation_token) -> bool:
    """Return True if a cancellation token (Event, callable, or flag object) is triggered."""
    if cancellation_token is None:
        return False
    if hasattr(cancellation_token, "is_set") and callable(cancellation_token.is_set):
        try:
            return bool(cancellation_token.is_set())
        except Exception:
            return False
    if hasattr(cancellation_token, "is_cancelled"):
        attr = getattr(cancellation_token, "is_cancelled")
        try:
            return bool(attr() if callable(attr) else attr)
        except Exception:
            return False
    if callable(cancellation_token):
        try:
            return bool(cancellation_token())
        except Exception:
            return False
    if hasattr(cancellation_token, "cancelled"):
        return bool(getattr(cancellation_token, "cancelled"))
    return bool(cancellation_token)


def load_and_normalize_audio(
    file_path: str,
    normalize_audio: bool = True,
    sample_rate: int = SAMPLE_RATE,
    ffmpeg_bin: str = "ffmpeg",
) -> np.ndarray:
    """
    Decode audio directly into float32 mono PCM at sample_rate.
    When normalize_audio=True, runs a single-pass FFmpeg pipe with dynaudnorm
    to avoid writing a huge intermediate WAV file and decoding twice.
    """
    if not normalize_audio:
        return whisperx.load_audio(file_path, sr=sample_rate)

    ffmpeg_cmd = [
        ffmpeg_bin, "-nostdin", "-threads", "0", "-i", file_path,
        "-af", "dynaudnorm=f=150:g=15",
        "-f", "s16le", "-ac", "1", "-acodec", "pcm_s16le",
        "-ar", str(sample_rate), "-"
    ]
    try:
        proc = subprocess.run(ffmpeg_cmd, capture_output=True, check=True)
        raw_bytes = proc.stdout or b""
        if len(raw_bytes) % 2 == 1:
            raw_bytes = raw_bytes[:len(raw_bytes) - 1]
        if not raw_bytes:
            raise ValueError("FFmpeg returned an empty PCM audio stream")
        return np.frombuffer(raw_bytes, np.int16).flatten().astype(np.float32) / 32768.0
    except FileNotFoundError:
        log_metric(f"\n[ERROR] FFmpeg binary '{ffmpeg_bin}' not found. Falling back to whisperx.load_audio without normalization.")
        return whisperx.load_audio(file_path, sr=sample_rate)
    except subprocess.CalledProcessError as e:
        stderr_tail = ""
        if getattr(e, "stderr", None):
            try:
                stderr_tail = e.stderr.decode("utf-8", errors="replace").strip()[-300:]
            except Exception:
                stderr_tail = ""
        detail = f" ({stderr_tail})" if stderr_tail else ""
        log_metric(f"\n[ERROR] FFmpeg failed during single-pass normalization: {e}{detail}. Falling back to whisperx.load_audio.")
        return whisperx.load_audio(file_path, sr=sample_rate)
    except ValueError as e:
        log_metric(f"\n[ERROR] Invalid audio output from FFmpeg: {e}. Falling back to whisperx.load_audio.")
        return whisperx.load_audio(file_path, sr=sample_rate)

# --- HELPER CLASSES & MONKEYPATCHING ---

_CURRENT_LOG_CALLBACK = None
_CURRENT_PROGRESS_CALLBACK = None

def set_callbacks(log_cb=None, progress_cb=None):
    """Set global callbacks for logging and progress tracking."""
    global _CURRENT_LOG_CALLBACK, _CURRENT_PROGRESS_CALLBACK
    _CURRENT_LOG_CALLBACK = log_cb
    _CURRENT_PROGRESS_CALLBACK = progress_cb

def report_progress(phase: str, percent: float, message: str = ""):
    """Report progress to active callback if registered."""
    if _CURRENT_PROGRESS_CALLBACK:
        try:
            _CURRENT_PROGRESS_CALLBACK(phase, percent, message)
        except Exception:
            pass

class WindowsSleepPreventer:
    """Context manager to prevent Windows from sleeping during execution."""
    ES_CONTINUOUS = 0x80000000
    ES_SYSTEM_REQUIRED = 0x00000001

    def __enter__(self):
        try:
            # Prevent system sleep
            ctypes.windll.kernel32.SetThreadExecutionState(
                self.ES_CONTINUOUS | self.ES_SYSTEM_REQUIRED
            )
            print("\n[System] Windows sleep mode temporarily disabled for this run.")
        except Exception as e:
            print(f"\n[System] Warning: Could not disable Windows sleep mode: {e}")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        try:
            # Re-enable system sleep
            ctypes.windll.kernel32.SetThreadExecutionState(self.ES_CONTINUOUS)
            print("[System] Windows sleep mode settings restored.")
        except Exception:
            pass

class TqdmList(list):
    """
    A list wrapper that updates a tqdm progress bar when iterated.
    Used to show progress during the alignment phase.

    WhisperX's align() iterates the segment list twice (fast text preprocessing
    pass, then GPU forced-alignment pass). Resetting the per-iteration counter
    on every __iter__() prevents N+k/N overflow (e.g., 888/652), and
    integer-percent throttling avoids flooding IPC logs on long sessions.
    """
    def __init__(self, iterable, desc, unit="seg", phase="Alignment"):
        super().__init__(iterable)
        self._desc = desc
        self._unit = unit
        self._phase = phase
        self._count = 0
        self._total = len(self)
        self._pass = 0
        self._tqdm = None

    def __iter__(self):
        self._pass += 1
        self._count = 0
        total = len(self)
        self._total = total
        bar_desc = self._desc if self._pass == 1 else f"{self._desc} (pass {self._pass})"
        bar = tqdm(total=total, desc=bar_desc, unit=self._unit)
        self._tqdm = bar
        last_pct = -1
        try:
            for item in super().__iter__():
                yield item
                self._count += 1
                bar.update(1)
                if total > 0:
                    pct = (self._count / total) * 100.0
                    pct_int = int(pct)
                    if pct_int != last_pct or self._count == total:
                        last_pct = pct_int
                        suffix = "" if self._pass == 1 else f" (pass {self._pass})"
                        report_progress(
                            self._phase,
                            pct,
                            f"Aligning segment {self._count}/{total}{suffix}",
                        )
        finally:
            bar.close()

def custom_transcribe(
    self,
    audio: Union[str, np.ndarray],
    batch_size: Optional[int] = None,
    num_workers=0,
    language: Optional[str] = None,
    task: Optional[str] = None,
    chunk_size=30,
    print_progress=False, # Kept for signature compatibility, but ignored in favor of tqdm
    combined_progress=False, # Kept for signature compatibility
    verbose=False,
) -> TranscriptionResult:
    """
    Monkeypatched version of whisperx.asr.FasterWhisperPipeline.transcribe
    to use tqdm for progress reporting.
    """
    if isinstance(audio, str):
        audio = load_audio(audio)

    def data(audio, segments):
        for seg in segments:
            f1 = int(seg['start'] * SAMPLE_RATE)
            f2 = int(seg['end'] * SAMPLE_RATE)
            # print(f2-f1)
            yield {'inputs': audio[f1:f2]}

    # Pre-process audio and merge chunks as defined by the respective VAD child class 
    if issubclass(type(self.vad_model), Vad):
        waveform = self.vad_model.preprocess_audio(audio)
        merge_chunks =  self.vad_model.merge_chunks
    else:
        waveform = Pyannote.preprocess_audio(audio)
        merge_chunks = Pyannote.merge_chunks

    # Show VAD progress? It's usually fast, but let's just do the main loop.
    print("Performing VAD...")
    report_progress("Transcription", 0.0, "Performing Voice Activity Detection (VAD)...")
    vad_segments = self.vad_model({"waveform": waveform, "sample_rate": SAMPLE_RATE})
    vad_segments = merge_chunks(
        vad_segments,
        chunk_size,
        onset=self._vad_params["vad_onset"],
        offset=self._vad_params["vad_offset"],
    )

    if self.tokenizer is None:
        language = language or self.detect_language(audio)
        task = task or "transcribe"
        self.tokenizer = Tokenizer(
            self.model.hf_tokenizer,
            self.model.model.is_multilingual,
            task=task,
            language=language,
        )
    else:
        language = language or self.tokenizer.language_code
        task = task or self.tokenizer.task
        if task != self.tokenizer.task or language != self.tokenizer.language_code:
            self.tokenizer = Tokenizer(
                self.model.hf_tokenizer,
                self.model.model.is_multilingual,
                task=task,
                language=language,
            )

    if self.suppress_numerals:
        previous_suppress_tokens = self.options.suppress_tokens
        def find_numeral_symbol_tokens(tokenizer):
            numeral_symbol_tokens = []
            for i in range(tokenizer.eot):
                token = tokenizer.decode([i]).removeprefix(" ")
                has_numeral_symbol = any(c in "0123456789%$£" for c in token)
                if has_numeral_symbol:
                    numeral_symbol_tokens.append(i)
            return numeral_symbol_tokens

        numeral_symbol_tokens = find_numeral_symbol_tokens(self.tokenizer)
        new_suppressed_tokens = numeral_symbol_tokens + self.options.suppress_tokens
        new_suppressed_tokens = list(set(new_suppressed_tokens))
        self.options = replace(self.options, suppress_tokens=new_suppressed_tokens)

    segments: List[SingleSegment] = []
    batch_size = batch_size or self._batch_size
    total_segments = len(vad_segments)
    
    # --- TQDM LOOP ---
    with tqdm(total=total_segments, unit="seg", desc="Transcribing") as pbar:
        for idx, out in enumerate(self.__call__(data(audio, vad_segments), batch_size=batch_size, num_workers=num_workers)):
            pbar.update(1)
            if total_segments > 0:
                report_progress("Transcription", ((idx + 1) / total_segments) * 100.0, f"Transcribing segment {idx+1}/{total_segments}")
            
            text = out['text']
            if batch_size in [0, 1, None]:
                text = text[0]
            if verbose:
                print(f"Transcript: [{round(vad_segments[idx]['start'], 3)} --> {round(vad_segments[idx]['end'], 3)}] {text}")
            segments.append(
                {
                    "text": text,
                    "start": round(vad_segments[idx]['start'], 3),
                    "end": round(vad_segments[idx]['end'], 3)
                }
            )

    # revert the tokenizer if multilingual inference is enabled
    if self.preset_language is None:
        self.tokenizer = None

    # revert suppressed tokens if suppress_numerals is enabled
    if self.suppress_numerals:
        self.options = replace(self.options, suppress_tokens=previous_suppress_tokens)

    return {"segments": segments, "language": language}

# Apply the monkeypatch
whisperx.asr.FasterWhisperPipeline.transcribe = custom_transcribe

# --- CONFIGURATION (NVIDIA RTX Optimized) ---
HF_TOKEN = os.getenv("HF_TOKEN") # Set this in your environment or a .env file
DEVICE_ASR = "cuda"           # Transcription BEST on GPU for NVIDIA
DEVICE_OTHER = "cuda"         # Align/Diarize best on GPU (CUDA) for NVIDIA
BATCH_SIZE = _env_int("WHISPER_BATCH_SIZE", 16, min_val=1)
COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8_float16")
DEFAULT_BEAM_SIZE = _env_int("WHISPER_BEAM_SIZE", 2, min_val=1)
DEFAULT_VAD_METHOD = os.getenv("WHISPER_VAD_METHOD", "pyannote")
DEFAULT_AUTO_MATCH_THRESHOLD = _env_float("VOICE_MATCH_THRESHOLD", 0.62)
DEFAULT_AUTO_MATCH_MARGIN = _env_float("VOICE_MATCH_MARGIN", 0.08)
LOG_FILE = "transcription_metrics.log"
DEFAULT_TRANSCRIPTS_DIR = os.environ.get("TRANSCRIPTS_DIR", r"E:\GIT\DnD\transcripts")

def log_metric(message):
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_entry = f"[{timestamp}] {message}"
    print(log_entry) # Also print to console
    if _CURRENT_LOG_CALLBACK:
        try:
            _CURRENT_LOG_CALLBACK(log_entry)
        except Exception:
            pass
    try:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(log_entry + "\n")
    except Exception:
        pass

class Timer:
    def __init__(self, name):
        self.name = name
        self.start = None
        self.end = None
        self.duration = 0

    def __enter__(self):
        self.start = time.time()
        log_metric(f"--- Starting: {self.name} ---")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.end = time.time()
        self.duration = self.end - self.start
        log_metric(f"--- Finished: {self.name} (Duration: {self.format_duration()}) ---")

    def format_duration(self):
        return str(datetime.timedelta(seconds=int(self.duration)))

def generate_ai_diff(
    raw_lines: List[str],
    refined_lines: List[str],
    diff_output_path: str,
    session_name: str,
    duration_str: str = "",
    batch_stats: dict = None
) -> dict:
    """
    Compares raw and refined transcript lines, computes change metrics,
    and writes a Markdown diff/evaluation report.
    """
    import re
    
    total_lines = max(len(raw_lines), len(refined_lines))
    modified_lines = []
    
    pattern = re.compile(r'^(\[\d{1,2}:\d{2}:\d{2} - \d{1,2}:\d{2}:\d{2}\])\s*\*\*(.+?)\*\*:\s*(.*)$')
    
    for idx in range(min(len(raw_lines), len(refined_lines))):
        raw = raw_lines[idx].strip()
        ref = refined_lines[idx].strip()
        
        if raw != ref:
            raw_match = pattern.match(raw)
            ref_match = pattern.match(ref)
            
            raw_spk = raw_match.group(2) if raw_match else "Unknown"
            ref_spk = ref_match.group(2) if ref_match else "Unknown"
            raw_text = raw_match.group(3) if raw_match else raw
            ref_text = ref_match.group(3) if ref_match else ref
            ts = raw_match.group(1) if raw_match else (ref_match.group(1) if ref_match else f"Line {idx+1}")
            
            # If speaker names differ, include speaker in the change cell
            if raw_spk != ref_spk:
                before_cell = f"**{raw_spk}**: {raw_text}"
                after_cell = f"**{ref_spk}**: {ref_text}"
                spk_header = f"{raw_spk} -> {ref_spk}"
            else:
                before_cell = raw_text
                after_cell = ref_text
                spk_header = raw_spk
            
            modified_lines.append({
                "line_num": idx + 1,
                "timestamp": ts,
                "speaker_info": spk_header,
                "before": before_cell,
                "after": after_cell
            })
            
    # Check for line count differences
    if len(raw_lines) != len(refined_lines):
        diff_len = abs(len(raw_lines) - len(refined_lines))
        note = f"⚠️ Line count mismatch: Raw has {len(raw_lines)} lines, Refined has {len(refined_lines)} lines ({diff_len} line delta)."
    else:
        note = "✅ Line counts match identically (100% line alignment preserved)."

    num_modified = len(modified_lines)
    pct_modified = (num_modified / total_lines * 100) if total_lines > 0 else 0.0
    
    out_lines = [
        f"# AI Refinement Evaluation & Diff Report",
        "",
        f"> **Session**: `{session_name}`  ",
        f"> **Date**: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ",
    ]
    if duration_str:
        out_lines.append(f"> **AI Processing Duration**: {duration_str}  ")
    out_lines.extend([
        "",
        "## Summary Metrics",
        "",
        "| Metric | Value |",
        "| :--- | :--- |",
        f"| **Total Dialogue Lines** | {total_lines} |",
        f"| **Lines Modified by AI** | {num_modified} ({pct_modified:.1f}%) |",
        f"| **Lines Unchanged** | {total_lines - num_modified} ({(100 - pct_modified):.1f}%) |",
    ])
    if batch_stats:
        out_lines.append(f"| **Batches Completed** | {batch_stats.get('completed', 0)} / {batch_stats.get('total', 0)} |")
        out_lines.append(f"| **Mismatched / Discarded Batches** | {batch_stats.get('failed', 0)} |")
        if batch_stats.get("provider"):
            out_lines.append(f"| **Provider** | {batch_stats['provider']} |")
        in_tok = batch_stats.get("prompt_tokens", 0)
        out_tok = batch_stats.get("output_tokens", 0)
        thoughts_tok = batch_stats.get("thoughts_tokens", 0)
        if in_tok > 0 or out_tok > 0 or thoughts_tok > 0:
            if thoughts_tok > 0:
                out_lines.append(
                    f"| **Token Usage** | {in_tok:,} in + {out_tok:,} out + {thoughts_tok:,} thoughts "
                    f"= {in_tok + out_tok + thoughts_tok:,} total |"
                )
            else:
                out_lines.append(f"| **Token Usage** | {in_tok:,} in + {out_tok:,} out = {in_tok + out_tok:,} total |")
        if "glossary_loaded" in batch_stats:
            out_lines.append(f"| **Campaign Glossary** | {'Loaded' if batch_stats.get('glossary_loaded') else 'None'} |")
        if batch_stats.get("dry_run"):
            est_tok = batch_stats.get("estimated_prompt_tokens", 0)
            out_lines.append(f"| **Dry Run** | Yes (~{est_tok:,} est. prompt tokens) |")
        if batch_stats.get("skipped_reason"):
            out_lines.append(f"| **Skipped Reason** | {batch_stats['skipped_reason']} |")
    out_lines.extend([
        f"| **Integrity Check** | {note} |",
        "",
        "## Detailed Line-by-Line Changes",
        "",
    ])
    if modified_lines:
        out_lines.append("| Line # | Time & Speaker | Before AI (Raw) | After AI (Refined) |")
        out_lines.append("| :--- | :--- | :--- | :--- |")
        for item in modified_lines:
            raw_clean = item['before'].replace('|', '\\|')
            ref_clean = item['after'].replace('|', '\\|')
            out_lines.append(f"| {item['line_num']} | {item['timestamp']} **{item['speaker_info']}** | {raw_clean} | {ref_clean} |")
    else:
        out_lines.append("_No lines were altered by the AI._")

    actual_diff_path = _atomic_write_text(diff_output_path, "\n".join(out_lines) + "\n")

    print(f"\n[AI Evaluation] Diff report written to: {actual_diff_path}")
    print(f"  -> Modified {num_modified}/{total_lines} lines ({pct_modified:.1f}%)")
    
    return {
        "total_lines": total_lines,
        "num_modified": num_modified,
        "pct_modified": pct_modified,
        "modified_lines": modified_lines,
        "diff_path": actual_diff_path,
    }

def sanitize_llm_lines(text: str) -> List[str]:
    """
    Cleans raw LLM output by stripping code fences, reasoning/thinking tags,
    and extraneous whitespace while preserving line structure.
    """
    import re
    # Strip <think>...</think> reasoning blocks from newer models
    cleaned = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
    
    lines = []
    for line in cleaned.splitlines():
        stripped = line.strip()
        # Skip markdown code fences
        if stripped.startswith("```") or stripped == "":
            continue
        lines.append(stripped)
    return lines

def _send_llm_batch_request_ex(
    chunk: List[str],
    endpoint: str,
    system_prompt: str,
    timeout: float = 360.0
) -> tuple[Optional[List[str]], Optional[str]]:
    """Sends a single batch request to LM Studio and returns (cleaned_lines, error_kind)."""
    prompt_content = "\n".join(chunk)
    payload = {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Refine these transcript lines:\n\n{prompt_content}"}
        ],
        "temperature": 0.1,
        "max_tokens": 4096
    }

    try:
        req_data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            endpoint,
            data=req_data,
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw_bytes = resp.read()
    except (TimeoutError, socket.timeout):
        return None, "timeout"
    except urllib.error.HTTPError as e:
        return None, f"lmstudio_http_{e.code}"
    except (urllib.error.URLError, ConnectionError, OSError, http.client.HTTPException) as e:
        reason = getattr(e, "reason", None)
        if isinstance(reason, (TimeoutError, socket.timeout)) or "timed out" in str(e).lower():
            return None, "timeout"
        return None, "lmstudio_connection_error"
    except Exception:
        return None, "lmstudio_unexpected_error"

    try:
        res_body = json.loads(raw_bytes.decode("utf-8"))
        output_text = res_body["choices"][0]["message"]["content"]
        output_lines = sanitize_llm_lines(output_text)
        if len(output_lines) == len(chunk):
            return output_lines, None
        return None, "content"
    except (UnicodeDecodeError, json.JSONDecodeError, KeyError, IndexError, TypeError, ValueError):
        return None, "content"
    except Exception:
        return None, "lmstudio_unexpected_error"


def _send_llm_batch_request(
    chunk: List[str],
    endpoint: str,
    system_prompt: str,
    timeout: float = 360.0
) -> Optional[List[str]]:
    """Sends a single batch request to LM Studio and returns cleaned lines if line count matches."""
    output_lines, _ = _send_llm_batch_request_ex(chunk, endpoint, system_prompt, timeout=timeout)
    return output_lines


def _process_chunk_adaptive(
    chunk: List[str],
    endpoint: str,
    system_prompt: str,
    batch_label: str,
    abort_state: Optional[dict] = None,
    cancellation_token=None,
) -> tuple[List[str], int, int]:
    """
    Recursively processes a dialogue chunk:
    1. Tries the full batch (e.g. 25 lines).
    2. On connection/HTTP/unexpected errors, aborts immediately without splitting.
    3. On timeout, splits adaptively while len(chunk) > 8; if still timing out at <= 8 lines, aborts.
    4. On content/line-count mismatch, splits adaptively while len(chunk) > 8; otherwise keeps raw lines.
    Returns (refined_lines, success_batches, fallback_batches).
    """
    if _is_cancelled(cancellation_token):
        return list(chunk), 0, 0

    print(f"  -> Processing batch {batch_label} ({len(chunk)} lines)... (Waiting for LLM response)")

    # 1. First attempt with full chunk
    result, error_kind = _send_llm_batch_request_ex(chunk, endpoint, system_prompt, timeout=360.0)
    if result is not None:
        print(f"     Batch {batch_label} completed successfully ({len(chunk)} lines).")
        return result, 1, 0

    # 2. Fatal server/connection/HTTP errors: abort immediately without splitting
    if error_kind in ("lmstudio_connection_error", "lmstudio_unexpected_error") or (
        error_kind and error_kind.startswith("lmstudio_http_")
    ):
        print(f"  [LM Studio Error] Batch {batch_label} ({len(chunk)} lines) failed ({error_kind}); aborting without splitting.")
        if abort_state is not None and not abort_state.get("reason"):
            abort_state["reason"] = error_kind
        return list(chunk), 0, 1

    # 3. Timeout: allow deliberate adaptive split while > 8 lines; abort if <= 8 still times out
    if error_kind == "timeout":
        if len(chunk) > 8:
            mid = (len(chunk) + 1) // 2
            chunk_a = chunk[:mid]
            chunk_b = chunk[mid:]
            print(f"  [Adaptive Split] Batch {batch_label} ({len(chunk)} lines) timed out -> Splitting into sub-batches: {len(chunk_a)} + {len(chunk_b)} lines...")

            lines_a, s_a, f_a = _process_chunk_adaptive(
                chunk_a, endpoint, system_prompt, f"{batch_label}a",
                abort_state=abort_state, cancellation_token=cancellation_token,
            )
            if (abort_state and abort_state.get("reason")) or _is_cancelled(cancellation_token):
                return lines_a + list(chunk_b), s_a, f_a

            lines_b, s_b, f_b = _process_chunk_adaptive(
                chunk_b, endpoint, system_prompt, f"{batch_label}b",
                abort_state=abort_state, cancellation_token=cancellation_token,
            )
            return lines_a + lines_b, s_a + s_b, f_a + f_b

        print(f"  [LM Studio Error] Sub-batch {batch_label} ({len(chunk)} lines) timed out after fallback; aborting run.")
        if abort_state is not None and not abort_state.get("reason"):
            abort_state["reason"] = "lmstudio_timeout_exhausted"
        return list(chunk), 0, 1

    # 4. Content mismatch / decode errors: keep existing adaptive split without aborting the whole run
    if len(chunk) > 8:
        mid = (len(chunk) + 1) // 2
        chunk_a = chunk[:mid]
        chunk_b = chunk[mid:]
        print(f"  [Adaptive Split] Batch {batch_label} ({len(chunk)} lines) mismatched -> Splitting into sub-batches: {len(chunk_a)} + {len(chunk_b)} lines...")

        lines_a, s_a, f_a = _process_chunk_adaptive(
            chunk_a, endpoint, system_prompt, f"{batch_label}a",
            abort_state=abort_state, cancellation_token=cancellation_token,
        )
        if (abort_state and abort_state.get("reason")) or _is_cancelled(cancellation_token):
            return lines_a + list(chunk_b), s_a, f_a

        lines_b, s_b, f_b = _process_chunk_adaptive(
            chunk_b, endpoint, system_prompt, f"{batch_label}b",
            abort_state=abort_state, cancellation_token=cancellation_token,
        )
        return lines_a + lines_b, s_a + s_b, f_a + f_b

    # 5. Final fallback: keep raw chunk
    print(f"  [LLM Warning] Sub-batch {batch_label} ({len(chunk)} lines) could not be refined by LLM. Keeping raw chunk.")
    return list(chunk), 0, 1

_GEMINI_SYSTEM_PROMPT_BASE = (
    "You are an expert editor for Dungeons & Dragons tabletop session audio transcripts.\n"
    "Your task is to refine each item's spoken `text` for accuracy:\n"
    "1. Correct mis-transcribed D&D vocabulary, spell names, character names, and homophones "
    "(e.g., 'man to core' -> 'manticore', 'tea fling' -> 'tiefling', 'elder itch' -> 'Eldritch').\n"
    "2. Fix missing punctuation, capitalization, and remove stuttered/hallucinated audio repetitions (e.g., 'the the the').\n"
    "3. Do NOT summarize, drop, merge, or alter the core meaning of any line. Preserve conversational tone.\n"
    "4. Return valid JSON matching the schema with every `id` preserved."
)

_LMSTUDIO_SYSTEM_PROMPT_BASE = (
    "You are an expert editor for Dungeons & Dragons tabletop session audio transcripts.\n"
    "Your task is to refine the provided transcript lines for accuracy:\n"
    "1. Correct mis-transcribed D&D vocabulary, spell names, character names, and homophones "
    "(e.g., 'man to core' -> 'manticore', 'tea fling' -> 'tiefling', 'elder itch' -> 'Eldritch').\n"
    "2. Fix missing punctuation, capitalization, and remove hallucinated audio repetitions (e.g., 'the the the').\n"
    "3. STRICT RULE: Keep every timestamp '[HH:MM:SS - HH:MM:SS]' and speaker tag '**Speaker Name**:' EXACTLY unchanged.\n"
    "4. STRICT RULE: Do NOT summarize, drop, or alter the core meaning of any line. Keep the line count and line order identical.\n"
    "Output ONLY the corrected transcript lines."
)


def _estimate_prompt_tokens(
    formatted_lines: List[str],
    total_batches: int,
    system_prompt_base: str,
    glossary: str = "",
) -> int:
    """Estimate total prompt tokens accounting for system prompt and glossary sent with every batch."""
    if total_batches <= 0:
        return 0
    per_batch_overhead = (len(system_prompt_base) + len(glossary)) // 4
    return (sum(len(l) for l in formatted_lines) // 4) + (total_batches * per_batch_overhead)


def _parse_retry_after(header_value: Optional[str], default_wait: float) -> float:
    """Parse HTTP Retry-After header (numeric seconds or HTTP-date), clamped to [0.0, 60.0]."""
    if not header_value:
        return default_wait
    raw = str(header_value).strip()
    if not raw:
        return default_wait
    try:
        return min(60.0, max(0.0, float(raw)))
    except (ValueError, TypeError):
        pass
    try:
        dt = email.utils.parsedate_to_datetime(raw)
        if dt is not None:
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=datetime.timezone.utc)
            delta = (dt - datetime.datetime.now(datetime.timezone.utc)).total_seconds()
            return min(60.0, max(0.0, delta))
    except Exception:
        pass
    return default_wait


def _load_campaign_glossary(glossary_path: Optional[str] = None) -> str:
    """Load an optional campaign glossary file (glossary.txt / glossary.md) for LLM context."""
    candidates = []
    if glossary_path:
        if not os.path.isfile(glossary_path):
            print(f"[Glossary] Warning: Specified glossary path not found: '{glossary_path}'")
        candidates.append(glossary_path)
    env_glossary = os.getenv("DND_GLOSSARY_PATH", "").strip()
    if env_glossary:
        candidates.append(env_glossary)
    candidates.extend([
        os.path.join(_script_dir, "glossary.txt"),
        os.path.join(_script_dir, "glossary.md"),
    ])

    for path in candidates:
        if path and os.path.isfile(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    content = f.read().strip()
                if content:
                    print(f"[Glossary] Loaded campaign glossary from: {path}")
                    return content
            except Exception as e:
                print(f"[Glossary] Warning: Could not read glossary '{path}': {e}")
    return ""


def _split_transcript_line(line: str) -> tuple[str, str, str]:
    """
    Split '[HH:MM:SS - HH:MM:SS] **Speaker**: text' into (prefix, speaker, text).
    If the line does not match the standard format, returns ('', '', line).
    """
    import re
    m = re.match(r'^(\[\d{1,2}:\d{2}:\d{2}\s*-\s*\d{1,2}:\d{2}:\d{2}\]\s*\*\*([^*]+)\*\*:\s*)(.*)$', line)
    if m:
        return m.group(1), m.group(2).strip(), m.group(3)
    return "", "", line


def _authorize_paid_gemini(
    model: str,
    num_lines: int,
    total_batches: int,
    est_prompt_tokens: int,
    allow_paid_api: bool = False,
    confirm_paid_cb=None,
) -> tuple[bool, str]:
    """
    Enforce explicit opt-in before making paid Google Gemini API requests.
    Returns (authorized, reason).
    """
    if allow_paid_api or os.getenv("DND_ALLOW_PAID_API", "").strip().lower() in ("1", "true", "yes"):
        return True, "authorized"

    if callable(confirm_paid_cb):
        try:
            approved = bool(confirm_paid_cb(model, num_lines, total_batches, est_prompt_tokens))
        except Exception as e:
            log_metric(f"[Safety Guard] Confirmation callback failed: {e}")
            return False, "user_declined"
        return (True, "confirmed") if approved else (False, "user_declined")

    if sys.stdin and hasattr(sys.stdin, "isatty") and sys.stdin.isatty():
        prompt = (
            f"\n[Safety Guard] About to send {num_lines} lines ({total_batches} batch(es), "
            f"~{est_prompt_tokens:,} estimated prompt tokens) to PAID Gemini model '{model}'.\n"
            f"Proceed with paid API call? [y/N]: "
        )
        try:
            answer = input(prompt).strip().lower()
        except (EOFError, KeyboardInterrupt):
            return False, "user_declined"
        return (True, "interactive_confirmed") if answer in ("y", "yes") else (False, "user_declined")

    return False, "paid_api_guard"


def _send_gemini_batch_request(
    chunk: List[str],
    api_key: str,
    model: str,
    system_prompt: str,
    timeout: float = 180.0,
    sleep_fn=time.sleep,
    cancellation_token=None,
    abort_event: Optional[threading.Event] = None,
) -> tuple[Optional[List[str]], dict]:
    """
    Send a batch of transcript lines to the Gemini REST API using structured JSON output
    keyed by line id so timestamps, speaker tags, and line alignment cannot drift.
    """
    parsed = [_split_transcript_line(line) for line in chunk]
    payload_items = [
        {"id": idx, "speaker": spk, "text": txt}
        for idx, (_, spk, txt) in enumerate(parsed)
    ]

    endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{
            "role": "user",
            "parts": [{
                "text": (
                    "Refine the spoken `text` for each item below. "
                    "Return every `id` from 0 to "
                    f"{len(payload_items) - 1} in the JSON `lines` array.\n\n"
                    + json.dumps(payload_items, ensure_ascii=False)
                )
            }]
        }],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
            "responseSchema": {
                "type": "OBJECT",
                "properties": {
                    "lines": {
                        "type": "ARRAY",
                        "items": {
                            "type": "OBJECT",
                            "properties": {
                                "id": {"type": "INTEGER"},
                                "text": {"type": "STRING"}
                            },
                            "required": ["id", "text"]
                        }
                    }
                },
                "required": ["lines"]
            }
        }
    }

    req_data = json.dumps(payload).encode("utf-8")
    usage = {
        "prompt_tokens": 0,
        "output_tokens": 0,
        "thoughts_tokens": 0,
        "error_kind": None,
    }

    def _should_abort() -> bool:
        return _is_cancelled(cancellation_token) or (abort_event is not None and abort_event.is_set())

    def _abort_error_kind() -> str:
        return "cancelled" if _is_cancelled(cancellation_token) else "aborted"

    for attempt in range(3):
        if _should_abort():
            usage["error_kind"] = _abort_error_kind()
            return None, usage

        try:
            req = urllib.request.Request(
                endpoint,
                data=req_data,
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": api_key
                },
                method="POST"
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw_resp_bytes = resp.read()
            try:
                res_body = json.loads(raw_resp_bytes.decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError) as parse_err:
                print(f"  [Gemini] Malformed JSON response body: {parse_err}")
                usage["error_kind"] = "content"
                return None, usage
            if not isinstance(res_body, dict):
                usage["error_kind"] = "content"
                return None, usage

            meta = res_body.get("usageMetadata", {}) or {}
            usage["prompt_tokens"] += max(0, int(meta.get("promptTokenCount", 0) or 0))
            usage["output_tokens"] += max(0, int(meta.get("candidatesTokenCount", 0) or 0))
            usage["thoughts_tokens"] += max(0, int(meta.get("thoughtsTokenCount", 0) or 0))

            candidates = res_body.get("candidates", [])
            if not candidates:
                usage["error_kind"] = "content"
                return None, usage

            content = candidates[0].get("content") or {}
            parts = content.get("parts") or []
            raw_json = "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
            try:
                parsed_json = json.loads(raw_json)
            except json.JSONDecodeError as parse_err:
                print(f"  [Gemini] Malformed JSON response: {parse_err}")
                usage["error_kind"] = "content"
                return None, usage

            if not isinstance(parsed_json, dict) or not isinstance(parsed_json.get("lines"), list):
                usage["error_kind"] = "content"
                return None, usage

            returned_items = parsed_json["lines"]
            by_id = {}
            for item in returned_items:
                if not isinstance(item, dict):
                    print("  [Gemini] Invalid response item (expected object); rejecting batch.")
                    usage["error_kind"] = "content"
                    return None, usage
                item_id = item.get("id")
                item_text = item.get("text")
                # Explicitly reject bool (subclass of int), str, float, None
                if type(item_id) is not int:
                    print(f"  [Gemini] Invalid item id type ({type(item_id).__name__}); rejecting batch.")
                    usage["error_kind"] = "content"
                    return None, usage
                if item_id < 0 or item_id >= len(chunk):
                    print(f"  [Gemini] Out-of-range item id {item_id} for batch of {len(chunk)}; rejecting batch.")
                    usage["error_kind"] = "content"
                    return None, usage
                if item_id in by_id:
                    print(f"  [Gemini] Duplicate item id {item_id}; rejecting batch.")
                    usage["error_kind"] = "content"
                    return None, usage
                if not isinstance(item_text, str):
                    print(f"  [Gemini] Non-string text for item id {item_id}; rejecting batch.")
                    usage["error_kind"] = "content"
                    return None, usage
                by_id[item_id] = item_text.strip()

            if len(by_id) < len(chunk) * 0.9:
                # Too many missing lines — let adaptive split retry smaller chunks
                usage["error_kind"] = "content"
                return None, usage

            reconstructed = []
            for idx, (prefix, _, orig_txt) in enumerate(parsed):
                refined_txt = by_id.get(idx, "").replace("\n", " ").strip()
                if not refined_txt:
                    refined_txt = orig_txt
                reconstructed.append(f"{prefix}{refined_txt}")
            usage["error_kind"] = None
            return reconstructed, usage

        except urllib.error.HTTPError as e:
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                pass
            if e.code in (429, 500, 502, 503, 504):
                if attempt < 2:
                    default_wait = float(2 ** (attempt + 1))
                    retry_after = e.headers.get("Retry-After") if getattr(e, "headers", None) else None
                    wait_s = _parse_retry_after(retry_after, default_wait)
                    if _should_abort():
                        usage["error_kind"] = _abort_error_kind()
                        return None, usage
                    print(f"  [Gemini] HTTP {e.code} — retrying in {wait_s:.1f}s...")
                    if _interruptible_sleep(wait_s, sleep_fn, cancellation_token, abort_event):
                        usage["error_kind"] = _abort_error_kind()
                        return None, usage
                    continue
                print(f"  [Gemini] HTTP {e.code} exhausted retries: {err_body}")
                usage["error_kind"] = "rate_limit_exhausted" if e.code == 429 else "transient_exhausted"
                return None, usage
            print(f"  [Gemini] HTTP {e.code} error: {err_body}")
            usage["error_kind"] = "fatal_http" if 400 <= e.code < 500 else "transient_exhausted"
            return None, usage
        except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as e:
            if attempt < 2:
                if _should_abort():
                    usage["error_kind"] = _abort_error_kind()
                    return None, usage
                wait_s = float(2 ** (attempt + 1))
                print(f"  [Gemini] Network/timeout error ({e}) — retrying in {wait_s:.1f}s...")
                if _interruptible_sleep(wait_s, sleep_fn, cancellation_token, abort_event):
                    usage["error_kind"] = _abort_error_kind()
                    return None, usage
                continue
            print(f"  [Gemini] Request error after retries: {e}")
            usage["error_kind"] = "transient_exhausted"
            return None, usage
        except Exception as e:
            print(f"  [Gemini] Unexpected request error: {e}")
            usage["error_kind"] = "unexpected_error"
            return None, usage

    usage["error_kind"] = "transient_exhausted"
    return None, usage


def _process_gemini_chunk_adaptive(
    chunk: List[str],
    api_key: str,
    model: str,
    system_prompt: str,
    batch_label: str,
    sleep_fn=time.sleep,
    cancellation_token=None,
    abort_event: Optional[threading.Event] = None,
    usage_meta: Optional[dict] = None,
) -> tuple[List[str], int, int, int, int]:
    """Process a Gemini batch with adaptive splitting on content errors only. Returns (lines, ok, fail, in_tok, out_tok)."""
    if _is_cancelled(cancellation_token) or (abort_event is not None and abort_event.is_set()):
        return list(chunk), 0, 0, 0, 0

    print(f"  -> Processing Gemini batch {batch_label} ({len(chunk)} lines)...")
    send_kwargs = {
        "sleep_fn": sleep_fn,
        "cancellation_token": cancellation_token,
    }
    if abort_event is not None:
        send_kwargs["abort_event"] = abort_event
    result, usage = _send_gemini_batch_request(
        chunk,
        api_key,
        model,
        system_prompt,
        **send_kwargs,
    )
    in_tok = usage.get("prompt_tokens", 0)
    out_tok = usage.get("output_tokens", 0)
    thoughts_tok = usage.get("thoughts_tokens", 0)
    if usage_meta is not None:
        usage_meta["thoughts_tokens"] = usage_meta.get("thoughts_tokens", 0) + thoughts_tok
    error_kind = usage.get("error_kind")

    if result is not None:
        tok_note = f"{in_tok}+{out_tok}+{thoughts_tok} thoughts" if thoughts_tok > 0 else f"{in_tok}+{out_tok}"
        print(f"     Gemini batch {batch_label} completed ({len(chunk)} lines, {tok_note} tokens).")
        return result, 1, 0, in_tok, out_tok

    if error_kind in ("cancelled", "aborted") or _is_cancelled(cancellation_token) or (abort_event is not None and abort_event.is_set()):
        return list(chunk), 0, 0, in_tok, out_tok

    if error_kind in ("fatal_http", "rate_limit_exhausted", "transient_exhausted", "unexpected_error"):
        if abort_event is not None:
            abort_event.set()
        if usage_meta is not None and not usage_meta.get("abort_reason"):
            usage_meta["abort_reason"] = error_kind
        print(f"  [Gemini Abort] Batch {batch_label} hit {error_kind}; stopping without adaptive split.")
        return list(chunk), 0, 1, in_tok, out_tok

    if error_kind == "content" and len(chunk) > 25:
        mid = (len(chunk) + 1) // 2
        chunk_a, chunk_b = chunk[:mid], chunk[mid:]
        print(f"  [Adaptive Split] Gemini batch {batch_label} ({len(chunk)} lines) -> splitting into {len(chunk_a)} + {len(chunk_b)}...")
        la, sa, fa, ia, oa = _process_gemini_chunk_adaptive(
            chunk_a, api_key, model, system_prompt, f"{batch_label}a",
            sleep_fn=sleep_fn, cancellation_token=cancellation_token,
            abort_event=abort_event, usage_meta=usage_meta,
        )
        lb, sb, fb, ib, ob = _process_gemini_chunk_adaptive(
            chunk_b, api_key, model, system_prompt, f"{batch_label}b",
            sleep_fn=sleep_fn, cancellation_token=cancellation_token,
            abort_event=abort_event, usage_meta=usage_meta,
        )
        return la + lb, sa + sb, fa + fb, in_tok + ia + ib, out_tok + oa + ob

    print(f"  [Gemini Warning] Sub-batch {batch_label} ({len(chunk)} lines) could not be refined. Keeping raw chunk.")
    return list(chunk), 0, 1, in_tok, out_tok


def _refine_with_gemini(
    formatted_lines: List[str],
    api_key: str,
    progress_cb=None,
    glossary_path: Optional[str] = None,
    model: Optional[str] = None,
    batch_size: Optional[int] = None,
    concurrency: Optional[int] = None,
    cancellation_token=None,
    dry_run: bool = False,
    sleep_fn=time.sleep,
) -> tuple[List[str], dict]:
    """Refine transcript lines using Google Gemini API with concurrent batching, structured JSON output, and optional glossary."""
    actual_model = (model or os.getenv("GEMINI_MODEL", "gemini-4-hydrogen")).strip() or "gemini-4-hydrogen"
    gemini_batch_size = _parse_positive_int(batch_size, "GEMINI_BATCH_SIZE", 250)
    max_workers = _parse_positive_int(concurrency, "GEMINI_CONCURRENCY", 4)

    chunks = [
        (idx, formatted_lines[i:i + gemini_batch_size])
        for idx, i in enumerate(range(0, len(formatted_lines), gemini_batch_size))
    ]
    total_batches = len(chunks)

    glossary = _load_campaign_glossary(glossary_path)
    est_prompt_tokens = _estimate_prompt_tokens(
        formatted_lines, total_batches, _GEMINI_SYSTEM_PROMPT_BASE, glossary
    )

    stats = {
        "provider": f"gemini ({actual_model})",
        "total": total_batches,
        "completed": 0,
        "failed": 0,
        "prompt_tokens": 0,
        "output_tokens": 0,
        "thoughts_tokens": 0,
        "glossary_loaded": bool(glossary),
        "estimated_prompt_tokens": est_prompt_tokens,
    }

    if dry_run:
        stats["dry_run"] = True
        log_metric(
            f"[DRY RUN] Would send {len(formatted_lines)} lines in {total_batches} batch(es) "
            f"to Gemini ({actual_model}), concurrency={max_workers}, "
            f"~{est_prompt_tokens:,} estimated prompt tokens, glossary={'Loaded' if glossary else 'None'}."
        )
        return list(formatted_lines), stats

    print(f"\n--- Refining Transcript with Google Gemini ({actual_model}) ---")
    print(f"[NOTICE] Batch size: {gemini_batch_size} lines | Concurrency: {max_workers} | Structured JSON alignment enabled.")

    if total_batches == 0:
        return [], stats

    if _is_cancelled(cancellation_token):
        stats["cancelled"] = True
        log_metric("[System] Gemini refinement cancelled before starting.")
        return list(formatted_lines), stats

    system_prompt = _GEMINI_SYSTEM_PROMPT_BASE
    if glossary:
        system_prompt += f"\n\nCampaign Glossary (prefer these exact spellings for names, places, and terms):\n{glossary}"

    ordered_results: List[Optional[List[str]]] = [None] * total_batches
    pool_workers = min(max_workers, max(1, total_batches))
    completed_futures = 0

    internal_stop = threading.Event()
    abort_event = threading.Event()
    composite_cancel = lambda: _is_cancelled(cancellation_token) or internal_stop.is_set()

    executor = concurrent.futures.ThreadPoolExecutor(max_workers=pool_workers)
    interrupted = False
    try:
        future_map = {}
        for batch_idx, chunk in chunks:
            if composite_cancel() or abort_event.is_set():
                if _is_cancelled(cancellation_token):
                    stats["cancelled"] = True
                break
            batch_label = f"{batch_idx + 1}/{total_batches}"
            batch_meta = {"thoughts_tokens": 0, "abort_reason": None}
            fut = executor.submit(
                _process_gemini_chunk_adaptive,
                chunk,
                api_key,
                actual_model,
                system_prompt,
                batch_label,
                sleep_fn=sleep_fn,
                cancellation_token=composite_cancel,
                abort_event=abort_event,
                usage_meta=batch_meta,
            )
            future_map[fut] = (batch_idx, chunk, batch_label, batch_meta)

        for fut in concurrent.futures.as_completed(future_map):
            batch_idx, chunk, batch_label, batch_meta = future_map[fut]
            try:
                chunk_refined, s_cnt, f_cnt, in_tok, out_tok = fut.result()
                ordered_results[batch_idx] = chunk_refined
                stats["completed"] += s_cnt
                stats["failed"] += f_cnt
                stats["prompt_tokens"] += in_tok
                stats["output_tokens"] += out_tok
                stats["thoughts_tokens"] += batch_meta.get("thoughts_tokens", 0)
                if batch_meta.get("abort_reason") and not stats.get("abort_reason"):
                    stats["abort_reason"] = batch_meta["abort_reason"]
            except concurrent.futures.CancelledError:
                ordered_results[batch_idx] = list(chunk)
            except Exception as e:
                print(f"  [Gemini Warning] Batch {batch_label} raised unexpected error: {e}. Keeping raw chunk.")
                ordered_results[batch_idx] = list(chunk)
                stats["failed"] += 1

            completed_futures += 1
            pct = (completed_futures / max(1, total_batches)) * 100.0
            msg = f"Completed Gemini batch {completed_futures}/{total_batches} ({batch_label})"
            try:
                if progress_cb:
                    progress_cb("LLM Refinement", pct, msg)
                else:
                    report_progress("LLM Refinement", pct, msg)
            except Exception as cb_err:
                print(f"  [Gemini Warning] Progress callback error ignored: {cb_err}")

            if _is_cancelled(cancellation_token) or abort_event.is_set():
                if _is_cancelled(cancellation_token):
                    stats["cancelled"] = True
                    internal_stop.set()
                for pending_fut in future_map:
                    pending_fut.cancel()
    except BaseException:
        interrupted = True
        internal_stop.set()
        abort_event.set()
        executor.shutdown(wait=False, cancel_futures=True)
        raise
    finally:
        if not interrupted:
            executor.shutdown(wait=True, cancel_futures=False)

    if _is_cancelled(cancellation_token):
        stats["cancelled"] = True

    if abort_event.is_set():
        if not stats.get("abort_reason") and not stats.get("cancelled"):
            stats["abort_reason"] = "aborted"
        if stats.get("abort_reason") and stats["completed"] == 0 and not stats.get("skipped_reason"):
            stats["skipped_reason"] = stats["abort_reason"]

    stats["partial"] = bool(
        (stats.get("abort_reason") or stats.get("cancelled")) and stats.get("completed", 0) > 0
    )

    refined_lines: List[str] = []
    for batch_idx, chunk in chunks:
        res_chunk = ordered_results[batch_idx]
        refined_lines.extend(res_chunk if res_chunk is not None else list(chunk))

    thoughts_tok = stats["thoughts_tokens"]
    total_tok = stats["prompt_tokens"] + stats["output_tokens"] + thoughts_tok
    if thoughts_tok > 0:
        tok_summary = (
            f"{stats['prompt_tokens']:,} in + {stats['output_tokens']:,} out + "
            f"{thoughts_tok:,} thoughts = {total_tok:,} total"
        )
    else:
        tok_summary = f"{stats['prompt_tokens']:,} in + {stats['output_tokens']:,} out = {total_tok:,} total"
    print(
        f"[Gemini] Refinement complete ({stats['completed']} batches ok, {stats['failed']} fallbacks | "
        f"Tokens: {tok_summary})."
    )
    return refined_lines, stats


def refine_transcript_with_llm(
    formatted_lines: List[str],
    api_url: Optional[str] = None,
    batch_size: int = 25,
    progress_cb=None,
    provider: Optional[str] = None,
    glossary_path: Optional[str] = None,
    allow_paid_api: bool = False,
    dry_run: bool = False,
    gemini_model: Optional[str] = None,
    gemini_batch_size: Optional[int] = None,
    gemini_concurrency: Optional[int] = None,
    cancellation_token=None,
    confirm_paid_cb=None,
) -> tuple[List[str], dict]:
    """
    Optional post-processing pass using local LLM (LM Studio REST API, default/free)
    or Google Gemini API (explicit opt-in required via allow_paid_api/DND_ALLOW_PAID_API/confirmation).
    """
    batch_size = max(1, int(batch_size or 25))
    selected_provider = (provider or os.getenv("LLM_PROVIDER", "lmstudio")).strip().lower() or "lmstudio"
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    actual_model = (gemini_model or os.getenv("GEMINI_MODEL", "gemini-4-hydrogen")).strip() or "gemini-4-hydrogen"
    actual_gemini_batch = _parse_positive_int(gemini_batch_size, "GEMINI_BATCH_SIZE", 250)

    def _run_gemini_guarded() -> tuple[List[str], dict]:
        total_batches = (len(formatted_lines) + actual_gemini_batch - 1) // actual_gemini_batch if formatted_lines else 0
        if dry_run:
            return _refine_with_gemini(
                formatted_lines,
                gemini_key,
                progress_cb=progress_cb,
                glossary_path=glossary_path,
                model=actual_model,
                batch_size=actual_gemini_batch,
                concurrency=gemini_concurrency,
                cancellation_token=cancellation_token,
                dry_run=True,
            )
        if not gemini_key:
            print("\n[Gemini WARNING] Gemini provider selected, but GEMINI_API_KEY is missing in .env. Skipping refinement.\n")
            return list(formatted_lines), {
                "provider": f"gemini ({actual_model})",
                "total": total_batches,
                "completed": 0,
                "failed": 0,
                "skipped_reason": "missing_api_key",
                "prompt_tokens": 0,
                "output_tokens": 0,
                "thoughts_tokens": 0,
            }

        glossary_preview = _load_campaign_glossary(glossary_path)
        est_prompt_tokens = _estimate_prompt_tokens(
            formatted_lines, total_batches, _GEMINI_SYSTEM_PROMPT_BASE, glossary_preview
        )

        authorized, reason = _authorize_paid_gemini(
            actual_model,
            len(formatted_lines),
            total_batches,
            est_prompt_tokens,
            allow_paid_api=allow_paid_api,
            confirm_paid_cb=confirm_paid_cb,
        )
        if not authorized:
            print(
                f"\n[Safety Guard] Blocked paid Gemini API call for model '{actual_model}' "
                f"(reason: {reason}, {total_batches} batch(es), ~{est_prompt_tokens:,} est. prompt tokens).\n"
                "  -> Pass --allow-paid-api, set DND_ALLOW_PAID_API=1, or use --dry-run-llm to preview.\n"
            )
            return list(formatted_lines), {
                "provider": f"gemini ({actual_model})",
                "total": total_batches,
                "completed": 0,
                "failed": 0,
                "skipped_reason": reason,
                "prompt_tokens": 0,
                "output_tokens": 0,
                "thoughts_tokens": 0,
                "glossary_loaded": bool(glossary_preview),
                "estimated_prompt_tokens": est_prompt_tokens,
            }

        return _refine_with_gemini(
            formatted_lines,
            gemini_key,
            progress_cb=progress_cb,
            glossary_path=glossary_path,
            model=actual_model,
            batch_size=actual_gemini_batch,
            concurrency=gemini_concurrency,
            cancellation_token=cancellation_token,
            dry_run=False,
        )

    if selected_provider == "gemini":
        return _run_gemini_guarded()

    if not api_url:
        api_url = os.getenv("LLM_API_URL", "http://localhost:1234/v1")

    endpoint = f"{api_url.rstrip('/')}/chat/completions"
    glossary = _load_campaign_glossary(glossary_path)
    lm_total_batches = (len(formatted_lines) + batch_size - 1) // batch_size if formatted_lines else 0
    est_prompt_tokens = _estimate_prompt_tokens(
        formatted_lines, lm_total_batches, _LMSTUDIO_SYSTEM_PROMPT_BASE, glossary
    )

    stats = {
        "provider": "lmstudio",
        "total": lm_total_batches,
        "completed": 0,
        "failed": 0,
        "prompt_tokens": 0,
        "output_tokens": 0,
        "thoughts_tokens": 0,
        "glossary_loaded": bool(glossary),
        "estimated_prompt_tokens": est_prompt_tokens,
    }

    if dry_run:
        stats["dry_run"] = True
        stats["provider"] = "lmstudio (dry-run)"
        log_metric(
            f"[DRY RUN] Would send {len(formatted_lines)} lines in {lm_total_batches} batch(es) "
            f"to LM Studio ({api_url}), ~{est_prompt_tokens:,} estimated prompt tokens, "
            f"glossary={'Loaded' if glossary else 'None'}."
        )
        return list(formatted_lines), stats

    # 1. Health check to test if LM Studio server is online AND a model is loaded
    loaded_model_id = None
    lm_skip_reason = None
    try:
        req = urllib.request.Request(f"{api_url.rstrip('/')}/models", method="GET")
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            if resp.status != 200:
                print(f"\n[LM Studio WARNING] Server reachable at {api_url} but returned status {resp.status}.")
                lm_skip_reason = f"lmstudio_http_{resp.status}"
            else:
                res_body = json.loads(resp.read().decode("utf-8"))
                models_data = res_body.get("data", [])
                if not models_data:
                    print(f"\n[LM Studio WARNING] Local LLM server detected at {api_url}, but NO MODEL IS LOADED!")
                    print("  -> Please load a model (e.g. Gemma, Llama 3) inside LM Studio.")
                    lm_skip_reason = "lmstudio_no_model"
                else:
                    loaded_model_id = models_data[0].get("id", "Unknown Model")
                    print(f"\n[LM Studio] Connected to local server. Loaded model: '{loaded_model_id}'")
    except Exception:
        print(f"\n[LM Studio WARNING] Local LLM server not detected at {api_url}.")
        print("  -> Please start the LM Studio server (Developer -> Local Server) and load a model.")
        lm_skip_reason = "lmstudio_unavailable"

    if lm_skip_reason:
        if selected_provider == "auto" and gemini_key:
            print("  -> LLM_PROVIDER=auto: falling back to Gemini (subject to paid-API safety guard).")
            return _run_gemini_guarded()
        print("  -> Skipping LLM refinement for this session.\n")
        stats["skipped_reason"] = lm_skip_reason
        return list(formatted_lines), stats

    stats["provider"] = f"lmstudio ({loaded_model_id})"

    print(f"\n--- Refining Transcript with Local LLM (LM Studio: {loaded_model_id}) ---")
    print(f"[NOTICE] Standard batch size: {batch_size} lines (with adaptive 13/12 fallback).")
    print("[NOTICE] Batch HTTP timeout: 360s (6 minutes).\n")

    system_prompt = _LMSTUDIO_SYSTEM_PROMPT_BASE
    if glossary:
        system_prompt += f"\n\nCampaign Glossary (prefer these exact spellings for names, places, and terms):\n{glossary}"

    refined_lines = []
    total_batches = stats["total"]
    abort_state = {"reason": None}
    try:
        _proc_sig = inspect.signature(_process_chunk_adaptive)
        _accepts_abort = (
            "abort_state" in _proc_sig.parameters
            or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in _proc_sig.parameters.values())
        )
    except (TypeError, ValueError):
        _accepts_abort = False

    for i in range(0, len(formatted_lines), batch_size):
        if _is_cancelled(cancellation_token):
            stats["cancelled"] = True
            log_metric("[System] LM Studio refinement cancelled; preserving remaining raw lines.")
            refined_lines.extend(formatted_lines[i:])
            break

        batch_num = i // batch_size + 1
        chunk = formatted_lines[i:i + batch_size]
        batch_label = f"{batch_num}/{total_batches}"

        pct = ((batch_num - 1) / max(1, total_batches)) * 100.0
        msg = f"Processing LLM batch {batch_label} ({len(chunk)} lines)..."
        try:
            if progress_cb:
                progress_cb("LLM Refinement", pct, msg)
            else:
                report_progress("LLM Refinement", pct, msg)
        except Exception as cb_err:
            print(f"  [LM Studio Warning] Progress callback error ignored: {cb_err}")

        if _accepts_abort:
            chunk_refined, s_count, f_count = _process_chunk_adaptive(
                chunk, endpoint, system_prompt, batch_label,
                abort_state=abort_state, cancellation_token=cancellation_token,
            )
        else:
            chunk_refined, s_count, f_count = _process_chunk_adaptive(
                chunk, endpoint, system_prompt, batch_label
            )
        refined_lines.extend(chunk_refined)
        stats["completed"] += s_count
        stats["failed"] += f_count

        if abort_state["reason"]:
            stats["abort_reason"] = abort_state["reason"]
            if stats["completed"] > 0:
                stats["partial"] = True
            else:
                stats["skipped_reason"] = abort_state["reason"]
            log_metric(f"[LM Studio] Aborting remaining batches due to {abort_state['reason']}.")
            refined_lines.extend(formatted_lines[i + batch_size:])
            break

    if _is_cancelled(cancellation_token):
        stats["cancelled"] = True

    print(f"[LM Studio] LLM refinement complete ({stats['completed']} successful batches, {stats['failed']} fallbacks).")
    return refined_lines, stats


def refine_existing_transcript(
    md_path: str,
    api_url: Optional[str] = None,
    batch_size: int = 25,
    progress_cb=None,
    log_cb=None,
    provider: Optional[str] = None,
    glossary_path: Optional[str] = None,
    allow_paid_api: bool = False,
    dry_run: bool = False,
    gemini_model: Optional[str] = None,
    gemini_batch_size: Optional[int] = None,
    gemini_concurrency: Optional[int] = None,
    cancellation_token=None,
    confirm_paid_cb=None,
):
    """
    Standalone function to refine an existing raw markdown transcript file,
    produce a refined version, and generate a diff/evaluation report.
    """
    import re
    if log_cb or progress_cb:
        set_callbacks(log_cb, progress_cb)

    if not os.path.exists(md_path):
        log_metric(f"Error: Transcript file '{md_path}' not found.")
        return

    log_metric(f"\n--- Loading Transcript: {md_path} ---")
    headers = []
    dialogue_lines = []
    pattern = re.compile(r'^\[\d{1,2}:\d{2}:\d{2} - \d{1,2}:\d{2}:\d{2}\]')

    with open(md_path, 'r', encoding='utf-8') as f:
        for line in f:
            stripped = line.rstrip()
            if pattern.search(stripped):
                dialogue_lines.append(stripped)
            elif not dialogue_lines:
                headers.append(stripped)

    if not dialogue_lines:
        log_metric("Error: No timestamped dialogue lines found in the file.")
        return

    log_metric(f"Found {len(dialogue_lines)} dialogue lines to refine.")

    base_name = os.path.splitext(os.path.basename(md_path))[0]
    # Strip existing _raw or _session_log suffixes for clean naming
    clean_base = base_name.replace("_session_log_raw", "").replace("_session_log_refined", "").replace("_raw", "")

    out_dir = os.path.dirname(os.path.abspath(md_path))
    refined_path = os.path.join(out_dir, f"{clean_base}_session_log_refined.md")
    diff_path = os.path.join(out_dir, f"{clean_base}_ai_diff.md")

    start_time = time.time()
    refined_lines, stats = refine_transcript_with_llm(
        dialogue_lines,
        api_url=api_url,
        batch_size=batch_size,
        progress_cb=progress_cb,
        provider=provider,
        glossary_path=glossary_path,
        allow_paid_api=allow_paid_api,
        dry_run=dry_run,
        gemini_model=gemini_model,
        gemini_batch_size=gemini_batch_size,
        gemini_concurrency=gemini_concurrency,
        cancellation_token=cancellation_token,
        confirm_paid_cb=confirm_paid_cb,
    )
    duration_str = str(datetime.timedelta(seconds=int(time.time() - start_time)))
    provider_label = stats.get("provider", provider or "lmstudio")

    is_partial = bool(stats.get("partial") or (stats.get("abort_reason") and stats.get("completed", 0) > 0))
    is_cancelled = bool(stats.get("cancelled"))
    is_dry_run = bool(stats.get("dry_run"))
    skipped_reason = stats.get("skipped_reason")
    did_refine = (
        not is_dry_run
        and not skipped_reason
        and not is_cancelled
        and stats.get("completed", 0) > 0
    )

    if not did_refine:
        final_skip_reason = skipped_reason or (
            "all_batches_failed"
            if not is_dry_run and not is_cancelled and stats.get("failed", 0) > 0
            else None
        )
        if is_dry_run:
            est_tok = stats.get("estimated_prompt_tokens", 0)
            log_metric(f"[DRY RUN] No files written for '{md_path}' (~{est_tok:,} est. prompt tokens).")
            report_progress("Dry Run", 100.0, f"Dry run complete ({provider_label}): ~{est_tok:,} est. prompt tokens.")
        elif is_cancelled:
            log_metric(f"[Cancelled] Refinement cancelled for '{md_path}'. No files written.")
            report_progress("Cancelled", 0.0, f"AI Refinement ({provider_label}) cancelled.")
        else:
            reason = final_skip_reason or "no_batches_completed"
            log_metric(f"[Skipped] Refinement produced no completed batches ({reason}). No files written.")
            report_progress("Skipped", 0.0, f"AI Refinement skipped ({reason}).")
        return {
            "refined_path": None,
            "diff_path": None,
            "stats": stats,
            "diff_results": None,
            "duration": duration_str,
            "provider": provider_label,
            "dry_run": is_dry_run,
            "cancelled": is_cancelled,
            "partial": False,
            "abort_reason": stats.get("abort_reason"),
            "skipped_reason": final_skip_reason,
        }

    # Never overwrite an existing complete refined/diff output on partial abort,
    # and never overwrite the input file (or its original diff report) case-insensitively.
    if is_partial:
        refined_path = os.path.join(out_dir, f"{clean_base}_session_log_refined_partial.md")
        diff_path = os.path.join(out_dir, f"{clean_base}_ai_diff_partial.md")
        if _paths_refer_to_same_file(refined_path, md_path):
            refined_path = os.path.join(out_dir, f"{clean_base}_session_log_re_refined_partial.md")
            diff_path = os.path.join(out_dir, f"{clean_base}_ai_diff_re_refined_partial.md")
    elif _paths_refer_to_same_file(refined_path, md_path):
        refined_path = os.path.join(out_dir, f"{clean_base}_session_log_re_refined.md")
        diff_path = os.path.join(out_dir, f"{clean_base}_ai_diff_re_refined.md")

    # Save refined transcript atomically
    ref_out = []
    if headers:
        ref_out.extend(headers)
        ref_out.append("")
    else:
        title = "D&D Session Transcript (Refined - Partial)" if is_partial else "D&D Session Transcript (Refined)"
        ref_out.append(f"# {title}")
        ref_out.append("")
        if is_partial:
            abort_reason = stats.get("abort_reason") or "aborted"
            ref_out.append(
                f"> Partial refinement with {provider_label} on {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')} "
                f"(aborted: {abort_reason}; {stats.get('completed', 0)}/{stats.get('total', 0)} batches completed)"
            )
        else:
            ref_out.append(f"> Refined with {provider_label} on {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}")
        ref_out.append("")
    ref_out.extend(f"{line}  " for line in refined_lines)
    actual_refined_path = _atomic_write_text(refined_path, "\n".join(ref_out) + "\n")

    if is_partial:
        abort_reason = stats.get("abort_reason") or "aborted"
        log_metric(
            f"[WARNING] Partial refinement ({stats.get('completed', 0)}/{stats.get('total', 0)} batches, "
            f"abort_reason={abort_reason}) saved to: {actual_refined_path}"
        )
    else:
        log_metric(f"Refined transcript saved to: {actual_refined_path}")

    # Generate Diff Report
    diff_results = generate_ai_diff(
        raw_lines=dialogue_lines,
        refined_lines=refined_lines,
        diff_output_path=diff_path,
        session_name=clean_base,
        duration_str=duration_str,
        batch_stats=stats
    )
    actual_diff_path = diff_results.get("diff_path", diff_path)

    if is_partial:
        abort_reason = stats.get("abort_reason") or "aborted"
        report_progress("Partial", 100.0, f"AI Refinement ({provider_label}) partially completed (aborted: {abort_reason}).")
        return {
            "refined_path": actual_refined_path,
            "diff_path": actual_diff_path,
            "stats": stats,
            "diff_results": diff_results,
            "duration": duration_str,
            "provider": provider_label,
            "dry_run": False,
            "cancelled": False,
            "partial": True,
            "abort_reason": stats.get("abort_reason"),
            "skipped_reason": None,
        }

    report_progress("Complete", 100.0, f"AI Refinement ({provider_label}) completed!")
    return {
        "refined_path": actual_refined_path,
        "diff_path": actual_diff_path,
        "stats": stats,
        "diff_results": diff_results,
        "duration": duration_str,
        "provider": provider_label,
        "dry_run": False,
        "cancelled": False,
        "partial": False,
        "abort_reason": None,
        "skipped_reason": None,
    }

def normalize_embedding(emb: np.ndarray) -> np.ndarray:
    """L2-normalizes an embedding vector onto the unit sphere."""
    if emb is None:
        return emb
    arr = np.asarray(emb, dtype=np.float32)
    norm = np.linalg.norm(arr)
    if norm > 1e-12:
        return arr / norm
    return arr


def match_speaker_embedding(
    emb: np.ndarray,
    library_models: dict,
    threshold: float = DEFAULT_AUTO_MATCH_THRESHOLD,
    margin: float = DEFAULT_AUTO_MATCH_MARGIN,
) -> dict:
    """
    Compare a speaker embedding against voice library profiles using unit-normalized
    cosine similarity with both a minimum threshold and top-1 vs top-2 margin guard.
    """
    query = normalize_embedding(np.asarray(emb, dtype=np.float32).flatten())
    if query is None or query.size == 0 or not np.isfinite(query).all() or np.linalg.norm(query) <= 1e-12:
        return {
            "matched": False,
            "best_match": None,
            "best_score": -1.0,
            "second_match": None,
            "second_score": -1.0,
            "margin": 0.0,
            "scores": [],
        }

    scored = []
    for lib_name, lib_emb in (library_models or {}).items():
        if lib_emb is None:
            continue
        ref = np.asarray(lib_emb, dtype=np.float32).flatten()
        if ref.shape != query.shape or not np.isfinite(ref).all():
            continue
        ref_norm = np.linalg.norm(ref)
        if ref_norm <= 1e-12:
            continue
        ref_unit = ref / ref_norm
        sim = float(np.clip(np.dot(query, ref_unit), -1.0, 1.0))
        if not np.isfinite(sim):
            continue
        scored.append((lib_name, sim))

    scored.sort(key=lambda x: x[1], reverse=True)
    best_match, best_score = scored[0] if scored else (None, -1.0)
    second_match, second_score = scored[1] if len(scored) >= 2 else (None, -1.0)
    gap = (best_score - second_score) if second_match is not None else 1.0
    matched = bool(best_match is not None and best_score >= threshold and gap >= margin)

    return {
        "matched": matched,
        "best_match": best_match,
        "best_score": best_score,
        "second_match": second_match,
        "second_score": second_score,
        "margin": gap,
        "scores": scored,
    }

def model_key_to_display(model_key: str) -> str:
    """Converts a voice_library file stem to a clean display name (e.g. Shaun__goblin -> Shaun (goblin))."""
    if "__" in model_key:
        base, persona = model_key.split("__", 1)
        return f"{base} ({persona})"
    return model_key

def parse_speaker_choice(chosen_info):
    """
    Parses a string or dict into (display_name, model_key, is_bg).
    Supports:
      - dict: {"name": "Shaun", "persona": "goblin", "is_bg": False}
      - string: "Shaun", "Shaun (goblin)", "Shaun__goblin", "Shaun/goblin", "Shaun bg", "Shaun (goblin) (bg)"
    Returns:
      (display_name, model_key, is_bg)
    """
    import re
    if isinstance(chosen_info, dict):
        base = chosen_info.get("name", "").strip()
        persona = chosen_info.get("persona", "").strip()
        is_bg = bool(chosen_info.get("is_bg", False))
    else:
        raw = str(chosen_info or "").strip()
        if not raw:
            return "", "", False
        is_bg = False
        # Check for 'bg' tag or '(bg)' or '[bg]'
        if re.search(r'(?:\b|_|\(|\[)bg(?:\b|_|\)|\])', raw, re.IGNORECASE):
            is_bg = True
            raw = re.sub(r'[\(\[]\s*bg\s*[\)\]]', '', raw, flags=re.IGNORECASE).strip()
            raw = re.sub(r'\s+bg\b', '', raw, flags=re.IGNORECASE).strip()

        # Check for persona in parentheses, slash, or double underscore
        persona = ""
        m_paren = re.match(r'^([^\(\/]+?)\s*[\(\/]\s*([^\)]+?)\s*\)?$', raw)
        if m_paren:
            base = m_paren.group(1).strip()
            persona = m_paren.group(2).strip()
        elif "__" in raw:
            parts = raw.split("__", 1)
            base = parts[0].strip()
            persona = parts[1].strip()
        else:
            base = raw.strip()

    safe_base = re.sub(r'[^a-zA-Z0-9]', '', base)
    safe_persona = re.sub(r'[^a-zA-Z0-9]', '', persona)

    if not safe_base:
        return "", "", False

    if safe_persona:
        model_key = f"{safe_base}__{safe_persona}"
        display_name = f"{safe_base} ({safe_persona})"
    else:
        model_key = safe_base
        display_name = safe_base

    if is_bg:
        display_name = f"{display_name} (bg)"

    return display_name, model_key, is_bg

def run_dnd_session(
    audio_path=None,
    skip_llm=False,
    batch_size=25,
    whisper_batch_size=None,
    device_diarize=None,
    normalize_audio=True,
    api_url=None,
    progress_cb=None,
    log_cb=None,
    speaker_identify_cb=None,
    cancellation_token=None,
    output_dir=DEFAULT_TRANSCRIPTS_DIR,
    provider=None,
    glossary_path=None,
    allow_paid_api=False,
    dry_run_llm=False,
    gemini_model=None,
    gemini_batch_size=None,
    gemini_concurrency=None,
    min_speakers=None,
    max_speakers=None,
    compute_type=None,
    beam_size=None,
    vad_method=None,
    voice_threshold=None,
    voice_margin=None,
    confirm_paid_cb=None,
):
    if log_cb or progress_cb:
        set_callbacks(log_cb, progress_cb)

    overall_timer = Timer("Total Session")
    overall_timer.__enter__() # Manually start total timer

    def _abort_cancelled(raw_path=None, standard_path=None, checkpoint_path=None):
        log_metric("[System] Pipeline cancelled by user.")
        report_progress("Cancelled", 0.0, "Pipeline cancelled by user.")
        overall_timer.__exit__(None, None, None)
        res = {
            "cancelled": True,
            "raw_path": raw_path,
            "standard_path": standard_path,
        }
        if checkpoint_path is not None:
            res["checkpoint_path"] = checkpoint_path
        return res

    if not audio_path:
        file_path = input("Enter path to recording: ").strip()
    else:
        file_path = audio_path.strip()

    file_path = file_path.strip('"\'')

    if not file_path or not os.path.exists(file_path):
        log_metric(f"File not found: '{file_path}'")
        overall_timer.__exit__(None, None, None)
        return

    log_metric(f"\n--- Auto-detecting Speaker IDs (SPEAKER_00, SPEAKER_01, etc.) ---")
    log_metric(f"You will be prompted to identify unknown speakers interactively.")

    # Diarization Device Prompt (Diarization on CPU is only needed as a fallback for VRAM/CUDA limits)
    if device_diarize is None:
        run_on_cpu = input("Run Diarization on CPU instead of GPU? (Only recommended if you experience GPU/CUDA errors) [y/N]: ").strip().lower() == 'y'
        device_diarize = "cpu" if run_on_cpu else DEVICE_OTHER

    cudnn_ok, cudnn_msg = configure_cudnn_safely()
    log_metric(f"[cuDNN] {cudnn_msg}")

    actual_compute_type = compute_type or COMPUTE_TYPE
    actual_beam_size = int(beam_size if beam_size is not None else DEFAULT_BEAM_SIZE)
    actual_vad_method = vad_method or DEFAULT_VAD_METHOD
    actual_whisper_batch = int(whisper_batch_size if whisper_batch_size is not None else BATCH_SIZE)
    actual_threshold = float(DEFAULT_AUTO_MATCH_THRESHOLD if voice_threshold is None else voice_threshold)
    actual_margin = float(DEFAULT_AUTO_MATCH_MARGIN if voice_margin is None else voice_margin)

    log_metric(
        f"\n--- Processing Locally (compute_type={actual_compute_type}, "
        f"batch_size={actual_whisper_batch}, beam_size={actual_beam_size}, vad={actual_vad_method}) ---"
    )

    if _is_cancelled(cancellation_token):
        return _abort_cancelled()

    # 0. Preprocess & Load Audio (Single-Pass FFmpeg Pipe)
    if normalize_audio:
        log_metric("\n--- Loading & Normalizing Audio (Single-Pass FFmpeg Pipe) ---")
        report_progress("Normalization", 0.0, "Normalizing and decoding audio with FFmpeg (dynaudnorm)...")
    else:
        log_metric("\n--- Loading Audio (Normalization Disabled) ---")
        report_progress("Normalization", 0.0, "Decoding audio...")

    with Timer("Audio Normalization" if normalize_audio else "Audio Loading") as t_norm:
        audio = load_and_normalize_audio(file_path, normalize_audio=normalize_audio, sample_rate=SAMPLE_RATE)

    audio_duration = len(audio) / SAMPLE_RATE
    log_metric(f"Audio Duration: {str(datetime.timedelta(seconds=int(audio_duration)))}")

    if _is_cancelled(cancellation_token):
        return _abort_cancelled()

    # 1. Transcribe
    report_progress("Transcription", 0.0, "Loading WhisperX model (large-v3-turbo)...")
    with Timer("Loading & Transcription") as t_transcribe:
        load_kwargs = {
            "compute_type": actual_compute_type,
            "language": "en",
            "asr_options": {"beam_size": actual_beam_size},
        }
        if actual_vad_method:
            load_kwargs["vad_method"] = actual_vad_method
        try:
            model = whisperx.load_model("large-v3-turbo", DEVICE_ASR, **load_kwargs)
        except TypeError:
            load_kwargs.pop("vad_method", None)
            model = whisperx.load_model("large-v3-turbo", DEVICE_ASR, **load_kwargs)

        result = model.transcribe(audio, batch_size=actual_whisper_batch, language="en")

    del model
    gc.collect()
    _safe_cuda_empty_cache()

    if _is_cancelled(cancellation_token):
        return _abort_cancelled()

    # 2. Align
    report_progress("Alignment", 0.0, "Aligning transcript words and timestamps...")
    with Timer("Alignment") as t_align:
        model_a, metadata = whisperx.load_align_model(language_code=result["language"], device=DEVICE_OTHER)
        result["segments"] = TqdmList(result["segments"], desc="Aligning", unit="seg")
        result = whisperx.align(result["segments"], model_a, metadata, audio, DEVICE_OTHER)

    del model_a
    gc.collect()
    _safe_cuda_empty_cache()

    # Prepare output paths & save pre-diarization raw checkpoint so ASR+alignment work is never lost
    orig_name = os.path.basename(file_path)
    clean_stem = os.path.splitext(orig_name)[0]
    out_folder = output_dir or DEFAULT_TRANSCRIPTS_DIR
    os.makedirs(out_folder, exist_ok=True)

    checkpoint_output_filename = os.path.join(out_folder, f"{clean_stem}_session_log_checkpoint.md")
    raw_output_filename = os.path.join(out_folder, f"{clean_stem}_session_log_raw.md")
    standard_output_filename = os.path.join(out_folder, f"{clean_stem}_session_log.md")
    refined_output_filename = os.path.join(out_folder, f"{clean_stem}_session_log_refined.md")
    partial_refined_output_filename = os.path.join(out_folder, f"{clean_stem}_session_log_refined_partial.md")
    diff_output_filename = os.path.join(out_folder, f"{clean_stem}_ai_diff.md")
    partial_diff_output_filename = os.path.join(out_folder, f"{clean_stem}_ai_diff_partial.md")

    def _format_transcript_lines(segments) -> List[str]:
        out = []
        for seg in segments:
            speaker_id = seg.get("speaker", "UNKNOWN")
            st_str = str(datetime.timedelta(seconds=int(seg["start"])))
            et_str = str(datetime.timedelta(seconds=int(seg["end"])))
            out.append(f"[{st_str} - {et_str}] **{speaker_id}**: {seg['text'].strip()}")
        return out

    def _build_transcript_md(title: str, lines: List[str], extra_meta: Optional[List[str]] = None) -> str:
        header = [
            f"# {title}",
            "",
            f"> Processed on {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}",
            f"> Audio Duration: {str(datetime.timedelta(seconds=int(audio_duration)))}",
        ]
        if extra_meta:
            header.extend(extra_meta)
        header.append("")
        return "\n".join(header + [f"{ln}  " for ln in lines]) + "\n"

    undiarized_lines = _format_transcript_lines(result.get("segments", []))
    actual_checkpoint_path = _atomic_write_text(
        checkpoint_output_filename,
        _build_transcript_md(
            "D&D Session Transcript (Raw - Pre-Diarization Checkpoint)",
            undiarized_lines,
        ),
    )
    log_metric(f"[Checkpoint] Pre-diarization raw transcript saved to: {actual_checkpoint_path}")

    if _is_cancelled(cancellation_token):
        return _abort_cancelled(raw_path=actual_checkpoint_path, checkpoint_path=actual_checkpoint_path)

    # 3. Diarize (with VRAM-aware batch sizing, stage cache flush, OOM/CUDA-error recovery, embeddings & progress)
    cuda_poisoned = False

    def _call_diarize_with_compat(d_model, on_cuda: bool = False):
        stage_flushed = [False]
        last_reported_int = [-1]

        def _diarize_progress(pct: float):
            if on_cuda and not stage_flushed[0] and pct >= 50.0:
                stage_flushed[0] = True
                _safe_cuda_empty_cache()
            int_pct = int(pct)
            if int_pct > last_reported_int[0] or pct >= 100.0:
                last_reported_int[0] = int_pct
                report_progress("Diarization", pct, f"Diarizing audio ({int_pct}%)...")

        diarize_kwargs = {
            "min_speakers": min_speakers,
            "max_speakers": max_speakers,
            "return_embeddings": True,
            "progress_callback": _diarize_progress,
        }
        try:
            return d_model(audio, **diarize_kwargs)
        except TypeError:
            diarize_kwargs.pop("progress_callback", None)
            try:
                return d_model(audio, **diarize_kwargs)
            except TypeError:
                diarize_kwargs.pop("return_embeddings", None)
                return d_model(audio, **diarize_kwargs)

    log_metric("\n--- Diarizing Speakers ---")
    report_progress("Diarization", 0.0, "Running PyAnnote speaker diarization pipeline...")

    speaker_embeddings = None
    with Timer("Diarization") as t_diarize:
        if device_diarize == "cpu":
            log_metric(">> Running Diarization on CPU...")
        diarize_model = whisperx.diarize.DiarizationPipeline(token=HF_TOKEN, device=device_diarize)
        seg_bs, emb_bs, free_gib = _select_diarize_batch_sizes()
        if device_diarize != "cpu" and hasattr(diarize_model, "model"):
            if hasattr(diarize_model.model, "segmentation_batch_size"):
                diarize_model.model.segmentation_batch_size = seg_bs
            if hasattr(diarize_model.model, "embedding_batch_size"):
                diarize_model.model.embedding_batch_size = emb_bs
            vram_note = f" (free VRAM: {free_gib:.2f} GiB)" if free_gib is not None else ""
            log_metric(f"[Diarization] CUDA batch sizes set: segmentation={seg_bs}, embedding={emb_bs}{vram_note}")

        oom_step1 = False
        fatal_cuda_step1 = False
        step1_err_msg = ""
        try:
            diarize_out = _call_diarize_with_compat(diarize_model, on_cuda=(device_diarize != "cpu"))
        except Exception as diarize_err:
            if device_diarize != "cpu" and _is_cuda_fatal_error(diarize_err):
                fatal_cuda_step1 = True
                cuda_poisoned = True
                step1_err_msg = f"{type(diarize_err).__name__}: {diarize_err}"
            elif device_diarize != "cpu" and _is_cuda_oom(diarize_err):
                oom_step1 = True
                step1_err_msg = f"{type(diarize_err).__name__}: {diarize_err}"
            else:
                raise

        if fatal_cuda_step1:
            # CUDA context is poisoned after cudaErrorUnknown / driver allocation failure —
            # skip doomed CUDA retries and recover directly on CPU.
            log_metric(
                f"[Diarization WARNING] Fatal CUDA error ({step1_err_msg}); "
                "CUDA context is unusable — falling back directly to CPU diarization..."
            )
            del diarize_model
            gc.collect()
            _safe_cuda_empty_cache()
            diarize_model = whisperx.diarize.DiarizationPipeline(token=HF_TOKEN, device="cpu")
            diarize_out = _call_diarize_with_compat(diarize_model, on_cuda=False)
        elif oom_step1:
            # Retry OUTSIDE except block so Python releases exception-frame refs to GPU tensors first
            gc.collect()
            _safe_cuda_empty_cache()

            oom_recovered = False
            retry_seg = 16 if seg_bs > 16 else max(8, seg_bs // 2)
            retry_emb = 16 if emb_bs > 16 else max(4, emb_bs // 2)
            if (retry_seg < seg_bs or retry_emb < emb_bs) and hasattr(diarize_model, "model"):
                log_metric(
                    f"[Diarization WARNING] CUDA OOM ({step1_err_msg}) with "
                    f"segmentation={seg_bs}, embedding={emb_bs}. "
                    f"Cleared cache and retrying with segmentation={retry_seg}, embedding={retry_emb}..."
                )
                if hasattr(diarize_model.model, "segmentation_batch_size"):
                    diarize_model.model.segmentation_batch_size = retry_seg
                if hasattr(diarize_model.model, "embedding_batch_size"):
                    diarize_model.model.embedding_batch_size = retry_emb

                oom_step2 = False
                oom_step2_msg = ""
                try:
                    diarize_out = _call_diarize_with_compat(diarize_model, on_cuda=True)
                    oom_recovered = True
                except Exception as retry_err:
                    if _is_cuda_fatal_error(retry_err):
                        cuda_poisoned = True
                        oom_step2 = True
                        oom_step2_msg = f"{type(retry_err).__name__}: {retry_err}"
                    elif _is_cuda_oom(retry_err):
                        oom_step2 = True
                        oom_step2_msg = f"{type(retry_err).__name__}: {retry_err}"
                    else:
                        raise

                if oom_step2:
                    log_metric(
                        f"[Diarization WARNING] CUDA failure persists ({oom_step2_msg}) after reduced batch retry."
                    )

            if not oom_recovered:
                log_metric("[Diarization WARNING] Falling back to CPU diarization...")
                del diarize_model
                gc.collect()
                _safe_cuda_empty_cache()
                diarize_model = whisperx.diarize.DiarizationPipeline(token=HF_TOKEN, device="cpu")
                diarize_out = _call_diarize_with_compat(diarize_model, on_cuda=False)

        if isinstance(diarize_out, tuple) and len(diarize_out) == 2:
            diarize_segments, speaker_embeddings = diarize_out
        else:
            diarize_segments, speaker_embeddings = diarize_out, None

    del diarize_model
    gc.collect()
    _safe_cuda_empty_cache()

    if _is_cancelled(cancellation_token):
        return _abort_cancelled(raw_path=actual_checkpoint_path, checkpoint_path=actual_checkpoint_path)

    # 4. Final Merge & Voice Identification
    report_progress("Voice Identification", 70.0, "Matching speakers against voice library...")
    llm_duration_str = "N/A"
    stats = {}
    did_refine = False
    is_partial = False
    actual_refined_path = None
    actual_diff_path = None
    provider_label = None
    with Timer("Merge & Save") as t_merge:
        final_result = whisperx.assign_word_speakers(diarize_segments, result)

        log_metric(
            f"\n--- Identifying Speakers vs Voice Library "
            f"(threshold={actual_threshold:.2f}, margin={actual_margin:.2f}) ---"
        )
        emb_model = None
        emb_inference = None
        speaker_mapping = {}
        cancelled_during_id = False

        def _get_emb_inference():
            nonlocal emb_model, emb_inference
            if emb_inference is not None:
                return emb_inference
            from pyannote.audio import Model, Inference
            hf_token_lib = os.getenv("HF_TOKEN")
            log_metric("  [Embed] Lazy-loading fallback WeSpeaker embedding model...")
            emb_model = Model.from_pretrained("pyannote/wespeaker-voxceleb-resnet34-LM", use_auth_token=hf_token_lib)
            if not emb_model:
                emb_model = Model.from_pretrained("pyannote/embedding", use_auth_token=hf_token_lib)
            device_emb = torch.device("cpu" if cuda_poisoned or not torch.cuda.is_available() else "cuda")
            emb_model.to(device_emb)
            emb_inference = Inference(emb_model, window="whole")
            return emb_inference

        try:
            import glob

            os.makedirs("voice_library", exist_ok=True)
            voice_files = glob.glob(os.path.join("voice_library", "*.npy"))

            library_models = {}
            for vf in voice_files:
                name = os.path.splitext(os.path.basename(vf))[0]
                try:
                    loaded_emb = np.load(vf)
                    library_models[name] = normalize_embedding(loaded_emb.flatten())
                except Exception as ex:
                    log_metric(f"Warning: Failed to load voice profile {vf}: {ex}")

            if library_models:
                log_metric(f"Loaded {len(library_models)} voices from voice_library/")
            else:
                log_metric("Voice library is currently empty. Starting fresh: you will be prompted to identify and enroll speakers.")

            speaker_chunks = {}
            for seg in final_result["segments"]:
                spk = seg.get("speaker", "UNKNOWN")
                if spk.startswith("SPEAKER_"):
                    if spk not in speaker_chunks:
                        speaker_chunks[spk] = []
                    speaker_chunks[spk].append((seg["start"], seg["end"]))

            for spk, chunks in speaker_chunks.items():
                if _is_cancelled(cancellation_token):
                    cancelled_during_id = True
                    break

                try:
                    chunks.sort(key=lambda x: x[1] - x[0], reverse=True)
                    total_dur = sum(max(0.0, c_end - c_start) for c_start, c_end in chunks)

                    # Prefer reusing diarization WeSpeaker embeddings directly (avoids reloading WeSpeaker)
                    avg_emb = None
                    cleanest_slice = None
                    raw_diar_emb = speaker_embeddings.get(spk) if isinstance(speaker_embeddings, dict) else None
                    if raw_diar_emb is not None:
                        cand = normalize_embedding(np.asarray(raw_diar_emb, dtype=np.float32).flatten())
                        if cand is not None and cand.size > 0 and np.isfinite(cand).all() and np.linalg.norm(cand) > 1e-12:
                            avg_emb = cand
                            log_metric(f"  [Embed] Reused diarization WeSpeaker embedding for {spk} (dim={cand.size})")

                    # Fallback: lazy-load WeSpeaker and extract sub-segment embeddings if diarization embedding missing
                    if avg_emb is None:
                        inference = _get_emb_inference()
                        spk_embeds = []
                        spk_scored_slices = []
                        harvested_dur = 0.0

                        for c_start, c_end in chunks:
                            dur = c_end - c_start
                            if dur < 1.0:
                                continue

                            slice_windows = []
                            if dur > 3.0:
                                curr_s = c_start
                                while curr_s + 1.5 <= c_end:
                                    slice_windows.append((curr_s, min(curr_s + 2.0, c_end)))
                                    curr_s += 1.0
                            else:
                                slice_windows.append((c_start, c_end))

                            for s_start, s_end in slice_windows:
                                s_dur = s_end - s_start
                                s_samp = int(s_start * SAMPLE_RATE)
                                e_samp = int(s_end * SAMPLE_RATE)
                                c_audio = audio[s_samp:e_samp]
                                t_chunk = torch.from_numpy(c_audio).unsqueeze(0)

                                try:
                                    emb = inference({"waveform": t_chunk, "sample_rate": SAMPLE_RATE})
                                    emb = normalize_embedding(np.asarray(emb, dtype=np.float32).flatten())
                                    slice_match = match_speaker_embedding(
                                        emb, library_models, threshold=actual_threshold, margin=actual_margin
                                    )
                                    spk_embeds.append(emb)
                                    spk_scored_slices.append({
                                        "emb": emb,
                                        "best_name": slice_match["best_match"],
                                        "best_score": slice_match["best_score"],
                                        "start": s_start,
                                        "end": s_end,
                                    })
                                    harvested_dur += s_dur
                                    if harvested_dur > 20.0:
                                        break
                                except Exception:
                                    pass
                            if harvested_dur > 20.0:
                                break

                        if spk_scored_slices:
                            votes = {}
                            for s in spk_scored_slices:
                                if s["best_score"] > 0.85 and s["best_name"]:
                                    votes[s["best_name"]] = votes.get(s["best_name"], 0) + 1

                            consensus_name = None
                            if votes:
                                top_voted = max(votes.items(), key=lambda x: x[1])
                                if top_voted[1] >= max(1, len(spk_scored_slices) // 3):
                                    consensus_name = top_voted[0]

                            if consensus_name:
                                pure_embeds = [
                                    s["emb"] for s in spk_scored_slices
                                    if s["best_name"] == consensus_name and s["best_score"] > 0.75
                                ]
                                avg_emb = np.mean(pure_embeds, axis=0) if pure_embeds else np.mean(spk_embeds, axis=0)
                            else:
                                avg_emb = np.mean(spk_embeds, axis=0)

                            avg_emb = normalize_embedding(avg_emb.flatten())
                            cleanest_slice = max(spk_scored_slices, key=lambda x: x["best_score"])
                            total_dur = harvested_dur

                    if avg_emb is None:
                        log_metric(f"  [Warning] Could not obtain voice embedding for {spk}; leaving tag unchanged.")
                        continue

                    match_res = match_speaker_embedding(
                        avg_emb, library_models, threshold=actual_threshold, margin=actual_margin
                    )
                    best_match = match_res["best_match"]
                    best_score = match_res["best_score"]
                    second_match = match_res["second_match"]
                    gap = match_res["margin"]

                    if match_res["matched"]:
                        display_match = model_key_to_display(best_match)
                        log_metric(
                            f"[Match] Reassigned {spk} -> {display_match} "
                            f"(Similarity: {best_score * 100:.1f}%, Margin: {gap * 100:.1f}%)"
                        )
                        speaker_mapping[spk] = display_match
                    else:
                        display_best = model_key_to_display(best_match) if best_match else None
                        if best_match and best_score > 0.40:
                            margin_note = f", margin {gap * 100:.1f}%" if second_match is not None else ""
                            best_str = f"Ambiguous match with {display_best} at {best_score * 100:.1f}%{margin_note}"
                        elif display_best:
                            best_str = f"Best was {display_best} at {best_score * 100:.1f}%"
                        else:
                            best_str = "No library match"

                        log_metric(f"\n[Prompt Required] {spk} ({best_str})")

                        # Pick a clean 2.0s–5.0s playback snippet from the longest contiguous chunk (or cleanest slice)
                        if cleanest_slice:
                            play_st = cleanest_slice["start"]
                            play_en = cleanest_slice["end"]
                        else:
                            c0_st, c0_en = chunks[0]
                            play_st = c0_st
                            c0_dur = c0_en - c0_st
                            play_en = c0_st + min(max(2.0, c0_dur), 5.0) if c0_dur >= 2.0 else c0_en
                        play_en = min(play_en, len(audio) / SAMPLE_RATE)

                        st_samp = int(play_st * SAMPLE_RATE)
                        en_samp = int(play_en * SAMPLE_RATE)
                        playback_audio = audio[st_samp:en_samp]
                        temp_playback_file = f"temp_playback_{spk}.wav"

                        try:
                            scaled_audio = np.int16(np.clip(playback_audio, -1.0, 1.0) * 32767)
                            wavfile.write(temp_playback_file, SAMPLE_RATE, scaled_audio)

                            chosen_info = None
                            if speaker_identify_cb:
                                chosen_info = speaker_identify_cb(
                                    spk_tag=spk,
                                    audio_clip_path=temp_playback_file,
                                    best_match=display_best,
                                    best_score=best_score,
                                    library_names=sorted(list(library_models.keys())),
                                    duration=total_dur
                                )
                            else:
                                # CLI interactive prompt
                                while True:
                                    print(f"\nPlaying audio sample for {spk}...")
                                    winsound.PlaySound(temp_playback_file, winsound.SND_FILENAME)
                                    print(f"Identified {spk} ({best_str})")
                                    print("Options:")
                                    print("  - Enter name (e.g. 'Shaun')")
                                    print("  - Enter roleplay voice (e.g. 'Shaun (goblin)' or 'Shaun/goblin')")
                                    print("  - Enter best guess (e.g. 'Shaun bg' or 'Shaun (goblin) bg' - will NOT train voice library)")
                                    print(f"  - Press Enter to keep as {spk}, or type 'replay' to listen again")
                                    user_input = input("Who is speaking? ").strip()

                                    if user_input.lower() == 'replay':
                                        continue
                                    elif user_input == "":
                                        chosen_info = ""
                                        break
                                    else:
                                        chosen_info = user_input
                                        break

                            if _is_cancelled(cancellation_token):
                                cancelled_during_id = True
                                break

                            if chosen_info:
                                display_name, model_key, is_bg = parse_speaker_choice(chosen_info)
                                if display_name:
                                    speaker_mapping[spk] = display_name
                                    is_generic_unnamed = model_key.lower() in ("unknown", "skip", "none", "unassigned", "unnamed")
                                    if is_bg or is_generic_unnamed:
                                        if is_generic_unnamed:
                                            log_metric(f"Assigned {spk} -> {display_name} [Skipped Voice Training]")
                                        else:
                                            log_metric(f"Assigned {spk} -> {display_name} [Best Guess - Not Trained]")
                                    else:
                                        log_metric(f"Assigned {spk} -> {display_name}")
                                        out_file = os.path.join("voice_library", f"{model_key}.npy")
                                        if os.path.exists(out_file):
                                            old_embedding = normalize_embedding(np.load(out_file).flatten())
                                            if old_embedding is not None and old_embedding.shape == avg_emb.shape:
                                                log_metric(f"  -> Refining existing profile for {model_key} (Weighted blend)...")
                                                avg_emb = normalize_embedding(0.7 * old_embedding + 0.3 * avg_emb)
                                            else:
                                                log_metric(
                                                    f"  -> [Warning] Shape mismatch for {model_key} "
                                                    f"(old={getattr(old_embedding, 'shape', None)} vs new={avg_emb.shape}); replacing profile."
                                                )
                                        else:
                                            log_metric(f"  -> Creating new profile for {model_key}...")

                                        np.save(out_file, avg_emb)
                                        log_metric(f"  -> Saved {out_file} (Harvested {round(total_dur, 1)}s of speech)")
                                        library_models[model_key] = avg_emb
                                else:
                                    log_metric(f"Leaving as {spk}")
                            else:
                                log_metric(f"Leaving as {spk}")
                        finally:
                            if os.path.exists(temp_playback_file):
                                try:
                                    os.remove(temp_playback_file)
                                except Exception:
                                    pass
                except Exception as spk_err:
                    log_metric(f"  [Warning] Error during speaker identification for {spk}: {spk_err}; continuing with remaining speakers.")
                    continue

        except Exception as e:
            log_metric(f"Error during speaker identification: {e}")
        finally:
            need_cleanup = (emb_inference is not None) or (emb_model is not None)
            if emb_inference is not None:
                del emb_inference
                emb_inference = None
            if emb_model is not None:
                del emb_model
                emb_model = None
            if need_cleanup:
                gc.collect()
                _safe_cuda_empty_cache()

        # Always apply any speaker labels collected so far, even if a later speaker errored or was cancelled
        for seg in final_result["segments"]:
            spk = seg.get("speaker", "UNKNOWN")
            if spk in speaker_mapping:
                seg["speaker"] = speaker_mapping[spk]

        raw_lines = _format_transcript_lines(final_result["segments"])

        is_cancelled_after_voice = cancelled_during_id or _is_cancelled(cancellation_token)
        if is_cancelled_after_voice:
            actual_checkpoint_path = _atomic_write_text(
                checkpoint_output_filename,
                _build_transcript_md("D&D Session Transcript (Checkpoint - Cancelled During Speaker ID)", raw_lines),
            )
            log_metric(
                f"[Checkpoint] Cancelled during speaker identification; partial transcript saved to: "
                f"{actual_checkpoint_path} (existing raw/session logs preserved)."
            )
            return _abort_cancelled(
                raw_path=None,
                standard_path=None,
                checkpoint_path=actual_checkpoint_path,
            )

        log_metric("\n--- Writing Markdown ---")

        # 1. ALWAYS write raw transcript atomically
        raw_output_filename = _atomic_write_text(
            raw_output_filename,
            _build_transcript_md("D&D Session Transcript (Raw)", raw_lines),
        )
        log_metric(f"\n[Output] Raw transcript saved to: {raw_output_filename}")

        # Clean up pre-diarization checkpoint once speaker-labeled raw output is safely written
        for ckpt in {checkpoint_output_filename, actual_checkpoint_path}:
            if ckpt and os.path.exists(ckpt) and not _paths_refer_to_same_file(ckpt, raw_output_filename):
                try:
                    os.remove(ckpt)
                except OSError:
                    pass

        # Also write the default session_log.md with raw content initially
        standard_output_filename = _atomic_write_text(
            standard_output_filename,
            _build_transcript_md("D&D Session Transcript", raw_lines),
        )

        # 2. Optional LLM Refinement Pass
        if not skip_llm:
            requested_label = provider or os.getenv("LLM_PROVIDER", "lmstudio")
            report_progress("LLM Refinement", 80.0, f"Refining transcript with {requested_label}...")
            llm_start_time = time.time()
            refined_lines, stats = refine_transcript_with_llm(
                raw_lines,
                api_url=api_url,
                batch_size=max(1, int(batch_size or 25)),
                progress_cb=progress_cb,
                provider=provider,
                glossary_path=glossary_path,
                allow_paid_api=allow_paid_api,
                dry_run=dry_run_llm,
                gemini_model=gemini_model,
                gemini_batch_size=gemini_batch_size,
                gemini_concurrency=gemini_concurrency,
                cancellation_token=cancellation_token,
                confirm_paid_cb=confirm_paid_cb,
            )
            llm_duration_str = str(datetime.timedelta(seconds=int(time.time() - llm_start_time)))
            provider_label = stats.get("provider", requested_label)
            log_metric(f"LLM Refinement ({provider_label}) finished in {llm_duration_str}")

            if stats.get("cancelled"):
                return _abort_cancelled(raw_path=raw_output_filename, standard_path=standard_output_filename)

            is_partial = bool(
                stats.get("partial") or (stats.get("abort_reason") and stats.get("completed", 0) > 0)
            )
            did_refine = (
                not stats.get("dry_run")
                and not stats.get("skipped_reason")
                and not stats.get("cancelled")
                and stats.get("completed", 0) > 0
            )

            if did_refine and is_partial:
                abort_reason = stats.get("abort_reason") or "aborted"
                actual_refined_path = _atomic_write_text(
                    partial_refined_output_filename,
                    _build_transcript_md(
                        "D&D Session Transcript (Refined - Partial)",
                        refined_lines,
                        extra_meta=[
                            f"> Partial refinement with {provider_label} in {llm_duration_str} "
                            f"(aborted: {abort_reason}; {stats.get('completed', 0)}/{stats.get('total', 0)} batches completed)"
                        ],
                    ),
                )
                log_metric(
                    f"[Output WARNING] Partial refinement ({stats.get('completed', 0)}/{stats.get('total', 0)} batches, "
                    f"abort_reason={abort_reason}) saved to: {actual_refined_path}. "
                    f"Active session log kept as raw: {standard_output_filename}"
                )
                diff_res = generate_ai_diff(
                    raw_lines=raw_lines,
                    refined_lines=refined_lines,
                    diff_output_path=partial_diff_output_filename,
                    session_name=clean_stem,
                    duration_str=llm_duration_str,
                    batch_stats=stats,
                )
                actual_diff_path = diff_res.get("diff_path", partial_diff_output_filename)
            elif did_refine:
                # Write refined file atomically
                actual_refined_path = _atomic_write_text(
                    refined_output_filename,
                    _build_transcript_md(
                        "D&D Session Transcript (Refined)",
                        refined_lines,
                        extra_meta=[f"> Refined with {provider_label} in {llm_duration_str}"],
                    ),
                )
                log_metric(f"[Output] Refined transcript saved to: {actual_refined_path}")

                # Update main session_log.md atomically to the refined content
                standard_output_filename = _atomic_write_text(
                    standard_output_filename,
                    _build_transcript_md("D&D Session Transcript", refined_lines),
                )

                # 3. Generate AI Diff & Evaluation Report
                diff_res = generate_ai_diff(
                    raw_lines=raw_lines,
                    refined_lines=refined_lines,
                    diff_output_path=diff_output_filename,
                    session_name=clean_stem,
                    duration_str=llm_duration_str,
                    batch_stats=stats,
                )
                actual_diff_path = diff_res.get("diff_path", diff_output_filename)
            else:
                if stats.get("dry_run"):
                    est_tok = stats.get("estimated_prompt_tokens", 0)
                    log_metric(
                        f"[DRY RUN] Skipping refined/diff writes (~{est_tok:,} est. prompt tokens). "
                        f"Active session log kept as raw: {standard_output_filename}"
                    )
                else:
                    reason = stats.get("skipped_reason") or (
                        "all_batches_failed" if stats.get("failed", 0) > 0 else "no_batches_completed"
                    )
                    log_metric(
                        f"[LLM Refinement] No refined output written (reason: {reason}). "
                        f"Active session log kept as raw: {standard_output_filename}"
                    )

    overall_timer.__exit__(None, None, None)

    final_skipped_reason = None
    if not skip_llm and not did_refine:
        final_skipped_reason = stats.get("skipped_reason") or (
            "all_batches_failed"
            if not stats.get("dry_run") and not stats.get("cancelled") and stats.get("failed", 0) > 0
            else None
        )

    log_metric("\n" + "="*50)
    log_metric(f"{'Phase':<25} | {'Duration':<15}")
    log_metric("-" * 50)
    log_metric(f"{'Audio Load/Normalize':<25} | {t_norm.format_duration():<15}")
    log_metric(f"{'Transcription':<25} | {t_transcribe.format_duration():<15}")
    log_metric(f"{'Alignment':<25} | {t_align.format_duration():<15}")
    log_metric(f"{'Diarization':<25} | {t_diarize.format_duration():<15}")
    log_metric(f"{'LLM Refinement':<25} | {llm_duration_str:<15}")
    log_metric(f"{'Merge & Save':<25} | {t_merge.format_duration():<15}")
    log_metric("-" * 50)
    log_metric(f"{'Total Runtime':<25} | {overall_timer.format_duration():<15}")
    log_metric("="*50 + "\n")

    log_metric(f"\n[Success] Transcripts and logs generated:")
    log_metric(f"  -> Raw Transcript:     {raw_output_filename}")
    if not skip_llm and did_refine:
        label_prefix = "Partial Refined" if is_partial else "Refined Transcript"
        diff_prefix = "Partial Diff Report" if is_partial else "AI Diff Report"
        log_metric(f"  -> {label_prefix:<18}: {actual_refined_path}")
        log_metric(f"  -> {diff_prefix:<18}: {actual_diff_path}")
    log_metric(f"  -> Active Session Log: {standard_output_filename}")

    if not skip_llm and not did_refine:
        if stats.get("dry_run"):
            report_progress("Complete", 100.0, "Transcription finished (LLM refinement was dry-run).")
        else:
            reason = final_skipped_reason or "no_batches_completed"
            report_progress("Complete", 100.0, f"Transcription finished (LLM refinement skipped: {reason}).")
    elif not skip_llm and did_refine and is_partial:
        abort_reason = stats.get("abort_reason") or "aborted"
        report_progress("Partial", 100.0, f"Transcription finished (LLM refinement partial: {abort_reason}).")
    else:
        report_progress("Complete", 100.0, "Transcription pipeline finished successfully!")

    return {
        "raw_path": raw_output_filename,
        "refined_path": actual_refined_path if (not skip_llm and did_refine) else None,
        "diff_path": actual_diff_path if (not skip_llm and did_refine) else None,
        "standard_path": standard_output_filename,
        "audio_duration": audio_duration,
        "total_duration": overall_timer.format_duration(),
        "stats": stats if not skip_llm else None,
        "provider": provider_label if not skip_llm else None,
        "dry_run": bool(stats.get("dry_run", False)) if not skip_llm else False,
        "skipped_reason": final_skipped_reason,
        "partial": bool(is_partial) if (not skip_llm and did_refine) else False,
        "abort_reason": stats.get("abort_reason") if not skip_llm else None,
        "cancelled": False,
    }


# --- VOICE HARVESTING (LIBRARY CREATION) ---

def time_str_to_seconds(time_str):
    import re
    parts = time_str.split(':')
    if len(parts) == 3:
        h, m, s = [int(p) for p in parts]
        return h * 3600 + m * 60 + s
    elif len(parts) == 2:
        m, s = [int(p) for p in parts]
        return m * 60 + s
    return 0

def parse_markdown_for_speakers(md_path):
    import re
    speaker_segments = {}
    pattern = re.compile(r'^\[(\d{1,2}:\d{2}:\d{2})\s*-\s*(\d{1,2}:\d{2}:\d{2})\]\s*\*\*(.+?)\*\*:')
    
    with open(md_path, 'r', encoding='utf-8') as f:
        for line in f:
            match = pattern.search(line)
            if match:
                start_str, end_str, speaker = match.groups()
                start_sec = time_str_to_seconds(start_str)
                end_sec = time_str_to_seconds(end_str)
                
                spk_clean = speaker.strip()
                if spk_clean.startswith("SPEAKER_"):
                    continue
                # Ignore unverified best guesses from voice training
                if re.search(r'(?:\b|_|\(|\[)bg(?:\b|_|\)|\])', spk_clean, re.IGNORECASE):
                    continue
                    
                if spk_clean not in speaker_segments:
                    speaker_segments[spk_clean] = []
                speaker_segments[spk_clean].append((start_sec, end_sec))
    return speaker_segments

def train_voices(md_path, audio_path, progress_cb=None, log_cb=None):
    if log_cb or progress_cb:
        set_callbacks(log_cb, progress_cb)

    if not os.path.exists(md_path) or not os.path.exists(audio_path):
        log_metric("Error: Markdown or audio file not found.")
        return {"success": False, "error": "Markdown or audio file not found."}
        
    os.makedirs("voice_library", exist_ok=True)
    speaker_segments = parse_markdown_for_speakers(md_path)
    
    if not speaker_segments:
        log_metric("No valid named speakers found. Did you edit the SPEAKER_XX tags and leave the timestamps?")
        return {"success": False, "error": "No valid named speakers found in transcript."}
        
    log_metric(f"Found {len(speaker_segments)} unique named speakers.")
    cudnn_ok, cudnn_msg = configure_cudnn_safely()
    log_metric(f"[cuDNN] {cudnn_msg}")
    report_progress("Voice Training", 0.0, "Loading PyAnnote Embedding Model...")
    
    HF_TOKEN = os.getenv("HF_TOKEN")
    from pyannote.audio import Model, Inference
    
    log_metric("Loading PyAnnote Embedding Model...")
    model = Model.from_pretrained("pyannote/wespeaker-voxceleb-resnet34-LM", use_auth_token=HF_TOKEN)
    if not model:
        model = Model.from_pretrained("pyannote/embedding", use_auth_token=HF_TOKEN)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    inference = Inference(model, window="whole")
    
    log_metric(f"Loading Audio {audio_path}...")
    report_progress("Voice Training", 20.0, f"Loading Audio {os.path.basename(audio_path)}...")
    audio_data = whisperx.load_audio(audio_path)
    
    total_spks = len(speaker_segments)
    harvested = []
    
    for idx, (speaker, segments) in enumerate(speaker_segments.items()):
        pct = 20.0 + ((idx / total_spks) * 75.0)
        report_progress("Voice Training", pct, f"Harvesting voice profile for {speaker} ({idx+1}/{total_spks})...")
        log_metric(f"\nProcessing embeddings for: {speaker}")
        speaker_embeddings = []
        total_duration = 0.0
        segments.sort(key=lambda x: x[1] - x[0], reverse=True)
        
        for start_sec, end_sec in segments:
            duration = end_sec - start_sec
            if duration < 1.0: continue
                
            start_sample = int(start_sec * SAMPLE_RATE)
            end_sample = int(end_sec * SAMPLE_RATE)
            chunk_audio = audio_data[start_sample:end_sample]
            tensor_chunk = torch.from_numpy(chunk_audio).unsqueeze(0)
            
            try:
                emb = inference({"waveform": tensor_chunk, "sample_rate": SAMPLE_RATE})
                speaker_embeddings.append(normalize_embedding(emb))
                total_duration += duration
                if total_duration > 20.0: break
            except Exception as e:
                pass
                
        if speaker_embeddings:
            avg_embedding = np.mean(speaker_embeddings, axis=0)
            avg_embedding = normalize_embedding(avg_embedding)
            
            display_name, model_key, _ = parse_speaker_choice(speaker)
            if not model_key:
                model_key = "".join([c for c in speaker if c.isalnum() or c == '_'])
                display_name = speaker
                
            out_file = os.path.join("voice_library", f"{model_key}.npy")
            
            is_refinement = os.path.exists(out_file)
            if is_refinement:
                log_metric(f"  -> Found existing profile for {display_name}. Refining voice print (weighted blend)...")
                old_embedding = normalize_embedding(np.load(out_file))
                avg_embedding = normalize_embedding(0.7 * old_embedding + 0.3 * avg_embedding)
                
            np.save(out_file, avg_embedding)
            log_metric(f"  -> Saved {out_file} (Harvested {round(total_duration, 1)} seconds)")
            harvested.append({
                "speaker": display_name,
                "duration": round(total_duration, 1),
                "is_refined": is_refinement,
                "path": out_file
            })
        else:
            log_metric(f"  -> Failed to harvest audio for {speaker}")
            
    report_progress("Complete", 100.0, f"Successfully harvested {len(harvested)} voice profiles!")
    return {
        "success": True,
        "harvested": harvested,
        "total_speakers": len(speaker_segments)
    }


def diff_two_transcripts(raw_md_path: str, refined_md_path: str, output_diff_path: str = None):
    """Utility to compare any two transcript markdown files and output an AI diff report."""
    import re
    if not os.path.exists(raw_md_path) or not os.path.exists(refined_md_path):
        print(f"Error: One or both files not found: '{raw_md_path}', '{refined_md_path}'")
        return
        
    pattern = re.compile(r'^\[\d{1,2}:\d{2}:\d{2} - \d{1,2}:\d{2}:\d{2}\]')
    
    def read_lines(path):
        lines = []
        with open(path, 'r', encoding='utf-8') as f:
            for l in f:
                s = l.rstrip()
                if pattern.search(s):
                    lines.append(s)
        return lines
        
    raw_lines = read_lines(raw_md_path)
    refined_lines = read_lines(refined_md_path)
    
    if not output_diff_path:
        base = os.path.splitext(raw_md_path)[0].replace("_session_log_raw", "").replace("_raw", "")
        output_diff_path = f"{base}_ai_diff.md"
        
    session_name = os.path.splitext(os.path.basename(raw_md_path))[0]
    generate_ai_diff(raw_lines, refined_lines, output_diff_path, session_name=session_name)


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for D&D Transcribe."""
    parser = argparse.ArgumentParser(description="D&D Transcription, AI Refinement & Voice Training")
    parser.add_argument("-a", "--audio", type=str, help="Path to the audio recording file (supports tab completion).")
    parser.add_argument("-i", "--input", type=str, help="Alias for --audio / -a.")

    # Standalone AI Refinement & Diff Options
    parser.add_argument("--refine", type=str, help="Run AI refinement and generate a diff on an existing markdown transcript.")
    parser.add_argument("--diff", nargs=2, metavar=('RAW_MD', 'REFINED_MD'), help="Compare two markdown transcripts and generate an AI diff report.")
    parser.add_argument("--batch-size", type=int, default=25, help="Batch size (number of dialogue lines) per LM Studio request (default: 25, auto-splits to 13/12 on failure).")
    parser.add_argument("--api-url", type=str, default=None, help="LLM API URL (default: http://localhost:1234/v1 or LLM_API_URL env var).")
    parser.add_argument("--no-llm", action="store_true", help="Skip LLM transcript refinement.")

    # Provider / Gemini / Safety Guard Options
    parser.add_argument("--provider", choices=["lmstudio", "gemini", "auto"], default=None, help="LLM refinement provider (default: lmstudio via LLM_PROVIDER env).")
    parser.add_argument("--allow-paid-api", action="store_true", help="Explicitly authorize paid Gemini API calls without prompting.")
    parser.add_argument("--dry-run-llm", action="store_true", help="Estimate batch count and prompt tokens without making any LLM HTTP calls.")
    parser.add_argument("--gemini-model", type=str, default=None, help="Gemini model ID (default: GEMINI_MODEL env or gemini-4-hydrogen).")
    parser.add_argument("--gemini-batch-size", type=int, default=None, help="Lines per Gemini batch (default: GEMINI_BATCH_SIZE env or 250).")
    parser.add_argument("--gemini-concurrency", type=int, default=None, help="Max concurrent Gemini requests (default: GEMINI_CONCURRENCY env or 4).")
    parser.add_argument("--glossary", type=str, default=None, help="Path to campaign glossary file (glossary.md / glossary.txt).")

    # Transcription, Diarization & Voice Matching Options
    parser.add_argument("--min-speakers", type=int, default=None, help="Minimum speaker count hint for diarization.")
    parser.add_argument("--max-speakers", type=int, default=None, help="Maximum speaker count hint for diarization.")
    parser.add_argument("--whisper-batch-size", type=int, default=None, help=f"WhisperX batch size (default: {BATCH_SIZE}).")
    parser.add_argument("--compute-type", type=str, default=None, help=f"WhisperX compute type (default: {COMPUTE_TYPE}).")
    parser.add_argument("--beam-size", type=int, default=None, help=f"WhisperX decoding beam size (default: {DEFAULT_BEAM_SIZE}).")
    parser.add_argument("--vad-method", type=str, default=None, help=f"WhisperX VAD method (default: {DEFAULT_VAD_METHOD}).")
    parser.add_argument("--voice-threshold", type=float, default=None, help=f"Voice auto-match cosine threshold (default: {DEFAULT_AUTO_MATCH_THRESHOLD}).")
    parser.add_argument("--voice-margin", type=float, default=None, help=f"Minimum top-1 vs top-2 voice match margin (default: {DEFAULT_AUTO_MATCH_MARGIN}).")
    parser.add_argument("--device-diarize", type=str, default=None, help="Device for diarization (e.g. 'cuda' or 'cpu').")

    # Voice Harvesting / Training
    parser.add_argument("--train", action="store_true", help="Harvest voices from an annotated markdown transcript to build the voice_library.")
    parser.add_argument("--md", type=str, help="Path to the edited markdown (.md) file (for --train)")

    parser.add_argument("-o", "--output-dir", type=str, default=DEFAULT_TRANSCRIPTS_DIR, help=f"Directory for output transcripts (default: {DEFAULT_TRANSCRIPTS_DIR}).")
    return parser


if __name__ == "__main__":
    parser = build_arg_parser()
    args = parser.parse_args()

    selected_audio = args.audio or args.input

    with WindowsSleepPreventer():
        if args.diff:
            diff_two_transcripts(args.diff[0], args.diff[1])
        elif args.refine:
            refine_existing_transcript(
                args.refine,
                api_url=args.api_url,
                batch_size=args.batch_size,
                provider=args.provider,
                glossary_path=args.glossary,
                allow_paid_api=args.allow_paid_api,
                dry_run=args.dry_run_llm,
                gemini_model=args.gemini_model,
                gemini_batch_size=args.gemini_batch_size,
                gemini_concurrency=args.gemini_concurrency,
            )
        elif args.train:
            if not args.md or not selected_audio:
                print("Error: --train requires both --md and --audio/-a arguments.")
            else:
                train_voices(args.md, selected_audio)
        else:
            run_dnd_session(
                audio_path=selected_audio,
                skip_llm=args.no_llm,
                batch_size=args.batch_size,
                whisper_batch_size=args.whisper_batch_size,
                device_diarize=args.device_diarize,
                api_url=args.api_url,
                output_dir=args.output_dir,
                provider=args.provider,
                glossary_path=args.glossary,
                allow_paid_api=args.allow_paid_api,
                dry_run_llm=args.dry_run_llm,
                gemini_model=args.gemini_model,
                gemini_batch_size=args.gemini_batch_size,
                gemini_concurrency=args.gemini_concurrency,
                min_speakers=args.min_speakers,
                max_speakers=args.max_speakers,
                compute_type=args.compute_type,
                beam_size=args.beam_size,
                vad_method=args.vad_method,
                voice_threshold=args.voice_threshold,
                voice_margin=args.voice_margin,
            )