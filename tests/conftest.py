"""
Shared offline pytest fixtures and safety guards for D&D Transcribe v1.5.0.

Hard guarantees enforced for every test:
  - No real HTTP requests (urllib.request.urlopen raises immediately unless mocked).
  - No leakage of local .env variables into test execution.
  - No writes to E:\\GIT\\DnD\\transcription_metrics.log, voice_library/, transcripts/, or .env.
  - Isolated working directory (tmp_path) and isolated module globals per test.
"""
import io
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Iterable, List, Optional

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import dnd_transcribe  # noqa: E402
import main as tb_main  # noqa: E402


ISOLATED_ENV_VARS = (
    "GEMINI_API_KEY",
    "LLM_PROVIDER",
    "DND_ALLOW_PAID_API",
    "DND_DISABLE_CUDNN",
    "DND_GLOSSARY_PATH",
    "HF_TOKEN",
    "GEMINI_MODEL",
    "GEMINI_BATCH_SIZE",
    "GEMINI_CONCURRENCY",
    "WHISPER_BATCH_SIZE",
    "WHISPER_COMPUTE_TYPE",
    "WHISPER_BEAM_SIZE",
    "WHISPER_VAD_METHOD",
    "VOICE_MATCH_THRESHOLD",
    "VOICE_MATCH_MARGIN",
    "LLM_API_URL",
    "DIARIZE_BATCH_SIZE",
    "DIARIZE_SEGMENTATION_BATCH_SIZE",
    "DIARIZE_EMBEDDING_BATCH_SIZE",
    "TRANSCRIPTS_DIR",
)


@pytest.fixture(autouse=True)
def isolate_env(monkeypatch):
    """Strip .env-loaded and shell environment variables so tests are deterministic."""
    for var in ISOLATED_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(dnd_transcribe, "HF_TOKEN", None)


@pytest.fixture(autouse=True)
def isolate_paths_and_globals(monkeypatch, tmp_path):
    """Redirect cwd, metrics log, glossary lookup root, and callbacks into tmp_path."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(dnd_transcribe, "LOG_FILE", str(tmp_path / "metrics.log"))
    monkeypatch.setattr(dnd_transcribe, "_script_dir", str(tmp_path))
    monkeypatch.setattr(tb_main, "_module_root", str(tmp_path))
    monkeypatch.setattr(dnd_transcribe, "_CURRENT_LOG_CALLBACK", None)
    monkeypatch.setattr(dnd_transcribe, "_CURRENT_PROGRESS_CALLBACK", None)
    monkeypatch.setattr(dnd_transcribe, "_CUDNN_PROBE_RESULT", None)


@pytest.fixture(autouse=True)
def block_real_network(monkeypatch):
    """Hard network guard: fail immediately if any test invokes unmocked urlopen."""
    def _blocked_urlopen(url, *args, **kwargs):
        target = getattr(url, "full_url", url)
        raise AssertionError(
            f"NETWORK GUARD TRIGGERED: unmocked urllib.request.urlopen({target!r}). "
            "All tests in this suite must be 100% offline."
        )

    monkeypatch.setattr(urllib.request, "urlopen", _blocked_urlopen)


class FakeHTTPResponse:
    """Minimal context-manager HTTP response stand-in for mocked urllib.request.urlopen."""

    def __init__(self, body: dict | str | bytes, status: int = 200, headers: Optional[dict] = None):
        if isinstance(body, (dict, list)):
            self._data = json.dumps(body).encode("utf-8")
        elif isinstance(body, str):
            self._data = body.encode("utf-8")
        else:
            self._data = bytes(body)
        self.status = status
        self.headers = headers or {}

    def read(self) -> bytes:
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False


def make_transcript_line(
    idx: int = 0,
    speaker: str = "Alice",
    text: Optional[str] = None,
    start_s: Optional[int] = None,
    end_s: Optional[int] = None,
) -> str:
    """Build a canonical transcript line '[HH:MM:SS - HH:MM:SS] **Speaker**: text'."""
    st = idx * 5 if start_s is None else start_s
    et = st + 4 if end_s is None else end_s
    sh, rem = divmod(st, 3600)
    sm, ss = divmod(rem, 60)
    eh, erem = divmod(et, 3600)
    em, es = divmod(erem, 60)
    body = f"I cast Eldritch Blast line {idx}." if text is None else text
    return f"[{sh:02d}:{sm:02d}:{ss:02d} - {eh:02d}:{em:02d}:{es:02d}] **{speaker}**: {body}"


def make_transcript_lines(count: int, speaker: str = "Alice", text_prefix: str = "Line") -> List[str]:
    """Generate `count` uniquely indexed transcript lines."""
    return [
        make_transcript_line(idx=i, speaker=speaker, text=f"{text_prefix} {i}.")
        for i in range(count)
    ]


def make_gemini_response(
    items: List[dict],
    prompt_tokens: int = 100,
    output_tokens: int = 50,
    raw_text: Optional[str] = None,
    include_candidates: bool = True,
) -> FakeHTTPResponse:
    """Build a FakeHTTPResponse matching the Gemini generateContent JSON schema."""
    payload = {
        "usageMetadata": {
            "promptTokenCount": prompt_tokens,
            "candidatesTokenCount": output_tokens,
        }
    }
    if include_candidates:
        text_content = json.dumps({"lines": items}) if raw_text is None else raw_text
        payload["candidates"] = [
            {"content": {"parts": [{"text": text_content}]}}
        ]
    else:
        payload["candidates"] = []
    return FakeHTTPResponse(payload, status=200)


def make_http_error(
    code: int,
    url: str = "https://generativelanguage.googleapis.com/test",
    body: str = "error",
    headers: Optional[dict] = None,
) -> urllib.error.HTTPError:
    """Build a urllib.error.HTTPError with optional headers (e.g. Retry-After)."""
    hdrs = headers or {}
    return urllib.error.HTTPError(
        url=url,
        code=code,
        msg=f"HTTP {code}",
        hdrs=hdrs,
        fp=io.BytesIO(body.encode("utf-8")),
    )


def unit_vector(values: Iterable[float]) -> np.ndarray:
    """Return a float32 L2-normalized numpy vector."""
    arr = np.asarray(list(values), dtype=np.float32)
    norm = np.linalg.norm(arr)
    assert norm > 0, "unit_vector requires a non-zero input"
    return arr / norm
