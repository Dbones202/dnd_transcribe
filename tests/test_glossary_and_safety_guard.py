"""Offline tests for campaign glossary loading, paid-API safety guard, and cancellation."""
import json
import threading
import urllib.request

import dnd_transcribe
from conftest import FakeHTTPResponse, make_gemini_response, make_transcript_lines


# ---------------------------------------------------------------------------
# Glossary loading (_load_campaign_glossary)
# ---------------------------------------------------------------------------

def test_glossary_priority_explicit_over_env_and_defaults(monkeypatch, tmp_path):
    explicit = tmp_path / "explicit.md"
    env_file = tmp_path / "env_glossary.md"
    default_txt = tmp_path / "glossary.txt"
    default_md = tmp_path / "glossary.md"

    explicit.write_text("ExplicitTerm: Zarnak", encoding="utf-8")
    env_file.write_text("EnvTerm: Valoria", encoding="utf-8")
    default_txt.write_text("DefaultTxt: Kael", encoding="utf-8")
    default_md.write_text("DefaultMd: Lyra", encoding="utf-8")

    monkeypatch.setenv("DND_GLOSSARY_PATH", str(env_file))

    assert dnd_transcribe._load_campaign_glossary(str(explicit)) == "ExplicitTerm: Zarnak"
    assert dnd_transcribe._load_campaign_glossary(None) == "EnvTerm: Valoria"

    monkeypatch.delenv("DND_GLOSSARY_PATH", raising=False)
    assert dnd_transcribe._load_campaign_glossary(None) == "DefaultTxt: Kael"


def test_glossary_missing_or_empty_returns_empty(tmp_path):
    assert dnd_transcribe._load_campaign_glossary(None) == ""
    empty_file = tmp_path / "empty.md"
    empty_file.write_text("   \n\t  ", encoding="utf-8")
    assert dnd_transcribe._load_campaign_glossary(str(empty_file)) == ""


def test_glossary_injected_into_gemini_and_lmstudio_prompts(monkeypatch, tmp_path):
    glossary_file = tmp_path / "camp_glossary.md"
    glossary_file.write_text("Neverwinter, Drizzt, Vecna", encoding="utf-8")
    lines = make_transcript_lines(2, speaker="Alice", text_prefix="Check")

    captured_gemini_sys = []

    def fake_gemini_urlopen(req, timeout=None):
        body = json.loads(req.data.decode("utf-8"))
        captured_gemini_sys.append(body["systemInstruction"]["parts"][0]["text"])
        return make_gemini_response(
            [{"id": 0, "text": "Check 0."}, {"id": 1, "text": "Check 1."}]
        )

    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key")
    monkeypatch.setattr(urllib.request, "urlopen", fake_gemini_urlopen)

    _, g_stats = dnd_transcribe.refine_transcript_with_llm(
        lines,
        provider="gemini",
        glossary_path=str(glossary_file),
        allow_paid_api=True,
        gemini_model="gemini-test",
    )
    assert g_stats["glossary_loaded"] is True
    assert captured_gemini_sys and "Neverwinter, Drizzt, Vecna" in captured_gemini_sys[0]

    captured_lm_sys = []

    def fake_lm_urlopen(req, timeout=None):
        if req.full_url.endswith("/models"):
            return FakeHTTPResponse({"data": [{"id": "local-gemma"}]}, status=200)
        body = json.loads(req.data.decode("utf-8"))
        captured_lm_sys.append(body["messages"][0]["content"])
        return FakeHTTPResponse(
            {"choices": [{"message": {"content": "\n".join(lines)}}]},
            status=200,
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_lm_urlopen)

    _, l_stats = dnd_transcribe.refine_transcript_with_llm(
        lines,
        api_url="http://localhost:1234/v1",
        provider="lmstudio",
        glossary_path=str(glossary_file),
    )
    assert l_stats["glossary_loaded"] is True
    assert captured_lm_sys and "Neverwinter, Drizzt, Vecna" in captured_lm_sys[0]


# ---------------------------------------------------------------------------
# Paid-API Safety Guard (_authorize_paid_gemini & refine_transcript_with_llm)
# ---------------------------------------------------------------------------

def test_default_provider_is_lmstudio_even_when_gemini_key_present(monkeypatch):
    lines = make_transcript_lines(2, speaker="Alice")
    called_urls = []

    def fake_urlopen(req, timeout=None):
        called_urls.append(req.full_url)
        if req.full_url.endswith("/models"):
            return FakeHTTPResponse({"data": [{"id": "local-llama"}]}, status=200)
        return FakeHTTPResponse(
            {"choices": [{"message": {"content": "\n".join(lines)}}]},
            status=200,
        )

    monkeypatch.setenv("GEMINI_API_KEY", "fake-secret-key")
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    _, stats = dnd_transcribe.refine_transcript_with_llm(lines)
    assert stats["provider"].startswith("lmstudio")
    assert all("generativelanguage.googleapis.com" not in u for u in called_urls)


def test_gemini_blocked_non_interactively_without_opt_in(monkeypatch):
    lines = make_transcript_lines(3, speaker="Alice")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    monkeypatch.setattr(dnd_transcribe.sys.stdin, "isatty", lambda: False)

    out, stats = dnd_transcribe.refine_transcript_with_llm(
        lines, provider="gemini", allow_paid_api=False
    )
    # Network guard guarantees zero HTTP calls occurred.
    assert out == lines
    assert stats["skipped_reason"] == "paid_api_guard"
    assert stats["completed"] == 0


def test_gemini_dry_run_makes_zero_http_calls_and_estimates_tokens():
    lines = make_transcript_lines(5, speaker="Alice", text_prefix="Attack roll")
    out, stats = dnd_transcribe.refine_transcript_with_llm(
        lines, provider="gemini", dry_run=True
    )
    assert out == lines
    assert stats["dry_run"] is True
    assert stats["estimated_prompt_tokens"] > 0
    assert stats["completed"] == 0


def test_gemini_authorized_via_allow_paid_api_flag(monkeypatch):
    lines = make_transcript_lines(2, speaker="Alice", text_prefix="Old")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout=None: make_gemini_response(
            [{"id": 0, "text": "New 0."}, {"id": 1, "text": "New 1."}]
        ),
    )

    out, stats = dnd_transcribe.refine_transcript_with_llm(
        lines, provider="gemini", allow_paid_api=True, gemini_model="gemini-test"
    )
    assert stats["completed"] == 1
    assert out[0].endswith("New 0.")
    assert out[1].endswith("New 1.")


def test_gemini_authorized_via_env_var(monkeypatch):
    lines = make_transcript_lines(1, speaker="Alice", text_prefix="Old")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    monkeypatch.setenv("DND_ALLOW_PAID_API", "1")
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout=None: make_gemini_response([{"id": 0, "text": "Approved."}]),
    )

    out, stats = dnd_transcribe.refine_transcript_with_llm(lines, provider="gemini")
    assert stats["completed"] == 1
    assert out[0].endswith("Approved.")


def test_gemini_confirm_paid_callback(monkeypatch):
    lines = make_transcript_lines(2, speaker="Alice")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")

    # Declined -> zero HTTP calls (network guard active)
    out_declined, stats_declined = dnd_transcribe.refine_transcript_with_llm(
        lines,
        provider="gemini",
        allow_paid_api=False,
        confirm_paid_cb=lambda model, n_lines, n_batches, est: False,
    )
    assert out_declined == lines
    assert stats_declined["skipped_reason"] == "user_declined"

    # Approved -> invokes mocked Gemini
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout=None: make_gemini_response(
            [{"id": 0, "text": "Yes 0."}, {"id": 1, "text": "Yes 1."}]
        ),
    )
    out_ok, stats_ok = dnd_transcribe.refine_transcript_with_llm(
        lines,
        provider="gemini",
        allow_paid_api=False,
        confirm_paid_cb=lambda model, n_lines, n_batches, est: True,
    )
    assert stats_ok["completed"] == 1
    assert out_ok[0].endswith("Yes 0.")


def test_auto_provider_prefers_lmstudio_when_online(monkeypatch):
    lines = make_transcript_lines(2, speaker="Alice")
    called_urls = []

    def fake_urlopen(req, timeout=None):
        called_urls.append(req.full_url)
        if req.full_url.endswith("/models"):
            return FakeHTTPResponse({"data": [{"id": "local-qwen"}]}, status=200)
        return FakeHTTPResponse(
            {"choices": [{"message": {"content": "\n".join(lines)}}]},
            status=200,
        )

    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    _, stats = dnd_transcribe.refine_transcript_with_llm(
        lines, provider="auto", allow_paid_api=True
    )
    assert stats["provider"] == "lmstudio (local-qwen)"
    assert all("generativelanguage.googleapis.com" not in u for u in called_urls)


def test_auto_provider_offline_lmstudio_enforces_paid_api_guard(monkeypatch):
    lines = make_transcript_lines(2, speaker="Alice")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    monkeypatch.setattr(dnd_transcribe.sys.stdin, "isatty", lambda: False)

    def offline_urlopen(req, timeout=None):
        if "localhost" in req.full_url:
            raise ConnectionRefusedError("LM Studio offline")
        raise AssertionError(f"Should NOT reach paid endpoint: {req.full_url}")

    monkeypatch.setattr(urllib.request, "urlopen", offline_urlopen)

    out, stats = dnd_transcribe.refine_transcript_with_llm(
        lines, provider="auto", allow_paid_api=False
    )
    assert out == lines
    assert stats["skipped_reason"] == "paid_api_guard"


def test_gemini_missing_api_key_skips_cleanly():
    lines = make_transcript_lines(2, speaker="Alice")
    out, stats = dnd_transcribe.refine_transcript_with_llm(
        lines, provider="gemini", allow_paid_api=True
    )
    assert out == lines
    assert stats["skipped_reason"] == "missing_api_key"
    assert stats["completed"] == 0


# ---------------------------------------------------------------------------
# Cancellation during LLM refinement
# ---------------------------------------------------------------------------

def test_cancellation_stops_gemini_before_starting():
    lines = make_transcript_lines(4, speaker="Alice")
    token = threading.Event()
    token.set()

    out, stats = dnd_transcribe._refine_with_gemini(
        lines, api_key="fake-key", cancellation_token=token, batch_size=2, concurrency=2
    )
    assert out == lines
    assert stats["cancelled"] is True
    assert stats["completed"] == 0


def test_cancellation_stops_lmstudio_mid_run_and_preserves_raw(monkeypatch):
    lines = make_transcript_lines(6, speaker="Alice", text_prefix="Raw")
    token = threading.Event()
    batches_called = 0

    def fake_urlopen(req, timeout=None):
        if req.full_url.endswith("/models"):
            return FakeHTTPResponse({"data": [{"id": "local-model"}]}, status=200)
        raise AssertionError("Should use monkeypatched _process_chunk_adaptive")

    def fake_chunk(chunk, endpoint, system_prompt, batch_label):
        nonlocal batches_called
        batches_called += 1
        token.set()  # Cancel after batch 1 completes
        return [ln.replace("Raw", "Refined") for ln in chunk], 1, 0

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(dnd_transcribe, "_process_chunk_adaptive", fake_chunk)

    out, stats = dnd_transcribe.refine_transcript_with_llm(
        lines, provider="lmstudio", batch_size=2, cancellation_token=token
    )
    assert batches_called == 1
    assert stats["cancelled"] is True
    assert out[:2] == [ln.replace("Raw", "Refined") for ln in lines[:2]]
    assert out[2:] == lines[2:]


# ---------------------------------------------------------------------------
# P2: Env parsing edge cases & missing explicit glossary warning
# ---------------------------------------------------------------------------

def test_p2_empty_gemini_batch_size_env_does_not_crash_lmstudio(monkeypatch):
    lines = make_transcript_lines(2, speaker="Alice")
    monkeypatch.setenv("GEMINI_BATCH_SIZE", "")
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout=None: (_ for _ in ()).throw(ConnectionRefusedError("offline")),
    )

    out, stats = dnd_transcribe.refine_transcript_with_llm(lines, provider="lmstudio")
    assert out == lines
    assert stats["skipped_reason"] == "lmstudio_unavailable"


def test_p2_batch_size_zero_does_not_raise_zero_division(monkeypatch):
    lines = make_transcript_lines(2, speaker="Alice")
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout=None: (_ for _ in ()).throw(ConnectionRefusedError("offline")),
    )

    out, stats = dnd_transcribe.refine_transcript_with_llm(lines, provider="lmstudio", batch_size=0)
    assert out == lines
    assert stats["total"] == 1
    assert stats["skipped_reason"] == "lmstudio_unavailable"


def test_p2_missing_explicit_glossary_logs_warning(tmp_path, capsys):
    missing = str(tmp_path / "does_not_exist.md")
    res = dnd_transcribe._load_campaign_glossary(missing)
    assert res == ""
    captured = capsys.readouterr()
    assert "Warning" in captured.out
    assert "does_not_exist.md" in captured.out
