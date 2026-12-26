"""Offline P0-1 regression tests for no-op overwrite protection and atomic writes."""
import json
import os
import re
import threading
import types
import urllib.error
import urllib.request

import numpy as np
import pytest

import dnd_transcribe
import main as tb_main
from conftest import FakeHTTPResponse, make_gemini_response, unit_vector


SENTINEL = "DO NOT OVERWRITE"


def _seed_transcript_and_outputs(tmp_path, stem="ep99"):
    raw_md = tmp_path / f"{stem}_session_log_raw.md"
    raw_md.write_text(
        "# D&D Session Transcript (Raw)\n\n"
        "[00:00:00 - 00:00:04] **Alice**: Raw line zero.\n"
        "[00:00:05 - 00:00:09] **Bob**: Raw line one.\n",
        encoding="utf-8",
    )
    refined_md = tmp_path / f"{stem}_session_log_refined.md"
    diff_md = tmp_path / f"{stem}_ai_diff.md"
    refined_md.write_text(SENTINEL, encoding="utf-8")
    diff_md.write_text(SENTINEL, encoding="utf-8")
    return raw_md, refined_md, diff_md


# ---------------------------------------------------------------------------
# Real refine_existing_transcript() across all 5 no-op cases
# ---------------------------------------------------------------------------

def test_p0_1_refine_existing_gemini_dry_run_no_overwrite(tmp_path):
    raw_md, refined_md, diff_md = _seed_transcript_and_outputs(tmp_path)

    res = dnd_transcribe.refine_existing_transcript(
        md_path=str(raw_md), provider="gemini", dry_run=True
    )

    assert refined_md.read_text(encoding="utf-8") == SENTINEL
    assert diff_md.read_text(encoding="utf-8") == SENTINEL
    assert res["refined_path"] is None
    assert res["diff_path"] is None
    assert res["dry_run"] is True
    assert res["cancelled"] is False
    assert res["skipped_reason"] is None


def test_p0_1_refine_existing_gemini_paid_guard_no_overwrite(monkeypatch, tmp_path):
    raw_md, refined_md, diff_md = _seed_transcript_and_outputs(tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    monkeypatch.setattr(dnd_transcribe.sys.stdin, "isatty", lambda: False)

    res = dnd_transcribe.refine_existing_transcript(
        md_path=str(raw_md), provider="gemini", allow_paid_api=False
    )

    assert refined_md.read_text(encoding="utf-8") == SENTINEL
    assert diff_md.read_text(encoding="utf-8") == SENTINEL
    assert res["refined_path"] is None
    assert res["diff_path"] is None
    assert res["dry_run"] is False
    assert res["cancelled"] is False
    assert res["skipped_reason"] == "paid_api_guard"


def test_p0_1_refine_existing_lmstudio_offline_no_overwrite(monkeypatch, tmp_path):
    raw_md, refined_md, diff_md = _seed_transcript_and_outputs(tmp_path)
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout=None: (_ for _ in ()).throw(ConnectionRefusedError("offline")),
    )

    res = dnd_transcribe.refine_existing_transcript(
        md_path=str(raw_md), provider="lmstudio"
    )

    assert refined_md.read_text(encoding="utf-8") == SENTINEL
    assert diff_md.read_text(encoding="utf-8") == SENTINEL
    assert res["refined_path"] is None
    assert res["diff_path"] is None
    assert res["dry_run"] is False
    assert res["cancelled"] is False
    assert res["skipped_reason"] == "lmstudio_unavailable"


def test_p0_1_refine_existing_lmstudio_dry_run_no_overwrite(tmp_path):
    raw_md, refined_md, diff_md = _seed_transcript_and_outputs(tmp_path)

    res = dnd_transcribe.refine_existing_transcript(
        md_path=str(raw_md), provider="lmstudio", dry_run=True
    )

    assert refined_md.read_text(encoding="utf-8") == SENTINEL
    assert diff_md.read_text(encoding="utf-8") == SENTINEL
    assert res["refined_path"] is None
    assert res["diff_path"] is None
    assert res["dry_run"] is True
    assert res["cancelled"] is False
    assert res["skipped_reason"] is None


def test_p0_1_refine_existing_cancelled_before_and_mid_no_overwrite(monkeypatch, tmp_path):
    raw_md, refined_md, diff_md = _seed_transcript_and_outputs(tmp_path)

    # 1. Pre-cancelled (Gemini)
    pre_tok = threading.Event()
    pre_tok.set()
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    res_pre = dnd_transcribe.refine_existing_transcript(
        md_path=str(raw_md),
        provider="gemini",
        allow_paid_api=True,
        cancellation_token=pre_tok,
    )
    assert refined_md.read_text(encoding="utf-8") == SENTINEL
    assert diff_md.read_text(encoding="utf-8") == SENTINEL
    assert res_pre["refined_path"] is None
    assert res_pre["diff_path"] is None
    assert res_pre["cancelled"] is True
    assert res_pre["dry_run"] is False

    # 2. Cancelled mid-refinement (LM Studio cancels after batch 1)
    mid_tok = threading.Event()

    def fake_urlopen(req, timeout=None):
        if req.full_url.endswith("/models"):
            return FakeHTTPResponse({"data": [{"id": "local-model"}]}, status=200)
        raise AssertionError("Should use monkeypatched _process_chunk_adaptive")

    def fake_chunk(chunk, endpoint, system_prompt, batch_label):
        mid_tok.set()
        return [ln.replace("Raw", "Refined") for ln in chunk], 1, 0

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(dnd_transcribe, "_process_chunk_adaptive", fake_chunk)

    res_mid = dnd_transcribe.refine_existing_transcript(
        md_path=str(raw_md),
        provider="lmstudio",
        batch_size=1,
        cancellation_token=mid_tok,
    )
    assert refined_md.read_text(encoding="utf-8") == SENTINEL
    assert diff_md.read_text(encoding="utf-8") == SENTINEL
    assert res_mid["refined_path"] is None
    assert res_mid["diff_path"] is None
    assert res_mid["cancelled"] is True
    assert res_mid["dry_run"] is False


def test_p0_1_refine_existing_input_is_refined_file_never_overwrites(monkeypatch, tmp_path):
    source_md = tmp_path / "ep77_session_log_refined.md"
    original_content = (
        "# Already Refined\n\n"
        "[00:00:00 - 00:00:04] **Alice**: Keep me intact.\n"
    )
    source_md.write_text(original_content, encoding="utf-8")

    # Dry run leaves source completely untouched
    dry_res = dnd_transcribe.refine_existing_transcript(
        md_path=str(source_md), provider="gemini", dry_run=True
    )
    assert dry_res["refined_path"] is None
    assert source_md.read_text(encoding="utf-8") == original_content

    # Successful mocked refinement writes *_session_log_re_refined.md, NOT source_md
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout=None: make_gemini_response(
            [{"id": 0, "text": "Newly re-refined."}]
        ),
    )
    ok_res = dnd_transcribe.refine_existing_transcript(
        md_path=str(source_md),
        provider="gemini",
        allow_paid_api=True,
        gemini_model="gemini-test",
    )
    assert source_md.read_text(encoding="utf-8") == original_content
    assert ok_res["refined_path"] is not None
    assert ok_res["refined_path"].endswith("ep77_session_log_re_refined.md")
    re_refined_text = (tmp_path / "ep77_session_log_re_refined.md").read_text(encoding="utf-8")
    assert "Newly re-refined." in re_refined_text


# ---------------------------------------------------------------------------
# Mocked run_dnd_session() overwrite protection
# ---------------------------------------------------------------------------

def _install_minimal_session_mocks(monkeypatch, tmp_path):
    audio_file = tmp_path / "ep55.wav"
    audio_file.write_bytes(b"RIFFfake")
    fake_audio = np.zeros(16000 * 4, dtype=np.float32)

    monkeypatch.setattr(dnd_transcribe, "configure_cudnn_safely", lambda **k: (True, "mock ok"))
    monkeypatch.setattr(dnd_transcribe, "load_and_normalize_audio", lambda *a, **k: fake_audio)

    class FakeASRModel:
        def transcribe(self, audio, batch_size=None, language="en"):
            return {
                "language": "en",
                "segments": [
                    {"start": 0.0, "end": 2.0, "text": "Raw spoken one."},
                    {"start": 2.0, "end": 4.0, "text": "Raw spoken two."},
                ],
            }

    class FakeDiarizer:
        def __init__(self, token=None, device="cpu"):
            self.model = types.SimpleNamespace(segmentation_batch_size=1, embedding_batch_size=1)

        def __call__(self, audio, **kwargs):
            return ([], {"SPEAKER_00": unit_vector([1.0, 0.0])})

    monkeypatch.setattr(dnd_transcribe.whisperx, "load_model", lambda *a, **k: FakeASRModel())
    monkeypatch.setattr(dnd_transcribe.whisperx, "load_align_model", lambda **k: (object(), {}))
    monkeypatch.setattr(
        dnd_transcribe.whisperx, "align", lambda segs, *a, **k: {"segments": list(segs)}
    )
    monkeypatch.setattr(dnd_transcribe.whisperx.diarize, "DiarizationPipeline", FakeDiarizer)
    monkeypatch.setattr(
        dnd_transcribe.whisperx,
        "assign_word_speakers",
        lambda diar_segs, res: {
            "segments": [
                {"start": 0.0, "end": 2.0, "speaker": "SPEAKER_00", "text": "Raw spoken one."},
                {"start": 2.0, "end": 4.0, "speaker": "SPEAKER_00", "text": "Raw spoken two."},
            ]
        },
    )

    out_dir = tmp_path / "out"
    out_dir.mkdir(exist_ok=True)
    refined_md = out_dir / "ep55_session_log_refined.md"
    diff_md = out_dir / "ep55_ai_diff.md"
    session_md = out_dir / "ep55_session_log.md"
    refined_md.write_text(SENTINEL, encoding="utf-8")
    diff_md.write_text(SENTINEL, encoding="utf-8")
    return audio_file, out_dir, refined_md, diff_md, session_md


@pytest.mark.parametrize("case", ["dry_run", "paid_api_guard", "mid_llm_cancel"])
def test_p0_1_run_dnd_session_preserves_existing_refined_and_diff(monkeypatch, tmp_path, case):
    audio_file, out_dir, refined_md, diff_md, session_md = _install_minimal_session_mocks(monkeypatch, tmp_path)
    progress_events = []
    token = threading.Event()

    kwargs = {
        "audio_path": str(audio_file),
        "skip_llm": False,
        "device_diarize": "cpu",
        "output_dir": str(out_dir),
        "provider": "gemini",
        "speaker_identify_cb": lambda **k: "",
        "progress_cb": lambda ph, pct, msg: progress_events.append((ph, pct, msg)),
        "cancellation_token": token,
    }

    if case == "dry_run":
        kwargs["dry_run_llm"] = True
    elif case == "paid_api_guard":
        monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
        monkeypatch.setattr(dnd_transcribe.sys.stdin, "isatty", lambda: False)
        kwargs["allow_paid_api"] = False
    elif case == "mid_llm_cancel":
        monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
        kwargs["allow_paid_api"] = True
        kwargs["gemini_batch_size"] = 1
        kwargs["gemini_concurrency"] = 1

        def cancel_during_gemini(req, timeout=None):
            token.set()
            return make_gemini_response([{"id": 0, "text": "Should not be saved."}])

        monkeypatch.setattr(urllib.request, "urlopen", cancel_during_gemini)

    res = dnd_transcribe.run_dnd_session(**kwargs)

    assert refined_md.read_text(encoding="utf-8") == SENTINEL
    assert diff_md.read_text(encoding="utf-8") == SENTINEL
    assert res.get("refined_path") is None
    assert res.get("diff_path") is None

    session_text = session_md.read_text(encoding="utf-8")
    assert "Raw spoken one." in session_text
    assert "Should not be saved." not in session_text

    if case == "dry_run":
        assert res["dry_run"] is True
        assert res["cancelled"] is False
    elif case == "paid_api_guard":
        assert res["skipped_reason"] == "paid_api_guard"
        assert res["cancelled"] is False
    elif case == "mid_llm_cancel":
        assert res["cancelled"] is True
        assert not any(ph == "Complete" and pct == 100.0 for ph, pct, _ in progress_events)


# ---------------------------------------------------------------------------
# main.refine_transcript consumer on dry_run / skipped_reason / cancelled
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "case,engine_res,expected_status,expected_flag",
    [
        (
            "dry_run",
            {
                "refined_path": None,
                "diff_path": None,
                "dry_run": True,
                "cancelled": False,
                "skipped_reason": None,
                "provider": "gemini (gemini-test)",
                "stats": {"dry_run": True, "estimated_prompt_tokens": 321},
            },
            "completed",
            ("dry_run", True),
        ),
        (
            "skipped_reason",
            {
                "refined_path": None,
                "diff_path": None,
                "dry_run": False,
                "cancelled": False,
                "skipped_reason": "paid_api_guard",
                "provider": "gemini (gemini-test)",
                "stats": {"skipped_reason": "paid_api_guard"},
            },
            "completed",
            ("skipped_reason", "paid_api_guard"),
        ),
        (
            "cancelled",
            {
                "refined_path": None,
                "diff_path": None,
                "dry_run": False,
                "cancelled": True,
                "skipped_reason": None,
                "provider": "lmstudio",
                "stats": {"cancelled": True},
            },
            "cancelled",
            ("status", "cancelled"),
        ),
    ],
)
def test_p0_1_main_refine_transcript_accurate_status_never_transcript_refined(
    monkeypatch, tmp_path, capsys, case, engine_res, expected_status, expected_flag
):
    md_file = tmp_path / "ep_raw.md"
    md_file.write_text("[00:00:00 - 00:00:04] **Alice**: Hello.\n", encoding="utf-8")
    monkeypatch.setattr(dnd_transcribe, "refine_existing_transcript", lambda **kw: engine_res)

    tb_main.refine_transcript({"transcript_path": str(md_file), "provider": "gemini"})

    events = [json.loads(ln) for ln in capsys.readouterr().out.strip().splitlines() if ln.strip()]
    statuses = [e for e in events if e["type"] == "status"]
    results = [e for e in events if e["type"] == "result"]
    assert statuses, f"No status events emitted for {case}"
    assert results, f"No result events emitted for {case}"

    final_status = statuses[-1]
    assert final_status["status"] == expected_status
    assert final_status["message"] != "Transcript refined"
    assert results[0]["data"][expected_flag[0]] == expected_flag[1]


# ---------------------------------------------------------------------------
# R2-4: Partial refinement non-clobber & P2 case-insensitive / WinError 5
# ---------------------------------------------------------------------------

def test_r2_4_refine_existing_partial_preserves_complete_refined_and_diff(monkeypatch, tmp_path):
    raw_md = tmp_path / "session_session_log_raw.md"
    raw_md.write_text(
        "# D&D Session Transcript (Raw)\n\n"
        "[00:00:00 - 00:00:04] **Alice**: Raw line zero.\n"
        "[00:00:05 - 00:00:09] **Bob**: Raw line one.\n",
        encoding="utf-8",
    )
    refined_md = tmp_path / "session_session_log_refined.md"
    diff_md = tmp_path / "session_ai_diff.md"
    refined_md.write_text("EXISTING COMPLETE REFINED", encoding="utf-8")
    diff_md.write_text("EXISTING COMPLETE DIFF", encoding="utf-8")

    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")

    def fake_gemini(formatted_lines, api_key, **kwargs):
        return (
            [formatted_lines[0].replace("Raw line zero.", "Partial refined zero."), formatted_lines[1]],
            {
                "provider": "gemini (gemini-test)",
                "total": 2,
                "completed": 1,
                "failed": 1,
                "prompt_tokens": 20,
                "output_tokens": 10,
                "thoughts_tokens": 0,
                "glossary_loaded": False,
                "partial": True,
                "abort_reason": "rate_limit_exhausted",
            },
        )

    monkeypatch.setattr(dnd_transcribe, "_refine_with_gemini", fake_gemini)

    res = dnd_transcribe.refine_existing_transcript(
        md_path=str(raw_md), provider="gemini", allow_paid_api=True, gemini_model="gemini-test"
    )

    # Existing complete files are 100% preserved
    assert refined_md.read_text(encoding="utf-8") == "EXISTING COMPLETE REFINED"
    assert diff_md.read_text(encoding="utf-8") == "EXISTING COMPLETE DIFF"

    # Partial files are written
    partial_refined = tmp_path / "session_session_log_refined_partial.md"
    partial_diff = tmp_path / "session_ai_diff_partial.md"
    assert partial_refined.exists()
    assert partial_diff.exists()
    assert "Partial refined zero." in partial_refined.read_text(encoding="utf-8")
    assert "rate_limit_exhausted" in partial_diff.read_text(encoding="utf-8") or "Partial" in partial_diff.read_text(encoding="utf-8")

    assert res["partial"] is True
    assert res["abort_reason"] == "rate_limit_exhausted"
    assert res["refined_path"] is not None
    assert res["refined_path"].endswith("session_session_log_refined_partial.md")
    assert res["diff_path"] is not None
    assert res["diff_path"].endswith("session_ai_diff_partial.md")


def test_r2_4_run_dnd_session_partial_preserves_complete_files_and_keeps_raw_session_log(monkeypatch, tmp_path):
    audio_file, out_dir, refined_md, diff_md, session_md = _install_minimal_session_mocks(monkeypatch, tmp_path)
    refined_md.write_text("EXISTING COMPLETE REFINED", encoding="utf-8")
    diff_md.write_text("EXISTING COMPLETE DIFF", encoding="utf-8")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")

    def fake_gemini(formatted_lines, api_key, **kwargs):
        return (
            [formatted_lines[0].replace("Raw spoken one.", "Partial spoken one."), formatted_lines[1]],
            {
                "provider": "gemini (gemini-test)",
                "total": 2,
                "completed": 1,
                "failed": 1,
                "prompt_tokens": 25,
                "output_tokens": 12,
                "thoughts_tokens": 0,
                "glossary_loaded": False,
                "partial": True,
                "abort_reason": "rate_limit_exhausted",
            },
        )

    monkeypatch.setattr(dnd_transcribe, "_refine_with_gemini", fake_gemini)

    res = dnd_transcribe.run_dnd_session(
        audio_path=str(audio_file),
        skip_llm=False,
        device_diarize="cpu",
        output_dir=str(out_dir),
        provider="gemini",
        allow_paid_api=True,
        speaker_identify_cb=lambda **k: "",
    )

    assert refined_md.read_text(encoding="utf-8") == "EXISTING COMPLETE REFINED"
    assert diff_md.read_text(encoding="utf-8") == "EXISTING COMPLETE DIFF"

    session_text = session_md.read_text(encoding="utf-8")
    assert "Raw spoken one." in session_text
    assert "Partial spoken one." not in session_text

    partial_refined = out_dir / "ep55_session_log_refined_partial.md"
    partial_diff = out_dir / "ep55_ai_diff_partial.md"
    assert partial_refined.exists()
    assert partial_diff.exists()
    assert "Partial spoken one." in partial_refined.read_text(encoding="utf-8")
    assert res["partial"] is True
    assert res["abort_reason"] == "rate_limit_exhausted"
    assert res["refined_path"].endswith("ep55_session_log_refined_partial.md")
    assert res["diff_path"].endswith("ep55_ai_diff_partial.md")


def test_p2_case_insensitive_uppercase_md_and_diff_protection(monkeypatch, tmp_path):
    source_md = tmp_path / "session_session_log_refined.MD"
    existing_diff = tmp_path / "session_ai_diff.md"
    original_src = (
        "# Already Refined\n\n"
        "[00:00:00 - 00:00:04] **Alice**: Keep uppercase MD intact.\n"
    )
    original_diff = "ORIGINAL DIFF SENTINEL"
    source_md.write_text(original_src, encoding="utf-8")
    existing_diff.write_text(original_diff, encoding="utf-8")

    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout=None: make_gemini_response([{"id": 0, "text": "Re-refined text."}]),
    )

    res = dnd_transcribe.refine_existing_transcript(
        md_path=str(source_md),
        provider="gemini",
        allow_paid_api=True,
        gemini_model="gemini-test",
    )

    assert source_md.read_text(encoding="utf-8") == original_src
    assert existing_diff.read_text(encoding="utf-8") == original_diff
    assert res["refined_path"].endswith("session_session_log_re_refined.md")
    assert res["diff_path"].endswith("session_ai_diff_re_refined.md")
    assert "Re-refined text." in (tmp_path / "session_session_log_re_refined.md").read_text(encoding="utf-8")
    assert (tmp_path / "session_ai_diff_re_refined.md").exists()


def test_p2_atomic_write_text_permission_error_falls_back_to_saved_path(monkeypatch, tmp_path):
    target = tmp_path / "locked_output.md"
    target.write_text("LOCKED ORIGINAL", encoding="utf-8")
    real_replace = os.replace
    target_attempts = 0

    def fake_replace(src, dst):
        nonlocal target_attempts
        if os.path.normcase(os.path.abspath(dst)) == os.path.normcase(os.path.abspath(str(target))):
            target_attempts += 1
            raise PermissionError(13, "Access denied")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", fake_replace)
    monkeypatch.setattr(dnd_transcribe.time, "sleep", lambda _: None)

    fallback_path = dnd_transcribe._atomic_write_text(str(target), "FALLBACK FULL CONTENT")

    assert target_attempts == 4  # initial + 3 retries
    assert target.read_text(encoding="utf-8") == "LOCKED ORIGINAL"
    assert fallback_path != str(target)
    assert re.match(r"^locked_output_saved_\d{8}_\d{6}(_\d+)?\.md$", os.path.basename(fallback_path))
    assert open(fallback_path, encoding="utf-8").read() == "FALLBACK FULL CONTENT"
    assert not list(tmp_path.glob(".tmp_*.tmp"))


# ---------------------------------------------------------------------------
# R3-1: LM Studio mid-run connection/HTTP/timeout failure abort & partial protection
# ---------------------------------------------------------------------------

def _make_lmstudio_response(lines):
    return FakeHTTPResponse(
        {"choices": [{"message": {"content": "\n".join(lines)}}]},
        status=200,
    )


def _extract_user_lines_from_request(req):
    body = json.loads(req.data.decode("utf-8"))
    user_msg = body["messages"][1]["content"]
    prefix = "Refine these transcript lines:\n\n"
    if user_msg.startswith(prefix):
        user_msg = user_msg[len(prefix):]
    return [ln for ln in user_msg.splitlines() if ln.strip()]


def test_r3_1_lmstudio_mid_run_connection_error_aborts_and_preserves_complete_files(monkeypatch, tmp_path):
    raw_lines = [
        f"[00:00:{i // 60:02d} - 00:00:{i // 60:02d}] **Alice**: Raw line {i}."
        for i in range(250)
    ]
    raw_md = tmp_path / "ep250_session_log_raw.md"
    raw_md.write_text("# D&D Session Transcript (Raw)\n\n" + "\n".join(raw_lines) + "\n", encoding="utf-8")
    refined_md = tmp_path / "ep250_session_log_refined.md"
    diff_md = tmp_path / "ep250_ai_diff.md"
    refined_md.write_text("EXISTING COMPLETE REFINED", encoding="utf-8")
    diff_md.write_text("EXISTING COMPLETE DIFF", encoding="utf-8")

    post_calls = []

    def fake_urlopen(req, timeout=None):
        if req.full_url.endswith("/models"):
            return FakeHTTPResponse({"data": [{"id": "local-gemma"}]}, status=200)
        post_calls.append(req.full_url)
        if len(post_calls) == 1:
            batch_lines = _extract_user_lines_from_request(req)
            return _make_lmstudio_response([ln.replace("Raw line", "Refined line") for ln in batch_lines])
        raise urllib.error.URLError(ConnectionRefusedError("server died"))

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    res = dnd_transcribe.refine_existing_transcript(
        md_path=str(raw_md),
        provider="lmstudio",
        batch_size=25,
    )

    assert len(post_calls) == 2
    assert res["stats"]["completed"] == 1
    assert res["stats"]["partial"] is True
    assert res["stats"]["abort_reason"] == "lmstudio_connection_error"
    assert res["partial"] is True
    assert res["abort_reason"] == "lmstudio_connection_error"
    assert refined_md.read_text(encoding="utf-8") == "EXISTING COMPLETE REFINED"
    assert diff_md.read_text(encoding="utf-8") == "EXISTING COMPLETE DIFF"
    partial_refined = tmp_path / "ep250_session_log_refined_partial.md"
    partial_diff = tmp_path / "ep250_ai_diff_partial.md"
    assert partial_refined.exists()
    assert partial_diff.exists()
    partial_text = partial_refined.read_text(encoding="utf-8")
    assert "Refined line 0." in partial_text
    assert "Raw line 25." in partial_text
    assert res["refined_path"].endswith("ep250_session_log_refined_partial.md")
    assert res["diff_path"].endswith("ep250_ai_diff_partial.md")

    # Verify run_dnd_session also preserves complete files and keeps session_log.md raw
    audio_file, out_dir, sess_refined, sess_diff, session_md = _install_minimal_session_mocks(monkeypatch, tmp_path)
    sess_refined.write_text("EXISTING COMPLETE REFINED", encoding="utf-8")
    sess_diff.write_text("EXISTING COMPLETE DIFF", encoding="utf-8")
    sess_posts = []

    def fake_session_urlopen(req, timeout=None):
        if req.full_url.endswith("/models"):
            return FakeHTTPResponse({"data": [{"id": "local-gemma"}]}, status=200)
        sess_posts.append(req.full_url)
        if len(sess_posts) == 1:
            batch_lines = _extract_user_lines_from_request(req)
            return _make_lmstudio_response([ln.replace("Raw spoken", "Refined spoken") for ln in batch_lines])
        raise ConnectionRefusedError("server died mid-session")

    monkeypatch.setattr(urllib.request, "urlopen", fake_session_urlopen)

    sess_res = dnd_transcribe.run_dnd_session(
        audio_path=str(audio_file),
        skip_llm=False,
        device_diarize="cpu",
        output_dir=str(out_dir),
        provider="lmstudio",
        batch_size=1,
        speaker_identify_cb=lambda **k: "",
    )

    assert len(sess_posts) == 2
    assert sess_refined.read_text(encoding="utf-8") == "EXISTING COMPLETE REFINED"
    assert sess_diff.read_text(encoding="utf-8") == "EXISTING COMPLETE DIFF"
    session_text = session_md.read_text(encoding="utf-8")
    assert "Raw spoken one." in session_text
    assert "Refined spoken one." not in session_text
    assert sess_res["partial"] is True
    assert sess_res["abort_reason"] == "lmstudio_connection_error"
    assert sess_res["refined_path"].endswith("ep55_session_log_refined_partial.md")
    assert sess_res["diff_path"].endswith("ep55_ai_diff_partial.md")


def test_r3_1_lmstudio_http_error_aborts_without_splitting(monkeypatch):
    lines = [f"[00:00:0{i % 10} - 00:00:0{i % 10}] **Alice**: Raw {i}." for i in range(50)]
    post_calls = []

    def fake_urlopen(req, timeout=None):
        if req.full_url.endswith("/models"):
            return FakeHTTPResponse({"data": [{"id": "local-gemma"}]}, status=200)
        post_calls.append(1)
        if len(post_calls) == 1:
            batch_lines = _extract_user_lines_from_request(req)
            return _make_lmstudio_response([ln.replace("Raw", "Refined") for ln in batch_lines])
        raise urllib.error.HTTPError(req.full_url, 500, "Internal Server Error", hdrs=None, fp=None)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    out, stats = dnd_transcribe.refine_transcript_with_llm(lines, provider="lmstudio", batch_size=25)

    assert len(post_calls) == 2
    assert stats["completed"] == 1
    assert stats["partial"] is True
    assert stats["abort_reason"] == "lmstudio_http_500"
    assert out[0].startswith("[00:00:00 - 00:00:00] **Alice**: Refined 0.")
    assert out[25] == lines[25]


def test_r3_1_lmstudio_timeout_splits_above_8_and_aborts_at_or_below_8(monkeypatch):
    # Case A: timeout on 12-line chunk splits into 6+6; first 6 still times out -> abort without running second 6
    lines_12 = [f"[00:00:00 - 00:00:01] **Alice**: Raw {i}." for i in range(12)]
    calls_a = []

    def fake_timeout_always(req, timeout=None):
        calls_a.append(len(_extract_user_lines_from_request(req)))
        raise TimeoutError("timed out")

    monkeypatch.setattr(urllib.request, "urlopen", fake_timeout_always)
    abort_state = {"reason": None}
    out_a, s_a, f_a = dnd_transcribe._process_chunk_adaptive(
        lines_12, "http://localhost:1234/v1/chat/completions", "sys", "1/1", abort_state=abort_state
    )
    assert calls_a == [12, 6]
    assert abort_state["reason"] == "lmstudio_timeout_exhausted"
    assert (s_a, f_a) == (0, 1)
    assert out_a == lines_12

    # Case B: timeout on 20-line chunk splits into 10+10 and both succeed
    lines_20 = [f"[00:00:00 - 00:00:01] **Alice**: Raw {i}." for i in range(20)]
    calls_b = []

    def fake_timeout_on_large(req, timeout=None):
        req_lines = _extract_user_lines_from_request(req)
        calls_b.append(len(req_lines))
        if len(req_lines) > 10:
            raise TimeoutError("timed out")
        return _make_lmstudio_response([ln.replace("Raw", "Refined") for ln in req_lines])

    monkeypatch.setattr(urllib.request, "urlopen", fake_timeout_on_large)
    abort_state_b = {"reason": None}
    out_b, s_b, f_b = dnd_transcribe._process_chunk_adaptive(
        lines_20, "http://localhost:1234/v1/chat/completions", "sys", "1/1", abort_state=abort_state_b
    )
    assert calls_b == [20, 10, 10]
    assert abort_state_b["reason"] is None
    assert (s_b, f_b) == (2, 0)
    assert all("Refined" in ln for ln in out_b)


def test_r3_1_lmstudio_content_mismatch_does_not_abort_run(monkeypatch):
    lines = [f"[00:00:00 - 00:00:01] **Alice**: Raw {i}." for i in range(8)]
    post_calls = []

    def fake_urlopen(req, timeout=None):
        if req.full_url.endswith("/models"):
            return FakeHTTPResponse({"data": [{"id": "local-gemma"}]}, status=200)
        post_calls.append(1)
        if len(post_calls) == 1:
            return _make_lmstudio_response(["only one line"])
        batch_lines = _extract_user_lines_from_request(req)
        return _make_lmstudio_response([ln.replace("Raw", "Refined") for ln in batch_lines])

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    out, stats = dnd_transcribe.refine_transcript_with_llm(lines, provider="lmstudio", batch_size=4)

    assert len(post_calls) == 2
    assert stats["completed"] == 1
    assert stats["failed"] == 1
    assert not stats.get("partial")
    assert stats.get("abort_reason") is None
    assert out[:4] == lines[:4]
    assert all("Refined" in ln for ln in out[4:])


# ---------------------------------------------------------------------------
# R3-2: Cancel during speaker ID must preserve existing raw and session logs
# ---------------------------------------------------------------------------

def test_r3_2_cancel_during_speaker_id_preserves_existing_raw_and_session_log(monkeypatch, tmp_path):
    audio_file = tmp_path / "ep77.wav"
    audio_file.write_bytes(b"RIFFfake")
    fake_audio = np.zeros(16000 * 6, dtype=np.float32)

    monkeypatch.setattr(dnd_transcribe, "configure_cudnn_safely", lambda **k: (True, "mock ok"))
    monkeypatch.setattr(dnd_transcribe, "load_and_normalize_audio", lambda *a, **k: fake_audio)

    class FakeASRModel:
        def transcribe(self, audio, batch_size=None, language="en"):
            return {
                "language": "en",
                "segments": [
                    {"start": 0.0, "end": 2.0, "text": "Speaker zero line."},
                    {"start": 2.0, "end": 4.0, "text": "Speaker one line."},
                ],
            }

    class FakeDiarizer:
        def __init__(self, token=None, device="cpu"):
            self.model = types.SimpleNamespace(segmentation_batch_size=1, embedding_batch_size=1)

        def __call__(self, audio, **kwargs):
            return ([], {"SPEAKER_00": unit_vector([1.0, 0.0]), "SPEAKER_01": unit_vector([0.0, 1.0])})

    monkeypatch.setattr(dnd_transcribe.whisperx, "load_model", lambda *a, **k: FakeASRModel())
    monkeypatch.setattr(dnd_transcribe.whisperx, "load_align_model", lambda **k: (object(), {}))
    monkeypatch.setattr(dnd_transcribe.whisperx, "align", lambda segs, *a, **k: {"segments": list(segs)})
    monkeypatch.setattr(dnd_transcribe.whisperx.diarize, "DiarizationPipeline", FakeDiarizer)
    monkeypatch.setattr(
        dnd_transcribe.whisperx,
        "assign_word_speakers",
        lambda diar_segs, res: {
            "segments": [
                {"start": 0.0, "end": 2.0, "speaker": "SPEAKER_00", "text": "Speaker zero line."},
                {"start": 2.0, "end": 4.0, "speaker": "SPEAKER_01", "text": "Speaker one line."},
            ]
        },
    )
    monkeypatch.chdir(tmp_path)

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    raw_md = out_dir / "ep77_session_log_raw.md"
    session_md = out_dir / "ep77_session_log.md"
    prev_content = "**Shaun**: Previous labelled transcript"
    raw_md.write_text(prev_content, encoding="utf-8")
    session_md.write_text(prev_content, encoding="utf-8")

    token = threading.Event()
    prompted = []

    def fake_speaker_cb(**kwargs):
        tag = kwargs["spk_tag"]
        prompted.append(tag)
        if tag == "SPEAKER_00":
            return "Alice"
        token.set()
        return "Bob"

    res = dnd_transcribe.run_dnd_session(
        audio_path=str(audio_file),
        skip_llm=False,
        device_diarize="cpu",
        output_dir=str(out_dir),
        cancellation_token=token,
        speaker_identify_cb=fake_speaker_cb,
    )

    assert prompted == ["SPEAKER_00", "SPEAKER_01"]
    assert raw_md.read_text(encoding="utf-8") == prev_content
    assert session_md.read_text(encoding="utf-8") == prev_content

    ckpt_md = out_dir / "ep77_session_log_checkpoint.md"
    assert ckpt_md.exists()
    ckpt_text = ckpt_md.read_text(encoding="utf-8")
    assert "**Alice**:" in ckpt_text
    assert "**Bob**:" not in ckpt_text
    assert not (tmp_path / "voice_library" / "Bob.npy").exists()

    assert res["cancelled"] is True
    assert res["raw_path"] is None
    assert res["standard_path"] is None
    assert os.path.abspath(res["checkpoint_path"]) == os.path.abspath(str(ckpt_md))


# ---------------------------------------------------------------------------
# R4-1: Cancel during final LM Studio batch must set stats['cancelled']
#       and preserve existing complete refined/diff files
# ---------------------------------------------------------------------------

def test_r4_1_lmstudio_cancel_during_final_batch_mismatch_preserves_files(monkeypatch, tmp_path):
    raw_lines = [
        f"[00:00:{i:02d} - 00:00:{i + 1:02d}] **Alice**: Raw line {i}."
        for i in range(20)
    ]
    raw_md = tmp_path / "ep_r4m_session_log_raw.md"
    raw_md.write_text("# D&D Session Transcript (Raw)\n\n" + "\n".join(raw_lines) + "\n", encoding="utf-8")
    refined_md = tmp_path / "ep_r4m_session_log_refined.md"
    diff_md = tmp_path / "ep_r4m_ai_diff.md"
    refined_md.write_text("EXISTING COMPLETE REFINED", encoding="utf-8")
    diff_md.write_text("EXISTING COMPLETE DIFF", encoding="utf-8")

    token = threading.Event()
    post_calls = []

    def fake_urlopen(req, timeout=None):
        if req.full_url.endswith("/models"):
            return FakeHTTPResponse({"data": [{"id": "local-gemma"}]}, status=200)
        batch_lines = _extract_user_lines_from_request(req)
        post_calls.append(len(batch_lines))
        if len(post_calls) == 1:
            # Force adaptive split (20 -> 10 + 10)
            return _make_lmstudio_response(["mismatch"])
        if len(post_calls) == 2:
            # User clicks Stop while first half of final batch finishes
            token.set()
            return _make_lmstudio_response([ln.replace("Raw line", "Refined line") for ln in batch_lines])
        raise AssertionError("Second half should not be sent after cancellation")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    res = dnd_transcribe.refine_existing_transcript(
        md_path=str(raw_md),
        provider="lmstudio",
        batch_size=25,
        cancellation_token=token,
    )

    assert post_calls == [20, 10]
    assert res["cancelled"] is True
    assert res["stats"]["cancelled"] is True
    assert res["refined_path"] is None
    assert res["diff_path"] is None
    assert refined_md.read_text(encoding="utf-8") == "EXISTING COMPLETE REFINED"
    assert diff_md.read_text(encoding="utf-8") == "EXISTING COMPLETE DIFF"


def test_r4_1_lmstudio_cancel_during_final_batch_timeout_preserves_files(monkeypatch, tmp_path):
    raw_lines = [
        f"[00:00:{i:02d} - 00:00:{i + 1:02d}] **Alice**: Raw line {i}."
        for i in range(50)
    ]
    raw_md = tmp_path / "ep_r4t_session_log_raw.md"
    raw_md.write_text("# D&D Session Transcript (Raw)\n\n" + "\n".join(raw_lines) + "\n", encoding="utf-8")
    refined_md = tmp_path / "ep_r4t_session_log_refined.md"
    diff_md = tmp_path / "ep_r4t_ai_diff.md"
    refined_md.write_text("EXISTING COMPLETE REFINED", encoding="utf-8")
    diff_md.write_text("EXISTING COMPLETE DIFF", encoding="utf-8")

    token = threading.Event()
    post_calls = []

    def fake_urlopen(req, timeout=None):
        if req.full_url.endswith("/models"):
            return FakeHTTPResponse({"data": [{"id": "local-gemma"}]}, status=200)
        batch_lines = _extract_user_lines_from_request(req)
        post_calls.append(len(batch_lines))
        if len(post_calls) == 1:
            return _make_lmstudio_response([ln.replace("Raw line", "Refined line") for ln in batch_lines])
        # User clicks Stop while batch 2 hangs and times out
        token.set()
        raise TimeoutError("timed out on final batch")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    res = dnd_transcribe.refine_existing_transcript(
        md_path=str(raw_md),
        provider="lmstudio",
        batch_size=25,
        cancellation_token=token,
    )

    assert post_calls == [25, 25]
    assert res["cancelled"] is True
    assert res["stats"]["cancelled"] is True
    assert res["refined_path"] is None
    assert res["diff_path"] is None
    assert refined_md.read_text(encoding="utf-8") == "EXISTING COMPLETE REFINED"
    assert diff_md.read_text(encoding="utf-8") == "EXISTING COMPLETE DIFF"


def test_r4_1_run_dnd_session_lmstudio_cancel_during_final_batch_preserves_files(monkeypatch, tmp_path):
    audio_file = tmp_path / "ep_r4s.wav"
    audio_file.write_bytes(b"RIFFfake")
    fake_audio = np.zeros(16000 * 22, dtype=np.float32)

    monkeypatch.setattr(dnd_transcribe, "configure_cudnn_safely", lambda **k: (True, "mock ok"))
    monkeypatch.setattr(dnd_transcribe, "load_and_normalize_audio", lambda *a, **k: fake_audio)

    raw_segs = [
        {"start": float(i), "end": float(i + 1), "speaker": "SPEAKER_00", "text": f"Raw line {i}."}
        for i in range(20)
    ]

    class FakeASRModel:
        def transcribe(self, audio, batch_size=None, language="en"):
            return {"language": "en", "segments": [dict(s) for s in raw_segs]}

    class FakeDiarizer:
        def __init__(self, token=None, device="cpu"):
            self.model = types.SimpleNamespace(segmentation_batch_size=1, embedding_batch_size=1)

        def __call__(self, audio, **kwargs):
            return ([], {"SPEAKER_00": unit_vector([1.0, 0.0])})

    monkeypatch.setattr(dnd_transcribe.whisperx, "load_model", lambda *a, **k: FakeASRModel())
    monkeypatch.setattr(dnd_transcribe.whisperx, "load_align_model", lambda **k: (object(), {}))
    monkeypatch.setattr(dnd_transcribe.whisperx, "align", lambda segs, *a, **k: {"segments": list(segs)})
    monkeypatch.setattr(dnd_transcribe.whisperx.diarize, "DiarizationPipeline", FakeDiarizer)
    monkeypatch.setattr(dnd_transcribe.whisperx, "assign_word_speakers", lambda d, r: {"segments": [dict(s) for s in raw_segs]})
    monkeypatch.chdir(tmp_path)

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    refined_md = out_dir / "ep_r4s_session_log_refined.md"
    diff_md = out_dir / "ep_r4s_ai_diff.md"
    session_md = out_dir / "ep_r4s_session_log.md"
    refined_md.write_text("EXISTING COMPLETE REFINED", encoding="utf-8")
    diff_md.write_text("EXISTING COMPLETE DIFF", encoding="utf-8")

    token = threading.Event()
    post_calls = []

    def fake_urlopen(req, timeout=None):
        if req.full_url.endswith("/models"):
            return FakeHTTPResponse({"data": [{"id": "local-gemma"}]}, status=200)
        batch_lines = _extract_user_lines_from_request(req)
        post_calls.append(len(batch_lines))
        if len(post_calls) == 1:
            return _make_lmstudio_response(["mismatch"])
        token.set()
        return _make_lmstudio_response([ln.replace("Raw line", "Refined line") for ln in batch_lines])

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    progress_events = []
    res = dnd_transcribe.run_dnd_session(
        audio_path=str(audio_file),
        skip_llm=False,
        device_diarize="cpu",
        output_dir=str(out_dir),
        provider="lmstudio",
        batch_size=25,
        cancellation_token=token,
        progress_cb=lambda ph, pct, msg: progress_events.append((ph, pct, msg)),
        speaker_identify_cb=lambda **k: "",
    )

    assert post_calls == [20, 10]
    assert res["cancelled"] is True
    assert refined_md.read_text(encoding="utf-8") == "EXISTING COMPLETE REFINED"
    assert diff_md.read_text(encoding="utf-8") == "EXISTING COMPLETE DIFF"
    assert "Refined line" not in session_md.read_text(encoding="utf-8")
    assert not any(ph == "Complete" and pct == 100.0 for ph, pct, _ in progress_events)
