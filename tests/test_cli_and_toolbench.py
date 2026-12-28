"""Offline tests for v1.5.0 CLI parser flags and Tool Bench main.py wrapper."""
import base64
import io
import json
import sys
import urllib.request

import pytest

import dnd_transcribe
import main as tb_main
from conftest import FakeHTTPResponse


def _parse_ldjson(capsys):
    out = capsys.readouterr().out.strip()
    return [json.loads(line) for line in out.splitlines() if line.strip()]


# ---------------------------------------------------------------------------
# dnd_transcribe.build_arg_parser()
# ---------------------------------------------------------------------------

def test_build_arg_parser_all_v150_flags():
    parser = dnd_transcribe.build_arg_parser()
    args = parser.parse_args([
        "-a", "session.mp3",
        "--provider", "gemini",
        "--allow-paid-api",
        "--dry-run-llm",
        "--gemini-model", "gemini-4-hydrogen",
        "--gemini-batch-size", "120",
        "--gemini-concurrency", "6",
        "--glossary", "camp_glossary.md",
        "--min-speakers", "3",
        "--max-speakers", "6",
        "--whisper-batch-size", "24",
        "--compute-type", "float16",
        "--beam-size", "4",
        "--vad-method", "silero",
        "--voice-threshold", "0.70",
        "--voice-margin", "0.10",
        "--device-diarize", "cpu",
        "--api-url", "http://127.0.0.1:9999/v1",
        "-o", "custom_out",
    ])
    assert args.audio == "session.mp3"
    assert args.provider == "gemini"
    assert args.allow_paid_api is True
    assert args.dry_run_llm is True
    assert args.gemini_model == "gemini-4-hydrogen"
    assert args.gemini_batch_size == 120
    assert args.gemini_concurrency == 6
    assert args.glossary == "camp_glossary.md"
    assert args.min_speakers == 3
    assert args.max_speakers == 6
    assert args.whisper_batch_size == 24
    assert args.compute_type == "float16"
    assert args.beam_size == 4
    assert args.vad_method == "silero"
    assert args.voice_threshold == 0.70
    assert args.voice_margin == 0.10
    assert args.device_diarize == "cpu"
    assert args.api_url == "http://127.0.0.1:9999/v1"
    assert args.output_dir == "custom_out"


# ---------------------------------------------------------------------------
# main.py: transcribe_session
# ---------------------------------------------------------------------------

def test_toolbench_transcribe_session_forwards_defaults_and_options(monkeypatch, tmp_path, capsys):
    audio_file = tmp_path / "ep1.wav"
    audio_file.write_bytes(b"RIFF")
    captured = {}

    def fake_run_dnd_session(**kwargs):
        captured.update(kwargs)
        return {"raw_path": None, "refined_path": None, "diff_path": None, "standard_path": None}

    monkeypatch.setattr(dnd_transcribe, "run_dnd_session", fake_run_dnd_session)

    tb_main.transcribe_session({
        "audio_path": str(audio_file),
        "output_dir": str(tmp_path / "out"),
        "glossary_path": str(tmp_path / "glossary.md"),
        "min_speakers": 3,
        "max_speakers": 6,
    })

    assert captured["batch_size"] == 25
    assert captured["whisper_batch_size"] == 16
    assert captured["provider"] == "lmstudio"
    assert captured["allow_paid_api"] is False
    assert captured["dry_run_llm"] is False
    assert captured["glossary_path"] == str(tmp_path / "glossary.md")
    assert captured["min_speakers"] == 3
    assert captured["max_speakers"] == 6

    events = _parse_ldjson(capsys)
    assert any(e["type"] == "status" and e["status"] == "completed" for e in events)
    assert any(e["type"] == "result" and e["data"]["status"] == "completed" for e in events)


def test_toolbench_speaker_identify_cb_encodes_inline_data_uri(monkeypatch, tmp_path, capsys):
    audio_file = tmp_path / "ep1.wav"
    audio_file.write_bytes(b"RIFF")
    clip_file = tmp_path / "clip.wav"
    clip_bytes = b"RIFF1234WAVEfmt "
    clip_file.write_bytes(clip_bytes)

    def fake_run_dnd_session(**kwargs):
        cb = kwargs["speaker_identify_cb"]
        monkeypatch.setattr(sys, "stdin", io.StringIO('{"value": "Shaun"}\n'))
        chosen = cb("SPEAKER_00", str(clip_file), "Alice", 0.55, ["Alice", "Shaun"], 3.2)
        assert chosen == "Shaun"
        return {"raw_path": None, "refined_path": None, "diff_path": None, "standard_path": None}

    monkeypatch.setattr(dnd_transcribe, "run_dnd_session", fake_run_dnd_session)

    tb_main.transcribe_session({
        "audio_path": str(audio_file),
        "output_dir": str(tmp_path / "out"),
    })

    events = _parse_ldjson(capsys)
    prompts = [e for e in events if e["type"] == "prompt"]
    assert len(prompts) == 1
    expected_url = "data:audio/wav;base64," + base64.b64encode(clip_bytes).decode("ascii")
    assert prompts[0]["audio_url"] == expected_url


# ---------------------------------------------------------------------------
# main.py: refine_transcript
# ---------------------------------------------------------------------------

def test_toolbench_refine_transcript_forwards_params(monkeypatch, tmp_path, capsys):
    md_file = tmp_path / "ep1_raw.md"
    md_file.write_text("[00:00:00 - 00:00:05] **Alice**: Hi.\n", encoding="utf-8")
    captured = {}

    def fake_refine_existing(**kwargs):
        captured.update(kwargs)
        return {
            "refined_path": str(tmp_path / "ep1_refined.md"),
            "diff_path": str(tmp_path / "ep1_diff.md"),
            "stats": {"provider": "gemini (gemini-test)"},
            "duration": "0:00:01",
        }

    monkeypatch.setattr(dnd_transcribe, "refine_existing_transcript", fake_refine_existing)

    tb_main.refine_transcript({
        "transcript_path": str(md_file),
        "provider": "gemini",
        "allow_paid_api": True,
        "dry_run": True,
        "glossary_path": str(tmp_path / "g.md"),
        "batch_size": 15,
    })

    assert captured["provider"] == "gemini"
    assert captured["allow_paid_api"] is True
    assert captured["dry_run"] is True
    assert captured["glossary_path"] == str(tmp_path / "g.md")
    assert captured["batch_size"] == 15

    events = _parse_ldjson(capsys)
    res_events = [e for e in events if e["type"] == "result"]
    assert len(res_events) == 1
    assert res_events[0]["data"]["status"] == "completed"


# ---------------------------------------------------------------------------
# main.py: run_diagnostics
# ---------------------------------------------------------------------------

def test_toolbench_run_diagnostics_emits_ldjson_without_leaking_gemini_key(monkeypatch, tmp_path, capsys):
    secret = "SUPER_SECRET_GEMINI_KEY_VALUE_987654"
    glossary = tmp_path / "glossary.md"
    glossary.write_text("Vecna", encoding="utf-8")

    monkeypatch.setenv("GEMINI_API_KEY", secret)
    monkeypatch.setenv("GEMINI_MODEL", "gemini-4-hydrogen")
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout=None: FakeHTTPResponse({"data": [{"id": "local-gemma"}]}, status=200),
    )

    tb_main.run_diagnostics({"api_url": "http://localhost:1234/v1"})

    raw_stdout = capsys.readouterr().out
    assert secret not in raw_stdout, "GEMINI_API_KEY must NEVER be leaked in diagnostics stdout!"

    events = [json.loads(line) for line in raw_stdout.strip().splitlines() if line.strip()]
    res_events = [e for e in events if e["type"] == "result"]
    assert len(res_events) == 1
    diag = res_events[0]["data"]["diagnostics"]

    assert "cudnn_available" in diag["pytorch"]
    assert diag["gemini_api_key"]["configured"] is True
    assert diag["gemini_api_key"]["model"] == "gemini-4-hydrogen"
    assert diag["campaign_glossary"]["found"] is True
    assert diag["lm_studio"]["online"] is True
    assert diag["lm_studio"]["models"] == ["local-gemma"]


# ---------------------------------------------------------------------------
# P1-1: Strict boolean parsing in main.py
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "raw_val,expected_non_strict,expected_strict",
    [
        (True, True, True),
        (False, False, False),
        (1, True, True),
        (0, False, False),
        ("true", True, True),
        ("TRUE", True, True),
        ("false", False, False),
        ("FALSE", False, False),
        ("yes", True, True),
        ("no", False, False),
        ("on", True, True),
        ("off", False, False),
        ("", False, False),
        ("maybe", True, False),
        (2, True, False),
        (float("nan"), True, False),
    ],
)
def test_p1_1_parse_bool_matrix(raw_val, expected_non_strict, expected_strict):
    # Use default=True so unknown inputs distinguish strict_false_on_unknown=True vs False.
    assert tb_main._parse_bool(raw_val, default=True, strict_false_on_unknown=False) is expected_non_strict
    assert tb_main._parse_bool(raw_val, default=True, strict_false_on_unknown=True) is expected_strict


def test_p1_1_allow_paid_api_string_false_never_becomes_true(monkeypatch, tmp_path, capsys):
    audio_file = tmp_path / "ep1.wav"
    audio_file.write_bytes(b"RIFF")
    md_file = tmp_path / "ep1_raw.md"
    md_file.write_text("[00:00:00 - 00:00:05] **Alice**: Hi.\n", encoding="utf-8")

    for bad_paid_val in ("false", "FALSE", "no", "off", "", "maybe", 2, float("nan")):
        t_captured = {}
        monkeypatch.setattr(
            dnd_transcribe,
            "run_dnd_session",
            lambda **kw: (t_captured.update(kw), {"raw_path": None, "refined_path": None, "diff_path": None, "standard_path": None})[1],
        )
        tb_main.transcribe_session({
            "audio_path": str(audio_file),
            "output_dir": str(tmp_path / "out"),
            "provider": "gemini",
            "allow_paid_api": bad_paid_val,
        })
        assert t_captured["allow_paid_api"] is False, f"transcribe_session leaked True for {bad_paid_val!r}"

        r_captured = {}
        monkeypatch.setattr(
            dnd_transcribe,
            "refine_existing_transcript",
            lambda **kw: (r_captured.update(kw), {"refined_path": None, "diff_path": None, "skipped_reason": "paid_api_guard", "stats": {"skipped_reason": "paid_api_guard"}})[1],
        )
        tb_main.refine_transcript({
            "transcript_path": str(md_file),
            "provider": "gemini",
            "allow_paid_api": bad_paid_val,
        })
        assert r_captured["allow_paid_api"] is False, f"refine_transcript leaked True for {bad_paid_val!r}"

    capsys.readouterr()


# ---------------------------------------------------------------------------
# P2: main.py speaker EOF, _prog_cb scaling, HF_TOKEN redaction, stdout redirect
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("stdin_payload", ["", "   \n", '{"value": ""}\n'])
def test_p2_speaker_identify_cb_empty_returns_empty_not_best_match(monkeypatch, tmp_path, capsys, stdin_payload):
    audio_file = tmp_path / "ep1.wav"
    audio_file.write_bytes(b"RIFF")
    seen = {}

    def fake_run_dnd_session(**kwargs):
        cb = kwargs["speaker_identify_cb"]
        monkeypatch.setattr(sys, "stdin", io.StringIO(stdin_payload))
        seen["chosen"] = cb("SPEAKER_00", None, "Alice", 0.58, ["Alice", "Bob"], 3.0)
        return {"raw_path": None, "refined_path": None, "diff_path": None, "standard_path": None}

    monkeypatch.setattr(dnd_transcribe, "run_dnd_session", fake_run_dnd_session)

    tb_main.transcribe_session({
        "audio_path": str(audio_file),
        "output_dir": str(tmp_path / "out"),
    })
    assert seen["chosen"] == "", f"Expected empty string on {stdin_payload!r}, got {seen['chosen']!r}"
    capsys.readouterr()


def test_p2_prog_cb_does_not_multiply_half_percent_to_50(capsys):
    tb_main._prog_cb("Diarization", 0.5, "half percent")
    events = _parse_ldjson(capsys)
    assert len(events) == 1
    assert events[0]["type"] == "progress"
    assert events[0]["percent"] in (0, 1)
    assert events[0]["percent"] != 50


def test_p2_run_diagnostics_redacts_hf_token_completely(monkeypatch, capsys):
    hf_secret = "hf_secret_1234567890"
    monkeypatch.setenv("HF_TOKEN", hf_secret)
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout=None: FakeHTTPResponse({"data": []}, status=200),
    )

    tb_main.run_diagnostics({"api_url": "http://localhost:1234/v1"})

    raw_stdout = capsys.readouterr().out
    assert hf_secret not in raw_stdout
    assert "hf_secret" not in raw_stdout
    assert "1234567890" not in raw_stdout
    events = [json.loads(line) for line in raw_stdout.strip().splitlines() if line.strip()]
    res_events = [e for e in events if e["type"] == "result"]
    assert res_events[0]["data"]["diagnostics"]["hf_token"] == {"configured": True}
    assert "preview" not in res_events[0]["data"]["diagnostics"]["hf_token"]


def test_p2_redirect_engine_stdout_to_stderr_protects_json_stdout(capsys):
    with tb_main._redirect_engine_stdout_to_stderr():
        print("noisy worker")
        tb_main.emit({"type": "log", "level": "info", "message": "clean json"})

    captured = capsys.readouterr()
    assert "noisy worker" in captured.err
    assert "noisy worker" not in captured.out
    parsed = [json.loads(line) for line in captured.out.strip().splitlines() if line.strip()]
    assert parsed == [{"type": "log", "level": "info", "message": "clean json"}]


# ---------------------------------------------------------------------------
# R2-4: Front-end partial & all_batches_failed reporting in main.py
# ---------------------------------------------------------------------------

def test_r2_4_main_refine_and_transcribe_partial_and_all_failed(monkeypatch, tmp_path, capsys):
    md_file = tmp_path / "ep_raw.md"
    md_file.write_text("[00:00:00 - 00:00:04] **Alice**: Hello.\n", encoding="utf-8")
    audio_file = tmp_path / "ep.wav"
    audio_file.write_bytes(b"RIFF")

    # 1. Partial refine_transcript
    monkeypatch.setattr(
        dnd_transcribe,
        "refine_existing_transcript",
        lambda **kw: {
            "refined_path": str(tmp_path / "ep_session_log_refined_partial.md"),
            "diff_path": str(tmp_path / "ep_ai_diff_partial.md"),
            "partial": True,
            "abort_reason": "rate_limit_exhausted",
            "provider": "gemini (gemini-test)",
            "stats": {"partial": True, "abort_reason": "rate_limit_exhausted", "completed": 1, "failed": 1, "total": 2},
            "duration": "0:00:02",
        },
    )
    tb_main.refine_transcript({"transcript_path": str(md_file), "provider": "gemini"})
    events = _parse_ldjson(capsys)
    assert any(e["type"] == "log" and e["level"] == "warning" for e in events)
    final_status = [e for e in events if e["type"] == "status"][-1]
    assert "partial" in final_status["message"].lower()
    assert final_status["message"] != "Transcript refined"
    res_data = [e for e in events if e["type"] == "result"][-1]["data"]
    assert res_data["partial"] is True
    assert res_data["abort_reason"] == "rate_limit_exhausted"

    # 2. Partial transcribe_session
    monkeypatch.setattr(
        dnd_transcribe,
        "run_dnd_session",
        lambda **kw: {
            "raw_path": None,
            "refined_path": None,
            "diff_path": None,
            "standard_path": None,
            "partial": True,
            "abort_reason": "rate_limit_exhausted",
            "stats": {"partial": True, "abort_reason": "rate_limit_exhausted", "completed": 1, "failed": 1, "total": 2},
        },
    )
    tb_main.transcribe_session({"audio_path": str(audio_file), "output_dir": str(tmp_path / "out"), "provider": "gemini"})
    events = _parse_ldjson(capsys)
    assert any(e["type"] == "log" and e["level"] == "warning" for e in events)
    final_status = [e for e in events if e["type"] == "status"][-1]
    assert "partial" in final_status["message"].lower()
    res_data = [e for e in events if e["type"] == "result"][-1]["data"]
    assert res_data["partial"] is True
    assert res_data["abort_reason"] == "rate_limit_exhausted"

    # 3. all_batches_failed in refine_transcript
    monkeypatch.setattr(
        dnd_transcribe,
        "refine_existing_transcript",
        lambda **kw: {
            "refined_path": None,
            "diff_path": None,
            "partial": False,
            "skipped_reason": "all_batches_failed",
            "provider": "gemini (gemini-test)",
            "stats": {"completed": 0, "failed": 2, "total": 2, "skipped_reason": "all_batches_failed"},
            "duration": "0:00:01",
        },
    )
    tb_main.refine_transcript({"transcript_path": str(md_file), "provider": "gemini"})
    events = _parse_ldjson(capsys)
    assert any(e["type"] == "log" and e["level"] == "warning" for e in events)
    final_status = [e for e in events if e["type"] == "status"][-1]
    assert "fail" in final_status["message"].lower()
    assert final_status["message"] != "Transcript refined"

    # 4. failed > 0, completed == 0 in transcribe_session
    monkeypatch.setattr(
        dnd_transcribe,
        "run_dnd_session",
        lambda **kw: {
            "raw_path": None,
            "refined_path": None,
            "diff_path": None,
            "standard_path": None,
            "stats": {"completed": 0, "failed": 2, "total": 2},
        },
    )
    tb_main.transcribe_session({"audio_path": str(audio_file), "output_dir": str(tmp_path / "out"), "provider": "gemini"})
    events = _parse_ldjson(capsys)
    assert any(e["type"] == "log" and e["level"] == "warning" for e in events)
    final_status = [e for e in events if e["type"] == "status"][-1]
    assert "fail" in final_status["message"].lower() or "skipped" in final_status["message"].lower()


# ---------------------------------------------------------------------------
# P2: Fail-safe dry_run boolean parsing in main.py
# ---------------------------------------------------------------------------

def test_p2_parse_bool_fail_safe_true_on_unknown():
    assert tb_main._parse_bool("y", default=False, fail_safe_true_on_unknown=True) is True
    assert tb_main._parse_bool("preview", default=False, fail_safe_true_on_unknown=True) is True
    assert tb_main._parse_bool(None, default=False, fail_safe_true_on_unknown=True) is False
    assert tb_main._parse_bool("false", default=False, fail_safe_true_on_unknown=True) is False


def test_p2_dry_run_typo_y_never_triggers_live_run(monkeypatch, tmp_path, capsys):
    audio_file = tmp_path / "ep1.wav"
    audio_file.write_bytes(b"RIFF")
    md_file = tmp_path / "ep1_raw.md"
    md_file.write_text("[00:00:00 - 00:00:04] **Alice**: Hi.\n", encoding="utf-8")

    t_captured = {}
    monkeypatch.setattr(
        dnd_transcribe,
        "run_dnd_session",
        lambda **kw: (
            t_captured.update(kw),
            {"raw_path": None, "refined_path": None, "diff_path": None, "standard_path": None, "dry_run": True},
        )[1],
    )
    tb_main.transcribe_session({
        "audio_path": str(audio_file),
        "output_dir": str(tmp_path / "out"),
        "provider": "gemini",
        "dry_run": "y",
    })
    assert t_captured["dry_run_llm"] is True

    r_captured = {}
    monkeypatch.setattr(
        dnd_transcribe,
        "refine_existing_transcript",
        lambda **kw: (
            r_captured.update(kw),
            {"refined_path": None, "diff_path": None, "dry_run": True, "stats": {"dry_run": True}},
        )[1],
    )
    tb_main.refine_transcript({
        "transcript_path": str(md_file),
        "provider": "gemini",
        "dry_run": "y",
    })
    assert r_captured["dry_run"] is True
    capsys.readouterr()


# ---------------------------------------------------------------------------
# R3-1, R3-3, R3-4: LM Studio abort reporting, mixed failures warning, blank dry_run
# ---------------------------------------------------------------------------

def test_r3_1_main_reports_partial_for_lmstudio_abort(monkeypatch, tmp_path, capsys):
    audio_file = tmp_path / "ep1.wav"
    audio_file.write_bytes(b"RIFF")
    md_file = tmp_path / "ep1_raw.md"
    md_file.write_text("[00:00:00 - 00:00:04] **Alice**: Hi.\n", encoding="utf-8")

    monkeypatch.setattr(
        dnd_transcribe,
        "refine_existing_transcript",
        lambda **kw: {
            "refined_path": str(tmp_path / "ep1_session_log_refined_partial.md"),
            "diff_path": str(tmp_path / "ep1_ai_diff_partial.md"),
            "partial": True,
            "abort_reason": "lmstudio_connection_error",
            "provider": "lmstudio (local-gemma)",
            "stats": {
                "completed": 1,
                "failed": 1,
                "total": 10,
                "partial": True,
                "abort_reason": "lmstudio_connection_error",
            },
            "duration": "0:00:05",
        },
    )
    tb_main.refine_transcript({"transcript_path": str(md_file), "provider": "lmstudio"})
    events = _parse_ldjson(capsys)
    final_status = [e for e in events if e["type"] == "status"][-1]
    assert "partial" in final_status["message"].lower()
    assert final_status["message"] != "Transcript refined"
    res_data = [e for e in events if e["type"] == "result"][-1]["data"]
    assert res_data["partial"] is True
    assert res_data["abort_reason"] == "lmstudio_connection_error"

    monkeypatch.setattr(
        dnd_transcribe,
        "run_dnd_session",
        lambda **kw: {
            "raw_path": None,
            "refined_path": None,
            "diff_path": None,
            "standard_path": None,
            "partial": True,
            "abort_reason": "lmstudio_connection_error",
            "stats": {
                "completed": 1,
                "failed": 1,
                "total": 10,
                "partial": True,
                "abort_reason": "lmstudio_connection_error",
            },
        },
    )
    tb_main.transcribe_session({"audio_path": str(audio_file), "output_dir": str(tmp_path / "out"), "provider": "lmstudio"})
    events = _parse_ldjson(capsys)
    final_status = [e for e in events if e["type"] == "status"][-1]
    assert "partial" in final_status["message"].lower()
    res_data = [e for e in events if e["type"] == "result"][-1]["data"]
    assert res_data["partial"] is True
    assert res_data["abort_reason"] == "lmstudio_connection_error"


def test_r3_3_main_mixed_content_failures_warn(monkeypatch, tmp_path, capsys):
    audio_file = tmp_path / "ep1.wav"
    audio_file.write_bytes(b"RIFF")
    md_file = tmp_path / "ep1_raw.md"
    md_file.write_text("[00:00:00 - 00:00:04] **Alice**: Hi.\n", encoding="utf-8")

    # 1. refine_transcript with 3 failed batches
    monkeypatch.setattr(
        dnd_transcribe,
        "refine_existing_transcript",
        lambda **kw: {
            "refined_path": str(tmp_path / "ep1_session_log_refined.md"),
            "diff_path": str(tmp_path / "ep1_ai_diff.md"),
            "partial": False,
            "provider": "lmstudio (local-gemma)",
            "stats": {"completed": 4, "failed": 3, "total": 7},
            "duration": "0:00:10",
        },
    )
    tb_main.refine_transcript({"transcript_path": str(md_file), "provider": "lmstudio"})
    events = _parse_ldjson(capsys)
    assert any(e["type"] == "log" and e["level"] == "warning" and "3 batch(es)" in e["message"] for e in events)
    final_status = [e for e in events if e["type"] == "status"][-1]
    assert "3 batch(es) kept raw" in final_status["message"]
    res_data = [e for e in events if e["type"] == "result"][-1]["data"]
    assert res_data["fallback_batches"] == 3

    # 2. transcribe_session with 3 failed batches
    monkeypatch.setattr(
        dnd_transcribe,
        "run_dnd_session",
        lambda **kw: {
            "raw_path": None,
            "refined_path": str(tmp_path / "ep1_session_log_refined.md"),
            "diff_path": None,
            "standard_path": None,
            "partial": False,
            "stats": {"completed": 4, "failed": 3, "total": 7},
        },
    )
    tb_main.transcribe_session({"audio_path": str(audio_file), "output_dir": str(tmp_path / "out"), "provider": "lmstudio"})
    events = _parse_ldjson(capsys)
    assert any(e["type"] == "log" and e["level"] == "warning" and "3 batch(es)" in e["message"] for e in events)
    final_status = [e for e in events if e["type"] == "status"][-1]
    assert "3 batch(es) kept raw" in final_status["message"]
    res_data = [e for e in events if e["type"] == "result"][-1]["data"]
    assert res_data["fallback_batches"] == 3


@pytest.mark.parametrize("blank_val", ["", "   "])
def test_r3_4_blank_dry_run_does_not_hide_dry_run_llm(monkeypatch, tmp_path, capsys, blank_val):
    audio_file = tmp_path / "ep1.wav"
    audio_file.write_bytes(b"RIFF")
    md_file = tmp_path / "ep1_raw.md"
    md_file.write_text("[00:00:00 - 00:00:04] **Alice**: Hi.\n", encoding="utf-8")

    t_captured = {}
    monkeypatch.setattr(
        dnd_transcribe,
        "run_dnd_session",
        lambda **kw: (
            t_captured.update(kw),
            {"raw_path": None, "refined_path": None, "diff_path": None, "standard_path": None, "dry_run": True},
        )[1],
    )
    tb_main.transcribe_session({
        "audio_path": str(audio_file),
        "output_dir": str(tmp_path / "out"),
        "provider": "gemini",
        "dry_run": blank_val,
        "dry_run_llm": True,
    })
    assert t_captured["dry_run_llm"] is True

    r_captured = {}
    monkeypatch.setattr(
        dnd_transcribe,
        "refine_existing_transcript",
        lambda **kw: (
            r_captured.update(kw),
            {"refined_path": None, "diff_path": None, "dry_run": True, "stats": {"dry_run": True}},
        )[1],
    )
    tb_main.refine_transcript({
        "transcript_path": str(md_file),
        "provider": "gemini",
        "dry_run": blank_val,
        "dry_run_llm": True,
    })
    assert r_captured["dry_run"] is True
    capsys.readouterr()


def test_v151_status_emits_both_status_and_value_for_toolbench_ui(capsys):
    tb_main.status("failed", "Something failed")
    tb_main.status("completed", "Done")
    events = _parse_ldjson(capsys)
    assert events == [
        {"type": "status", "status": "failed", "value": "failed", "message": "Something failed"},
        {"type": "status", "status": "completed", "value": "completed", "message": "Done"},
    ]
