"""Offline tests for voice matching, helper utilities, and mocked end-to-end run_dnd_session."""
import math
import sys
import threading
import types

import numpy as np
import pytest

import dnd_transcribe
from conftest import unit_vector


# ---------------------------------------------------------------------------
# Voice matching & normalization
# ---------------------------------------------------------------------------

def test_match_speaker_embedding_threshold_and_margin():
    alice = unit_vector([1.0, 0.0, 0.0, 0.0])
    bob = unit_vector([0.0, 1.0, 0.0, 0.0])
    library = {"Alice": alice, "Bob": bob}

    # Clear match above threshold (0.62) and margin (0.08)
    query_clear = unit_vector([0.95, 0.1, 0.0, 0.0])
    res_clear = dnd_transcribe.match_speaker_embedding(query_clear, library, threshold=0.62, margin=0.08)
    assert res_clear["matched"] is True
    assert res_clear["best_match"] == "Alice"
    assert res_clear["best_score"] > 0.9
    assert res_clear["margin"] > 0.5

    # Above threshold (~0.70) BUT second-best is ~0.66 (gap ~0.04 < 0.08)
    a = 0.70
    b = 0.66
    c = math.sqrt(max(0.0, 1.0 - a * a - b * b))
    query_ambig = unit_vector([a, b, c, 0.0])
    res_ambig = dnd_transcribe.match_speaker_embedding(query_ambig, library, threshold=0.62, margin=0.08)
    assert res_ambig["best_score"] >= 0.62
    assert res_ambig["margin"] < 0.08
    assert res_ambig["matched"] is False

    # Below threshold (~0.55)
    query_low = unit_vector([0.55, 0.0, math.sqrt(1.0 - 0.55 * 0.55), 0.0])
    res_low = dnd_transcribe.match_speaker_embedding(query_low, library, threshold=0.62, margin=0.08)
    assert res_low["matched"] is False
    assert res_low["best_score"] < 0.62


def test_match_speaker_embedding_single_empty_dim_mismatch_and_zero():
    vec = unit_vector([1.0, 0.0, 0.0])

    # Single-profile library defaults margin to 1.0
    res_single = dnd_transcribe.match_speaker_embedding(vec, {"Solo": vec}, threshold=0.62, margin=0.08)
    assert res_single["matched"] is True
    assert res_single["margin"] == 1.0

    # Empty library
    res_empty = dnd_transcribe.match_speaker_embedding(vec, {}, threshold=0.62, margin=0.08)
    assert res_empty["matched"] is False
    assert res_empty["best_match"] is None

    # Dimension mismatch safely skipped
    lib_mismatch = {
        "WrongDim": np.array([1.0, 0.0], dtype=np.float32),
        "RightDim": vec,
    }
    res_dim = dnd_transcribe.match_speaker_embedding(vec, lib_mismatch, threshold=0.62, margin=0.08)
    assert res_dim["matched"] is True
    assert res_dim["best_match"] == "RightDim"

    # Zero-vector handled cleanly without NaN
    zero = np.zeros(3, dtype=np.float32)
    res_zero = dnd_transcribe.match_speaker_embedding(zero, {"Solo": vec})
    assert res_zero["matched"] is False
    assert res_zero["best_match"] is None
    assert not math.isnan(res_zero["best_score"])
    assert not math.isnan(res_zero["margin"])

    norm_zero = dnd_transcribe.normalize_embedding(zero)
    assert not np.isnan(norm_zero).any()


# ---------------------------------------------------------------------------
# Helper unit tests
# ---------------------------------------------------------------------------

def test_parse_speaker_choice_variants():
    assert dnd_transcribe.parse_speaker_choice("Shaun") == ("Shaun", "Shaun", False)
    assert dnd_transcribe.parse_speaker_choice("Shaun (goblin)") == ("Shaun (goblin)", "Shaun__goblin", False)
    assert dnd_transcribe.parse_speaker_choice("Shaun/goblin") == ("Shaun (goblin)", "Shaun__goblin", False)
    assert dnd_transcribe.parse_speaker_choice("Shaun__goblin") == ("Shaun (goblin)", "Shaun__goblin", False)
    assert dnd_transcribe.parse_speaker_choice("Shaun bg") == ("Shaun (bg)", "Shaun", True)
    assert dnd_transcribe.parse_speaker_choice("Shaun (goblin) (bg)") == (
        "Shaun (goblin) (bg)", "Shaun__goblin", True
    )
    assert dnd_transcribe.parse_speaker_choice(
        {"name": "Shaun", "persona": "goblin", "is_bg": False}
    ) == ("Shaun (goblin)", "Shaun__goblin", False)
    assert dnd_transcribe.parse_speaker_choice("") == ("", "", False)


def test_model_key_to_display():
    assert dnd_transcribe.model_key_to_display("Shaun__goblin") == "Shaun (goblin)"
    assert dnd_transcribe.model_key_to_display("Alice") == "Alice"


def test_parse_markdown_for_speakers_skips_unknown_and_bg(tmp_path):
    md = tmp_path / "ep.md"
    md.write_text(
        "\n".join([
            "# Header",
            "[00:00:00 - 00:00:05] **Alice**: Hello.",
            "[00:00:05 - 00:00:10] **SPEAKER_00**: Mystery.",
            "[00:00:10 - 00:00:15] **Bob (bg)**: Guess.",
            "[00:00:15 - 00:00:22] **Shaun (goblin)**: Shiny!",
        ]),
        encoding="utf-8",
    )
    parsed = dnd_transcribe.parse_markdown_for_speakers(str(md))
    assert set(parsed.keys()) == {"Alice", "Shaun (goblin)"}
    assert parsed["Alice"] == [(0, 5)]
    assert parsed["Shaun (goblin)"] == [(15, 22)]


def test_time_str_to_seconds():
    assert dnd_transcribe.time_str_to_seconds("01:02:03") == 3723
    assert dnd_transcribe.time_str_to_seconds("05:10") == 310
    assert dnd_transcribe.time_str_to_seconds("invalid") == 0


def test_sanitize_llm_lines_strips_think_and_fences():
    raw = (
        "<think>\nLet me reason about this...\n</think>\n"
        "```markdown\n"
        "[00:00:00 - 00:00:02] **Alice**: Hello.\n\n"
        "[00:00:02 - 00:00:04] **Bob**: Hi!\n"
        "```"
    )
    assert dnd_transcribe.sanitize_llm_lines(raw) == [
        "[00:00:00 - 00:00:02] **Alice**: Hello.",
        "[00:00:02 - 00:00:04] **Bob**: Hi!",
    ]


# ---------------------------------------------------------------------------
# Mocked end-to-end run_dnd_session
# ---------------------------------------------------------------------------

def _install_pipeline_mocks(monkeypatch, tmp_path, diarize_return, diarize_capture):
    audio_file = tmp_path / "session.wav"
    audio_file.write_bytes(b"RIFFfake")
    fake_audio = np.zeros(16000 * 6, dtype=np.float32)

    monkeypatch.setattr(dnd_transcribe, "configure_cudnn_safely", lambda **k: (True, "mock cuDNN ok"))
    monkeypatch.setattr(dnd_transcribe, "load_and_normalize_audio", lambda *a, **k: fake_audio)

    class FakeASRModel:
        def transcribe(self, audio, batch_size=None, language="en"):
            return {
                "language": "en",
                "segments": [
                    {"start": 0.0, "end": 3.0, "text": "We enter the cave."},
                    {"start": 3.0, "end": 6.0, "text": "I cast elder itch blast."},
                ],
            }

    class FakeDiarizer:
        def __init__(self, token=None, device="cuda"):
            self.model = types.SimpleNamespace(segmentation_batch_size=1, embedding_batch_size=1)

        def __call__(self, audio, **kwargs):
            diarize_capture["kwargs"] = kwargs
            return diarize_return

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
                {"start": 0.0, "end": 3.0, "speaker": "SPEAKER_00", "text": "We enter the cave."},
                {"start": 3.0, "end": 6.0, "speaker": "SPEAKER_01", "text": "I cast elder itch blast."},
            ]
        },
    )
    return audio_file


def test_run_dnd_session_reuses_diarize_embeddings_and_provider_label(monkeypatch, tmp_path):
    # Enroll Alice in tmp voice_library/
    vlib = tmp_path / "voice_library"
    vlib.mkdir()
    alice_vec = unit_vector([1.0, 0.0, 0.0, 0.0])
    np.save(vlib / "Alice.npy", alice_vec)

    # Poison pyannote.audio so any attempt to lazy-load WeSpeaker fails loudly!
    poison_pkg = types.ModuleType("pyannote")
    poison_audio = types.ModuleType("pyannote.audio")

    class _PoisonModel:
        @classmethod
        def from_pretrained(cls, *a, **k):
            raise AssertionError("Fallback WeSpeaker Model.from_pretrained must NOT be called!")

    poison_audio.Model = _PoisonModel
    poison_audio.Inference = object
    monkeypatch.setitem(sys.modules, "pyannote", poison_pkg)
    monkeypatch.setitem(sys.modules, "pyannote.audio", poison_audio)

    capture = {}
    diarize_return = (
        [],
        {
            "SPEAKER_00": unit_vector([0.99, 0.05, 0.0, 0.0]),  # Matches Alice
            "SPEAKER_01": unit_vector([0.0, 1.0, 0.0, 0.0]),    # Unknown -> callback
        },
    )
    audio_file = _install_pipeline_mocks(monkeypatch, tmp_path, diarize_return, capture)

    def fake_llm(lines, **kwargs):
        return [ln.replace("elder itch blast", "Eldritch Blast") for ln in lines], {
            "provider": "gemini (gemini-test)",
            "total": 1,
            "completed": 1,
            "failed": 0,
            "prompt_tokens": 50,
            "output_tokens": 20,
            "glossary_loaded": False,
        }

    monkeypatch.setattr(dnd_transcribe, "refine_transcript_with_llm", fake_llm)

    out_dir = tmp_path / "out"
    res = dnd_transcribe.run_dnd_session(
        audio_path=str(audio_file),
        skip_llm=False,
        device_diarize="cpu",
        normalize_audio=True,
        output_dir=str(out_dir),
        min_speakers=3,
        max_speakers=6,
        provider="gemini",
        speaker_identify_cb=lambda **k: "Bob",
    )

    assert capture["kwargs"]["return_embeddings"] is True
    assert capture["kwargs"]["min_speakers"] == 3
    assert capture["kwargs"]["max_speakers"] == 6
    assert callable(capture["kwargs"]["progress_callback"])

    assert res["cancelled"] is False
    refined_text = (out_dir / "session_session_log_refined.md").read_text(encoding="utf-8")
    diff_text = (out_dir / "session_ai_diff.md").read_text(encoding="utf-8")

    assert "**Alice**: We enter the cave." in refined_text
    assert "**Bob**: I cast Eldritch Blast." in refined_text
    assert "Refined with gemini (gemini-test)" in refined_text
    assert "Local LLM (LM Studio)" not in refined_text
    assert "| **Provider** | gemini (gemini-test) |" in diff_text


def test_run_dnd_session_fallback_slice_extraction_when_embeddings_none(monkeypatch, tmp_path):
    vlib = tmp_path / "voice_library"
    vlib.mkdir()
    alice_vec = unit_vector([1.0, 0.0, 0.0, 0.0])
    np.save(vlib / "Alice.npy", alice_vec)

    fallback_calls = {"loaded": 0, "inferred": 0}
    fake_pkg = types.ModuleType("pyannote")
    fake_audio_mod = types.ModuleType("pyannote.audio")

    class _FakeModel:
        def to(self, device):
            return self

        @classmethod
        def from_pretrained(cls, *a, **k):
            fallback_calls["loaded"] += 1
            return cls()

    class _FakeInference:
        def __init__(self, model, window="whole"):
            pass

        def __call__(self, inp):
            fallback_calls["inferred"] += 1
            return unit_vector([0.98, 0.05, 0.0, 0.0])

    fake_audio_mod.Model = _FakeModel
    fake_audio_mod.Inference = _FakeInference
    monkeypatch.setitem(sys.modules, "pyannote", fake_pkg)
    monkeypatch.setitem(sys.modules, "pyannote.audio", fake_audio_mod)

    capture = {}
    audio_file = _install_pipeline_mocks(monkeypatch, tmp_path, ([], None), capture)

    res = dnd_transcribe.run_dnd_session(
        audio_path=str(audio_file),
        skip_llm=True,
        device_diarize="cpu",
        output_dir=str(tmp_path / "out"),
    )
    assert fallback_calls["loaded"] == 1
    assert fallback_calls["inferred"] >= 1
    raw_text = (tmp_path / "out" / "session_session_log_raw.md").read_text(encoding="utf-8")
    assert "**Alice**:" in raw_text
    assert res["cancelled"] is False


def test_run_dnd_session_cancellation_skips_llm(monkeypatch, tmp_path):
    token = threading.Event()
    capture = {}
    audio_file = _install_pipeline_mocks(monkeypatch, tmp_path, ([], {"SPEAKER_00": unit_vector([1, 0, 0, 0])}), capture)

    def cancel_on_identify(**kwargs):
        token.set()
        return "Alice"

    monkeypatch.setattr(
        dnd_transcribe,
        "refine_transcript_with_llm",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("LLM must NOT run after cancellation")),
    )

    res = dnd_transcribe.run_dnd_session(
        audio_path=str(audio_file),
        skip_llm=False,
        device_diarize="cpu",
        output_dir=str(tmp_path / "out"),
        cancellation_token=token,
        speaker_identify_cb=cancel_on_identify,
    )
    assert res["cancelled"] is True


# ---------------------------------------------------------------------------
# P1-6: Speaker label preservation on fallback model failure
# ---------------------------------------------------------------------------

def test_p1_6_preserves_matched_speaker_when_fallback_model_fails(monkeypatch, tmp_path):
    vlib = tmp_path / "voice_library"
    vlib.mkdir()
    np.save(vlib / "Alice.npy", unit_vector([1.0, 0.0, 0.0, 0.0]))

    fake_pkg = types.ModuleType("pyannote")
    fake_audio_mod = types.ModuleType("pyannote.audio")
    fallback_attempts = {"count": 0}

    class _FailingModel:
        @classmethod
        def from_pretrained(cls, *a, **k):
            fallback_attempts["count"] += 1
            raise RuntimeError("HF auth failed")

    fake_audio_mod.Model = _FailingModel
    fake_audio_mod.Inference = object
    monkeypatch.setitem(sys.modules, "pyannote", fake_pkg)
    monkeypatch.setitem(sys.modules, "pyannote.audio", fake_audio_mod)

    # SPEAKER_00 (FIRST speaker) is missing -> triggers fallback WeSpeaker load failure;
    # SPEAKER_01 (SECOND speaker) has a diarization embedding auto-matched to Alice.
    # Proves the loop catches SPEAKER_00's failure, continues to SPEAKER_01, and still applies Alice!
    diarize_return = (
        [],
        {"SPEAKER_01": unit_vector([0.99, 0.02, 0.0, 0.0])},
    )
    capture = {}
    audio_file = _install_pipeline_mocks(monkeypatch, tmp_path, diarize_return, capture)

    out_dir = tmp_path / "out"
    res = dnd_transcribe.run_dnd_session(
        audio_path=str(audio_file),
        skip_llm=True,
        device_diarize="cpu",
        output_dir=str(out_dir),
    )

    assert res["cancelled"] is False
    assert fallback_attempts["count"] >= 1
    raw_text = (out_dir / "session_session_log_raw.md").read_text(encoding="utf-8")
    assert "**SPEAKER_00**: We enter the cave." in raw_text
    assert "**Alice**: I cast elder itch blast." in raw_text


# ---------------------------------------------------------------------------
# P1-7: Diarization batch defaults, OOM recovery ladder, & checkpoint
# ---------------------------------------------------------------------------

def _install_cuda_diarizer_mocks(monkeypatch, tmp_path, call_behavior):
    audio_file = tmp_path / "session.wav"
    audio_file.write_bytes(b"RIFFfake")
    fake_audio = np.zeros(16000 * 6, dtype=np.float32)

    monkeypatch.setattr(dnd_transcribe, "configure_cudnn_safely", lambda **k: (True, "mock cuDNN ok"))
    monkeypatch.setattr(dnd_transcribe, "load_and_normalize_audio", lambda *a, **k: fake_audio)
    monkeypatch.setattr(dnd_transcribe.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(dnd_transcribe.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(
        dnd_transcribe.torch.cuda,
        "mem_get_info",
        lambda *a, **k: (6 * 1024 ** 3, 8 * 1024 ** 3),
        raising=False,
    )

    class FakeASRModel:
        def transcribe(self, audio, batch_size=None, language="en"):
            return {
                "language": "en",
                "segments": [
                    {"start": 0.0, "end": 3.0, "text": "Pre-diarization line one."},
                    {"start": 3.0, "end": 6.0, "text": "Pre-diarization line two."},
                ],
            }

    state = {"instances": [], "calls": []}

    class FakeDiarizer:
        def __init__(self, token=None, device="cuda"):
            self.device = device
            self.model = types.SimpleNamespace(segmentation_batch_size=1, embedding_batch_size=1)
            state["instances"].append(self)

        def __call__(self, audio, **kwargs):
            record = {
                "device": self.device,
                "seg_bs": self.model.segmentation_batch_size,
                "emb_bs": self.model.embedding_batch_size,
            }
            state["calls"].append(record)
            return call_behavior(self, state["calls"], audio, kwargs)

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
                {"start": 0.0, "end": 3.0, "speaker": "SPEAKER_00", "text": "Pre-diarization line one."},
                {"start": 3.0, "end": 6.0, "speaker": "SPEAKER_01", "text": "Pre-diarization line two."},
            ]
        },
    )
    return audio_file, state


def test_p1_7_cuda_diarization_default_batch_sizes_32_and_16(monkeypatch, tmp_path):
    audio_file, state = _install_cuda_diarizer_mocks(
        monkeypatch,
        tmp_path,
        lambda d, calls, audio, kw: ([], {"SPEAKER_00": unit_vector([1, 0]), "SPEAKER_01": unit_vector([0, 1])}),
    )
    res = dnd_transcribe.run_dnd_session(
        audio_path=str(audio_file),
        skip_llm=True,
        device_diarize="cuda",
        output_dir=str(tmp_path / "out"),
        speaker_identify_cb=lambda **k: "",
    )
    assert res["cancelled"] is False
    assert len(state["calls"]) == 1
    assert state["calls"][0] == {"device": "cuda", "seg_bs": 32, "emb_bs": 16}


def test_p1_7_cuda_oom_retries_at_reduced_batch_and_succeeds(monkeypatch, tmp_path):
    def behavior(d, calls, audio, kw):
        if len(calls) == 1:
            raise RuntimeError("CUDA out of memory.")
        return ([], {"SPEAKER_00": unit_vector([1, 0]), "SPEAKER_01": unit_vector([0, 1])})

    audio_file, state = _install_cuda_diarizer_mocks(monkeypatch, tmp_path, behavior)
    res = dnd_transcribe.run_dnd_session(
        audio_path=str(audio_file),
        skip_llm=True,
        device_diarize="cuda",
        output_dir=str(tmp_path / "out"),
        speaker_identify_cb=lambda **k: "",
    )
    assert res["cancelled"] is False
    assert state["calls"] == [
        {"device": "cuda", "seg_bs": 32, "emb_bs": 16},
        {"device": "cuda", "seg_bs": 16, "emb_bs": 8},
    ]
    assert len(state["instances"]) == 1


def test_p1_7_cuda_oom_both_attempts_falls_back_to_cpu(monkeypatch, tmp_path):
    def behavior(d, calls, audio, kw):
        if d.device == "cuda":
            raise RuntimeError("CUDA out of memory.")
        return ([], {"SPEAKER_00": unit_vector([1, 0]), "SPEAKER_01": unit_vector([0, 1])})

    audio_file, state = _install_cuda_diarizer_mocks(monkeypatch, tmp_path, behavior)
    res = dnd_transcribe.run_dnd_session(
        audio_path=str(audio_file),
        skip_llm=True,
        device_diarize="cuda",
        output_dir=str(tmp_path / "out"),
        speaker_identify_cb=lambda **k: "",
    )
    assert res["cancelled"] is False
    assert state["calls"][0] == {"device": "cuda", "seg_bs": 32, "emb_bs": 16}
    assert state["calls"][1] == {"device": "cuda", "seg_bs": 16, "emb_bs": 8}
    assert state["calls"][2]["device"] == "cpu"
    assert [inst.device for inst in state["instances"]] == ["cuda", "cpu"]


def test_p1_7_unrecoverable_diarization_error_preserves_pre_diarization_checkpoint(monkeypatch, tmp_path):
    def behavior(d, calls, audio, kw):
        raise RuntimeError("fatal diarization crash")

    audio_file, _ = _install_cuda_diarizer_mocks(monkeypatch, tmp_path, behavior)
    out_dir = tmp_path / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    existing_raw = out_dir / "session_session_log_raw.md"
    existing_raw.write_text("**Shaun**: Previous labelled transcript\n", encoding="utf-8")

    # 1. Unrecoverable diarization crash preserves existing raw file & writes checkpoint file
    with pytest.raises(RuntimeError, match="fatal diarization crash"):
        dnd_transcribe.run_dnd_session(
            audio_path=str(audio_file),
            skip_llm=True,
            device_diarize="cuda",
            output_dir=str(out_dir),
        )

    assert existing_raw.read_text(encoding="utf-8") == "**Shaun**: Previous labelled transcript\n"
    assert "**UNKNOWN**" not in existing_raw.read_text(encoding="utf-8")

    checkpoint = out_dir / "session_session_log_checkpoint.md"
    assert checkpoint.exists(), "Pre-diarization checkpoint file must be on disk!"
    content = checkpoint.read_text(encoding="utf-8")
    assert "Pre-Diarization Checkpoint" in content
    assert "Pre-diarization line one." in content
    assert "Pre-diarization line two." in content

    # 2. Cancellation during diarization also preserves existing raw file & keeps checkpoint
    token = threading.Event()

    def cancel_behavior(d, calls, audio, kw):
        token.set()
        return ([], {"SPEAKER_00": unit_vector([1, 0]), "SPEAKER_01": unit_vector([0, 1])})

    audio_file_c, _ = _install_cuda_diarizer_mocks(monkeypatch, tmp_path, cancel_behavior)
    res_cancel = dnd_transcribe.run_dnd_session(
        audio_path=str(audio_file_c),
        skip_llm=True,
        device_diarize="cuda",
        output_dir=str(out_dir),
        cancellation_token=token,
    )
    assert res_cancel["cancelled"] is True
    assert existing_raw.read_text(encoding="utf-8") == "**Shaun**: Previous labelled transcript\n"
    assert "**UNKNOWN**" not in existing_raw.read_text(encoding="utf-8")
    assert checkpoint.exists(), "Checkpoint must remain when cancelled during diarization!"
    assert "Pre-diarization line one." in checkpoint.read_text(encoding="utf-8")

    # 3. Normal successful run deletes session_session_log_checkpoint.md once raw output is written
    audio_file_ok, _ = _install_cuda_diarizer_mocks(
        monkeypatch,
        tmp_path,
        lambda d, calls, audio, kw: ([], {"SPEAKER_00": unit_vector([1, 0]), "SPEAKER_01": unit_vector([0, 1])}),
    )
    res_ok = dnd_transcribe.run_dnd_session(
        audio_path=str(audio_file_ok),
        skip_llm=True,
        device_diarize="cuda",
        output_dir=str(out_dir),
        speaker_identify_cb=lambda **k: "Shaun",
    )
    assert res_ok["cancelled"] is False
    assert existing_raw.exists()
    assert not checkpoint.exists(), "Checkpoint must be cleaned up after raw transcript is written!"


def test_r2_1_pyannote_memory_error_triggers_full_oom_recovery_ladder(monkeypatch, tmp_path):
    msg = "batch_size ( 64) is probably too large. Try with a smaller value until memory error disappears."
    is_oom_results = []

    def behavior(d, calls, audio, kw):
        if d.device == "cuda":
            err = MemoryError(msg)
            is_oom_results.append(isinstance(err, MemoryError))
            raise err
        return ([], {"SPEAKER_00": unit_vector([1, 0]), "SPEAKER_01": unit_vector([0, 1])})

    audio_file, state = _install_cuda_diarizer_mocks(monkeypatch, tmp_path, behavior)
    logs = []
    res = dnd_transcribe.run_dnd_session(
        audio_path=str(audio_file),
        skip_llm=True,
        device_diarize="cuda",
        output_dir=str(tmp_path / "out"),
        log_cb=logs.append,
        speaker_identify_cb=lambda **k: "",
    )
    assert res["cancelled"] is False
    assert is_oom_results == [True, True]
    assert state["calls"][0] == {"device": "cuda", "seg_bs": 32, "emb_bs": 16}
    assert state["calls"][1] == {"device": "cuda", "seg_bs": 16, "emb_bs": 8}
    assert state["calls"][2]["device"] == "cpu"
    assert [inst.device for inst in state["instances"]] == ["cuda", "cpu"]
    assert any("CUDA OOM (MemoryError:" in line for line in logs)
    assert any("Falling back to CPU diarization" in line for line in logs)


def test_r2_1_segmentation_only_oom_triggers_retry_at_reduced_batch(monkeypatch, tmp_path):
    monkeypatch.setenv("DIARIZE_SEGMENTATION_BATCH_SIZE", "64")
    monkeypatch.setenv("DIARIZE_EMBEDDING_BATCH_SIZE", "16")

    def behavior(d, calls, audio, kw):
        if len(calls) == 1:
            raise MemoryError("batch_size ( 64) is probably too large. Try with a smaller value until memory error disappears.")
        return ([], {"SPEAKER_00": unit_vector([1, 0]), "SPEAKER_01": unit_vector([0, 1])})

    audio_file, state = _install_cuda_diarizer_mocks(monkeypatch, tmp_path, behavior)
    res = dnd_transcribe.run_dnd_session(
        audio_path=str(audio_file),
        skip_llm=True,
        device_diarize="cuda",
        output_dir=str(tmp_path / "out"),
        speaker_identify_cb=lambda **k: "",
    )
    assert res["cancelled"] is False
    assert state["calls"] == [
        {"device": "cuda", "seg_bs": 64, "emb_bs": 16},
        {"device": "cuda", "seg_bs": 16, "emb_bs": 8},
    ]
    assert len(state["instances"]) == 1


# ---------------------------------------------------------------------------
# v1.5.1: Adaptive VRAM batch sizing, 50% stage cache flush, & cudaErrorUnknown recovery
# ---------------------------------------------------------------------------

def test_v151_select_diarize_batch_sizes_adapts_to_free_vram_and_env(monkeypatch):
    gib = 1024 ** 3
    assert dnd_transcribe._select_diarize_batch_sizes(free_vram_bytes=int(5.0 * gib))[:2] == (32, 16)
    assert dnd_transcribe._select_diarize_batch_sizes(free_vram_bytes=int(3.5 * gib))[:2] == (32, 16)
    assert dnd_transcribe._select_diarize_batch_sizes(free_vram_bytes=int(2.5 * gib))[:2] == (16, 8)
    assert dnd_transcribe._select_diarize_batch_sizes(free_vram_bytes=int(1.2 * gib))[:2] == (8, 4)

    monkeypatch.setenv("DIARIZE_SEGMENTATION_BATCH_SIZE", "48")
    monkeypatch.setenv("DIARIZE_EMBEDDING_BATCH_SIZE", "12")
    assert dnd_transcribe._select_diarize_batch_sizes(free_vram_bytes=int(1.2 * gib))[:2] == (48, 12)


def test_v151_diarization_flushes_cuda_cache_once_at_50_pct_and_throttles_progress(monkeypatch, tmp_path):
    cache_flushes = {"count": 0}
    diarize_progress_events = []

    def behavior(d, calls, audio, kw):
        cb = kw["progress_callback"]
        for pct in (10.1, 10.4, 10.9, 49.5, 50.0, 50.2, 75.0, 100.0):
            cb(pct)
        return ([], {"SPEAKER_00": unit_vector([1, 0]), "SPEAKER_01": unit_vector([0, 1])})

    audio_file, _ = _install_cuda_diarizer_mocks(monkeypatch, tmp_path, behavior)
    # Count only empty_cache calls during diarization
    orig_flush = dnd_transcribe._safe_cuda_empty_cache

    def counting_flush(torch_module=None):
        cache_flushes["count"] += 1
        return True

    monkeypatch.setattr(dnd_transcribe, "_safe_cuda_empty_cache", counting_flush)

    def prog_cb(phase, pct, msg):
        if phase == "Diarization" and "Diarizing audio" in msg:
            diarize_progress_events.append(int(pct))

    res = dnd_transcribe.run_dnd_session(
        audio_path=str(audio_file),
        skip_llm=True,
        device_diarize="cuda",
        output_dir=str(tmp_path / "out"),
        progress_cb=prog_cb,
        speaker_identify_cb=lambda **k: "",
    )
    assert res["cancelled"] is False
    # 10.1/10.4/10.9 collapsed to single 10; 50.0/50.2 collapsed to single 50
    assert diarize_progress_events == [10, 49, 50, 75, 100]
    # Flushed after ASR, after Align, once at 50% stage boundary, and after Diarization
    assert cache_flushes["count"] >= 4


def test_v151_fatal_cuda_unknown_error_recovers_on_cpu_and_survives_poisoned_empty_cache(monkeypatch, tmp_path):
    cuda_poisoned_sim = {"poisoned": False}
    emb_devices_used = []

    def behavior(d, calls, audio, kw):
        if d.device == "cuda":
            cuda_poisoned_sim["poisoned"] = True
            raise RuntimeError(
                "CUDA error: unknown error\n"
                "Search for `cudaErrorUnknown' in https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TYPES.html"
            )
        # CPU recovery succeeds without embeddings so fallback WeSpeaker path is also exercised
        return ([], None)

    audio_file, state = _install_cuda_diarizer_mocks(monkeypatch, tmp_path, behavior)

    def poisoned_empty_cache():
        if cuda_poisoned_sim["poisoned"]:
            raise RuntimeError("CUDA error: unknown error")

    monkeypatch.setattr(dnd_transcribe.torch.cuda, "empty_cache", poisoned_empty_cache)

    class FakeEmbModel:
        def to(self, dev):
            emb_devices_used.append(str(dev))
            return self

    class FakeInference:
        def __init__(self, model, window="whole"):
            pass

        def __call__(self, inp):
            return unit_vector([1.0, 0.0, 0.0, 0.0])

    fake_pyannote = types.ModuleType("pyannote.audio")
    fake_pyannote.Model = types.SimpleNamespace(from_pretrained=lambda *a, **k: FakeEmbModel())
    fake_pyannote.Inference = FakeInference
    monkeypatch.setitem(sys.modules, "pyannote.audio", fake_pyannote)

    logs = []
    res = dnd_transcribe.run_dnd_session(
        audio_path=str(audio_file),
        skip_llm=True,
        device_diarize="cuda",
        output_dir=str(tmp_path / "out"),
        log_cb=logs.append,
        speaker_identify_cb=lambda **k: "",
    )
    assert res["cancelled"] is False
    # Skipped doomed second CUDA attempt: 1 CUDA call -> immediate CPU fallback
    assert [c["device"] for c in state["calls"]] == ["cuda", "cpu"]
    assert [inst.device for inst in state["instances"]] == ["cuda", "cpu"]
    assert any("Fatal CUDA error" in ln for ln in logs)
    # Fallback WeSpeaker model must stay on CPU once CUDA context is poisoned
    assert emb_devices_used == ["cpu"]


def test_v152_tqdm_list_resets_across_alignment_passes_and_throttles(monkeypatch):
    """v1.5.2: TqdmList resets 1..N on each whisperx.align() pass and throttles integer-% spam."""
    events = []
    monkeypatch.setattr(
        dnd_transcribe,
        "report_progress",
        lambda phase, pct, msg="": events.append((phase, pct, msg)),
    )

    items = dnd_transcribe.TqdmList(range(652), desc="Aligning", unit="seg")
    # Pass 1 (text preprocessing) and Pass 2 (GPU forced alignment)
    assert list(items) == list(range(652))
    assert list(items) == list(range(652))

    # Empty list must not divide by zero or emit progress events
    empty_events_start = len(events)
    assert list(dnd_transcribe.TqdmList([], desc="Aligning", unit="seg")) == []
    assert len(events) == empty_events_start

    # Both passes throttled (<= 101 updates per pass instead of 652 each)
    assert len(events) <= 202
    assert all(phase == "Alignment" for phase, _, _ in events)
    assert all(0.0 <= pct <= 100.0 for _, pct, _ in events)
    # Never overflows past 652/652
    assert not any("/652" in msg and int(msg.split("segment ")[1].split("/")[0]) > 652 for _, _, msg in events)
    # Pass 1 ends at 652/652 without suffix; Pass 2 ends at 652/652 (pass 2)
    pass1_msgs = [msg for _, _, msg in events if "(pass 2)" not in msg]
    pass2_msgs = [msg for _, _, msg in events if "(pass 2)" in msg]
    assert pass1_msgs[-1] == "Aligning segment 652/652"
    assert pass2_msgs[0].startswith("Aligning segment 1/652 (pass 2)")
    assert pass2_msgs[-1] == "Aligning segment 652/652 (pass 2)"
