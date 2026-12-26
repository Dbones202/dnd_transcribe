"""Offline tests for single-pass FFmpeg audio normalization and cuDNN startup self-test."""
import subprocess
from types import SimpleNamespace

import numpy as np

import dnd_transcribe


# ---------------------------------------------------------------------------
# Single-pass FFmpeg pipe (load_and_normalize_audio)
# ---------------------------------------------------------------------------

def test_load_and_normalize_audio_single_pass_ffmpeg_pipe(monkeypatch, tmp_path):
    pcm = np.array([0, 16384, -32768], dtype=np.int16)
    captured = {}

    def fake_run(cmd, capture_output=False, check=False, **kwargs):
        captured["cmd"] = cmd
        captured["capture_output"] = capture_output
        captured["check"] = check
        captured["shell"] = kwargs.get("shell", False)
        return SimpleNamespace(stdout=pcm.tobytes(), stderr=b"")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(
        dnd_transcribe.whisperx,
        "load_audio",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("Fallback should not run")),
    )

    audio = dnd_transcribe.load_and_normalize_audio(
        str(tmp_path / "session.mp3"), normalize_audio=True, sample_rate=16000
    )

    cmd = captured["cmd"]
    assert captured["shell"] is not True
    assert captured["capture_output"] is True
    assert captured["check"] is True
    assert cmd[cmd.index("-af") + 1] == "dynaudnorm=f=150:g=15"
    assert cmd[cmd.index("-f") + 1] == "s16le"
    assert cmd[cmd.index("-ac") + 1] == "1"
    assert cmd[cmd.index("-ar") + 1] == "16000"
    assert cmd[-1] == "-"
    assert audio.dtype == np.float32
    np.testing.assert_allclose(audio, pcm.astype(np.float32) / 32768.0, atol=1e-7)
    assert list(tmp_path.glob("*.wav")) == []


def test_load_and_normalize_audio_trims_odd_trailing_byte(monkeypatch):
    pcm = np.array([1000, -1000], dtype=np.int16)
    odd_bytes = pcm.tobytes() + b"\x7f"

    monkeypatch.setattr(
        subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=odd_bytes, stderr=b"")
    )

    audio = dnd_transcribe.load_and_normalize_audio("fake.mp3", normalize_audio=True, sample_rate=16000)
    assert len(audio) == 2
    np.testing.assert_allclose(audio, pcm.astype(np.float32) / 32768.0, atol=1e-7)


def test_load_and_normalize_audio_fallbacks_on_errors(monkeypatch, tmp_path):
    sentinel = np.array([0.1, -0.2], dtype=np.float32)
    fallback_calls = []

    def fake_whisper_load(path, sr=16000):
        fallback_calls.append((path, sr))
        return sentinel

    monkeypatch.setattr(dnd_transcribe.whisperx, "load_audio", fake_whisper_load)

    # 1. Empty stdout
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=b"", stderr=b""))
    out1 = dnd_transcribe.load_and_normalize_audio("a.mp3", normalize_audio=True)
    np.testing.assert_array_equal(out1, sentinel)

    # 2. FileNotFoundError
    def raise_fnf(*a, **k):
        raise FileNotFoundError("ffmpeg missing")

    monkeypatch.setattr(subprocess, "run", raise_fnf)
    out2 = dnd_transcribe.load_and_normalize_audio("b.mp3", normalize_audio=True)
    np.testing.assert_array_equal(out2, sentinel)

    # 3. CalledProcessError
    def raise_cpe(*a, **k):
        raise subprocess.CalledProcessError(1, ["ffmpeg"], stderr=b"decode error")

    monkeypatch.setattr(subprocess, "run", raise_cpe)
    out3 = dnd_transcribe.load_and_normalize_audio("c.mp3", normalize_audio=True)
    np.testing.assert_array_equal(out3, sentinel)

    assert len(fallback_calls) == 3
    log_text = (tmp_path / "metrics.log").read_text(encoding="utf-8")
    assert "empty PCM" in log_text
    assert "not found" in log_text
    assert "FFmpeg failed" in log_text


def test_load_and_normalize_audio_disabled_calls_whisperx_directly(monkeypatch):
    sentinel = np.array([0.25], dtype=np.float32)
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(AssertionError("FFmpeg should not run"))
    )
    monkeypatch.setattr(dnd_transcribe.whisperx, "load_audio", lambda path, sr=16000: sentinel)

    out = dnd_transcribe.load_and_normalize_audio("raw.mp3", normalize_audio=False, sample_rate=16000)
    np.testing.assert_array_equal(out, sentinel)


# ---------------------------------------------------------------------------
# cuDNN startup self-test (configure_cudnn_safely)
# ---------------------------------------------------------------------------

def _make_fake_torch(cuda_avail=True, cudnn_avail=True, fail_exc=None, probe_counter=None):
    class _Ctx:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class _Layer:
        def __init__(self, *args, **kwargs):
            pass

        def cuda(self):
            return self

        def __call__(self, x):
            if probe_counter is not None:
                probe_counter["calls"] += 1
            if fail_exc is not None:
                raise fail_exc
            return x

    cudnn_ns = SimpleNamespace(
        enabled=True,
        allow_tf32=False,
        is_available=lambda: cudnn_avail,
        version=lambda: 90100,
    )
    matmul_ns = SimpleNamespace(allow_tf32=False)
    return SimpleNamespace(
        backends=SimpleNamespace(cudnn=cudnn_ns, cuda=SimpleNamespace(matmul=matmul_ns)),
        cuda=SimpleNamespace(
            is_available=lambda: cuda_avail,
            synchronize=lambda: None,
            get_device_name=lambda idx=0: "Fake RTX GPU",
        ),
        nn=SimpleNamespace(Conv1d=_Layer, Conv2d=_Layer, LSTM=_Layer),
        no_grad=lambda: _Ctx(),
        zeros=lambda shape, device=None: ("zeros", shape, device),
    )


def test_configure_cudnn_safely_passes_and_enables_tf32():
    fake_torch = _make_fake_torch(cuda_avail=True, cudnn_avail=True)
    ok, msg = dnd_transcribe.configure_cudnn_safely(torch_module=fake_torch)

    assert ok is True
    assert "90100" in msg
    assert "Fake RTX GPU" in msg
    assert fake_torch.backends.cudnn.enabled is True
    assert fake_torch.backends.cudnn.allow_tf32 is True
    assert fake_torch.backends.cuda.matmul.allow_tf32 is True


def test_configure_cudnn_safely_disables_cudnn_on_error_127():
    fake_torch = _make_fake_torch(fail_exc=RuntimeError("cudnnGetLibConfig Error 127"))
    ok, msg = dnd_transcribe.configure_cudnn_safely(torch_module=fake_torch)

    assert ok is False
    assert "Error 127" in msg
    assert fake_torch.backends.cudnn.enabled is False


def test_configure_cudnn_safely_cuda_unavailable():
    fake_torch = _make_fake_torch(cuda_avail=False, cudnn_avail=True)
    ok, msg = dnd_transcribe.configure_cudnn_safely(torch_module=fake_torch)
    assert ok is False
    assert "unavailable" in msg.lower()


def test_configure_cudnn_safely_env_disable(monkeypatch):
    counter = {"calls": 0}
    fake_torch = _make_fake_torch(probe_counter=counter)
    monkeypatch.setenv("DND_DISABLE_CUDNN", "1")

    ok, msg = dnd_transcribe.configure_cudnn_safely(torch_module=fake_torch)
    assert ok is False
    assert "DND_DISABLE_CUDNN" in msg
    assert fake_torch.backends.cudnn.enabled is False
    assert counter["calls"] == 0


def test_configure_cudnn_safely_caches_and_force_probe_reruns(monkeypatch):
    counter = {"calls": 0}
    fake_torch = _make_fake_torch(probe_counter=counter)
    monkeypatch.setattr(dnd_transcribe, "torch", fake_torch)
    monkeypatch.setattr(dnd_transcribe, "_CUDNN_PROBE_RESULT", None)

    ok1, _ = dnd_transcribe.configure_cudnn_safely(force_probe=False)
    calls_after_first = counter["calls"]
    assert ok1 is True
    assert calls_after_first == 3  # Conv1d, Conv2d, LSTM

    ok2, _ = dnd_transcribe.configure_cudnn_safely(force_probe=False)
    assert ok2 is True
    assert counter["calls"] == calls_after_first  # Cached!

    ok3, _ = dnd_transcribe.configure_cudnn_safely(force_probe=True)
    assert ok3 is True
    assert counter["calls"] == calls_after_first + 3  # Re-ran probe!


def test_configure_cudnn_safely_env_disable_overrides_cached_pass(monkeypatch):
    counter = {"calls": 0}
    fake_torch = _make_fake_torch(probe_counter=counter)
    monkeypatch.setattr(dnd_transcribe, "torch", fake_torch)
    monkeypatch.setattr(dnd_transcribe, "_CUDNN_PROBE_RESULT", None)

    ok1, _ = dnd_transcribe.configure_cudnn_safely(force_probe=False)
    assert ok1 is True
    assert fake_torch.backends.cudnn.enabled is True

    monkeypatch.setenv("DND_DISABLE_CUDNN", "1")
    ok2, msg2 = dnd_transcribe.configure_cudnn_safely(force_probe=False)
    assert ok2 is False
    assert "DND_DISABLE_CUDNN" in msg2
    assert fake_torch.backends.cudnn.enabled is False
