"""Offline P1-2 regression tests for GUI confirmation prompts, completion dialogs, and cancel events."""
import queue
import threading
import types

import dnd_gui


class _DummyWidget:
    def __init__(self):
        self.last_config = {}

    def config(self, **kwargs):
        self.last_config.update(kwargs)


def test_p1_2_make_confirm_paid_cb_message_includes_details():
    app = object.__new__(dnd_gui.DnDTranscribeApp)
    app._is_closing = False
    app.pipeline_queue = queue.Queue()
    app._pending_sync_lock = threading.Lock()
    app._pending_sync_events = []

    captured_msg = {}

    def respond():
        msg = app.pipeline_queue.get(timeout=2.0)
        captured_msg.update(msg)
        msg["container"]["allowed"] = True
        msg["event"].set()

    t = threading.Thread(target=respond, daemon=True)
    t.start()

    cb = app._make_confirm_paid_cb()
    allowed = cb("gemini-4-hydrogen", 500, 2, 12345)
    t.join(timeout=2.0)

    assert allowed is True
    assert captured_msg["type"] == "CONFIRM_PAID"
    prompt = captured_msg["prompt"]
    assert "gemini-4-hydrogen" in prompt
    assert "500" in prompt
    assert "2" in prompt
    assert "12,345" in prompt
    assert "paid" in prompt.lower()
    assert "gemini" in prompt.lower()


def test_p1_2_on_refine_completed_all_four_states(monkeypatch):
    info_calls = []
    warn_calls = []
    monkeypatch.setattr(
        dnd_gui.messagebox,
        "showinfo",
        lambda title, message, **kw: info_calls.append((title, message)),
    )
    monkeypatch.setattr(
        dnd_gui.messagebox,
        "showwarning",
        lambda title, message, **kw: warn_calls.append((title, message)),
    )

    populated = []
    app = object.__new__(dnd_gui.DnDTranscribeApp)
    app.lbl_status = _DummyWidget()
    app.active_diff_path = None
    app._populate_diff_tree = lambda d: populated.append(d)

    # 1. Cancelled
    app._on_refine_completed({"cancelled": True, "stats": {"cancelled": True}})
    assert info_calls[-1][0] == "Refinement Cancelled"
    assert "cancelled" in app.lbl_status.last_config["text"].lower()

    # 2. Dry run (must display exact estimated_prompt_tokens and total batch count!)
    app._on_refine_completed({
        "dry_run": True,
        "provider": "gemini (gemini-4-hydrogen)",
        "stats": {
            "provider": "gemini (gemini-4-hydrogen)",
            "total": 4,
            "estimated_prompt_tokens": 9876,
            "glossary_loaded": True,
            "dry_run": True,
        },
    })
    assert info_calls[-1][0] == "Dry Run Complete"
    assert "9,876" in info_calls[-1][1]
    assert "Batches: 4" in info_calls[-1][1]
    assert "Loaded" in info_calls[-1][1]

    # 3. Skipped reason
    app._on_refine_completed({
        "refined_path": None,
        "diff_path": None,
        "skipped_reason": "paid_api_guard",
        "provider": "gemini (gemini-4-hydrogen)",
        "stats": {
            "provider": "gemini (gemini-4-hydrogen)",
            "total": 3,
            "estimated_prompt_tokens": 5432,
            "skipped_reason": "paid_api_guard",
        },
    })
    assert warn_calls[-1][0] == "AI Refinement Skipped"
    assert "paid_api_guard" in warn_calls[-1][1]
    assert "No files were overwritten" in warn_calls[-1][1]
    assert "5,432" in warn_calls[-1][1]
    assert "Batches: 3" in warn_calls[-1][1]

    # 4. Success
    diff_payload = {"total_lines": 10, "num_modified": 2, "modified_lines": []}
    app._on_refine_completed({
        "refined_path": "E:/tmp/ep_session_log_refined.md",
        "diff_path": "E:/tmp/ep_ai_diff.md",
        "diff_results": diff_payload,
        "stats": {"completed": 1, "total": 1},
    })
    assert info_calls[-1][0] == "Refinement Complete"
    assert "ep_session_log_refined.md" in info_calls[-1][1]
    assert "ep_ai_diff.md" in info_calls[-1][1]
    assert populated == [diff_payload]
    assert app.active_diff_path == "E:/tmp/ep_ai_diff.md"


def test_p1_2_refine_cancellation_event_is_independent_of_main_cancellation():
    app = object.__new__(dnd_gui.DnDTranscribeApp)
    app.cancellation_event = threading.Event()
    app.refine_cancellation_event = threading.Event()
    app.lbl_status = _DummyWidget()
    app.btn_stop_refine = _DummyWidget()
    app._append_console = lambda *a, **k: None

    # Starting/clearing standalone refine event must NOT clear main cancellation_event
    app.cancellation_event.set()
    app.refine_cancellation_event.clear()
    assert app.cancellation_event.is_set() is True

    # Stopping standalone refine must NOT alter main cancellation_event
    app.cancellation_event.clear()
    app._on_stop_standalone_refine()
    assert app.refine_cancellation_event.is_set() is True
    assert app.cancellation_event.is_set() is False


class _DummyBanner:
    def pack(self, **kwargs):
        pass


def _make_dummy_pipeline_app():
    app = object.__new__(dnd_gui.DnDTranscribeApp)
    app.is_running = True
    app.btn_start = _DummyWidget()
    app.btn_stop = _DummyWidget()
    app.lbl_status = _DummyWidget()
    app.btn_open_refined = _DummyWidget()
    app.btn_open_diff = _DummyWidget()
    app.progress_bar = {"value": 0}
    app.lbl_progress_pct = _DummyWidget()
    app.stage_box = types.SimpleNamespace(master=types.SimpleNamespace(master=None))
    app.output_banner = _DummyBanner()
    app._append_console = lambda *a, **k: None
    app._highlight_stage = lambda *a, **k: None
    app._refresh_voice_library = lambda *a, **k: None
    app._populate_diff_tree = lambda *a, **k: None
    app.active_diff_path = None
    return app


def test_r2_4_gui_on_refine_completed_partial_and_all_batches_failed(monkeypatch):
    warn_calls = []
    monkeypatch.setattr(
        dnd_gui.messagebox,
        "showwarning",
        lambda title, message, **kw: warn_calls.append((title, message)),
    )
    monkeypatch.setattr(
        dnd_gui.messagebox,
        "showinfo",
        lambda title, message, **kw: (_ for _ in ()).throw(AssertionError(f"Unexpected showinfo: {title}")),
    )

    populated = []
    app = object.__new__(dnd_gui.DnDTranscribeApp)
    app.lbl_status = _DummyWidget()
    app.active_diff_path = None
    app._populate_diff_tree = lambda d: populated.append(d)

    # 1. Partial refinement
    app._on_refine_completed({
        "refined_path": "E:/tmp/ep_session_log_refined_partial.md",
        "diff_path": "E:/tmp/ep_ai_diff_partial.md",
        "partial": True,
        "abort_reason": "rate_limit_exhausted",
        "provider": "gemini (gemini-test)",
        "stats": {"partial": True, "abort_reason": "rate_limit_exhausted", "completed": 1, "total": 2, "failed": 1},
    })
    assert warn_calls[-1][0] == "Partial Refinement Saved"
    assert "rate_limit_exhausted" in warn_calls[-1][1]
    assert "preserved" in warn_calls[-1][1].lower()
    assert "partial" in app.lbl_status.last_config["text"].lower()

    # 2. all_batches_failed
    app._on_refine_completed({
        "refined_path": None,
        "diff_path": None,
        "skipped_reason": "all_batches_failed",
        "provider": "gemini (gemini-test)",
        "stats": {"completed": 0, "failed": 2, "total": 2, "skipped_reason": "all_batches_failed"},
    })
    assert warn_calls[-1][0] == "AI Refinement Skipped"
    assert "all_batches_failed" in warn_calls[-1][1]
    assert "No files were overwritten" in warn_calls[-1][1]


def test_r2_4_gui_on_pipeline_completed_partial_and_all_batches_failed(monkeypatch):
    warn_calls = []
    monkeypatch.setattr(
        dnd_gui.messagebox,
        "showwarning",
        lambda title, message, **kw: warn_calls.append((title, message)),
    )
    monkeypatch.setattr(
        dnd_gui.messagebox,
        "showinfo",
        lambda title, message, **kw: (_ for _ in ()).throw(AssertionError(f"Unexpected showinfo: {title}")),
    )

    app = _make_dummy_pipeline_app()

    # 1. Partial refinement
    app._on_pipeline_completed({
        "raw_path": "E:/tmp/ep_session_log_raw.md",
        "refined_path": "E:/tmp/ep_session_log_refined_partial.md",
        "diff_path": "E:/tmp/ep_ai_diff_partial.md",
        "partial": True,
        "abort_reason": "rate_limit_exhausted",
        "stats": {"partial": True, "abort_reason": "rate_limit_exhausted", "completed": 1, "total": 2, "failed": 1},
    })
    assert warn_calls[-1][0] == "Transcription Complete (Partial Refinement)"
    assert "rate_limit_exhausted" in warn_calls[-1][1]
    assert "preserved" in warn_calls[-1][1].lower()
    assert "partial" in app.lbl_status.last_config["text"].lower()

    # 2. all_batches_failed
    app._on_pipeline_completed({
        "raw_path": "E:/tmp/ep_session_log_raw.md",
        "refined_path": None,
        "diff_path": None,
        "skipped_reason": "all_batches_failed",
        "stats": {"completed": 0, "failed": 2, "total": 2, "skipped_reason": "all_batches_failed"},
    })
    assert warn_calls[-1][0] == "Transcription Complete (Refinement Failed)"
    assert "all_batches_failed" in warn_calls[-1][1]
    assert "No refined file was overwritten" in warn_calls[-1][1]


def test_r3_3_gui_mixed_content_failures_show_warning(monkeypatch):
    warn_calls = []
    monkeypatch.setattr(
        dnd_gui.messagebox,
        "showwarning",
        lambda title, message, **kw: warn_calls.append((title, message)),
    )
    monkeypatch.setattr(
        dnd_gui.messagebox,
        "showinfo",
        lambda title, message, **kw: (_ for _ in ()).throw(AssertionError(f"Unexpected showinfo: {title}")),
    )

    # 1. _on_refine_completed
    refine_app = object.__new__(dnd_gui.DnDTranscribeApp)
    refine_app.lbl_status = _DummyWidget()
    refine_app.active_diff_path = None
    refine_app._populate_diff_tree = lambda d: None

    refine_app._on_refine_completed({
        "refined_path": "E:/tmp/ep_session_log_refined.md",
        "diff_path": "E:/tmp/ep_ai_diff.md",
        "partial": False,
        "diff_results": {"total_lines": 10, "num_modified": 2, "modified_lines": []},
        "stats": {"completed": 4, "failed": 3, "total": 7},
    })
    assert len(warn_calls) == 1
    assert "3 batch(es) kept raw" in warn_calls[-1][1]
    assert "3 batch(es) kept raw" in refine_app.lbl_status.last_config["text"]

    # 2. _on_pipeline_completed
    pipe_app = _make_dummy_pipeline_app()
    pipe_app._on_pipeline_completed({
        "raw_path": "E:/tmp/ep_session_log_raw.md",
        "refined_path": "E:/tmp/ep_session_log_refined.md",
        "diff_path": "E:/tmp/ep_ai_diff.md",
        "partial": False,
        "stats": {"completed": 4, "failed": 3, "total": 7},
    })
    assert len(warn_calls) == 2
    assert "3 batch(es) kept raw" in warn_calls[-1][1]
    assert "3 batch(es) kept raw" in pipe_app.lbl_status.last_config["text"]
