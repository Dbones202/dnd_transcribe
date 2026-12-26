"""Offline tests for Gemini structured JSON refinement, retries, concurrency, and diff reporting."""
import datetime
import email.utils
import http.client
import json
import threading
import time
import urllib.error
import urllib.request

import pytest

import dnd_transcribe
from conftest import (
    FakeHTTPResponse,
    make_gemini_response,
    make_http_error,
    make_transcript_line,
    make_transcript_lines,
)


# ---------------------------------------------------------------------------
# Concurrent batch ordering (_refine_with_gemini)
# ---------------------------------------------------------------------------

def test_refine_with_gemini_concurrent_preserves_exact_order(monkeypatch):
    lines = make_transcript_lines(8, speaker="Alice", text_prefix="Raw")
    lock = threading.Lock()
    active_count = 0
    max_active = 0

    def fake_process_chunk(
        chunk,
        api_key,
        model,
        system_prompt,
        batch_label,
        sleep_fn=time.sleep,
        cancellation_token=None,
        abort_event=None,
        usage_meta=None,
    ):
        nonlocal active_count, max_active
        batch_num = int(batch_label.split("/")[0]) - 1
        with lock:
            active_count += 1
            max_active = max(max_active, active_count)
        try:
            # Batch 0 sleeps much longer than batches 1, 2, 3 so futures finish out of order.
            time.sleep(0.08 if batch_num == 0 else 0.01)
            refined = [ln.replace("Raw", "Refined") for ln in chunk]
            if usage_meta is not None:
                usage_meta["thoughts_tokens"] = batch_num
            return refined, 1, 0, 100 + batch_num, 20 + batch_num
        finally:
            with lock:
                active_count -= 1

    monkeypatch.setattr(dnd_transcribe, "_process_gemini_chunk_adaptive", fake_process_chunk)

    progress_events = []
    out_lines, stats = dnd_transcribe._refine_with_gemini(
        lines,
        api_key="fake-key",
        progress_cb=lambda phase, pct, msg: progress_events.append((phase, pct, msg)),
        model="gemini-test",
        batch_size=2,
        concurrency=4,
    )

    assert max_active >= 2, f"Expected concurrent execution, got max_active={max_active}"
    assert out_lines == [ln.replace("Raw", "Refined") for ln in lines]
    assert stats["total"] == 4
    assert stats["completed"] == 4
    assert stats["failed"] == 0
    assert stats["prompt_tokens"] == sum(100 + i for i in range(4))
    assert stats["output_tokens"] == sum(20 + i for i in range(4))
    assert stats["thoughts_tokens"] == sum(range(4))
    assert len(progress_events) == 4


def test_refine_with_gemini_empty_input():
    out_lines, stats = dnd_transcribe._refine_with_gemini(
        [], api_key="fake-key", model="gemini-test", batch_size=25, concurrency=2
    )
    assert out_lines == []
    assert stats["total"] == 0
    assert stats["completed"] == 0
    assert stats["failed"] == 0


# ---------------------------------------------------------------------------
# Retry & backoff (_send_gemini_batch_request)
# ---------------------------------------------------------------------------

def test_send_gemini_429_retry_after_header_and_cap(monkeypatch):
    chunk = make_transcript_lines(2, speaker="Bob", text_prefix="Spell")
    calls = []
    sleeps = []

    def fake_urlopen(req, timeout=None):
        calls.append(req)
        assert req.get_header("X-goog-api-key") == "test-key"
        assert "test-key" not in req.full_url
        if len(calls) == 1:
            raise make_http_error(429, headers={"Retry-After": "5"})
        if len(calls) == 2:
            raise make_http_error(429, headers={"Retry-After": "999"})
        return make_gemini_response(
            [{"id": 0, "text": "Spell zero."}, {"id": 1, "text": "Spell one."}],
            prompt_tokens=42,
            output_tokens=18,
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    out, usage = dnd_transcribe._send_gemini_batch_request(
        chunk, "test-key", "gemini-test", "system", sleep_fn=sleeps.append
    )

    assert len(calls) == 3
    assert sleeps == [5.0, 60.0]
    assert out is not None
    assert out[0].endswith("**Bob**: Spell zero.")
    assert out[1].endswith("**Bob**: Spell one.")
    assert usage == {"prompt_tokens": 42, "output_tokens": 18, "thoughts_tokens": 0, "error_kind": None}


def test_send_gemini_500_retries_and_succeeds(monkeypatch):
    chunk = make_transcript_lines(1, speaker="DM", text_prefix="Roll")
    attempts = 0
    sleeps = []

    def fake_urlopen(req, timeout=None):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise make_http_error(500, body="server boom")
        return make_gemini_response([{"id": 0, "text": "Roll initiative!"}], prompt_tokens=10, output_tokens=5)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    out, usage = dnd_transcribe._send_gemini_batch_request(
        chunk, "test-key", "gemini-test", "system", sleep_fn=sleeps.append
    )
    assert attempts == 2
    assert sleeps == [2.0]
    assert out is not None and out[0].endswith("**DM**: Roll initiative!")
    assert usage == {"prompt_tokens": 10, "output_tokens": 5, "thoughts_tokens": 0, "error_kind": None}


def test_send_gemini_503_exhausts_three_attempts(monkeypatch):
    chunk = make_transcript_lines(2, speaker="DM", text_prefix="Boom")
    attempts = 0
    sleeps = []

    def fake_urlopen(req, timeout=None):
        nonlocal attempts
        attempts += 1
        raise make_http_error(503, body="unavailable")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    out, usage = dnd_transcribe._send_gemini_batch_request(
        chunk, "test-key", "gemini-test", "system", sleep_fn=sleeps.append
    )
    assert attempts == 3
    assert sleeps == [2.0, 4.0]
    assert out is None
    assert usage == {
        "prompt_tokens": 0,
        "output_tokens": 0,
        "thoughts_tokens": 0,
        "error_kind": "transient_exhausted",
    }


@pytest.mark.parametrize("code", [400, 403])
def test_send_gemini_non_retryable_http_errors(monkeypatch, code):
    chunk = make_transcript_lines(2, speaker="Alice")
    attempts = 0
    sleeps = []

    def fake_urlopen(req, timeout=None):
        nonlocal attempts
        attempts += 1
        raise make_http_error(code, body="bad request")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    out, usage = dnd_transcribe._send_gemini_batch_request(
        chunk, "test-key", "gemini-test", "system", sleep_fn=sleeps.append
    )
    assert attempts == 1
    assert sleeps == []
    assert out is None
    assert usage == {
        "prompt_tokens": 0,
        "output_tokens": 0,
        "thoughts_tokens": 0,
        "error_kind": "fatal_http",
    }


def test_send_gemini_urlerror_and_timeouterror_retry(monkeypatch):
    chunk = make_transcript_lines(1, speaker="Alice")
    attempts = 0
    sleeps = []

    def fake_urlopen(req, timeout=None):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise urllib.error.URLError("temp dns failure")
        if attempts == 2:
            raise TimeoutError("timed out")
        return make_gemini_response([{"id": 0, "text": "Recovered."}])

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    out, _ = dnd_transcribe._send_gemini_batch_request(
        chunk, "test-key", "gemini-test", "system", sleep_fn=sleeps.append
    )
    assert attempts == 3
    assert sleeps == [2.0, 4.0]
    assert out is not None and out[0].endswith("**Alice**: Recovered.")


def test_send_gemini_missing_ids_below_90_percent_returns_none(monkeypatch):
    chunk = make_transcript_lines(10, speaker="Alice")
    items = [{"id": i, "text": f"Ref {i}"} for i in range(8)]  # 8/10 = 80% < 90%

    monkeypatch.setattr(
        urllib.request, "urlopen", lambda req, timeout=None: make_gemini_response(items, 50, 25)
    )

    out, usage = dnd_transcribe._send_gemini_batch_request(
        chunk, "test-key", "gemini-test", "system", sleep_fn=lambda _: None
    )
    assert out is None
    assert usage == {
        "prompt_tokens": 50,
        "output_tokens": 25,
        "thoughts_tokens": 0,
        "error_kind": "content",
    }


def test_send_gemini_malformed_json_and_empty_candidates(monkeypatch):
    chunk = make_transcript_lines(2, speaker="Alice")

    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout=None: make_gemini_response([], raw_text="{not valid json"),
    )
    out_bad, _ = dnd_transcribe._send_gemini_batch_request(
        chunk, "test-key", "gemini-test", "system", sleep_fn=lambda _: None
    )
    assert out_bad is None

    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout=None: make_gemini_response([], include_candidates=False),
    )
    out_empty, _ = dnd_transcribe._send_gemini_batch_request(
        chunk, "test-key", "gemini-test", "system", sleep_fn=lambda _: None
    )
    assert out_empty is None


def test_send_gemini_blank_text_falls_back_to_original_preserving_prefix(monkeypatch):
    chunk = [
        make_transcript_line(0, speaker="Shaun (goblin)", text="Original goblin line."),
        make_transcript_line(1, speaker="Alice", text="Original alice line."),
    ]
    items = [
        {"id": 0, "text": "   "},
        {"id": 1, "text": "Refined\nalice line."},
    ]
    monkeypatch.setattr(
        urllib.request, "urlopen", lambda req, timeout=None: make_gemini_response(items)
    )

    out, _ = dnd_transcribe._send_gemini_batch_request(
        chunk, "test-key", "gemini-test", "system", sleep_fn=lambda _: None
    )
    assert out == [
        "[00:00:00 - 00:00:04] **Shaun (goblin)**: Original goblin line.",
        "[00:00:05 - 00:00:09] **Alice**: Refined alice line.",
    ]


# ---------------------------------------------------------------------------
# Adaptive chunk splitting (_process_gemini_chunk_adaptive)
# ---------------------------------------------------------------------------

def test_adaptive_split_60_lines_into_30_plus_30_sums_tokens(monkeypatch):
    lines = make_transcript_lines(60, speaker="Alice", text_prefix="Raw")
    seen_sizes = []

    def fake_send(chunk, api_key, model, system_prompt, sleep_fn=time.sleep, cancellation_token=None):
        seen_sizes.append(len(chunk))
        if len(chunk) == 60:
            return None, {"prompt_tokens": 300, "output_tokens": 10, "thoughts_tokens": 0, "error_kind": "content"}
        if len(chunk) == 30:
            refined = [ln.replace("Raw", "Fixed") for ln in chunk]
            if chunk[0] == lines[0]:
                return refined, {"prompt_tokens": 160, "output_tokens": 80, "thoughts_tokens": 0, "error_kind": None}
            return refined, {"prompt_tokens": 170, "output_tokens": 90, "thoughts_tokens": 0, "error_kind": None}
        raise AssertionError(f"Unexpected chunk size: {len(chunk)}")

    monkeypatch.setattr(dnd_transcribe, "_send_gemini_batch_request", fake_send)

    out, ok, fail, in_tok, out_tok = dnd_transcribe._process_gemini_chunk_adaptive(
        lines, "k", "gemini-test", "sys", "1/1"
    )

    assert seen_sizes == [60, 30, 30]
    assert out == [ln.replace("Raw", "Fixed") for ln in lines]
    assert ok == 2
    assert fail == 0
    assert in_tok == 300 + 160 + 170
    assert out_tok == 10 + 80 + 90


def test_adaptive_split_25_or_fewer_returns_raw_with_fail_1(monkeypatch):
    lines = make_transcript_lines(25, speaker="Alice", text_prefix="Raw")

    monkeypatch.setattr(
        dnd_transcribe,
        "_send_gemini_batch_request",
        lambda *args, **kwargs: (None, {"prompt_tokens": 50, "output_tokens": 5}),
    )

    out, ok, fail, in_tok, out_tok = dnd_transcribe._process_gemini_chunk_adaptive(
        lines, "k", "gemini-test", "sys", "1/1"
    )
    assert out == lines
    assert ok == 0
    assert fail == 1
    assert in_tok == 50
    assert out_tok == 5


# ---------------------------------------------------------------------------
# Line parsing (_split_transcript_line)
# ---------------------------------------------------------------------------

def test_split_transcript_line_variants():
    p1, s1, t1 = dnd_transcribe._split_transcript_line(
        "[00:01:02 - 00:01:10] **Alice**: I roll for stealth."
    )
    assert p1 == "[00:01:02 - 00:01:10] **Alice**: "
    assert s1 == "Alice"
    assert t1 == "I roll for stealth."

    p2, s2, t2 = dnd_transcribe._split_transcript_line(
        "[0:05:10 - 0:05:15] **Shaun (goblin)**: Shiny coins!"
    )
    assert p2 == "[0:05:10 - 0:05:15] **Shaun (goblin)**: "
    assert s2 == "Shaun (goblin)"
    assert t2 == "Shiny coins!"

    p3, s3, t3 = dnd_transcribe._split_transcript_line(
        "[00:09:00 - 00:09:03] **Shaun (bg)**: Yeah."
    )
    assert p3 == "[00:09:00 - 00:09:03] **Shaun (bg)**: "
    assert s3 == "Shaun (bg)"
    assert t3 == "Yeah."

    p4, s4, t4 = dnd_transcribe._split_transcript_line("Unformatted plain line")
    assert (p4, s4, t4) == ("", "", "Unformatted plain line")


# ---------------------------------------------------------------------------
# Diff report (generate_ai_diff)
# ---------------------------------------------------------------------------

def test_generate_ai_diff_includes_metadata_and_table(tmp_path):
    raw_lines = [
        "[00:00:00 - 00:00:05] **Alice**: I cast elder itch blast | twice.",
        "[00:00:05 - 00:00:10] **Bob**: Same line unchanged.",
        "[00:00:10 - 00:00:15] **SPEAKER_01**: Watch the tea fling.",
    ]
    refined_lines = [
        "[00:00:00 - 00:00:05] **Alice**: I cast Eldritch Blast | twice.",
        "[00:00:05 - 00:00:10] **Bob**: Same line unchanged.",
        "[00:00:10 - 00:00:15] **Shaun**: Watch the tiefling.",
    ]
    diff_path = tmp_path / "session_ai_diff.md"
    stats = {
        "completed": 1,
        "total": 1,
        "failed": 0,
        "provider": "gemini (gemini-test)",
        "prompt_tokens": 1234,
        "output_tokens": 567,
        "glossary_loaded": True,
        "dry_run": True,
        "estimated_prompt_tokens": 1200,
        "skipped_reason": "paid_api_guard",
    }

    res = dnd_transcribe.generate_ai_diff(
        raw_lines=raw_lines,
        refined_lines=refined_lines,
        diff_output_path=str(diff_path),
        session_name="ep42",
        duration_str="0:00:12",
        batch_stats=stats,
    )

    assert res["total_lines"] == 3
    assert res["num_modified"] == 2
    assert round(res["pct_modified"], 1) == 66.7

    content = diff_path.read_text(encoding="utf-8")
    assert "| **Provider** | gemini (gemini-test) |" in content
    assert "| **Token Usage** | 1,234 in + 567 out = 1,801 total |" in content
    assert "| **Campaign Glossary** | Loaded |" in content
    assert "| **Dry Run** | Yes (~1,200 est. prompt tokens) |" in content
    assert "| **Skipped Reason** | paid_api_guard |" in content
    assert "elder itch blast \\| twice." in content
    assert "SPEAKER_01 -> Shaun" in content
    assert "100% line alignment preserved" in content


# ---------------------------------------------------------------------------
# P1-3: No failure request amplification & HTTP-date Retry-After
# ---------------------------------------------------------------------------

def test_p1_3_http_403_single_batch_no_split(monkeypatch):
    lines = make_transcript_lines(250, speaker="Alice", text_prefix="Raw")
    calls = 0

    def fake_urlopen(req, timeout=None):
        nonlocal calls
        calls += 1
        raise make_http_error(403, body="forbidden")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    abort_event = threading.Event()
    usage_meta = {}
    out, ok, fail, _, _ = dnd_transcribe._process_gemini_chunk_adaptive(
        lines, "k", "gemini-test", "sys", "1/1",
        sleep_fn=lambda _: None, abort_event=abort_event, usage_meta=usage_meta,
    )
    assert calls == 1
    assert out == lines
    assert ok == 0
    assert fail == 1
    assert abort_event.is_set() is True
    assert usage_meta["abort_reason"] == "fatal_http"


def test_p1_3_http_403_aborts_remaining_batches_without_splitting(monkeypatch):
    lines = make_transcript_lines(750, speaker="Alice", text_prefix="Raw")
    calls = 0
    lock = threading.Lock()

    def fake_urlopen(req, timeout=None):
        nonlocal calls
        with lock:
            calls += 1
        raise make_http_error(403, body="api key rejected")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    out, stats = dnd_transcribe._refine_with_gemini(
        lines, api_key="bad-key", model="gemini-test", batch_size=250, concurrency=1, sleep_fn=lambda _: None
    )
    assert calls == 1, f"Expected fatal 403 to abort remaining batches, got {calls} calls"
    assert out == lines
    assert stats["completed"] == 0
    assert stats["skipped_reason"] == "fatal_http"
    assert stats["abort_reason"] == "fatal_http"


def test_p1_3_http_403_concurrent_batches_never_split(monkeypatch):
    lines = make_transcript_lines(750, speaker="Alice", text_prefix="Raw")
    calls = 0
    lock = threading.Lock()

    def fake_urlopen(req, timeout=None):
        nonlocal calls
        with lock:
            calls += 1
        time.sleep(0.01)
        raise make_http_error(403, body="api key rejected")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    out, stats = dnd_transcribe._refine_with_gemini(
        lines, api_key="bad-key", model="gemini-test", batch_size=250, concurrency=3, sleep_fn=lambda _: None
    )
    assert 1 <= calls <= 3, f"Expected at most 3 concurrent calls with zero splitting, got {calls}"
    assert out == lines
    assert stats["completed"] == 0
    assert stats["skipped_reason"] == "fatal_http"


def test_p1_3_http_429_exhausted_exactly_three_calls_no_split(monkeypatch):
    lines = make_transcript_lines(250, speaker="Alice", text_prefix="Raw")
    calls = 0
    sleeps = []

    def fake_urlopen(req, timeout=None):
        nonlocal calls
        calls += 1
        raise make_http_error(429, body="quota exceeded")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    # Direct _send_gemini_batch_request check
    res, usage = dnd_transcribe._send_gemini_batch_request(
        lines, "k", "gemini-test", "sys", sleep_fn=sleeps.append
    )
    assert res is None
    assert calls == 3
    assert usage["error_kind"] == "rate_limit_exhausted"

    # Full _process_gemini_chunk_adaptive check (must NOT amplify 3 -> 93!)
    calls = 0
    sleeps.clear()
    abort_event = threading.Event()
    usage_meta = {}
    out, ok, fail, _, _ = dnd_transcribe._process_gemini_chunk_adaptive(
        lines, "k", "gemini-test", "sys", "1/1",
        sleep_fn=sleeps.append, abort_event=abort_event, usage_meta=usage_meta,
    )
    assert calls == 3, f"Expected EXACTLY 3 HTTP calls (no split amplification), got {calls}"
    assert sleeps == [2.0, 4.0]
    assert out == lines
    assert ok == 0
    assert fail == 1
    assert abort_event.is_set() is True
    assert usage_meta["abort_reason"] == "rate_limit_exhausted"


def test_p1_3_parse_retry_after_http_dates_and_bounds():
    now = datetime.datetime.now(datetime.timezone.utc)
    future_12s = email.utils.format_datetime(now + datetime.timedelta(seconds=12), usegmt=True)
    far_future = email.utils.format_datetime(now + datetime.timedelta(seconds=600), usegmt=True)
    past = email.utils.format_datetime(now - datetime.timedelta(seconds=30), usegmt=True)

    parsed_future = dnd_transcribe._parse_retry_after(future_12s, default_wait=2.0)
    assert 8.0 <= parsed_future <= 13.0

    assert dnd_transcribe._parse_retry_after(far_future, default_wait=2.0) == 60.0
    assert dnd_transcribe._parse_retry_after(past, default_wait=2.0) == 0.0
    assert dnd_transcribe._parse_retry_after("not-a-date", default_wait=7.5) == 7.5
    assert dnd_transcribe._parse_retry_after(None, default_wait=4.0) == 4.0
    assert dnd_transcribe._parse_retry_after("   ", default_wait=4.0) == 4.0


def test_p1_3_content_failure_malformed_json_splits_60_to_30_plus_30(monkeypatch):
    lines = make_transcript_lines(60, speaker="Alice", text_prefix="Raw")
    seen_sizes = []

    def fake_urlopen(req, timeout=None):
        body = json.loads(req.data.decode("utf-8"))
        user_text = body["contents"][0]["parts"][0]["text"]
        payload_json = user_text.split("\n\n", 1)[1]
        items = json.loads(payload_json)
        seen_sizes.append(len(items))
        if len(items) == 60:
            return make_gemini_response([], raw_text="{broken json")
        return make_gemini_response(
            [{"id": i, "text": it["text"].replace("Raw", "Fixed")} for i, it in enumerate(items)],
            prompt_tokens=100,
            output_tokens=50,
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    out, ok, fail, in_tok, out_tok = dnd_transcribe._process_gemini_chunk_adaptive(
        lines, "k", "gemini-test", "sys", "1/1", sleep_fn=lambda _: None
    )
    assert seen_sizes == [60, 30, 30]
    assert out == [ln.replace("Raw", "Fixed") for ln in lines]
    assert ok == 2
    assert fail == 0
    assert in_tok > 0
    assert out_tok > 0


# ---------------------------------------------------------------------------
# P1-4: Strict ID validation in _send_gemini_batch_request
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "case_name,build_items",
    [
        ("one_based_ids", lambda n: [{"id": i + 1, "text": f"Fix {i}"} for i in range(n)]),
        ("boolean_ids", lambda n: [{"id": bool(i % 2), "text": f"Fix {i}"} for i in range(n)]),
        ("negative_id", lambda n: [{"id": -1 if i == 0 else i, "text": f"Fix {i}"} for i in range(n)]),
        ("out_of_range_id", lambda n: [{"id": n if i == 0 else i, "text": f"Fix {i}"} for i in range(n)]),
        ("duplicate_ids", lambda n: [{"id": 0 if i < 2 else i, "text": f"Fix {i}"} for i in range(n)]),
    ],
)
def test_p1_4_strict_id_validation_rejects_invalid_ids(monkeypatch, case_name, build_items):
    chunk = make_transcript_lines(20, speaker="Alice", text_prefix="Raw")
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout=None: make_gemini_response(build_items(len(chunk)), 50, 25),
    )

    out, usage = dnd_transcribe._send_gemini_batch_request(
        chunk, "k", "gemini-test", "sys", sleep_fn=lambda _: None
    )
    assert out is None, f"Case {case_name} should have been rejected"
    assert usage["error_kind"] == "content"


def test_p1_4_strict_id_validation_rejects_bool_id_without_duplicate_int(monkeypatch):
    # No duplicate integer 1: removing `type(item_id) is not int` would treat True == 1 and accept this!
    chunk = make_transcript_lines(2, speaker="Alice", text_prefix="Raw")
    payload = [{"id": 0, "text": "ok"}, {"id": True, "text": "sneaky"}]
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout=None: make_gemini_response(payload, 20, 10),
    )

    out, usage = dnd_transcribe._send_gemini_batch_request(
        chunk, "k", "gemini-test", "sys", sleep_fn=lambda _: None
    )
    assert out is None, "Boolean id True must be rejected even without integer 1 present"
    assert usage["error_kind"] == "content"


# ---------------------------------------------------------------------------
# R2-3: Connection errors, HTTP 502/504, in-flight abort_event, interruptible sleep
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda: http.client.RemoteDisconnected("Remote end closed connection without response"),
        lambda: ConnectionResetError(10054, "Connection reset by peer"),
        lambda: http.client.IncompleteRead(b"partial", 100),
    ],
    ids=["RemoteDisconnected", "ConnectionResetError", "IncompleteRead"],
)
def test_r2_3_http_disconnect_and_reset_retry_three_times_no_split_and_abort(monkeypatch, exc_factory):
    lines = make_transcript_lines(250, speaker="Alice", text_prefix="Raw")
    calls = 0
    sleeps = []

    def fake_urlopen(req, timeout=None):
        nonlocal calls
        calls += 1
        raise exc_factory()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    # 1. Direct _send_gemini_batch_request check
    out, usage = dnd_transcribe._send_gemini_batch_request(
        lines, "k", "gemini-test", "sys", sleep_fn=sleeps.append
    )
    assert out is None
    assert calls == 3
    assert sleeps == [2.0, 4.0]
    assert usage["error_kind"] == "transient_exhausted"

    # 2. Full adaptive chunk check: must NEVER classify as "content" or split 250 lines
    calls = 0
    sleeps.clear()
    abort_event = threading.Event()
    usage_meta = {}
    out_lines, ok, fail, _, _ = dnd_transcribe._process_gemini_chunk_adaptive(
        lines, "k", "gemini-test", "sys", "1/1",
        sleep_fn=sleeps.append, abort_event=abort_event, usage_meta=usage_meta,
    )
    assert calls == 3, f"Expected EXACTLY 3 attempts (no splitting), got {calls}"
    assert sleeps == [2.0, 4.0]
    assert out_lines == lines
    assert ok == 0
    assert fail == 1
    assert abort_event.is_set() is True
    assert usage_meta["abort_reason"] == "transient_exhausted"


@pytest.mark.parametrize("code", [502, 504])
def test_r2_3_http_502_and_504_retry_and_succeed(monkeypatch, code):
    chunk = make_transcript_lines(1, speaker="DM", text_prefix="Roll")
    attempts = 0
    sleeps = []

    def fake_urlopen(req, timeout=None):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise make_http_error(code, body=f"gateway {code}")
        return make_gemini_response([{"id": 0, "text": "Recovered!"}], prompt_tokens=12, output_tokens=6)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    out, usage = dnd_transcribe._send_gemini_batch_request(
        chunk, "test-key", "gemini-test", "system", sleep_fn=sleeps.append
    )
    assert attempts == 2
    assert sleeps == [2.0]
    assert out is not None and out[0].endswith("**DM**: Recovered!")
    assert usage["error_kind"] is None


def test_r2_3_in_flight_abort_event_stops_retrying_immediately(monkeypatch):
    chunk = make_transcript_lines(2, speaker="Alice")
    abort_event = threading.Event()
    attempts = 0
    sleeps = []

    def fake_urlopen(req, timeout=None):
        nonlocal attempts
        attempts += 1
        # Simulate another batch tripping abort_event (e.g., HTTP 403) while this request is in flight
        abort_event.set()
        raise make_http_error(503, body="temporary error")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    out, usage = dnd_transcribe._send_gemini_batch_request(
        chunk, "k", "gemini-test", "sys",
        sleep_fn=sleeps.append, abort_event=abort_event,
    )
    assert out is None
    assert attempts == 1
    assert sleeps == []
    assert usage["error_kind"] == "aborted"


def test_r2_3_interruptible_sleep_wakes_immediately_on_abort_event():
    abort_event = threading.Event()

    def trip_soon():
        time.sleep(0.05)
        abort_event.set()

    t = threading.Thread(target=trip_soon, daemon=True)
    t.start()

    t0 = time.monotonic()
    interrupted = dnd_transcribe._interruptible_sleep(30.0, sleep_fn=time.sleep, abort_event=abort_event)
    elapsed = time.monotonic() - t0
    t.join(timeout=1.0)

    assert interrupted is True
    assert elapsed < 0.5, f"Expected immediate wakeup (<0.5s), took {elapsed:.3f}s"


# ---------------------------------------------------------------------------
# R2-4: Partial refinement stats when a later batch aborts
# ---------------------------------------------------------------------------

def test_r2_4_refine_with_gemini_marks_partial_on_429_after_first_batch(monkeypatch):
    lines = make_transcript_lines(4, speaker="Alice", text_prefix="Raw")
    calls = 0

    def fake_urlopen(req, timeout=None):
        nonlocal calls
        calls += 1
        if calls == 1:
            return make_gemini_response(
                [{"id": 0, "text": "Refined 0."}, {"id": 1, "text": "Refined 1."}],
                prompt_tokens=30,
                output_tokens=15,
            )
        raise make_http_error(429, body="quota exceeded")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    out, stats = dnd_transcribe._refine_with_gemini(
        lines,
        api_key="fake-key",
        model="gemini-test",
        batch_size=2,
        concurrency=1,
        sleep_fn=lambda _: None,
    )
    assert stats["completed"] == 1
    assert stats["failed"] == 1
    assert stats["partial"] is True
    assert stats["abort_reason"] == "rate_limit_exhausted"
    assert out[0].endswith("**Alice**: Refined 0.")
    assert out[1].endswith("**Alice**: Refined 1.")
    assert out[2] == lines[2]
    assert out[3] == lines[3]


# ---------------------------------------------------------------------------
# P2: LM Studio progress_cb exception safety
# ---------------------------------------------------------------------------

def test_p2_lmstudio_progress_callback_exception_is_caught(monkeypatch):
    lines = make_transcript_lines(4, speaker="Alice", text_prefix="Raw")

    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout=None: FakeHTTPResponse({"data": [{"id": "local-test"}]}, status=200),
    )
    monkeypatch.setattr(
        dnd_transcribe,
        "_process_chunk_adaptive",
        lambda chunk, endpoint, system_prompt, batch_label: (
            [ln.replace("Raw", "Refined") for ln in chunk],
            1,
            0,
        ),
    )

    cb_calls = 0

    def exploding_cb(phase, pct, msg):
        nonlocal cb_calls
        cb_calls += 1
        raise RuntimeError("UI callback blew up")

    out, stats = dnd_transcribe.refine_transcript_with_llm(
        lines,
        api_url="http://localhost:1234/v1",
        batch_size=2,
        progress_cb=exploding_cb,
        provider="lmstudio",
    )
    assert cb_calls == 2
    assert out == [ln.replace("Raw", "Refined") for ln in lines]
    assert stats["completed"] == 2
    assert stats["failed"] == 0


# ---------------------------------------------------------------------------
# P1-5: KeyboardInterrupt & progress_cb exception safety in _refine_with_gemini
# ---------------------------------------------------------------------------

def test_p1_5_keyboard_interrupt_propagates_and_stops_queued_batches(monkeypatch):
    lines = make_transcript_lines(8, speaker="Alice", text_prefix="Raw")
    started = []
    lock = threading.Lock()
    first_done = threading.Event()

    def fake_process_chunk(
        chunk, api_key, model, system_prompt, batch_label,
        sleep_fn=time.sleep, cancellation_token=None, abort_event=None, usage_meta=None,
    ):
        with lock:
            started.append(batch_label)
        if batch_label == "1/4":
            first_done.set()
            return [ln.replace("Raw", "Ref") for ln in chunk], 1, 0, 10, 5
        time.sleep(0.1)
        if cancellation_token and cancellation_token():
            return list(chunk), 0, 0, 0, 0
        return [ln.replace("Raw", "Ref") for ln in chunk], 1, 0, 10, 5

    monkeypatch.setattr(dnd_transcribe, "_process_gemini_chunk_adaptive", fake_process_chunk)

    def interrupting_progress_cb(phase, pct, msg):
        raise KeyboardInterrupt("user pressed Ctrl+C")

    t0 = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        dnd_transcribe._refine_with_gemini(
            lines,
            api_key="fake-key",
            progress_cb=interrupting_progress_cb,
            model="gemini-test",
            batch_size=2,
            concurrency=1,
        )
    elapsed = time.monotonic() - t0
    assert elapsed < 1.0, f"Executor shutdown hung after KeyboardInterrupt ({elapsed:.2f}s)"
    assert started == ["1/4"], f"Queued batches should not have started after KeyboardInterrupt: {started}"


def test_p1_5_progress_callback_exception_is_caught_and_refinement_completes(monkeypatch):
    lines = make_transcript_lines(4, speaker="Alice", text_prefix="Raw")

    def fake_process_chunk(
        chunk, api_key, model, system_prompt, batch_label,
        sleep_fn=time.sleep, cancellation_token=None, abort_event=None, usage_meta=None,
    ):
        return [ln.replace("Raw", "Refined") for ln in chunk], 1, 0, 20, 10

    monkeypatch.setattr(dnd_transcribe, "_process_gemini_chunk_adaptive", fake_process_chunk)

    cb_calls = 0

    def exploding_progress_cb(phase, pct, msg):
        nonlocal cb_calls
        cb_calls += 1
        raise RuntimeError("UI error")

    out, stats = dnd_transcribe._refine_with_gemini(
        lines,
        api_key="fake-key",
        progress_cb=exploding_progress_cb,
        model="gemini-test",
        batch_size=2,
        concurrency=2,
    )
    assert cb_calls == 2
    assert out == [ln.replace("Raw", "Refined") for ln in lines]
    assert stats["completed"] == 2
    assert stats["failed"] == 0


# ---------------------------------------------------------------------------
# P2: thoughtsTokenCount tracking & _estimate_prompt_tokens scaling
# ---------------------------------------------------------------------------

def test_p2_thoughts_token_count_tracked_in_stats_and_diff(monkeypatch, tmp_path):
    lines = make_transcript_lines(2, speaker="Alice", text_prefix="Raw")

    def fake_urlopen(req, timeout=None):
        payload = {
            "usageMetadata": {
                "promptTokenCount": 120,
                "candidatesTokenCount": 40,
                "thoughtsTokenCount": 75,
            },
            "candidates": [{
                "content": {
                    "parts": [{"text": json.dumps({"lines": [
                        {"id": 0, "text": "Ref 0."},
                        {"id": 1, "text": "Ref 1."},
                    ]})}]
                }
            }],
        }
        return make_gemini_response([], raw_text="").__class__(payload, status=200)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    out, stats = dnd_transcribe._refine_with_gemini(
        lines, api_key="fake-key", model="gemini-test", batch_size=2, concurrency=1
    )
    assert stats["prompt_tokens"] == 120
    assert stats["output_tokens"] == 40
    assert stats["thoughts_tokens"] == 75

    diff_path = tmp_path / "thoughts_diff.md"
    dnd_transcribe.generate_ai_diff(
        raw_lines=lines,
        refined_lines=out,
        diff_output_path=str(diff_path),
        session_name="thoughts_ep",
        batch_stats=stats,
    )
    content = diff_path.read_text(encoding="utf-8")
    assert "| **Token Usage** | 120 in + 40 out + 75 thoughts = 235 total |" in content


def test_p2_estimate_prompt_tokens_scales_per_batch():
    lines = ["x" * 400] * 4  # 1600 chars => 400 tokens for dialogue alone
    sys_prompt = "s" * 200   # 50 tokens per batch
    glossary = "g" * 400     # 100 tokens per batch

    est_0 = dnd_transcribe._estimate_prompt_tokens(lines, 0, sys_prompt, glossary)
    assert est_0 == 0

    est_1 = dnd_transcribe._estimate_prompt_tokens(lines, 1, sys_prompt, glossary)
    est_4 = dnd_transcribe._estimate_prompt_tokens(lines, 4, sys_prompt, glossary)
    est_no_gloss = dnd_transcribe._estimate_prompt_tokens(lines, 4, sys_prompt, "")

    assert est_1 == 400 + (50 + 100) * 1
    assert est_4 == 400 + (50 + 100) * 4
    assert est_4 - est_no_gloss == 4 * 100
