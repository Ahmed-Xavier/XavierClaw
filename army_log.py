"""Non-blocking background logger from agent/launcher processes to Foxglove bridge.

Publishes structured events to Foxglove bridge intake port via HTTP.
Off when XAVIERCLAW_LOG_TO_FOXGLOVE == "0".
Queue maxsize: 1000 (drops oldest/overflow when full).
Never raises, never blocks callers.
"""

import json
import os
import queue
import threading
from typing import Any, Dict
import urllib.request
import urllib.error

_queue: "queue.Queue[Dict[str, Any]]" = queue.Queue(maxsize=1000)
_worker_thread = None
_worker_lock = threading.Lock()


def _truncate_strings(obj: Any, max_chars: int = 20000) -> Any:
    """Bound ordinary event strings; retain full LLM request/response text."""
    if isinstance(obj, str):
        if len(obj) > max_chars:
            truncated_len = len(obj) - max_chars
            return obj[:max_chars] + f"...[truncated {truncated_len} chars]"
        return obj
    elif isinstance(obj, dict):
        return {k: _truncate_strings(v, max_chars) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_truncate_strings(v, max_chars) for v in obj]
    return obj


def _worker_loop():
    """Background worker thread that POSTs queued events to bridge intake."""
    while True:
        try:
            item = _queue.get()
            if item is None:
                break

            port = int(os.environ.get("XAVIERCLAW_LOG_PORT", "8767"))
            url = f"http://127.0.0.1:{port}/log_event"
            payload = json.dumps(item, ensure_ascii=False).encode("utf-8")

            req = urllib.request.Request(
                url,
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=0.5):
                    pass
            except Exception:
                # Swallow all network/transport errors
                pass
            finally:
                _queue.task_done()
        except Exception:
            pass


def _ensure_worker_started():
    global _worker_thread
    if _worker_thread is None or not _worker_thread.is_alive():
        with _worker_lock:
            if _worker_thread is None or not _worker_thread.is_alive():
                _worker_thread = threading.Thread(target=_worker_loop, daemon=True)
                _worker_thread.start()


def log(topic: str, kind: str, data: Dict[str, Any], source: str = "agent") -> None:
    """Enqueue an event to be sent to Foxglove bridge intake asynchronously."""
    try:
        if os.environ.get("XAVIERCLAW_LOG_TO_FOXGLOVE", "1") == "0":
            return

        _ensure_worker_started()

        event_limit = 1_000_000 if topic in (
            "/army/llm_request", "/army/llm_response", "/army/context_usage"
        ) else 20000
        item = {
            "topic": topic,
            "kind": kind,
            "source": source,
            "data": _truncate_strings(data, event_limit),
        }
        try:
            _queue.put_nowait(item)
        except queue.Full:
            # Drop when queue is full
            pass
    except Exception:
        # Never raise
        pass


def flush(timeout: float = 2.0) -> None:
    """Wait until all queued items have been processed (for testing/cleanup)."""
    try:
        _queue.join()
    except Exception:
        pass
