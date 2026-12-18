"""Idle heartbeat scheduler for Army's robot-side mood and Telegram nudges."""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

import requests

logger = logging.getLogger("Heartbeat")
_ROOT = Path(__file__).resolve().parent
_APP_DIR = _ROOT / "XavierClaw"
if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from config import TELEGRAM_OWNER_CHAT_ID

HEARTBEAT_ENABLED = os.environ.get("XAVIERCLAW_HEARTBEAT", "1") != "0"
HB_BORED_S = float(os.environ.get("XAVIERCLAW_HB_BORED_S", "180"))
HB_REACH_S = float(os.environ.get("XAVIERCLAW_HB_REACH_S", "300"))
HB_LOOK_S = float(os.environ.get("XAVIERCLAW_HB_LOOK_S", "30"))
HB_NUDGE_INTERVAL_S = float(os.environ.get("XAVIERCLAW_HB_NUDGE_S", "300"))
HB_QUIET = os.environ.get("XAVIERCLAW_HB_QUIET", "23:00-08:00")
HB_TICK_S = 1.0
_OWNER_CHAT_PATH = _ROOT / "data" / "owner_chat.json"


def stage_for_idle(seconds: float, bored_s: float = HB_BORED_S,
                   reach_s: float = HB_REACH_S) -> str:
    """Map idle seconds to the calm, bored, or reach_out stage."""
    if seconds < bored_s:
        return "calm"
    if seconds < reach_s:
        return "bored"
    return "reach_out"


def in_quiet_hours(now: datetime, spec: str = HB_QUIET) -> bool:
    """Return whether local ``now`` falls in HH:MM-HH:MM quiet hours."""
    try:
        start_text, end_text = spec.strip().split("-", 1)
        start_h, start_m = (int(part) for part in start_text.split(":"))
        end_h, end_m = (int(part) for part in end_text.split(":"))
        if not (0 <= start_h < 24 and 0 <= end_h < 24 and
                0 <= start_m < 60 and 0 <= end_m < 60):
            return False
        start = start_h * 60 + start_m
        end = end_h * 60 + end_m
        current_time = now.astimezone().time() if now.tzinfo else now.time()
        current = current_time.hour * 60 + current_time.minute
        if start == end:
            return True
        if start < end:
            return start <= current < end
        return current >= start or current < end
    except (AttributeError, TypeError, ValueError):
        return False


class Heartbeat:
    """Tracks idle time and schedules robot moods and serialized Telegram nudges."""

    def __init__(
        self,
        event_bus: Any,
        robot_url: str,
        bot_provider: Callable[[], Any],
        *,
        enabled: Optional[bool] = None,
        bored_s: Optional[float] = None,
        reach_s: Optional[float] = None,
        look_s: Optional[float] = None,
        nudge_interval_s: Optional[float] = None,
        quiet_spec: Optional[str] = None,
        data_dir: Optional[Path] = None,
        monotonic: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], datetime] = lambda: datetime.now().astimezone(),
        http_post: Callable[..., Any] = requests.post,
        start_thread: bool = True,
    ):
        self.event_bus = event_bus
        self.robot_url = robot_url.rstrip("/")
        self.bot_provider = bot_provider
        self.enabled = HEARTBEAT_ENABLED if enabled is None else enabled
        self.bored_s = HB_BORED_S if bored_s is None else float(bored_s)
        self.reach_s = HB_REACH_S if reach_s is None else float(reach_s)
        self.look_s = HB_LOOK_S if look_s is None else float(look_s)
        self.nudge_interval_s = (
            HB_NUDGE_INTERVAL_S if nudge_interval_s is None else float(nudge_interval_s)
        )
        self.quiet_spec = HB_QUIET if quiet_spec is None else quiet_spec
        self.owner_chat_path = (
            Path(data_dir) / "owner_chat.json" if data_dir is not None else _OWNER_CHAT_PATH
        )
        self._monotonic = monotonic
        self._wall_clock = wall_clock
        self._http_post = http_post

        self._lock = threading.RLock()
        self._last_input = self._monotonic()
        self._generation = 0
        self._stage = "calm"
        self._mood: Optional[str] = None
        self._mood_applied = True
        self._pending_mood: Optional[str] = None
        self._muted = False
        self._nudge_count = 0
        self._next_nudge_s = self.reach_s
        self._nudge_queued = False
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        if self.enabled and start_thread:
            self.start()

    def start(self) -> None:
        if not self.enabled or (self._thread and self._thread.is_alive()):
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name="ArmyHeartbeat")
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _run(self) -> None:
        while not self._stop_event.wait(HB_TICK_S):
            try:
                self.tick()
            except Exception:
                logger.exception("Heartbeat tick failed")

    def on_event(self, event: Any) -> None:
        if not self.enabled or event.type not in {
            "telegram_in", "terminal_in", "agent_start", "agent_end"
        }:
            return
        with self._lock:
            self._last_input = self._monotonic()
            self._generation += 1
            self._mood = None
            self._mood_applied = False
            self._pending_mood = "calm"
            self._nudge_count = 0
            self._next_nudge_s = self.reach_s
            self._nudge_queued = False
            old_stage = self._stage
            self._stage = "calm"
            generation = self._generation
            idle = 0.0
        if old_stage != "calm":
            self._emit("heartbeat_stage", {
                "stage": "calm", "idle_seconds": idle, "generation": generation,
            })

    def _post_mood(self, mood: str) -> bool:
        try:
            response = self._http_post(
                f"{self.robot_url}/mood", json={"mood": mood}, timeout=2,
            )
            if getattr(response, "status_code", 200) != 200:
                logger.warning("Robot mood request returned HTTP %s", response.status_code)
                return False
            return True
        except Exception as exc:
            logger.debug("Could not set robot mood %s: %s", mood, exc)
            return False

    def _owner_chat_id(self) -> Optional[int]:
        configured = str(TELEGRAM_OWNER_CHAT_ID or os.environ.get("TELEGRAM_OWNER_CHAT_ID", "")).strip()
        if configured:
            try:
                return int(configured)
            except ValueError:
                logger.warning("TELEGRAM_OWNER_CHAT_ID must be an integer")
                return None
        try:
            value = json.loads(self.owner_chat_path.read_text(encoding="utf-8"))
            return int(value["chat_id"])
        except (OSError, ValueError, TypeError, KeyError):
            return None

    def is_generation_current(self, generation: int) -> bool:
        with self._lock:
            return self.enabled and int(generation) == self._generation

    def set_muted(self, muted: bool) -> None:
        with self._lock:
            self._muted = bool(muted)

    @property
    def muted(self) -> bool:
        with self._lock:
            return self._muted

    def tick(self, now: Optional[datetime] = None) -> str:
        """Run one scheduler tick; exposed for deterministic unit tests."""
        if not self.enabled:
            return "disabled"
        monotonic_now = self._monotonic()
        wall_now = now or self._wall_clock()
        post_mood = None
        with self._lock:
            idle_seconds = max(0.0, monotonic_now - self._last_input)
            stage = stage_for_idle(idle_seconds, self.bored_s, self.reach_s)
            old_stage = self._stage
            old_mood = self._mood
            self._stage = stage
            desired_mood = None
            if idle_seconds >= self.bored_s:
                desired_mood = "look" if idle_seconds < self.bored_s + self.look_s else "slump"
            if desired_mood != self._mood:
                self._mood = desired_mood
                self._mood_applied = False
            if self._pending_mood is not None:
                post_mood = desired_mood or self._pending_mood
                self._pending_mood = None
            elif stage == "calm" and not self._mood_applied:
                post_mood = "calm"
            if stage != "calm" and not self._mood_applied and self._mood and post_mood is None:
                post_mood = self._mood
            mood = self._mood
            generation = self._generation
            queue_nudge = (
                stage == "reach_out"
                and idle_seconds >= self._next_nudge_s
                and not self._nudge_queued
            )
            nudge_number = self._nudge_count + 1
        if old_stage != stage or old_mood != mood:
            self._emit("heartbeat_stage", {
                "stage": stage,
                "idle_seconds": round(idle_seconds, 1),
                "mood": mood,
            })
        if queue_nudge:
            self._queue_nudge(mood or "slump", idle_seconds, wall_now, generation, nudge_number)
        if post_mood is not None:
            applied = self._post_mood(post_mood)
            with self._lock:
                if generation == self._generation:
                    if post_mood == "calm":
                        self._mood_applied = applied
                        if not applied:
                            self._pending_mood = "calm"
                    elif post_mood == self._mood:
                        self._mood_applied = applied
        return stage

    def _queue_nudge(self, mood: str, idle_seconds: float, now: datetime,
                     generation: int, nudge_number: int) -> None:
        if in_quiet_hours(now, self.quiet_spec):
            return
        with self._lock:
            if self._muted:
                return
        bot = self.bot_provider()
        if bot is None or not getattr(bot, "running", False) or not getattr(bot, "polling_online", False):
            self.message_skipped(generation)
            return
        chat_id = self._owner_chat_id()
        if chat_id is None:
            self.message_skipped(generation)
            return
        try:
            work_queue = bot._get_or_create_worker(chat_id)
            with self._lock:
                if generation != self._generation or self._nudge_queued:
                    return
                self._nudge_queued = True
                work_queue.put({
                    "type": "heartbeat",
                    "mood": mood,
                    "idle_minutes": max(1, int(idle_seconds // 60)),
                    "nudge_number": nudge_number,
                    "generation": generation,
                })
        except Exception:
            logger.exception("Could not enqueue heartbeat message")
            self.message_skipped(generation)

    def message_sent(self, chat_id: int, mood: str, idle_minutes: int,
                     nudge_number: int, generation: int, text: str) -> None:
        """Record delivery and schedule the next five-minute check-in."""
        with self._lock:
            if generation == self._generation:
                self._nudge_count = max(self._nudge_count, int(nudge_number))
                self._nudge_queued = False
                idle_now = max(0.0, self._monotonic() - self._last_input)
                self._next_nudge_s = idle_now + self.nudge_interval_s
        self._emit("heartbeat_message", {
            "chat_id": chat_id,
            "mood": mood,
            "idle_minutes": idle_minutes,
            "nudge_number": nudge_number,
            "generation": generation,
            "text": text,
        })

    def message_skipped(self, generation: int) -> None:
        """Release a queued slot and retry after the normal nudge interval."""
        with self._lock:
            if generation != self._generation:
                return
            self._nudge_queued = False
            idle_now = max(0.0, self._monotonic() - self._last_input)
            self._next_nudge_s = idle_now + self.nudge_interval_s

    def _emit(self, event_type: str, data: dict) -> None:
        if self.event_bus:
            self.event_bus.emit(event_type, "heartbeat", data)
