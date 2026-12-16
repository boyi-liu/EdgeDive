"""Bounded producer/consumer inference. Only the next observation is buffered."""

import threading
import time

from .schedule import Policy, Scheduler
from .sources import Frame


class Mailbox:
    """Keep the newest pending frame and count replacements without retaining images."""

    def __init__(self):
        self.lock = threading.Condition()
        self.pending = None
        self.skipped = 0
        self.skipped_bytes = 0
        self.closed = False
        self.error = None

    def offer(self, frame):
        with self.lock:
            if self.closed:
                return False
            if self.pending is not None:
                self.skipped += 1
                self.skipped_bytes += self.pending.rgb.nbytes
            self.pending = frame
            self.lock.notify()
            return True

    def finish(self, error=None):
        with self.lock:
            self.closed = True
            self.error = error
            self.lock.notify_all()

    def take(self):
        with self.lock:
            self.lock.wait_for(lambda: self.pending is not None or self.closed)
            if self.pending is None and self.error is not None:
                raise self.error
            item = self.pending, self.skipped, self.skipped_bytes
            self.pending = None
            self.skipped = self.skipped_bytes = 0
            return item


def stream(frames, backend, policy=None, *, pace=False):
    """Read a live RGB iterator, or pace recorded frames by PTS.

    Use immutable images or transfer ownership of each buffer. Supply a finite
    read timeout for external sources. Closing the generator stops the producer.
    """
    policy = Policy("latest") if policy is None else policy
    if policy.mode not in ("latest", "budget"):
        raise ValueError("live mode requires latest or budget")
    gate = Scheduler(policy)
    box = Mailbox()
    stop = threading.Event()
    origin = time.perf_counter()

    def now():
        return (time.perf_counter() - origin) * 1000

    def produce():
        try:
            last = -1
            prev = -1
            for item in frames:
                if item.index <= last or item.pts_ms < prev:
                    raise ValueError("unordered live frames")
                last, prev = item.index, item.pts_ms
                if pace and stop.wait(max(0, (item.pts_ms - now()) / 1000)):
                    break
                # In unpaced mode, arrival at the application defines capture.
                frame = item if pace else Frame(item.index, now(), item.rgb)
                if stop.is_set() or not box.offer(frame):
                    break
        except Exception as exc:  # noqa: BLE001 - deliver source failures to the consumer
            box.finish(exc)
        else:
            box.finish()

    thread = threading.Thread(target=produce, daemon=True, name="edgedive-capture")
    thread.start()
    try:
        while True:
            frame, missed, missed_bytes = box.take()
            if frame is None:
                break
            start = now()
            reason, info = gate.decide(frame, start)
            dispatch = now()
            admitted = info["charge_bytes"] > 0
            result = backend.infer(frame.rgb) if admitted else None
            end = now()
            yield {
                "index": frame.index,
                "pts_ms": frame.pts_ms,
                "start_ms": start,
                "admitted": admitted,
                "reason": reason,
                "overwritten": missed,
                "overwritten_bytes": missed_bytes,
                "schedule_ms": dispatch - start,
                "service_ms": end - dispatch if admitted else 0.0,
                "age_ms": end - frame.pts_ms if admitted else None,
                "input_bytes": frame.rgb.nbytes,
                "policy_metrics": info,
                "metrics": result.metrics if result else {},
                "output": result.output if result else None,
            }
    finally:
        stop.set()
        thread.join(timeout=1.0)
