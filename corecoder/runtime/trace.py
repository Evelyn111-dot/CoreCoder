
import json
import logging
from datetime import datetime, timezone
from threading import Lock

logger = logging.getLogger(__name__)


class RuntimeTrace:

    def __init__(self):
        self.events = []
        self._lock = Lock()

    def on_start(self, context):
        logger.info(
            "Runtime started: request_id=%s session_id=%s",
            context.request_id,
            context.session_id,
        )

    def on_complete(self, context):
        logger.info(
            "Runtime completed: request_id=%s duration_ms=%.2f",
            context.request_id,
            context.duration_ms,
        )

    def on_error(self, context):
        logger.error(
            "Runtime failed: request_id=%s error=%s",
            context.request_id,
            context.error,
        )

    def record_event(
        self,
        request_id,
        event_type,
        name,
        duration_ms,
        status,
        error=None,
    ):
        """Record one LLM or tool execution event."""

        event = {
            "request_id": request_id,
            "event_type": event_type,
            "name": name,
            "timestamp": datetime.now(timezone.utc).isoformat(
                timespec="milliseconds"
            ),
            "duration_ms": round(duration_ms, 2),
            "status": status,
            "error": error,
        }

        with self._lock:
            self.events.append(event)

        logger.info("Runtime event: %s", event)

    def get_events(self, request_id=None):
        """Get a snapshot of trace events."""

        with self._lock:
            events = [
                event.copy()
                for event in self.events
                if request_id is None
                or event["request_id"] == request_id
            ]

        return events

    def get_summary(self, request_id=None):
        """Calculate execution statistics."""

        events = self.get_events(request_id)

        llm_events = [
            e for e in events
            if e["event_type"] == "llm"
        ]

        tool_events = [
            e for e in events
            if e["event_type"] == "tool"
        ]

        def calculate_stats(items):
            total_time = sum(
                e["duration_ms"] for e in items
            )

            failed_count = sum(
                1 for e in items
                if e["status"] == "failed"
            )

            return {
                "count": len(items),
                "total_time_ms": round(total_time, 2),
                "average_time_ms": round(
                    total_time / len(items), 2
                ) if items else 0,
                "failed_count": failed_count,
            }

        return {
            "request_id": request_id,
            "total_events": len(events),
            "llm": calculate_stats(llm_events),
            "tool": calculate_stats(tool_events),
        }

    def export_json(self, request_id=None, indent=2):
        """Export trace events and summary as JSON."""

        data = {
            "request_id": request_id,
            "events": self.get_events(request_id),
            "summary": self.get_summary(request_id),
        }

        return json.dumps(
            data,
            ensure_ascii=False,
            indent=indent,
        )

    def print_summary(self, request_id=None):
        """Print all trace events and duration summary."""

        events = self.get_events(request_id)
        summary = self.get_summary(request_id)

        print("\n========== Runtime Trace ==========")

        for index, event in enumerate(events, 1):
            print(f"\n[{index}] {event['event_type'].upper()}")
            print(f"    name: {event['name']}")
            print(f"    timestamp: {event['timestamp']}")
            print(f"    duration: {event['duration_ms']:.2f} ms")
            print(f"    status: {event['status']}")

            if event.get("error"):
                print(f"    error: {event['error']}")

        print("\n========== Runtime Summary ==========")

        for event_type in ("llm", "tool"):
            stats = summary[event_type]

            print(f"{event_type.upper()} calls: {stats['count']}")
            print(f"Total time: {stats['total_time_ms']:.2f} ms")
            print(f"Average time: {stats['average_time_ms']:.2f} ms")
            print(f"Failed calls: {stats['failed_count']}")

        print("====================================\n")
