from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from uuid import uuid4


class RuntimeStatus(str, Enum):
    CREATED = "created"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class RuntimeContext:
    request_id: str = field(
        default_factory=lambda: str(uuid4())
    )

    session_id: str = ""

    status: RuntimeStatus = RuntimeStatus.CREATED

    started_at: datetime | None = None
    finished_at: datetime | None = None

    error: str | None = None

    def start(self):
        self.status = RuntimeStatus.RUNNING
        self.started_at = datetime.now(timezone.utc)

    def complete(self):
        self.status = RuntimeStatus.COMPLETED
        self.finished_at = datetime.now(timezone.utc)

    def fail(self, error: str):
        self.status = RuntimeStatus.FAILED
        self.error = error
        self.finished_at = datetime.now(timezone.utc)

    @property
    def duration_ms(self):
        if not self.started_at or not self.finished_at:
            return None

        return (
            self.finished_at - self.started_at
        ).total_seconds() * 1000