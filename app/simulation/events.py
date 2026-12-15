"""Simulation event types and records.

Ordering rule:
  1. Lower ``execute_at`` first.
  2. At equal timestamps, lower ``sequence_no`` first (allocation order).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional


class EventType(str, Enum):
    JOB_SUBMITTED = "JOB_SUBMITTED"
    NODE_READY = "NODE_READY"
    NODE_FAILED = "NODE_FAILED"
    JOB_COMPLETED = "JOB_COMPLETED"
    JOB_CANCELLED = "JOB_CANCELLED"
    IDLE_TIMEOUT = "IDLE_TIMEOUT"
    SCHEDULER_RETRY = "SCHEDULER_RETRY"


class EventStatus(str, Enum):
    PENDING = "PENDING"
    DONE = "DONE"
    CANCELLED = "CANCELLED"


@dataclass(order=True)
class ScheduledEvent:
    """Heap-ordered future event.

    Non-ordering fields use ``compare=False`` so heapq only sorts by
    (execute_at, sequence_no).
    """

    execute_at: int
    sequence_no: int
    event_type: EventType = field(compare=False)
    event_id: str = field(compare=False)
    payload: Dict[str, Any] = field(default_factory=dict, compare=False)
    status: EventStatus = field(default=EventStatus.PENDING, compare=False)
    related_job_id: Optional[str] = field(default=None, compare=False)
    related_node_id: Optional[str] = field(default=None, compare=False)
    # Matches nodes.idle_since when the timeout was scheduled; used to
    # ignore stale IDLE_TIMEOUT events after a node becomes busy again.
    idle_epoch: Optional[int] = field(default=None, compare=False)

    def payload_json(self) -> str:
        return json.dumps(self.payload, separators=(",", ":"))
