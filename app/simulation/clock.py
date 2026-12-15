"""Simulated clock using integer seconds.

The clock never sleeps. Callers advance time explicitly or by processing
the next scheduled event.
"""

from __future__ import annotations

from app.storage.repository import Repository


class SimulatedClock:
    """Authoritative simulated time, persisted via ``simulation_state``."""

    def __init__(self, repo: Repository) -> None:
        self._repo = repo
        self._time, self._next_seq = repo.get_clock()

    @property
    def now(self) -> int:
        return self._time

    @property
    def next_sequence_no(self) -> int:
        return self._next_seq

    def allocate_sequence(self) -> int:
        """Return a monotonically increasing sequence number for event ordering."""
        seq = self._next_seq
        self._next_seq += 1
        return seq

    def advance_to(self, timestamp: int) -> None:
        """Jump the clock forward. Never moves backward."""
        if timestamp < self._time:
            raise ValueError(
                f"cannot move clock backward from {self._time} to {timestamp}"
            )
        self._time = timestamp

    def persist(self) -> None:
        """Write clock + sequence counter to SQLite."""
        self._repo.set_clock(self._time, self._next_seq)

    def reload(self) -> None:
        """Restore in-memory clock from SQLite (e.g. after restart)."""
        self._time, self._next_seq = self._repo.get_clock()
