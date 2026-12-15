"""Deterministic tests for the fake cloud provider."""

from __future__ import annotations

import pytest

from app.broker.provider import (
    CapacityUnavailable,
    FakeCloudProvider,
    MaxNodesReached,
    dumps_provider_state,
    loads_provider_state,
)
from app.config import BrokerConfig
from app.storage.repository import Repository


@pytest.fixture
def cfg() -> BrokerConfig:
    return BrokerConfig(
        random_seed=123,
        max_live_nodes=3,
        startup_failure_probability=0.0,
        startup_delay_min_seconds=240,
        startup_delay_max_seconds=240,
    )


def test_launch_assigns_monotonic_node_ids(cfg: BrokerConfig):
    provider = FakeCloudProvider(cfg, outages=[])
    a = provider.try_launch("gpu-s", now=0, live_node_count=0)
    b = provider.try_launch("gpu-m", now=1, live_node_count=1)
    assert a.node_id == "n-1"
    assert b.node_id == "n-2"
    assert a.gpus == 1
    assert b.gpus == 4
    assert b.hourly_price == 4.50


def test_startup_delay_within_configured_range():
    cfg = BrokerConfig(
        random_seed=7,
        startup_failure_probability=0.0,
        startup_delay_min_seconds=240,
        startup_delay_max_seconds=480,
    )
    provider = FakeCloudProvider(cfg, outages=[])
    delays = []
    for i in range(40):
        launch = provider.try_launch("gpu-s", now=0, live_node_count=0)
        # Reset live count argument; we only care about delay distribution.
        delays.append(launch.outcome_at - launch.launched_at)
        assert not launch.will_fail_startup
    assert min(delays) >= 240
    assert max(delays) <= 480


def test_startup_failure_reported_after_fifteen_minutes():
    cfg = BrokerConfig(
        random_seed=1,
        startup_failure_probability=1.0,
        startup_failure_timeout_seconds=900,
    )
    provider = FakeCloudProvider(cfg, outages=[])
    launch = provider.try_launch("gpu-l", now=100, live_node_count=0)
    assert launch.will_fail_startup is True
    assert launch.outcome_at == 100 + 900


def test_capacity_unavailable_during_outage_window(cfg: BrokerConfig):
    provider = FakeCloudProvider(cfg, outages=[(50, 150)])
    assert provider.capacity_available(49) is True
    assert provider.capacity_available(50) is False
    assert provider.capacity_available(149) is False
    assert provider.capacity_available(150) is True

    with pytest.raises(CapacityUnavailable):
        provider.try_launch("gpu-s", now=100, live_node_count=0)
    assert provider.rejected_capacity == 1

    # Outside the window, launch succeeds.
    launch = provider.try_launch("gpu-s", now=200, live_node_count=0)
    assert launch.node_id == "n-1"


def test_max_nodes_reached(cfg: BrokerConfig):
    provider = FakeCloudProvider(cfg, outages=[])
    with pytest.raises(MaxNodesReached):
        provider.try_launch("gpu-s", now=0, live_node_count=3)
    assert provider.rejected_max_nodes == 1


def test_rejected_launch_does_not_consume_node_id(cfg: BrokerConfig):
    provider = FakeCloudProvider(cfg, outages=[(0, 10)])
    with pytest.raises(CapacityUnavailable):
        provider.try_launch("gpu-s", now=5, live_node_count=0)
    launch = provider.try_launch("gpu-s", now=20, live_node_count=0)
    assert launch.node_id == "n-1"


def test_outages_are_bursts_not_independent(cfg: BrokerConfig):
    provider = FakeCloudProvider(cfg, outage_horizon_seconds=7 * 24 * 3600)
    windows = provider.outages()
    assert len(windows) >= 1
    for start, end in windows:
        assert end > start
        # Each outage lasts at least the configured minimum (burst).
        assert (end - start) >= cfg.capacity_outage_min_seconds


def test_provider_state_roundtrip_preserves_future_launches(
    cfg: BrokerConfig, repo: Repository
):
    provider = FakeCloudProvider(cfg, outages=[(1000, 1100)])
    first = provider.try_launch("gpu-s", now=0, live_node_count=0)
    state = provider.export_state()
    rng_json, outages_json, next_seq = dumps_provider_state(state)
    repo.save_provider_state(rng_json, outages_json, next_seq)

    loaded = loads_provider_state(*repo.load_provider_state())
    restored = FakeCloudProvider(cfg, outages=[])
    restored.import_state(loaded)

    second = restored.try_launch("gpu-m", now=10, live_node_count=1)
    assert first.node_id == "n-1"
    assert second.node_id == "n-2"
    # Outage window survived restart.
    with pytest.raises(CapacityUnavailable):
        restored.try_launch("gpu-s", now=1050, live_node_count=2)


def test_deterministic_seed_reproduces_launch_plan():
    def sequence(seed: int):
        cfg = BrokerConfig(
            random_seed=seed,
            max_live_nodes=100,
            startup_failure_probability=0.2,
            startup_delay_min_seconds=240,
            startup_delay_max_seconds=480,
        )
        p = FakeCloudProvider(cfg, outages=[])
        return [
            p.try_launch("gpu-s", now=0, live_node_count=0)
            for _ in range(20)
        ]

    a = [(x.will_fail_startup, x.outcome_at, x.node_id) for x in sequence(99)]
    b = [(x.will_fail_startup, x.outcome_at, x.node_id) for x in sequence(99)]
    c = [(x.will_fail_startup, x.outcome_at, x.node_id) for x in sequence(100)]
    assert a == b
    assert a != c
