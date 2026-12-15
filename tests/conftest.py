"""Shared pytest fixtures."""

from __future__ import annotations

import pytest

from app.config import BrokerConfig
from app.storage.database import Database
from app.storage.repository import Repository


@pytest.fixture
def config() -> BrokerConfig:
    return BrokerConfig(random_seed=1)


@pytest.fixture
def db() -> Database:
    database = Database(":memory:")
    yield database
    database.close()


@pytest.fixture
def repo(db: Database) -> Repository:
    return Repository(db)
