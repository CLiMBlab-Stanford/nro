"""Version of the messages a worker shell exchanges with the scheduler.

The scheduler accepts its own version and the previous one, so a worker shell
started by the previous release can finish its attempt after a live reload.
Workers from 0.67 and earlier send no version and count as version 0.
"""

from __future__ import annotations

WORKER_PROTOCOL = 1
UPGRADE = {"upgrade": True}
CLAIM_ACTIONS = frozenset({"claim", "claim_resource_step", "claim_ingestion"})
TOKEN_ENV = "NRO_WORKER_TOKEN"
SEQUENCE_ENV = "NRO_WORKER_SEQUENCE"
UPGRADED_FROM_ENV = "NRO_WORKER_UPGRADED_FROM"


class WorkerUpgradeRequired(Exception):
    """The scheduler runs a newer release; the worker shell must re-execute."""


def accepted(version: int) -> bool:
    """Return whether this scheduler accepts a worker protocol version."""
    return WORKER_PROTOCOL - 1 <= version <= WORKER_PROTOCOL


def is_upgrade(value: object) -> bool:
    """Return whether a claim result asks the worker to re-execute."""
    return value == UPGRADE
