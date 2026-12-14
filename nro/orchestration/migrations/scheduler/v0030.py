"""Cite parents by work-item identity in recorded scientific contracts.

A citation by contract fingerprint changed whenever a release canonicalized a
parent's contract differently, which made consumers look scientifically
changed although neither they nor their parents had. See
``nro.orchestration.migrations.citations`` for the conversion rule.
"""

from nro.orchestration.migrations import Column, CreateTable, ForeignKey, Migration
from nro.orchestration.migrations.citations import CiteParentsByIdentity

MIGRATION = Migration(
    destination=30,
    summary="Cite parents by work-item identity in recorded scientific contracts",
    operations=(
        CreateTable(
            "retired_parent_citations",
            (
                Column("work_item_id", "INTEGER", nullable=False),
                Column("contract_json", "TEXT", nullable=False),
            ),
            primary_key=("work_item_id", "contract_json"),
            foreign_keys=(ForeignKey("work_item_id", "work_items", on_delete="CASCADE"),),
        ),
        CiteParentsByIdentity(),
    ),
)
