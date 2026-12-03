"""Move bulky JSON out of scanned tables and cache scientific-contract fingerprints.

Work-item and execution rows carried about 5 KB of JSON each, so every scan of
either table read mostly documents that only claims, completions, and
artifact-reuse lookups need. The documents move to one-to-one payload tables.
"""

from nro.orchestration.migrations import (
    Column,
    CreateIndex,
    CreateTable,
    CreateTrigger,
    ForeignKey,
    Migration,
    MoveColumns,
)

_WORK_ITEM_PAYLOAD = ("artifact_contract_json", "command_json", "input_paths_json")
_EXECUTION_PAYLOAD = (
    "context_json",
    "binding_sources_json",
    "provenance_json",
    "scientific_contract_json",
)

# Any write to a work item's scientific contract removes its cached
# fingerprint, so no writer can leave a stale entry behind.
_FORGET_NEW = "DELETE FROM scientific_fingerprints WHERE work_item_id=NEW.work_item_id"
_FORGET_OLD = "DELETE FROM scientific_fingerprints WHERE work_item_id=OLD.work_item_id"

MIGRATION = Migration(
    destination=28,
    summary="Move work-item JSON to payload tables and cache scientific-contract fingerprints",
    operations=(
        CreateTable(
            "work_item_payloads",
            (
                Column("work_item_id", "INTEGER", nullable=False),
                *(Column(name, "TEXT", nullable=False) for name in _WORK_ITEM_PAYLOAD),
            ),
            primary_key=("work_item_id",),
            foreign_keys=(ForeignKey("work_item_id", "work_items", on_delete="CASCADE"),),
        ),
        MoveColumns("work_items", "id", "work_item_payloads", "work_item_id", _WORK_ITEM_PAYLOAD),
        CreateTable(
            "work_item_execution_payloads",
            (
                Column("work_item_id", "INTEGER", nullable=False),
                *(Column(name, "TEXT", nullable=False) for name in _EXECUTION_PAYLOAD),
            ),
            primary_key=("work_item_id",),
            foreign_keys=(
                ForeignKey(
                    "work_item_id",
                    "work_item_execution",
                    target="work_item_id",
                    on_delete="CASCADE",
                ),
            ),
        ),
        MoveColumns(
            "work_item_execution",
            "work_item_id",
            "work_item_execution_payloads",
            "work_item_id",
            _EXECUTION_PAYLOAD,
        ),
        CreateTable(
            "scientific_fingerprints",
            (
                Column("work_item_id", "INTEGER", nullable=False),
                Column("canonicalization", "TEXT", nullable=False),
                Column("fingerprint", "TEXT", nullable=False),
            ),
            primary_key=("work_item_id",),
            foreign_keys=(ForeignKey("work_item_id", "work_items", on_delete="CASCADE"),),
        ),
        CreateIndex(
            "scientific_fingerprint_lookup",
            "scientific_fingerprints",
            ("fingerprint", "canonicalization"),
        ),
        CreateTrigger(
            "scientific_fingerprint_insert",
            "work_item_execution_payloads",
            "INSERT",
            (_FORGET_NEW,),
        ),
        CreateTrigger(
            "scientific_fingerprint_update",
            "work_item_execution_payloads",
            "UPDATE",
            (_FORGET_OLD, _FORGET_NEW),
            columns=("work_item_id", "scientific_contract_json"),
        ),
        CreateTrigger(
            "scientific_fingerprint_delete",
            "work_item_execution_payloads",
            "DELETE",
            (_FORGET_OLD,),
        ),
        CreateIndex("work_item_project", "work_items", ("project",)),
        CreateIndex("work_item_output_root", "work_items", ("output_root",)),
        CreateIndex(
            "work_item_execution_branch_key", "work_item_execution", ("branch", "logical_key")
        ),
    ),
    compact=True,
)
