"""Record how each request was planned so a new release can compare its plan.

When a scheduler first runs a new release, it replans each active request with
the request's original release and with the new one, using the recorded
planner arguments, and holds work that only the original release would plan.
Requests admitted before this schema have no recorded arguments and are not
compared.
"""

from nro.orchestration.migrations import Column, CreateTable, ForeignKey, Migration

MIGRATION = Migration(
    destination=31,
    summary="Record planner arguments and plan-check state for each request",
    operations=(
        CreateTable(
            "request_planning",
            (
                Column("request_id", "TEXT", nullable=False),
                Column("argv_json", "TEXT", nullable=False),
                Column("checkout", "TEXT", nullable=False),
                Column("plan_check", "TEXT", nullable=False, default="clear"),
                Column("plan_check_detail", "TEXT"),
            ),
            primary_key=("request_id",),
            foreign_keys=(ForeignKey("request_id", "requests", on_delete="CASCADE"),),
        ),
    ),
)
