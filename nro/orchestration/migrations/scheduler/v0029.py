"""Record the WORK retention level a request asks for.

A NULL level means the request named none, so the worker keeps every
intermediate, as it did before this column existed.
"""

from nro.orchestration.migrations import AddColumn, Column, Migration

MIGRATION = Migration(
    destination=29,
    summary="Record each request's WORK retention level",
    operations=(AddColumn("requests", Column("retention_level", "INTEGER")),),
)
