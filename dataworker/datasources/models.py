from __future__ import annotations

from pydantic import BaseModel, Field


class TableMeta(BaseModel):
    name: str
    rows: int | None = None  # None: not counted (live databases)
    columns: list[str] = Field(default_factory=list)
