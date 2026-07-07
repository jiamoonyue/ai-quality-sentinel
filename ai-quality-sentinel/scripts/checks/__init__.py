"""AI Quality Sentinel — shared data types for all checkers."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Severity(Enum):
    CRITICAL = "🔴"
    WARNING = "🟡"
    INFO = "🔵"


@dataclass
class Finding:
    """A single issue found by a checker."""
    severity: Severity
    file: str
    line: int
    code_snippet: str
    message: str
    suggestion: str


@dataclass
class CheckResult:
    """Aggregated result from one checker module."""
    checker_name: str
    status: str  # "pass" | "partial" | "fail" | "skipped"
    findings: list[Finding] = field(default_factory=list)
    skipped_files: list[str] = field(default_factory=list)
    error: str | None = None
