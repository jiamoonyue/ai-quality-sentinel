"""Shared utilities for checker modules."""
from __future__ import annotations

import ast
import json
from pathlib import Path

MAX_FILES = 1000
SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "env", "node_modules", ".tox", ".eggs", "checkpoints", ".ipynb_checkpoints"}


def collect_python_files(project_path: str) -> list[str]:
    """Collect up to MAX_FILES .py and .ipynb files, skipping common venv/cache dirs."""
    files = []
    root = Path(project_path)
    for ext in ["*.py", "*.ipynb"]:
        for f in root.rglob(ext):
            if len(files) >= MAX_FILES:
                break
            parts = set(f.parts)
            if parts & SKIP_DIRS:
                continue
            files.append(str(f))
    files.sort()
    return files


def read_file_safe(filepath: str) -> list[str] | None:
    """Read file with encoding fallback."""
    for enc in ["utf-8", "utf-8-sig", "latin-1", "gbk"]:
        try:
            with open(filepath, "r", encoding=enc) as f:
                return f.readlines()
        except (UnicodeDecodeError, PermissionError):
            continue
    return None


def parse_ast_safe(filepath: str, source: str) -> ast.Module | None:
    """Parse AST with exception handling."""
    try:
        return ast.parse(source, filename=filepath)
    except SyntaxError:
        return None


def get_source_line(lines: list[str], lineno: int) -> str:
    """Safely extract a source line by line number."""
    if 0 < lineno <= len(lines):
        return lines[lineno - 1].strip()[:120]
    return ""


def extract_ipynb_cells(filepath: str) -> list[str] | None:
    """Extract all code cells from a Jupyter notebook as source lines."""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            nb = json.load(f)
        lines = []
        for cell in nb.get('cells', []):
            if cell.get('cell_type') == 'code':
                source = ''.join(cell.get('source', []))
                lines.append(source)
        return lines
    except Exception:
        return None
