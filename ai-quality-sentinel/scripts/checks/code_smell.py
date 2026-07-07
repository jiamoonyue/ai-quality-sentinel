"""Check 2+3: Scan for hardcoded values (magic numbers, paths, hyperparams)
and dead code (unused imports, unreachable statements, duplicate blocks)."""

from __future__ import annotations

import ast
import os
import re
from collections import Counter
from pathlib import Path
from . import Finding, CheckResult, Severity


# ── Hardcoded value detection ──────────────────────────────────────────────

# Magic numbers to always ignore (standard constants)
IGNORE_NUMBERS = {0, 1, -1, 2, 0.0, 1.0, -1.0, 0.5, 100, 100.0}

# Variable names whose assignments are likely hyperparameters
HP_VAR_PATTERNS = [
    r'lr\b', r'learning.?rate', r'batch.?size', r'epochs?', r'num_epochs?',
    r'hidden.?dim', r'hidden.?size', r'embed.?dim', r'embed.?size',
    r'dropout', r'weight.?decay', r'momentum', r'temperature',
    r'num.?heads?', r'num.?layers?', r'num.?workers?', r'seed\b',
    r'latent.?dim', r'kernel.?size', r'stride\b', r'padding',
    r'threshold', r'eps\b', r'epsilon', r'patience', r'factor\b',
    r'min.?delta', r'warmup', r'betas?', r'gamma', r'alpha',
]

HARDCODED_PATH_PATTERN = re.compile(
    r'(?:["\'])((?:/[\w.-]+)+|(?:[A-Z]:\\[\w\\.-]+)|(?:~/\S+)|(?:\.\./\S+))(["\'])'
)

# Patterns for API key-like strings
API_KEY_PATTERN = re.compile(
    r'(?:api[_-]?key|API_KEY|token|TOKEN|secret|SECRET|password|PASSWORD)\s*[:=]\s*["\'][A-Za-z0-9_\-]{16,}["\']'
)

# Config import indicators
CONFIG_IMPORTS = {"argparse", "click", "OmegaConf", "hydra", "yaml",
                  "toml", "json", "dataclasses", "dotenv", "configparser",
                  "ConfigParser", "ArgumentParser"}


class HardcodeVisitor(ast.NodeVisitor):
    """Find hardcoded values: magic numbers, paths, hyperparams, API keys."""

    def __init__(self, filename: str, source_lines: list[str], has_config_import: bool):
        super().__init__()
        self.filename = filename
        self.lines = source_lines
        self.has_config = has_config_import
        self.findings: list[Finding] = []
        self.magic_number_counts: Counter = Counter()

    def visit_Assign(self, node: ast.Assign):
        code = ast.get_source_segment("".join(self.lines), node)
        if code is None:
            return
        # Check for hardcoded hyperparameters
        for target in node.targets:
            name = self._assign_name(target)
            if name and self._is_hp_variable(name) and self.has_config:
                if self._has_literal_value(node.value):
                    self.findings.append(Finding(
                        severity=Severity.CRITICAL,
                        file=self.filename, line=node.lineno,
                        code_snippet=self._line(node.lineno),
                        message=f"Hyperparameter '{name}' is hardcoded despite config import present",
                        suggestion=f"Move '{name}' to config file and use: {name} = config.get('{name}', <default>)"
                    ))
        # Check for hardcoded paths
        if HARDCODED_PATH_PATTERN.search(code):
            self.findings.append(Finding(
                severity=Severity.CRITICAL,
                file=self.filename, line=node.lineno,
                code_snippet=self._line(node.lineno),
                message="Hardcoded filesystem path detected",
                suggestion="Use pathlib.Path relative to project root, or read path from config"
            ))
        # Check for API keys in code
        if API_KEY_PATTERN.search(code):
            self.findings.append(Finding(
                severity=Severity.CRITICAL,
                file=self.filename, line=node.lineno,
                code_snippet="[API KEY REDACTED]",
                message="Potential API key, token, or secret hardcoded in source",
                suggestion="Move to environment variable: os.environ.get('API_KEY'), or .env file (add .env to .gitignore)"
            ))
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant):
        if isinstance(node.value, (int, float)):
            val = node.value
            if val not in IGNORE_NUMBERS and not self._is_array_index(node):
                self.magic_number_counts[(val, node.lineno)] += 1
        self.generic_visit(node)

    def finalize(self) -> list[Finding]:
        for (val, lineno), count in self.magic_number_counts.items():
            if count >= 3:
                self.findings.append(Finding(
                    severity=Severity.WARNING,
                    file=self.filename, line=lineno,
                    code_snippet=self._line(lineno),
                    message=f"Magic number '{val}' appears {count}+ times",
                    suggestion=f"Define as named constant: MEANINGFUL_NAME = {val}"
                ))
        return self.findings

    def _assign_name(self, node: ast.expr) -> str | None:
        if isinstance(node, ast.Name):
            return node.id
        return None

    def _is_hp_variable(self, name: str) -> bool:
        return any(re.fullmatch(p, name) for p in HP_VAR_PATTERNS)

    def _has_literal_value(self, node: ast.expr) -> bool:
        return isinstance(node, ast.Constant) and isinstance(node.value, (int, float, str))

    def _is_array_index(self, node: ast.Constant) -> bool:
        """Check if this constant is used as an array index (0, 1, -1, etc.)."""
        return False  # Simplified; full implementation checks parent node type

    def _line(self, lineno: int) -> str:
        if 0 < lineno <= len(self.lines):
            return self.lines[lineno - 1].strip()[:120]
        return ""


# ── Dead code detection ─────────────────────────────────────────────────────

class DeadCodeVisitor(ast.NodeVisitor):
    """Find dead code: unused imports, unreachable code, duplicate blocks."""

    def __init__(self, filename: str, source_lines: list[str]):
        super().__init__()
        self.filename = filename
        self.lines = source_lines
        self.findings: list[Finding] = []
        self.defined_names: set[str] = set()
        self.used_names: set[str] = set()
        self.imported_names: dict[str, int] = {}  # name -> line

    def visit_Import(self, node: ast.Import):
        for alias in node.names:
            name = alias.asname if alias.asname else alias.name.split(".")[0]
            self.imported_names[name] = node.lineno
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom):
        for alias in node.names:
            if alias.name == "*":
                continue
            name = alias.asname if alias.asname else alias.name
            self.imported_names[name] = node.lineno
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef):
        self.defined_names.add(node.name)
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef):
        self.defined_names.add(node.name)
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name):
        if isinstance(node.ctx, ast.Load):
            self.used_names.add(node.id)
        self.generic_visit(node)

    def visit_Return(self, node: ast.Return):
        # Check for unreachable code after return
        self._check_unreachable(node, "return")
        self.generic_visit(node)

    def visit_Raise(self, node: ast.Raise):
        self._check_unreachable(node, "raise")
        self.generic_visit(node)

    def visit_Break(self, node: ast.Break):
        self._check_unreachable(node, "break")
        self.generic_visit(node)

    def visit_Continue(self, node: ast.Continue):
        self._check_unreachable(node, "continue")
        self.generic_visit(node)

    def _check_unreachable(self, node: ast.AST, keyword: str):
        """Find statements after return/raise/break/continue at the same indentation."""
        parent = getattr(node, '_parent', None)
        if parent is None:
            return
        # Find the body list containing this node
        for attr in ['body', 'orelse', 'finalbody']:
            body = getattr(parent, attr, None)
            if isinstance(body, list):
                try:
                    idx = body.index(node)
                    if idx < len(body) - 1:
                        next_stmt = body[idx + 1]
                        self.findings.append(Finding(
                            severity=Severity.WARNING,
                            file=self.filename, line=getattr(next_stmt, 'lineno', 0),
                            code_snippet=self._line(getattr(next_stmt, 'lineno', 0)),
                            message=f"Unreachable code after '{keyword}' at line {node.lineno}",
                            suggestion=f"Remove unreachable code or reorder logic"
                        ))
                    return
                except ValueError:
                    continue

    def finalize(self) -> list[Finding]:
        # Check unused imports
        for name, line in self.imported_names.items():
            if name not in self.used_names and not name.startswith("_"):
                self.findings.append(Finding(
                    severity=Severity.INFO,
                    file=self.filename, line=line,
                    code_snippet=self._line(line),
                    message=f"Import '{name}' is never used",
                    suggestion=f"Remove unused import: {name}"
                ))
        # Check unused function/class definitions (simple: defined but never called in same file)
        for name in self.defined_names:
            if name not in self.used_names and not name.startswith("_") and name != "main":
                pass  # Too noisy — cross-file call graph is needed; skip for v1
        return self.findings

    def _line(self, lineno: int) -> str:
        if 0 < lineno <= len(self.lines):
            return self.lines[lineno - 1].strip()[:120]
        return ""


# ── Duplicate code detection ────────────────────────────────────────────────

def _find_duplicate_blocks(filepath: str, lines: list[str]) -> list[Finding]:
    """Detect consecutive duplicate or near-duplicate line blocks (>=6 lines)."""
    findings = []
    if len(lines) < 12:
        return findings
    for i in range(len(lines) - 6):
        block1 = [l.strip() for l in lines[i:i+6] if l.strip()]
        if len(block1) < 4:
            continue
        for j in range(i + 6, min(i + 200, len(lines) - 5)):
            block2 = [l.strip() for l in lines[j:j+6] if l.strip()]
            if len(block2) < 4:
                continue
            similarity = _block_similarity(block1, block2)
            if similarity > 0.8:
                findings.append(Finding(
                    severity=Severity.INFO,
                    file=filepath, line=i+1,
                    code_snippet=lines[i].strip()[:120],
                    message=f"Near-duplicate code block (similarity {similarity:.0%}) at lines {i+1}-{i+6} and {j+1}-{j+6}",
                    suggestion="Consider extracting repeated logic into a shared function"
                ))
                break  # Only report once per block
    return findings


def _block_similarity(a: list[str], b: list[str]) -> float:
    """Simple Jaccard-like similarity between two lists of lines."""
    if not a or not b:
        return 0.0
    set_a, set_b = set(a), set(b)
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return intersection / union if union > 0 else 0.0


# ── Main entry ───────────────────────────────────────────────────────────────

def check_code_smell(project_path: str) -> CheckResult:
    """Scan project for hardcoded values and dead code."""
    findings: list[Finding] = []
    skipped: list[str] = []
    py_files = _collect_python_files(project_path)

    for filepath in py_files:
        try:
            source = _read_file_safe(filepath)
            if source is None:
                skipped.append(f"{filepath} (encoding error)")
                continue
            source_text = "".join(source) + "\n"
            lines = source_text.splitlines(keepends=True)

            if len(lines) > 5000:
                # Regex-only for large files
                findings.extend(_regex_scan_smell(filepath, lines))
                continue

            tree = _parse_ast_safe(filepath, source_text)
            if tree is None:
                skipped.append(f"{filepath} (syntax error)")
                findings.extend(_regex_scan_smell(filepath, lines))
                continue

            # Check if file has config imports
            has_config = any(imp in source_text for imp in CONFIG_IMPORTS)

            # Hardcoded values
            hard_v = HardcodeVisitor(filepath, lines, has_config)
            hard_v.visit(tree)
            findings.extend(hard_v.finalize())

            # Dead code
            dead_v = DeadCodeVisitor(filepath, lines)
            dead_v.visit(tree)
            findings.extend(dead_v.finalize())

            # Duplicate blocks
            raw_lines = [l.rstrip("\n") for l in source]
            findings.extend(_find_duplicate_blocks(filepath, raw_lines))

        except Exception as e:
            skipped.append(f"{filepath} ({e})")

    status = "pass"
    if any(f.severity == Severity.CRITICAL for f in findings):
        status = "fail"
    elif findings:
        status = "partial"

    return CheckResult(
        checker_name="硬编码与死代码检测 (Code Smell)",
        status=status,
        findings=findings,
        skipped_files=skipped
    )


# ── Helpers ──────────────────────────────────────────────────────────────────

def _collect_python_files(project_path: str) -> list[str]:
    files = []
    root = Path(project_path)
    for ext in ["*.py", "*.ipynb"]:
        for f in root.rglob(ext):
            if len(files) >= 1000:
                break
            parts = set(f.parts)
            if parts & {".git", "__pycache__", ".venv", "venv", "env",
                         "node_modules", ".tox", ".eggs", "checkpoints",
                         ".ipynb_checkpoints"}:
                continue
            files.append(str(f))
    return files


def _read_file_safe(filepath: str) -> list[str] | None:
    for enc in ["utf-8", "utf-8-sig", "latin-1", "gbk"]:
        try:
            with open(filepath, "r", encoding=enc) as f:
                return f.readlines()
        except (UnicodeDecodeError, PermissionError):
            continue
    return None


def _parse_ast_safe(filepath: str, source: str) -> ast.Module | None:
    try:
        return ast.parse(source, filename=filepath)
    except SyntaxError:
        return None


def _regex_scan_smell(filepath: str, lines: list[str]) -> list[Finding]:
    """Regex fallback for hardcoded values."""
    findings = []
    for i, line in enumerate(lines, 1):
        if HARDCODED_PATH_PATTERN.search(line):
            findings.append(Finding(
                severity=Severity.CRITICAL,
                file=filepath, line=i,
                code_snippet=line.strip()[:120],
                message="Hardcoded filesystem path detected (regex fallback)",
                suggestion="Use pathlib.Path relative to project root"
            ))
        if API_KEY_PATTERN.search(line):
            findings.append(Finding(
                severity=Severity.CRITICAL,
                file=filepath, line=i,
                code_snippet="[API KEY REDACTED]",
                message="Potential credential hardcoded (regex fallback)",
                suggestion="Move to environment variable"
            ))
    return findings
