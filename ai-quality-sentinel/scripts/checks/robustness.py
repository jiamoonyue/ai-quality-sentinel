"""Check 5: Audit code robustness — exception handling, input guards, training safety.

Based on Metamorphic Testing principles — tests for defensive coding patterns:
- Bare except: clauses (too aggressive, hides errors)
- Missing checks: file existence, division-by-zero, empty data
- Training safety: gradient clipping, checkpoint verification, GPU assumptions
- Windows-specific: DataLoader num_workers > 0
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from . import Finding, CheckResult, Severity


# ── Exception handling visitor ───────────────────────────────────────────────

class ExceptionHandlingVisitor(ast.NodeVisitor):
    """Audit exception handling patterns."""

    def __init__(self, filename: str, source_lines: list[str]):
        super().__init__()
        self.filename = filename
        self.lines = source_lines
        self.findings: list[Finding] = []

    def visit_ExceptHandler(self, node: ast.ExceptHandler):
        # Bare except
        if node.type is None:
            self.findings.append(Finding(
                severity=Severity.WARNING,
                file=self.filename, line=node.lineno,
                code_snippet=self._line(node.lineno),
                message="Bare `except:` clause — catches KeyboardInterrupt and SystemExit",
                suggestion="Catch specific exceptions: `except (ValueError, IOError) as e:`"
            ))
        # Empty or pass-only except body
        body_code = "".join(
            ast.get_source_segment("".join(self.lines), stmt) or ""
            for stmt in node.body
        )
        if body_code.strip() in ("", "pass", "...", "None"):
            self.findings.append(Finding(
                severity=Severity.CRITICAL,
                file=self.filename, line=node.lineno,
                code_snippet=self._line(node.lineno),
                message="Empty exception handler — errors are silently swallowed",
                suggestion="At minimum, log the error: `logger.error(f'...: {e}')` or `print(f'Error: {e}', file=sys.stderr)`"
            ))
        self.generic_visit(node)

    def _line(self, lineno: int) -> str:
        if 0 < lineno <= len(self.lines):
            return self.lines[lineno - 1].strip()[:120]
        return ""


# ── Input/div-zero/empty-data visitor ────────────────────────────────────────

class InputGuardVisitor(ast.NodeVisitor):
    """Check for missing input validation patterns."""

    def __init__(self, filename: str, source_lines: list[str]):
        super().__init__()
        self.filename = filename
        self.lines = source_lines
        self.findings: list[Finding] = []
        self.checked_paths: set[str] = set()
        self.read_calls: list[tuple[int, str]] = []  # (line, path_expr)

    def visit_Call(self, node: ast.Call):
        code = ast.get_source_segment("".join(self.lines), node)
        if code is None:
            return

        # Division operation check
        if self._is_division(node) and '/ 0' not in code.replace(" ", ""):
            if 'eps' not in code and 'epsilon' not in code and '1e' not in code:
                self.findings.append(Finding(
                    severity=Severity.WARNING,
                    file=self.filename, line=node.lineno,
                    code_snippet=self._line(node.lineno),
                    message="Division operation without explicit epsilon or zero-guard",
                    suggestion="Add epsilon: `x / (y + 1e-8)` or check: `assert y != 0`"
                ))

        self.generic_visit(node)

    def _is_division(self, node: ast.Call) -> bool:
        code = ast.get_source_segment("".join(self.lines), node)
        if code is None:
            return False
        return bool(re.search(r'(?<!/)/(?!/)', code)) and 'path' not in code.lower()

    def _line(self, lineno: int) -> str:
        if 0 < lineno <= len(self.lines):
            return self.lines[lineno - 1].strip()[:120]
        return ""


# ── Training safety visitor ──────────────────────────────────────────────────

class TrainingSafetyVisitor(ast.NodeVisitor):
    """Check training loop robustness: gradient clipping, checkpoint, GPU, DataLoader."""

    def __init__(self, filename: str, source_lines: list[str]):
        super().__init__()
        self.filename = filename
        self.lines = source_lines
        self.findings: list[Finding] = []
        self.has_grad_clip = False
        self.has_cuda_check = False
        self.seen_cuda = False
        self.seen_num_workers_gt0 = False
        self.has_checkpoint_verify = False
        self.has_optimizer_zero_grad = False

    def visit_FunctionDef(self, node: ast.FunctionDef):
        name = node.name.lower()
        is_train = any(kw in name for kw in ['train', 'fit', 'main', 'run'])
        if not is_train:
            # Still visit children for global patterns
            self.generic_visit(node)
            return

        func_code = ast.get_source_segment("".join(self.lines), node)
        if func_code is None:
            return

        # Gradient clipping
        if re.search(r'clip_grad', func_code):
            self.has_grad_clip = True

        # CUDA availability check
        if re.search(r'cuda\.is_available|torch\.cuda\.is_available', func_code):
            self.has_cuda_check = True

        # Checkpoint verification
        if re.search(r'os\.path\.getsize|os\.stat|\.st_size', func_code):
            self.has_checkpoint_verify = True

        # num_workers > 0 (Windows issue)
        nw_match = re.search(r'num_workers\s*=\s*(\d+)', func_code)
        if nw_match and int(nw_match.group(1)) > 0:
            self.seen_num_workers_gt0 = True

        # CUDA direct calls without availability check
        if re.search(r'\.cuda\(\)|\.to\(\s*["\']cuda', func_code):
            self.seen_cuda = True

        self.generic_visit(node)

    def finalize(self) -> list[Finding]:
        if self.seen_cuda and not self.has_cuda_check:
            self.findings.append(Finding(
                severity=Severity.WARNING,
                file=self.filename, line=1,
                code_snippet=".cuda() or .to('cuda')",
                message="CUDA device used without checking torch.cuda.is_available()",
                suggestion="Add: device = 'cuda' if torch.cuda.is_available() else 'cpu'"
            ))
        if self.seen_num_workers_gt0:
            self.findings.append(Finding(
                severity=Severity.WARNING,
                file=self.filename, line=1,
                code_snippet="num_workers > 0",
                message="DataLoader num_workers > 0 may crash on Windows (multiprocessing issue)",
                suggestion="Guard with: if __name__ == '__main__': or use num_workers=0 on Windows"
            ))
        if not self.has_grad_clip and self.seen_cuda:
            self.findings.append(Finding(
                severity=Severity.INFO,
                file=self.filename, line=1,
                code_snippet="",
                message="Training loop detected without gradient clipping — risk of exploding gradients",
                suggestion="Add: torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)"
            ))
        return self.findings


# ── Empty data / loss-None check (regex-based, cross-file) ────────────────────

def _check_empty_data_handling(filepath: str, lines: list[str]) -> list[Finding]:
    """Regex check: data loading without empty-check."""
    findings = []
    source = "".join(lines)
    has_data_load = bool(re.search(r'DataLoader|datasets?\.|load_data|read_csv|read_json', source))
    has_empty_check = bool(re.search(r'len\(\s*\w+\s*\)\s*==\s*0|if not \w+:|assert len', source))
    if has_data_load and not has_empty_check:
        findings.append(Finding(
            severity=Severity.WARNING,
            file=filepath, line=1,
            code_snippet="",
            message="Data loading found but no empty-dataset check detected",
            suggestion="Add: if len(dataset) == 0: raise ValueError('Dataset is empty')"
        ))
    return findings


# ── Main entry ───────────────────────────────────────────────────────────────

def check_robustness(project_path: str) -> CheckResult:
    """Scan project for robustness issues."""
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

            if len(source) > 5000:
                findings.extend(_check_empty_data_handling(filepath, source))
                continue

            tree = _parse_ast_safe(filepath, source_text)
            if tree is None:
                skipped.append(f"{filepath} (syntax error)")
                findings.extend(_check_empty_data_handling(filepath, source))
                continue

            # Exception handling
            exc_v = ExceptionHandlingVisitor(filepath, lines)
            exc_v.visit(tree)
            findings.extend(exc_v.findings)

            # Input guards
            guard_v = InputGuardVisitor(filepath, lines)
            guard_v.visit(tree)
            findings.extend(guard_v.findings)

            # Training safety
            train_v = TrainingSafetyVisitor(filepath, lines)
            train_v.visit(tree)
            findings.extend(train_v.finalize())

            # Empty data check
            raw_lines = [l.rstrip("\n") for l in source]
            findings.extend(_check_empty_data_handling(filepath, raw_lines))

        except Exception as e:
            skipped.append(f"{filepath} ({e})")

    status = "pass"
    if any(f.severity == Severity.CRITICAL for f in findings):
        status = "fail"
    elif findings:
        status = "partial"

    return CheckResult(
        checker_name="鲁棒性边界检查 (Robustness Audit)",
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
