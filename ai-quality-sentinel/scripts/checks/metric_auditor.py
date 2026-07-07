"""Check 4: Verify metric calculation correctness.

Audits custom metric implementations for:
- Accuracy: checks if 'correct' comes from argmax comparison
- Precision/Recall: checks confusion-matrix-based computation
- Per-batch vs full-dataset aggregation consistency
- Train/validation data leakage through shared statistics
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from . import Finding, CheckResult, Severity


# Known metric function name patterns
METRIC_FUNC_PATTERNS = [
    r'accuracy', r'precision', r'recall', r'f1\b', r'fbeta', r'auc',
    r'iou\b', r'intersection.over.union', r'dice\b', r'perplexity',
    r'bleu\b', r'rouge\b', r'wer\b', r'cer\b', r'mae\b', r'mse\b',
    r'rmse\b', r'psnr\b', r'ssim\b', r'ap\b', r'map\b', r'ndcg\b',
    r'compute.metric', r'calculate.metric', r'eval.metric', r'my.metric',
]

# Train statistics used in validation loops (potential leak)
TRAIN_STAT_PATTERNS = [
    r'train_mean', r'train_std', r'train_stats', r'train_statistics',
    r'global_mean', r'global_std', r'dataset_mean', r'dataset_std',
    r'\.fit\(', r'\.transform\(', r'StandardScaler',
]


class MetricFunctionVisitor(ast.NodeVisitor):
    """Visit metric-named functions and audit their implementations."""

    def __init__(self, filename: str, source_lines: list[str]):
        super().__init__()
        self.filename = filename
        self.lines = source_lines
        self.findings: list[Finding] = []

    def visit_FunctionDef(self, node: ast.FunctionDef):
        name = node.name.lower()
        is_metric = any(re.search(p, name) for p in METRIC_FUNC_PATTERNS)
        if not is_metric:
            self.generic_visit(node)
            return

        func_code = ast.get_source_segment("".join(self.lines), node)
        if func_code is None:
            return

        # ── Accuracy check ──
        if re.search(r'accuracy|acc\b', name) and '/ total' in func_code or '/ len' in func_code:
            # Check if numerator comes from argmax or direct comparison
            if 'argmax' not in func_code and 'arg_max' not in func_code and 'max(' not in func_code:
                self.findings.append(Finding(
                    severity=Severity.WARNING,
                    file=self.filename, line=node.lineno,
                    code_snippet=self._line(node.lineno),
                    message=f"Accuracy function '{node.name}' may not use argmax for logit->class conversion",
                    suggestion="Ensure: preds = torch.argmax(logits, dim=1); accuracy = (preds == labels).float().mean()"
                ))

        # ── Precision/Recall/F1 check ──
        if re.search(r'precision|recall|f1|fbeta', name):
            has_tp = bool(re.search(r'\btp\b|true.?positive', func_code))
            has_fp = bool(re.search(r'\bfp\b|false.?positive', func_code))
            has_fn = bool(re.search(r'\bfn\b|false.?negative', func_code))
            has_sklearn = bool(re.search(r'sklearn\.metrics|classification_report', func_code))

            if not has_sklearn and not (has_tp and has_fp):
                self.findings.append(Finding(
                    severity=Severity.WARNING,
                    file=self.filename, line=node.lineno,
                    code_snippet=self._line(node.lineno),
                    message=f"Metric '{node.name}' may not use proper TP/FP/FN confusion matrix terms",
                    suggestion="Use sklearn.metrics.precision_recall_fscore_support or compute: tp/(tp+fp) with explicit confusion matrix"
                ))

        # ── Mean aggregation without dim ──
        if re.search(r'torch\.mean\(.*\)|\.mean\(\)', func_code):
            if 'dim=' not in func_code:
                self.findings.append(Finding(
                    severity=Severity.INFO,
                    file=self.filename, line=node.lineno,
                    code_snippet=self._line(node.lineno),
                    message=f"Metric '{node.name}' uses .mean() without explicit 'dim=' -- may collapse all dimensions",
                    suggestion="Specify dim explicitly: tensor.mean(dim=0) for per-sample, or tensor.mean() for scalar"
                ))

        self.generic_visit(node)

    def _line(self, lineno: int) -> str:
        if 0 < lineno <= len(self.lines):
            return self.lines[lineno - 1].strip()[:120]
        return ""


class DataLeakVisitor(ast.NodeVisitor):
    """Check for potential train/val data leakage in validation loops."""

    def __init__(self, filename: str, source_lines: list[str]):
        super().__init__()
        self.filename = filename
        self.lines = source_lines
        self.findings: list[Finding] = []
        self.in_val_loop = False

    def visit_FunctionDef(self, node: ast.FunctionDef):
        name = node.name.lower()
        if any(kw in name for kw in ['val', 'valid', 'test', 'eval']):
            self.in_val_loop = True
            self.generic_visit(node)
            self.in_val_loop = False

    def visit_Call(self, node: ast.Call):
        if not self.in_val_loop:
            self.generic_visit(node)
            return
        code = ast.get_source_segment("".join(self.lines), node)
        if code is None:
            return
        for pat in TRAIN_STAT_PATTERNS:
            if re.search(pat, code):
                self.findings.append(Finding(
                    severity=Severity.CRITICAL,
                    file=self.filename, line=node.lineno,
                    code_snippet=self._line(node.lineno),
                    message=f"Validation loop references training statistics -- potential data leakage",
                    suggestion="Use only validation-set statistics in validation loops. Compute train stats once and save separately."
                ))
        self.generic_visit(node)

    def _line(self, lineno: int) -> str:
        if 0 < lineno <= len(self.lines):
            return self.lines[lineno - 1].strip()[:120]
        return ""


# ── Main entry ───────────────────────────────────────────────────────────────

def check_metrics(project_path: str) -> CheckResult:
    """Scan project for metric calculation issues and data leakage."""
    findings: list[Finding] = []
    skipped: list[str] = []
    py_files = _collect_python_files(project_path)

    for filepath in py_files:
        try:
            source = _read_file_safe(filepath)
            if source is None:
                skipped.append(f"{filepath} (encoding error)")
                continue
            if len(source) > 5000:
                continue
            source_text = "".join(source) + "\n"
            lines = source_text.splitlines(keepends=True)

            tree = _parse_ast_safe(filepath, source_text)
            if tree is None:
                skipped.append(f"{filepath} (syntax error)")
                continue

            metric_v = MetricFunctionVisitor(filepath, lines)
            metric_v.visit(tree)
            findings.extend(metric_v.findings)

            leak_v = DataLeakVisitor(filepath, lines)
            leak_v.visit(tree)
            findings.extend(leak_v.findings)

        except Exception as e:
            skipped.append(f"{filepath} ({e})")

    status = "pass"
    if any(f.severity == Severity.CRITICAL for f in findings):
        status = "fail"
    elif findings:
        status = "partial"

    return CheckResult(
        checker_name="指标计算真实性 (Metric Auditor)",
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
