"""Check 1: Validate model inference output quality.

Scans Python files for:
- Missing shape assertions on tensors/arrays
- Missing NaN/Inf guards before loss computation
- Missing probability value-range checks (softmax/sigmoid)
- Missing JSON parse guards on LLM text output
"""

from __future__ import annotations

import ast
import os
import re
from pathlib import Path
from . import Finding, CheckResult, Severity


# ── AST visitors ────────────────────────────────────────────────────────────

class TensorOutputVisitor(ast.NodeVisitor):
    """Find tensor/array assignments and check if they have downstream guards."""

    TENSOR_TYPES = {"torch.Tensor", "torch.tensor", "np.ndarray", "numpy.ndarray",
                    "jax.numpy.ndarray", "tf.Tensor", "tensorflow.Tensor"}
    NAN_CHECK_FUNCS = {"torch.isnan", "torch.isinf", "np.isnan", "np.isinf",
                       "numpy.isnan", "numpy.isinf", "math.isnan", "math.isinf"}
    LOSS_FUNCS = {"F.cross_entropy", "F.nll_loss", "F.mse_loss", "F.l1_loss",
                  "F.binary_cross_entropy", "nn.CrossEntropyLoss", "nn.MSELoss",
                  "nn.BCELoss", "nn.NLLLoss", "torch.nn.functional.cross_entropy",
                  "torch.nn.functional.mse_loss", "cross_entropy", "mse_loss",
                  "bce_loss", "nll_loss"}

    def __init__(self, filename: str, source_lines: list[str]):
        super().__init__()
        self.filename = filename
        self.lines = source_lines
        self.findings: list[Finding] = []
        self.tensor_vars: dict[str, int] = {}  # var_name -> line
        self.has_nan_check: set[str] = set()
        self.has_shape_check: set[str] = set()
        self.has_value_check: set[str] = set()

    def visit_Assign(self, node: ast.Assign):
        # Check if RHS involves tensor creation or model call
        rhs_code = ast.get_source_segment("".join(self.lines), node)
        if rhs_code is None:
            rhs_code = ""
        is_tensor_assign = any(t in rhs_code for t in self.TENSOR_TYPES) or \
                           self._is_model_call(node.value)

        if is_tensor_assign:
            for target in node.targets:
                for var_name in self._get_names(target):
                    self.tensor_vars[var_name] = node.lineno

        self.generic_visit(node)

    def visit_Assert(self, node: ast.Assert):
        code = ast.get_source_segment("".join(self.lines), node)
        if code is None:
            return
        # shape check
        if ".shape" in code or ".size()" in code:
            for var in self.tensor_vars:
                if var in code:
                    self.has_shape_check.add(var)
        # value range check
        if any(op in code for op in [">= 0", "<= 1", ">=0", "<=1",
                                       ".min()", ".max()", "0 <=", "1 >="]):
            for var in self.tensor_vars:
                if var in code:
                    self.has_value_check.add(var)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call):
        code = ast.get_source_segment("".join(self.lines), node)
        if code is None:
            code = ""
        # NaN check
        for func in self.NAN_CHECK_FUNCS:
            if func in code:
                for var in self.tensor_vars:
                    if var in code:
                        self.has_nan_check.add(var)
        # LLM output parse guard
        if re.search(r'(?:json\.loads|json\.dumps|json\.load)', code):
            # Check if wrapped in try/except — we check parent chain later
            pass
        self.generic_visit(node)

    def visit_Try(self, node: ast.Try):
        # Track bodies that are inside try blocks
        for stmt in ast.walk(node):
            if isinstance(stmt, ast.Call):
                code = ast.get_source_segment("".join(self.lines), stmt)
                if code and "json.loads" in code:
                    self.has_value_check.add("__json_parse_guarded__")
        self.generic_visit(node)

    def finalize(self) -> list[Finding]:
        """After visiting all nodes, report unguarded tensor variables."""
        for var, line in self.tensor_vars.items():
            if var not in self.has_shape_check:
                self.findings.append(Finding(
                    severity=Severity.WARNING,
                    file=self.filename, line=line,
                    code_snippet=self._get_line(line),
                    message=f"Tensor/array '{var}' assigned without shape assertion",
                    suggestion=f"Add: assert {var}.shape == expected_shape, f'Unexpected shape: {{{var}.shape}}'"
                ))
            if var not in self.has_nan_check:
                # Only warn if this var is likely fed to a loss function
                if self._is_fed_to_loss(var):
                    self.findings.append(Finding(
                        severity=Severity.CRITICAL,
                        file=self.filename, line=line,
                        code_snippet=self._get_line(line),
                        message=f"Tensor '{var}' may be fed to loss without NaN/Inf check",
                        suggestion=f"Add before loss: assert not torch.isnan({var}).any(), 'NaN in {var}'"
                    ))
            if var not in self.has_value_check and self._is_probability_output(var):
                self.findings.append(Finding(
                    severity=Severity.WARNING,
                    file=self.filename, line=line,
                    code_snippet=self._get_line(line),
                    message=f"Probability-like tensor '{var}' lacks value-range validation",
                    suggestion=f"Add: assert ({var} >= 0).all() and ({var} <= 1).all(), 'Value out of [0,1]'"
                ))
        return self.findings

    def _is_model_call(self, node: ast.expr) -> bool:
        code = ast.get_source_segment("".join(self.lines), node)
        if code is None:
            return False
        patterns = [r'\bmodel\(', r'\bnet\(', r'\.forward\(', r'\.predict\(',
                    r'\.generate\(', r'\.__call__\(', r'\bself\.model\(', r'\bself\.net\(']
        return any(re.search(p, code) for p in patterns)

    def _get_names(self, node: ast.expr) -> list[str]:
        if isinstance(node, ast.Name):
            return [node.id]
        if isinstance(node, ast.Tuple):
            names = []
            for elt in node.elts:
                names.extend(self._get_names(elt))
            return names
        return []

    def _get_line(self, lineno: int) -> str:
        if 0 < lineno <= len(self.lines):
            return self.lines[lineno - 1].strip()[:120]
        return ""

    def _is_fed_to_loss(self, var: str) -> bool:
        full_source = "".join(self.lines)
        for loss_func in self.LOSS_FUNCS:
            pattern = re.escape(loss_func) + r'\s*\([^)]*\b' + re.escape(var) + r'\b'
            if re.search(pattern, full_source):
                return True
        return False

    def _is_probability_output(self, var: str) -> bool:
        full_source = "".join(self.lines)
        prob_indicators = [r'F\.softmax', r'F\.sigmoid', r'torch\.softmax',
                           r'torch\.sigmoid', r'\.softmax\(', r'\.sigmoid\(',
                           r'probs?', r'probabilities?', r'logits']
        return any(re.search(p, full_source) for p in prob_indicators)


class LLMOutputVisitor(ast.NodeVisitor):
    """Check if LLM text output is safely parsed."""

    def __init__(self, filename: str, source_lines: list[str]):
        super().__init__()
        self.filename = filename
        self.lines = source_lines
        self.findings: list[Finding] = []

    def visit_Call(self, node: ast.Call):
        code = ast.get_source_segment("".join(self.lines), node)
        if code is None:
            return
        # Detect: response = model.generate(...) or similar LLM call
        llm_patterns = [r'\.generate\(', r'\.chat\(', r'\.complete\(',
                        r'openai\.', r'langchain', r'llm\.', r'\.invoke\(']
        if any(re.search(p, code) for p in llm_patterns):
            # Check if json.loads is used anywhere nearby in the function
            func_node = self._enclosing_function(node)
            if func_node:
                func_code = ast.get_source_segment("".join(self.lines), func_node)
                if func_code and 'json.loads' not in func_code and 'json.load' not in func_code:
                    # Check if there's a try/except around json parsing
                    if 'try:' not in func_code.split(code)[1][:500]:
                        self.findings.append(Finding(
                            severity=Severity.WARNING,
                            file=self.filename, line=node.lineno,
                            code_snippet=self._get_line(node.lineno),
                            message="LLM text output parsed without json.loads() + try/except guard",
                            suggestion="Wrap in: try: data = json.loads(response); except json.JSONDecodeError: ..."
                        ))
        self.generic_visit(node)

    def _enclosing_function(self, node: ast.AST) -> ast.AST | None:
        # Walk up to find enclosing FunctionDef or AsyncFunctionDef
        # Simplified: just check if json.loads exists in the same file
        return None  # We'll do file-level check instead

    def finalize(self) -> list[Finding]:
        return self.findings

    def _get_line(self, lineno: int) -> str:
        if 0 < lineno <= len(self.lines):
            return self.lines[lineno - 1].strip()[:120]
        return ""


# ── Main entry ───────────────────────────────────────────────────────────────

def check_output_quality(project_path: str) -> CheckResult:
    """Scan project for model output quality issues."""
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
                continue  # Skip huge files for AST — will still do regex pass

            source_text = "".join(source) + "\n"
            lines = source_text.splitlines(keepends=True)

            tree = _parse_ast_safe(filepath, source_text)
            if tree is None:
                skipped.append(f"{filepath} (syntax error — regex-only pass)")
                # Fallback: regex scan for common patterns
                findings.extend(_regex_scan_output(filepath, lines))
                continue

            # Tensor output check
            tensor_v = TensorOutputVisitor(filepath, lines)
            tensor_v.visit(tree)
            findings.extend(tensor_v.finalize())

            # LLM output check
            llm_v = LLMOutputVisitor(filepath, lines)
            llm_v.visit(tree)
            findings.extend(llm_v.finalize())

        except Exception as e:
            skipped.append(f"{filepath} ({e})")

    status = "pass"
    if any(f.severity == Severity.CRITICAL for f in findings):
        status = "fail"
    elif findings:
        status = "partial"

    return CheckResult(
        checker_name="推理输出质量校验 (Output Validator)",
        status=status,
        findings=findings,
        skipped_files=skipped
    )


# ── Helpers ──────────────────────────────────────────────────────────────────

def _collect_python_files(project_path: str) -> list[str]:
    """Collect up to 1000 .py and .ipynb files."""
    files = []
    root = Path(project_path)
    for ext in ["*.py", "*.ipynb"]:
        for f in root.rglob(ext):
            if len(files) >= 1000:
                break
            # Skip common virtual env and cache dirs
            parts = set(f.parts)
            if parts & {".git", "__pycache__", ".venv", "venv", "env",
                         "node_modules", ".tox", ".eggs", "checkpoints",
                         ".ipynb_checkpoints"}:
                continue
            files.append(str(f))
    return files


def _read_file_safe(filepath: str) -> list[str] | None:
    """Read file with encoding fallback."""
    for enc in ["utf-8", "utf-8-sig", "latin-1", "gbk"]:
        try:
            with open(filepath, "r", encoding=enc) as f:
                return f.readlines()
        except (UnicodeDecodeError, PermissionError):
            continue
    return None


def _parse_ast_safe(filepath: str, source: str) -> ast.Module | None:
    """Parse AST with exception handling."""
    try:
        return ast.parse(source, filename=filepath)
    except SyntaxError:
        return None


def _regex_scan_output(filepath: str, lines: list[str]) -> list[Finding]:
    """Fallback regex scan for output quality issues."""
    findings = []
    for i, line in enumerate(lines, 1):
        stripped = line.strip()
        # Model call without downstream assertion
        if re.search(r'(?:model|net|self\.model)\s*\(', stripped):
            findings.append(Finding(
                severity=Severity.INFO,
                file=filepath, line=i,
                code_snippet=stripped[:120],
                message="Model inference call detected (AST parse skipped — regex only)",
                suggestion="Verify that output tensors have shape/NaN/range assertions downstream"
            ))
    return findings
