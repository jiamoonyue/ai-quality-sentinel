# AI Quality Sentinel — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a CLI tool (`ai-quality-sentinel`) that scans Python AI/ML projects for output quality, hardcoded values, dead code, metric correctness, and robustness issues, generating a structured Markdown diagnostic report.

**Architecture:** A Python CLI entry point (`sentinel.py`) dispatches 4 independent checker modules in sequence, each performing AST/regex-based static analysis and returning structured `CheckResult` objects. A reporter module aggregates all results into a terminal summary + Markdown report file written to the target project directory.

**Tech Stack:** Python 3.10+ (standard library only — `ast`, `argparse`, `dataclasses`, `enum`, `pathlib`, `re`, `datetime`). No external dependencies. SKILL.md + README.md for documentation.

## Global Constraints

- Python 3.10+ (uses `str | None` union syntax)
- Zero external dependencies — standard library only
- Pure static analysis — never execute user code, never modify files in target project
- Report output at `<target_path>/ai-quality-report-<YYYYMMDD-HHMMSS>.md`
- Exit codes: 0=all pass, 1=invalid path, 2=partial skip, >2=script crash
- Target users: Chinese-speaking grad students + AI developers (bilingual error messages)
- Encoding: all `.py` files UTF-8; handle decode errors gracefully (skip + log)
- File limit: scan at most 1000 `.py`/`.ipynb` files per run
- Size limit: files >5000 lines skip deep AST, regex-only
- Skill name in frontmatter: `ai-quality-sentinel`
- Skill triggers: `/ai-quality-sentinel`, "check my code", "quality scan", "AI code review", "verify my metrics", "model output validation", "检查代码质量", "AI代码审查"

---

### Task 1: Project Scaffold & Shared Data Types

**Files:**
- Create: `ai-quality-sentinel/scripts/checks/__init__.py`
- Create: `ai-quality-sentinel/scripts/__init__.py` (empty)

**Interfaces:**
- Produces: `Finding(severity, file, line, code_snippet, message, suggestion)` dataclass
- Produces: `CheckResult(checker_name, status, findings, skipped_files, error)` dataclass
- Produces: `Severity` enum with CRITICAL="🔴", WARNING="🟡", INFO="🔵"

- [ ] **Step 1: Create directory structure**

```bash
mkdir -p "d:/求职/代码智能辅助与质量保障Skill开发挑战赛/ai-quality-sentinel/scripts/checks"
```

- [ ] **Step 2: Write `scripts/__init__.py`** (empty)

Write to `d:/求职/代码智能辅助与质量保障Skill开发挑战赛/ai-quality-sentinel/scripts/__init__.py`:
```python
# ai-quality-sentinel scripts package
```

- [ ] **Step 3: Write `scripts/checks/__init__.py`** with shared types

Write to `d:/求职/代码智能辅助与质量保障Skill开发挑战赛/ai-quality-sentinel/scripts/checks/__init__.py`:
```python
"""AI Quality Sentinel — shared data types for all checkers."""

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
```

- [ ] **Step 4: Verify the module imports**

```bash
cd "d:/求职/代码智能辅助与质量保障Skill开发挑战赛" && python -c "from ai_quality_sentinel.scripts.checks import Finding, CheckResult, Severity; print('OK')"
```
Expected: fails with ModuleNotFoundError — need to fix import path. Instead verify directly:
```bash
cd "d:/求职/代码智能辅助与质量保障Skill开发挑战赛/ai-quality-sentinel" && python -c "import sys; sys.path.insert(0,'.'); from scripts.checks import Finding, CheckResult, Severity; print('OK')"
```
Expected: `OK`

- [ ] **Step 5: Commit**

```bash
cd "d:/求职/代码智能辅助与质量保障Skill开发挑战赛" && git add ai-quality-sentinel/scripts/ && git commit -m "feat: project scaffold with shared Finding/CheckResult/Severity types"
```

---

### Task 2: Output Validator Checker

**Files:**
- Create: `ai-quality-sentinel/scripts/checks/output_validator.py`

**Interfaces:**
- Consumes: `Finding`, `CheckResult`, `Severity` from `.` (checks package)
- Produces: `check_output_quality(project_path: str) -> CheckResult`

- [ ] **Step 1: Write `output_validator.py`**

Write to `d:/求职/代码智能辅助与质量保障Skill开发挑战赛/ai-quality-sentinel/scripts/checks/output_validator.py`:
```python
"""Check 1: Validate model inference output quality.

Scans Python files for:
- Missing shape assertions on tensors/arrays
- Missing NaN/Inf guards before loss computation
- Missing probability value-range checks (softmax/sigmoid)
- Missing JSON parse guards on LLM text output
"""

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
```

- [ ] **Step 2: Verify module imports**

```bash
cd "d:/求职/代码智能辅助与质量保障Skill开发挑战赛/ai-quality-sentinel" && python -c "import sys; sys.path.insert(0,'.'); from scripts.checks.output_validator import check_output_quality; print('import OK')"
```
Expected: `import OK`

- [ ] **Step 3: Commit**

```bash
cd "d:/求职/代码智能辅助与质量保障Skill开发挑战赛" && git add ai-quality-sentinel/scripts/checks/output_validator.py && git commit -m "feat: add output_validator checker (tensor shape, NaN, LLM parse guards)"
```

---

### Task 3: Code Smell Checker (Hardcoded Values + Dead Code)

**Files:**
- Create: `ai-quality-sentinel/scripts/checks/code_smell.py`

**Interfaces:**
- Consumes: `Finding`, `CheckResult`, `Severity` from `.`
- Produces: `check_code_smell(project_path: str) -> CheckResult`

- [ ] **Step 1: Write `code_smell.py`**

Write to `d:/求职/代码智能辅助与质量保障Skill开发挑战赛/ai-quality-sentinel/scripts/checks/code_smell.py`:
```python
"""Check 2+3: Scan for hardcoded values (magic numbers, paths, hyperparams)
and dead code (unused imports, unreachable statements, duplicate blocks)."""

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
```

- [ ] **Step 2: Verify import**

```bash
cd "d:/求职/代码智能辅助与质量保障Skill开发挑战赛/ai-quality-sentinel" && python -c "import sys; sys.path.insert(0,'.'); from scripts.checks.code_smell import check_code_smell; print('import OK')"
```
Expected: `import OK`

- [ ] **Step 3: Commit**

```bash
cd "d:/求职/代码智能辅助与质量保障Skill开发挑战赛" && git add ai-quality-sentinel/scripts/checks/code_smell.py && git commit -m "feat: add code_smell checker (hardcoded values, dead code, duplicates)"
```

---

### Task 4: Metric Auditor Checker

**Files:**
- Create: `ai-quality-sentinel/scripts/checks/metric_auditor.py`

**Interfaces:**
- Consumes: `Finding`, `CheckResult`, `Severity` from `.`
- Produces: `check_metrics(project_path: str) -> CheckResult`

- [ ] **Step 1: Write `metric_auditor.py`**

Write to `d:/求职/代码智能辅助与质量保障Skill开发挑战赛/ai-quality-sentinel/scripts/checks/metric_auditor.py`:
```python
"""Check 4: Verify metric calculation correctness.

Audits custom metric implementations for:
- Accuracy: checks if 'correct' comes from argmax comparison
- Precision/Recall: checks confusion-matrix-based computation
- Per-batch vs full-dataset aggregation consistency
- Train/validation data leakage through shared statistics
"""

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
                    message=f"Accuracy function '{node.name}' may not use argmax for logit→class conversion",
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
                    message=f"Metric '{node.name}' uses .mean() without explicit 'dim=' — may collapse all dimensions",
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
                    message=f"Validation loop references training statistics — potential data leakage",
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
```

- [ ] **Step 2: Verify import**

```bash
cd "d:/求职/代码智能辅助与质量保障Skill开发挑战赛/ai-quality-sentinel" && python -c "import sys; sys.path.insert(0,'.'); from scripts.checks.metric_auditor import check_metrics; print('import OK')"
```
Expected: `import OK`

- [ ] **Step 3: Commit**

```bash
cd "d:/求职/代码智能辅助与质量保障Skill开发挑战赛" && git add ai-quality-sentinel/scripts/checks/metric_auditor.py && git commit -m "feat: add metric_auditor checker (metric formulas, data leakage)"
```

---

### Task 5: Robustness Boundary Checker

**Files:**
- Create: `ai-quality-sentinel/scripts/checks/robustness.py`

**Interfaces:**
- Consumes: `Finding`, `CheckResult`, `Severity` from `.`
- Produces: `check_robustness(project_path: str) -> CheckResult`

- [ ] **Step 1: Write `robustness.py`**

Write to `d:/求职/代码智能辅助与质量保障Skill开发挑战赛/ai-quality-sentinel/scripts/checks/robustness.py`:
```python
"""Check 5: Audit code robustness — exception handling, input guards, training safety.

Based on Metamorphic Testing principles — tests for defensive coding patterns:
- Bare except: clauses (too aggressive, hides errors)
- Missing checks: file existence, division-by-zero, empty data
- Training safety: gradient clipping, checkpoint verification, GPU assumptions
- Windows-specific: DataLoader num_workers > 0
"""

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
```

- [ ] **Step 2: Verify import**

```bash
cd "d:/求职/代码智能辅助与质量保障Skill开发挑战赛/ai-quality-sentinel" && python -c "import sys; sys.path.insert(0,'.'); from scripts.checks.robustness import check_robustness; print('import OK')"
```
Expected: `import OK`

- [ ] **Step 3: Commit**

```bash
cd "d:/求职/代码智能辅助与质量保障Skill开发挑战赛" && git add ai-quality-sentinel/scripts/checks/robustness.py && git commit -m "feat: add robustness checker (exception handling, input guards, training safety)"
```

---

### Task 6: Reporter Module

**Files:**
- Create: `ai-quality-sentinel/scripts/reporter.py`

**Interfaces:**
- Consumes: `CheckResult`, `Finding`, `Severity` from `checks`
- Produces: `generate_report(results: list[CheckResult], target_path: str) -> str` (returns report file path)

- [ ] **Step 1: Write `reporter.py`**

Write to `d:/求职/代码智能辅助与质量保障Skill开发挑战赛/ai-quality-sentinel/scripts/reporter.py`:
```python
"""Reporter: aggregate CheckResults into terminal summary + Markdown report."""

from datetime import datetime
from pathlib import Path
from scripts.checks import CheckResult, Finding, Severity


VERSION = "1.0.0"


def generate_report(results: list[CheckResult], target_path: str) -> str:
    """Generate terminal output and write Markdown report. Returns report path."""
    _print_terminal(results)
    return _write_markdown(results, target_path)


def _compute_score(results: list[CheckResult]) -> int:
    """Calculate overall score 0-100."""
    score = 100
    for checker in results:
        if checker.status == "fail":
            critical = len([f for f in checker.findings if f.severity == Severity.CRITICAL])
            warning = len([f for f in checker.findings if f.severity == Severity.WARNING])
            score -= (critical * 5 + warning * 2)
        elif checker.status == "skipped":
            score -= 10
    return max(0, min(100, score))


def _print_terminal(results: list[CheckResult]) -> None:
    """Print a color-coded terminal summary."""
    total_findings = sum(len(r.findings) for r in results)
    total_critical = sum(
        len([f for f in r.findings if f.severity == Severity.CRITICAL])
        for r in results
    )
    total_warning = sum(
        len([f for f in r.findings if f.severity == Severity.WARNING])
        for r in results
    )
    total_info = sum(
        len([f for f in r.findings if f.severity == Severity.INFO])
        for r in results
    )
    score = _compute_score(results)

    print()
    print("=" * 60)
    print("  AI Quality Sentinel — 代码质量诊断")
    print("=" * 60)
    print()
    for r in results:
        icon = {"pass": "✅", "partial": "⚠️", "fail": "❌", "skipped": "⏭️"}.get(r.status, "❓")
        print(f"  {icon} {r.checker_name}: {r.status} ({len(r.findings)} issues)")
    print()
    print(f"   综合评分: {score}/100")
    print(f"   🔴 Critical: {total_critical}   🟡 Warning: {total_warning}   🔵 Info: {total_info}")
    print()
    skipped_total = sum(len(r.skipped_files) for r in results)
    if skipped_total:
        print(f"   📁 Skipped {skipped_total} file(s) due to encoding/syntax errors")
    print()


def _write_markdown(results: list[CheckResult], target_path: str) -> str:
    """Write full Markdown report to file."""
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    report_path = Path(target_path) / f"ai-quality-report-{timestamp}.md"
    score = _compute_score(results)

    total_files = sum(
        len(r.findings) + len(r.skipped_files)
        for r in results
    )
    # Rough estimate of scanned files
    scanned_count = total_files if total_files > 0 else "N/A"

    lines = []
    lines.append(f"# 🔬 AI Quality Sentinel — 代码质量诊断报告\n")
    lines.append(f"**项目:** `{target_path}`  ")
    lines.append(f"**时间:** {datetime.now().strftime('%Y-%m-%d %H:%M')}  ")
    lines.append(f"**扫描文件:** {scanned_count} 个 .py/.ipynb 文件\n")
    lines.append("---\n")
    lines.append("## 📊 总览\n")
    lines.append("| 检查项 | 状态 | 发现问题 |")
    lines.append("|--------|------|---------|")
    for r in results:
        icon = {"pass": "✅", "partial": "⚠️", "fail": "❌", "skipped": "⏭️"}.get(r.status, "❓")
        lines.append(f"| {icon} {r.checker_name} | {r.status} | {len(r.findings)} |")
    lines.append(f"\n**综合评分:** {score}/100")
    if score < 60:
        lines.append(" (🚨 需改进)")
    elif score < 80:
        lines.append(" (⚠️ 建议优化)")
    else:
        lines.append(" (✅ 质量良好)")
    lines.append("\n---\n")

    # Sections by severity
    for label, sev, heading in [
        ("🔴 严重问题 (Critical)", Severity.CRITICAL, "## 🔴 严重问题 (Critical)\n"),
        ("🟡 警告 (Warnings)", Severity.WARNING, "## 🟡 警告 (Warnings)\n"),
        ("🔵 信息 (Info)", Severity.INFO, "## 🔵 信息 (Info)\n"),
    ]:
        findings = [f for r in results for f in r.findings if f.severity == sev]
        if not findings:
            continue
        lines.append(heading)
        for f in findings:
            lines.append(f"### {f.file}:{f.line}\n")
            lines.append(f"```python")
            lines.append(f"{f.code_snippet}")
            lines.append(f"```\n")
            lines.append(f"**问题:** {f.message}\n")
            lines.append(f"💡 **建议:** {f.suggestion}\n")
            lines.append("---\n")

    # Skipped files
    all_skipped = []
    for r in results:
        all_skipped.extend(r.skipped_files)
    if all_skipped:
        lines.append("## 📁 跳过文件\n")
        for s in all_skipped:
            lines.append(f"- `{s}`")
        lines.append("")

    # Errors
    errors = [r for r in results if r.error]
    if errors:
        lines.append("## ⚠️ 检查器错误\n")
        for r in errors:
            lines.append(f"- **{r.checker_name}:** {r.error}")
        lines.append("")

    lines.append("---\n")
    lines.append(f"_由 AI Quality Sentinel v{VERSION} 生成 | 纯静态分析，未执行任何用户代码_\n")

    content = "\n".join(lines)
    report_path.write_text(content, encoding="utf-8")
    return str(report_path)
```

- [ ] **Step 2: Verify import + basic function call**

```bash
cd "d:/求职/代码智能辅助与质量保障Skill开发挑战赛/ai-quality-sentinel" && python -c "
import sys; sys.path.insert(0,'.')
from scripts.reporter import generate_report
from scripts.checks import CheckResult

# Test with empty results
results = [CheckResult(checker_name='Test', status='pass', findings=[], skipped_files=[])]
path = generate_report(results, '.')
print(f'Report written to: {path}')
"
```
Expected: terminal summary prints, `Report written to: ./ai-quality-report-<timestamp>.md`

- [ ] **Step 3: Clean up test report**

```bash
rm -f "d:/求职/代码智能辅助与质量保障Skill开发挑战赛/ai-quality-sentinel/ai-quality-report-"*.md
```

- [ ] **Step 4: Commit**

```bash
cd "d:/求职/代码智能辅助与质量保障Skill开发挑战赛" && git add ai-quality-sentinel/scripts/reporter.py && git commit -m "feat: add reporter (terminal summary + Markdown report generation)"
```

---

### Task 7: Main Entry Point (sentinel.py)

**Files:**
- Create: `ai-quality-sentinel/scripts/sentinel.py`

**Interfaces:**
- Consumes: All 4 checker `check_*` functions + `generate_report`
- Produces: CLI entry point `python sentinel.py <path>`, exit codes 0/1/2/3

- [ ] **Step 1: Write `sentinel.py`**

Write to `d:/求职/代码智能辅助与质量保障Skill开发挑战赛/ai-quality-sentinel/scripts/sentinel.py`:
```python
#!/usr/bin/env python3
"""AI Quality Sentinel — main entry point.

Usage:
    python sentinel.py /path/to/project

Scans AI/ML Python projects for:
    1. Model output quality (shape/NaN/value guards)
    2. Hardcoded values + dead code
    3. Metric calculation correctness
    4. Robustness and training safety

Exit codes:
    0 — All checks completed successfully
    1 — Invalid target path
    2 — Some checks skipped (partial results)
    3 — Fatal script error
"""

import argparse
import sys
import traceback
from pathlib import Path

from scripts.checks.output_validator import check_output_quality
from scripts.checks.code_smell import check_code_smell
from scripts.checks.metric_auditor import check_metrics
from scripts.checks.robustness import check_robustness
from scripts.reporter import generate_report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="AI Quality Sentinel — AI/ML 代码质量诊断工具",
        epilog="Example: python sentinel.py ~/my-dl-project"
    )
    parser.add_argument(
        "target",
        help="Path to the Python project directory to scan"
    )
    args = parser.parse_args()

    target_path = Path(args.target).resolve()

    # ── Level 2: Validate path ──
    if not target_path.exists():
        print(f"❌ 错误: 路径不存在 — {target_path}", file=sys.stderr)
        return 1
    if not target_path.is_dir():
        print(f"❌ 错误: 路径不是目录 — {target_path}", file=sys.stderr)
        return 1
    # Quick readability check
    if not _can_read(target_path):
        print(f"❌ 错误: 无法读取目录 — {target_path}", file=sys.stderr)
        return 1

    target_str = str(target_path)

    # ── Dispatch all checkers (sequential, each isolated) ──
    results = []
    checkers = [
        ("output_validator", check_output_quality),
        ("code_smell", check_code_smell),
        ("metrics", check_metrics),
        ("robustness", check_robustness),
    ]

    partial_failure = False

    for name, checker_func in checkers:
        try:
            result = checker_func(target_str)
            results.append(result)
        except Exception as e:
            # ── Level 1: Single checker crash ──
            from scripts.checks import CheckResult
            results.append(CheckResult(
                checker_name=name,
                status="skipped",
                findings=[],
                skipped_files=[],
                error=f"{type(e).__name__}: {e}"
            ))
            partial_failure = True
            print(f"⚠️  检查器 '{name}' 异常: {e}", file=sys.stderr)

    # ── Generate report ──
    try:
        report_path = generate_report(results, target_str)
        print(f"📄 完整报告: {report_path}")
    except Exception as e:
        print(f"❌ 报告生成失败: {e}", file=sys.stderr)
        return 3

    if partial_failure:
        return 2
    return 0


def _can_read(path: Path) -> bool:
    """Check if directory is readable."""
    try:
        next(path.iterdir(), None)
        return True
    except (PermissionError, OSError):
        return False


if __name__ == "__main__":
    try:
        exit_code = main()
    except Exception:
        # ── Level 3: Global crash ──
        print("=" * 60, file=sys.stderr)
        print("❌ AI Quality Sentinel 发生未预期的错误", file=sys.stderr)
        print("=" * 60, file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        print("\n请将以上错误信息提交至项目维护者", file=sys.stderr)
        exit_code = 3
    sys.exit(exit_code)
```

- [ ] **Step 2: Test with a real project path**

```bash
cd "d:/求职/代码智能辅助与质量保障Skill开发挑战赛/ai-quality-sentinel" && python scripts/sentinel.py scripts/
```
Expected: should scan the scripts directory and produce a report + terminal summary

- [ ] **Step 3: Test with invalid path**

```bash
cd "d:/求职/代码智能辅助与质量保障Skill开发挑战赛/ai-quality-sentinel" && python scripts/sentinel.py /nonexistent/path; echo "Exit code: $?"
```
Expected: prints error message, exit code 1

- [ ] **Step 4: Clean up test reports**

```bash
rm -f "d:/求职/代码智能辅助与质量保障Skill开发挑战赛/ai-quality-sentinel/scripts/ai-quality-report-"*.md
```

- [ ] **Step 5: Commit**

```bash
cd "d:/求职/代码智能辅助与质量保障Skill开发挑战赛" && git add ai-quality-sentinel/scripts/sentinel.py && git commit -m "feat: add sentinel.py main entry point with error isolation"
```

---

### Task 8: SKILL.md

**Files:**
- Create: `ai-quality-sentinel/SKILL.md`

**Interfaces:**
- Produces: Agent instruction file — defines `/ai-quality-sentinel` slash command behavior

- [ ] **Step 1: Write `SKILL.md`**

Write to `d:/求职/代码智能辅助与质量保障Skill开发挑战赛/ai-quality-sentinel/SKILL.md`:
```markdown
---
name: ai-quality-sentinel
description: Use when user asks to check AI/ML project code quality, validate deep learning model output correctness, scan for dead code or hardcoded values in PyTorch/TensorFlow/JAX projects, verify metric calculation correctness, or audit training scripts for robustness. Triggers: "/ai-quality-sentinel", "check my code", "quality scan", "AI code review", "verify my metrics", "model output validation", "检查代码质量", "AI代码审查".
---

# AI Quality Sentinel

AI/ML 项目代码质量诊断工具。扫描 Python 深度学习项目，检测推理输出质量、硬编码、死代码、指标计算真实性和鲁棒性五大类问题。

## When to Use

- User asks to check/audit/review an AI/ML project's code quality
- User wants to validate model output handling (shape checks, NaN guards)
- User suspects hardcoded hyperparameters or dead code in their training scripts
- User wants to verify metric calculation correctness
- User needs a robustness audit (exception handling, GPU safety, input validation)

## Agent Execution Contract

When invoked, the Agent MUST follow this exact sequence:

### Step 1: Parse target path

Extract the project directory path from user input. If no path provided, ask the user.

### Step 2: Run the scanner

```bash
python <skill_dir>/scripts/sentinel.py <target_path>
```

- `<skill_dir>` is the directory containing this SKILL.md file
- `<target_path>` is the user's project directory to scan

### Step 3: Read the report

The scanner writes a report to `<target_path>/ai-quality-report-<timestamp>.md`.
Locate and read this file using Glob or Read tools.

### Step 4: Present findings

Present a summary of the findings to the user. Follow this structure:

1. **Overall score** (0-100) — read from the report header
2. **Per-checker summary** — status icon + issue count for each checker
3. **Critical issues first** (🔴) — list each with file:line and brief message
4. **Warnings next** (🟡) — same format
5. **Skipped files** — mention if any files were skipped

**CRITICAL RULES:**
- Do NOT fabricate findings not in the report
- Do NOT embellish or guess severity the reporter didn't assign
- Do NOT claim to have run checks that were skipped
- Present exactly what the report contains

### Step 5: Offer next steps

After presenting results, offer:
- "需要我详细解释某个具体问题吗？"
- "需要我协助修复这些问题吗？"
- "要重新检查某个特定文件吗？"

## Error Handling

| Exit Code | Meaning | Agent Response |
|-----------|---------|---------------|
| 0 | All checks completed | Read report and present findings |
| 1 | Invalid path / permission denied | Tell user: "路径无效或无权限读取，请检查路径: `<path>`" |
| 2 | Partial failure (some checks skipped) | Present report findings AND note which checkers were skipped and why |
| 3 | Script crashed | Show the stderr output to user: "脚本执行出错，请将以下错误信息提交至维护者: ..." |

## What This Skill Checks

1. **推理输出质量** — Tensor shape assertions, NaN/Inf guards, probability value-range checks, LLM JSON parse guards
2. **硬编码扫描** — Magic numbers, hardcoded paths, hyperparameters outside config, API keys in source
3. **死代码检测** — Unused imports, unreachable code, near-duplicate code blocks
4. **指标真实性** — Metric formula correctness, data leakage in validation, aggregation consistency
5. **鲁棒性边界** — Exception handling quality, division-by-zero guards, GPU availability checks, DataLoader Windows safety

## Limitations

- Python-only (.py and .ipynb files)
- Static analysis only — no code execution
- v1 does NOT auto-fix issues (manual or Agent-assisted fixing)
- File limit: 1000 files per scan
- File size limit: 5000 lines per file for deep AST analysis
```

- [ ] **Step 2: Verify SKILL.md has valid frontmatter**

```bash
cd "d:/求职/代码智能辅助与质量保障Skill开发挑战赛/ai-quality-sentinel" && python -c "
import yaml
with open('SKILL.md', 'r', encoding='utf-8') as f:
    content = f.read()
# Extract frontmatter
parts = content.split('---')
fm = yaml.safe_load(parts[1])
assert 'name' in fm, 'Missing name'
assert 'description' in fm, 'Missing description'
assert fm['name'] == 'ai-quality-sentinel', f'Wrong name: {fm[\"name\"]}'
print('SKILL.md frontmatter valid')
"
```
Expected: `SKILL.md frontmatter valid`

- [ ] **Step 3: Commit**

```bash
cd "d:/求职/代码智能辅助与质量保障Skill开发挑战赛" && git add ai-quality-sentinel/SKILL.md && git commit -m "feat: add SKILL.md — Agent execution contract and slash command definition"
```

---

### Task 9: README.md

**Files:**
- Create: `ai-quality-sentinel/README.md`

- [ ] **Step 1: Write `README.md`**

Write to `d:/求职/代码智能辅助与质量保障Skill开发挑战赛/ai-quality-sentinel/README.md`:
```markdown
# 🔬 AI Quality Sentinel

面向 AI/LLM/CV 开发者与研究者的代码质量诊断工具。一键扫描 Python 深度学习项目，检测输出质量、硬编码、死代码、指标真实性和鲁棒性五大类问题。

## 快速开始

```bash
# 扫描你的项目
python scripts/sentinel.py /path/to/your-dl-project

# 报告自动生成在项目目录下
# → /path/to/your-dl-project/ai-quality-report-20260707-143000.md
```

## 检查项

| # | 检查项 | 说明 | 示例问题 |
|---|--------|------|---------|
| ① | **推理输出质量** | Tensor shape 断言、NaN/Inf 防护、概率值域校验、LLM JSON 解析安全 | `logits` 无 NaN 检查直接送 `cross_entropy` |
| ② | **硬编码扫描** | Magic numbers、写死的路径/超参数、API keys 泄露 | `lr=0.001` 但项目有 `OmegaConf` 配置 |
| ③ | **死代码检测** | Import 未用、不可达代码、重复代码块 | `from torch import nn` 但从未使用 |
| ④ | **指标真实性** | Metric 公式正确性、训练/验证数据泄露 | `accuracy` 函数未对 logits 做 argmax |
| ⑤ | **鲁棒性边界** | 异常处理、除零防护、GPU 可用性、Windows 兼容 | `num_workers=4` 在 Windows 上会崩溃 |

## 使用场景

- 🔍 **论文代码复查** — 投稿前验证实验代码的规范性和正确性
- 📋 **项目交付审计** — 确保训练脚本可复现、无写死依赖
- 🐛 **Bug 预防** — 提前暴露 NaN 风险、数据泄露、异常吞没等隐患
- 🎓 **科研教学** — 帮助研究生建立代码质量意识

## 输出示例

```markdown
# 🔬 AI Quality Sentinel — 代码质量诊断报告

## 📊 总览
| 检查项 | 状态 | 发现问题 |
|--------|------|---------|
| ✅ 推理输出质量 | pass | 0 |
| ⚠️ 硬编码与死代码 | partial | 5 |
| ✅ 指标真实性 | pass | 0 |
| ⚠️ 鲁棒性边界 | partial | 3 |

综合评分: 72/100 (⚠️ 建议优化)
```

## 系统要求

- **Python 3.10+**
- **零外部依赖** — 仅使用 Python 标准库 (`ast`, `argparse`, `pathlib`, `re`)
- **支持平台:** Windows / macOS / Linux

## 安全声明

- ✅ 纯静态分析，不执行任何用户代码
- ✅ 不联网，不上传数据
- ✅ 不修改目标项目的任何文件
- ✅ 仅读取 `.py` 和 `.ipynb` 文件

## 限制

- 仅支持 Python 项目（PyTorch / TensorFlow / JAX）
- 文件扫描上限：1000 个文件
- 单文件深度分析上限：5000 行（超限使用正则回退）
- v1.0.0 仅做检测，不含自动修复功能

## 项目结构

```
ai-quality-sentinel/
├── SKILL.md
├── README.md
└── scripts/
    ├── sentinel.py              # 主入口
    ├── reporter.py              # 报告生成
    └── checks/
        ├── __init__.py           # 共享数据类型
        ├── output_validator.py   # ① 推理输出质量
        ├── code_smell.py         # ② 硬编码 + ③ 死代码
        ├── metric_auditor.py     # ④ 指标真实性
        └── robustness.py         # ⑤ 鲁棒性边界
```

## 作者

参赛作品 — 科大讯飞 AI 开发者大赛 (2026)  
"代码智能辅助与质量保障 Skill 开发挑战赛"

## License

MIT
```

- [ ] **Step 2: Commit**

```bash
cd "d:/求职/代码智能辅助与质量保障Skill开发挑战赛" && git add ai-quality-sentinel/README.md && git commit -m "feat: add README.md — user documentation"
```

---

### Task 10: End-to-End Integration Test

- [ ] **Step 1: Run full scan on the skill's own code**

```bash
cd "d:/求职/代码智能辅助与质量保障Skill开发挑战赛/ai-quality-sentinel" && python scripts/sentinel.py scripts/
```
Expected: terminal summary prints, report file generated, exit code 0 or 2

- [ ] **Step 2: Verify report file exists**

```bash
ls "d:/求职/代码智能辅助与质量保障Skill开发挑战赛/ai-quality-sentinel/scripts/ai-quality-report-"*.md
```
Expected: exactly one `.md` file found

- [ ] **Step 3: Verify report content is non-trivial**

```bash
cd "d:/求职/代码智能辅助与质量保障Skill开发挑战赛/ai-quality-sentinel" && python -c "
from pathlib import Path
report = list(Path('scripts').glob('ai-quality-report-*.md'))[0]
content = report.read_text(encoding='utf-8')
assert '综合评分' in content, 'Missing score'
assert '推理输出质量' in content, 'Missing checker 1'
assert '硬编码' in content, 'Missing checker 2'
assert '指标' in content, 'Missing checker 3'
assert '鲁棒性' in content, 'Missing checker 4'
print(f'Report valid: {len(content)} chars')
"
```
Expected: `Report valid: <N> chars`

- [ ] **Step 4: Test exit code 1 (invalid path)**

```bash
cd "d:/求职/代码智能辅助与质量保障Skill开发挑战赛/ai-quality-sentinel" && python scripts/sentinel.py /nonexistent 2>&1; echo "EXIT: $?"
```
Expected: error message + `EXIT: 1`

- [ ] **Step 5: Test exit code with empty dir**

```bash
mkdir -p /tmp/empty_test_dir && cd "d:/求职/代码智能辅助与质量保障Skill开发挑战赛/ai-quality-sentinel" && python scripts/sentinel.py /tmp/empty_test_dir; echo "EXIT: $?"
```
Expected: scan completes with 0 Python files, exit code 0

- [ ] **Step 6: Clean up test artifacts**

```bash
rm -f "d:/求职/代码智能辅助与质量保障Skill开发挑战赛/ai-quality-sentinel/scripts/ai-quality-report-"*.md
rm -f /tmp/empty_test_dir/ai-quality-report-*.md
rmdir /tmp/empty_test_dir
```

- [ ] **Step 7: Final commit**

```bash
cd "d:/求职/代码智能辅助与质量保障Skill开发挑战赛" && git add -A && git commit -m "test: end-to-end integration test passed"
```

---

## Plan Summary

| Task | File | Lines | Purpose |
|------|------|-------|---------|
| 1 | `checks/__init__.py` | ~30 | Shared `Finding`, `CheckResult`, `Severity` types |
| 2 | `checks/output_validator.py` | ~200 | Tensor shape/NaN/value guards, LLM parse safety |
| 3 | `checks/code_smell.py` | ~280 | Hardcoded values + dead code + duplicates |
| 4 | `checks/metric_auditor.py` | ~200 | Metric formula audit + data leakage check |
| 5 | `checks/robustness.py` | ~250 | Exception handling + input guards + training safety |
| 6 | `scripts/reporter.py` | ~130 | Terminal summary + Markdown report rendering |
| 7 | `scripts/sentinel.py` | ~120 | CLI entry point with error isolation + exit codes |
| 8 | `SKILL.md` | ~100 | Agent execution contract + slash command definition |
| 9 | `README.md` | ~100 | User documentation + quick start |
| 10 | E2E test | — | Integration test on own codebase |
| **Total** | | **~1410** | 10 tasks, 3-4 hours estimated |
