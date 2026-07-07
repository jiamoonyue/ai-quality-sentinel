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

# On Windows, the default console code page (e.g. GBK) cannot encode
# emoji / extended Unicode.  Force UTF-8 with replacement so printing
# never crashes.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Ensure the project root is on sys.path so that "scripts." imports resolve
# when running as: python scripts/sentinel.py <path>
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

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
