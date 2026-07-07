"""Reporter: aggregate CheckResults into terminal summary + Markdown report."""

from __future__ import annotations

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
        elif checker.status == "partial":
            score -= len(checker.findings) * 0.5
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
    print("  AI Quality Sentinel - Code Quality Diagnosis")
    print("=" * 60)
    print()
    for r in results:
        icon = {"pass": "[PASS]", "partial": "[WARN]", "fail": "[FAIL]", "skipped": "[SKIP]"}.get(r.status, "[?]")
        print(f"  {icon} {r.checker_name}: {r.status} ({len(r.findings)} issues)")
    print()
    print(f"   Overall Score: {score}/100")
    print(f"   Critical: {total_critical}   Warning: {total_warning}   Info: {total_info}")
    print()
    skipped_total = sum(len(r.skipped_files) for r in results)
    if skipped_total:
        print(f"   Skipped {skipped_total} file(s) due to encoding/syntax errors")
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
