---
name: ai-quality-sentinel
description: "Use when user asks to check AI/ML project code quality, validate deep learning model output correctness, scan for dead code or hardcoded values in PyTorch/TensorFlow/JAX projects, verify metric calculation correctness, or audit training scripts for robustness. Triggers: \"/ai-quality-sentinel\", \"check my code\", \"quality scan\", \"AI code review\", \"verify my metrics\", \"model output validation\", \"检查代码质量\", \"AI代码审查\"."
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
