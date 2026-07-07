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
