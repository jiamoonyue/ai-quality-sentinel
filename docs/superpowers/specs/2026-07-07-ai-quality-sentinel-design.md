# AI Quality Sentinel — 设计文档

**版本:** 1.0.0  
**日期:** 2026-07-07  
**赛事:** 科大讯飞 AI 开发者大赛 — 代码智能辅助与质量保障 Skill 开发挑战赛  
**状态:** 待实现

---

## 一、产品定位

面向深度学习研究者（硕博研究生）和 AI 独立开发者的代码质量诊断工具。输入一个 Python 项目路径，自动扫描 AI/LLM/CV 代码中的输出质量、工程规范、指标真实性和鲁棒性四大类问题，生成结构化诊断报告。

### 双榜单竞争策略

| 榜单 | 得分逻辑 | 设计对策 |
|------|---------|---------|
| **专家榜** | 100分制，稳定性(30)+创新性(30)+结果质量(20)占80% | 分层错误处理、统一输出结构、前沿方法(Metamorphic Testing) |
| **热度榜** | 下载量+收藏量 | 高频刚需(每个AI开发者都要检查代码)、命令行零门槛 |

---

## 二、架构概览

```
ai-quality-sentinel/
├── SKILL.md                         # Agent 触发手册（斜杠命令 /ai-quality-sentinel）
├── README.md                        # 用户文档：安装、用法、检查项说明、示例
├── scripts/
│   ├── sentinel.py                  # 主入口：CLI 参数解析 + 调度4个检查器
│   ├── reporter.py                  # 汇总结果 → 终端摘要 + Markdown 报告
│   └── checks/
│       ├── __init__.py
│       ├── output_validator.py      # ① 推理输出质量校验
│       ├── code_smell.py            # ② 硬编码 + ③ 死代码检测
│       ├── metric_auditor.py        # ④ 指标计算逻辑真实性
│       └── robustness.py            # ⑤ 鲁棒性边界检查
└── templates/
    └── quality_report.md            # 报告输出模板（内嵌到 reporter.py）
```

### 文件职责矩阵

| 文件 | 职责 | 受众 |
|------|------|------|
| `SKILL.md` | 定义命令触发、Agent 执行契约、异常处理指引 | AI Agent |
| `README.md` | 安装指南、用法示例、检查项说明、常见问题 | 用户 + 评审 |
| `sentinel.py` | CLI入口（argparse）、参数校验、调度检查器、调用 reporter | 用户直接调用 |
| `reporter.py` | 汇总 CheckResult → 终端彩色摘要 + 渲染 Markdown 报告 | 被 sentinel 调用 |
| `output_validator.py` | AST遍历找模型调用点 → 检查 shape 断言、NaN/Inf 防护、值域、格式校验 | 被 sentinel 调用 |
| `code_smell.py` | 魔数扫描(AST+正则)、硬编码路径/超参数、死代码(未使用导入/函数)、重复块 | 被 sentinel 调用 |
| `metric_auditor.py` | 识别 metric 函数定义 → 校验与标准公式一致性、检查数据泄露 | 被 sentinel 调用 |
| `robustness.py` | 异常处理完整性、除零检查、空数据处理、GPU可用性、梯度裁剪 | 被 sentinel 调用 |

---

## 三、数据流

```
用户: /ai-quality-sentinel /path/to/project
  │
  ▼
Agent 加载 SKILL.md → 解析命令和路径
  │
  ▼
Bash: python scripts/sentinel.py /path/to/project
  │
  ▼
sentinel.py: 校验路径 → 并行调度 4 个检查器
  ├── output_validator.py  ──┐
  ├── code_smell.py        ──┤ 各自扫描 AST/正则，互不依赖
  ├── metric_auditor.py    ──┤ 一个失败不影响其他
  └── robustness.py        ──┘
  │
  ▼
reporter.py: 汇总所有 CheckResult → 终端摘要 + Markdown 报告
  │
  ▼
Agent 读取报告 → 向用户解读 + 补充可操作建议
  │
  ▼
用户拿到完整诊断结果
```

### 关键设计决策

- **检查器并行运行** — 各自独立，互不依赖；一个挂了其他继续
- **Agent 不参与检测** — Python 做完所有静态分析，Agent 只做"读报告 + 翻译成人话"
- **报告落盘** — `<project_path>/ai-quality-report-<timestamp>.md`，用户可以复查、分享

---

## 四、五个检查器详细设计

### 4.1 推理输出质量 (`output_validator.py`)

**核心思路:** 不执行模型推理（太重），而是审计代码中"是否有输出质量防护"。

**扫描策略 (AST 遍历):**

```
找到所有 torch.Tensor / numpy.ndarray 变量赋值点
├── shape 断言检查
│   ├── ✅ assert output.shape == expected
│   ├── ⚠️ 有条件判断但不 raise
│   └── ❌ 完全无检查
├── NaN/Inf 防护
│   ├── ✅ torch.isnan().any() 后跟 raise
│   └── ❌ 输出直送 loss 无检查
├── 概率值域校验 (softmax/sigmoid)
│   └── ✅ assert 0 <= probs <= 1
├── LLM 输出格式校验
│   ├── ✅ json.loads + try/except
│   └── ❌ 直接解析 LLM 返回字符串
└── CV 模型输出
    ├── ✅ shape 检查 + 值域检查
    └── ❌ 无检查就送入后处理
```

### 4.2 硬编码扫描 (`code_smell.py` — 上半部分)

**扫描策略 (正则 + AST 值推断):**

```
硬编码检测：
├── Magic Numbers — 非 0/1/-1 的字面量数值
│   ├── 排除: 数组索引 [0]、range(start, stop)、enumerate
│   ├── 标记: lr=0.001, hidden_dim=512, num_epochs=100, batch_size=32
│   └── 阈值: 同一数值字面量出现 ≥3 次触发警告
├── 硬编码路径
│   ├── 正则: /home/... , C:\Users\... , ../data/...
│   └── 排除: sys.path 操作、__file__ 相对推导
├── 写死的超参数
│   ├── 检查是否有 argparse/click/OmegaConf/hydra 导入
│   └── 若有配置导入但参数仍字面量 → 报告
└── 硬编码字符串
    ├── API keys pattern: r'[A-Za-z0-9_-]{20,}'
    └── URLs 硬编码在代码中
```

### 4.3 死代码检测 (`code_smell.py` — 下半部分)

```
死代码检测：
├── import 未使用 (AST Import 节点 → 全文件引用查找)
├── 函数/类定义从未调用 (simple call-graph — 同一文件内)
├── 变量赋值但从未读取
├── 不可达代码
│   └── return/raise/break/continue 后同一缩进级别有语句
└── 重复代码块
    └── 连续 ≥6 行相似度 >80%
```

### 4.4 指标真实性 (`metric_auditor.py`)

**核心思路:** 审查自定义 metric 实现与标准公式是否一致。

```
扫描策略：
├── 识别常见 metric 函数名
│   └── accuracy, precision, recall, f1, auc, iou, perplexity, bleu, rouge...
├── 对比实现与标准公式
│   ├── accuracy: correct/total — 检查 correct 是否来自 argmax
│   ├── precision: tp/(tp+fp) — 检查 tp 变量是否真的来自 confusion matrix
│   ├── mean 聚合: 检查是否有 dim 指定
│   └── 对包含 torch.mean 但未先做 argmax/logit 处理的 → ⚠️
├── 训练/验证数据泄露
│   └── 验证循环中是否引用了 train 的 mean/std
└── 指标聚合方式
    └── per-batch 累加 vs 全量计算是否一致
```

### 4.5 鲁棒性边界 (`robustness.py`)

**基于 Metamorphic Testing 思想 — 不跑测试，审计代码的"防御性":**

```
扫描策略：
├── 异常处理完整性
│   ├── try/except 覆盖关键操作 (文件IO、模型加载、数据处理)
│   ├── 裸 except: 的数量（过于粗暴）
│   └── except 块是否为空 pass / 只 print
├── 输入边界处理
│   ├── os.path.exists() 在文件读取前
│   ├── 除零风险 — 分母是否检查 != 0 或加 epsilon
│   └── 空数据 — len(data) == 0 检查
├── 训练鲁棒性
│   ├── loss 可能为 None（某些框架在特定条件下返回 None）
│   ├── torch.nn.utils.clip_grad_norm_ 是否存在
│   └── checkpoint 保存后是否验证文件完整性 (os.path.getsize)
└── GPU 相关
    ├── .cuda() 或 .to(device) — 是否假设 GPU 一定可用
    ├── batch size 是否可能导致 OOM（无异常处理）
    └── DataLoader num_workers 是否硬编码为 >0（Windows 上会挂）
```

---

## 五、统一数据结构

```python
from dataclasses import dataclass, field
from enum import Enum

class Severity(Enum):
    CRITICAL = "🔴"
    WARNING  = "🟡"
    INFO     = "🔵"

@dataclass
class Finding:
    severity: Severity
    file: str
    line: int
    code_snippet: str
    message: str
    suggestion: str

@dataclass
class CheckResult:
    checker_name: str
    status: str            # "pass" | "partial" | "fail" | "skipped"
    findings: list[Finding] = field(default_factory=list)
    skipped_files: list[str] = field(default_factory=list)
    error: str | None = None
```

---

## 六、错误处理与稳定性设计

### 分层降级策略

| 层级 | 场景 | 行为 |
|------|------|------|
| L0 | 全部正常 | 终端绿色摘要 + 完整 Markdown 报告 |
| L1 | 单个检查器异常 | 该检查器返回 `{error: "...", findings: []}`，其他3个继续运行 |
| L2 | 路径无效/无权限 | sentinel.py 立即 exit(1)，打印明确错误信息 |
| L3 | Python 脚本崩溃 | 全局 try/except 捕获，输出临时错误报告到 stdout |

### 检查器内部安全边界

| 场景 | 策略 |
|------|------|
| 文件编码异常 | 跳过该文件，记录到 `skipped_files` |
| AST 解析失败（语法不完整） | 回退到正则匹配，降低精度但不出错 |
| 超大文件（>5000行） | 跳过 AST 深度分析，仅做正则扫描 |
| 文件数量超限 | 限制扫描 1000 个 .py 文件，报告注明 |
| 二进制/非 Python 文件 | 扩展名白名单过滤：`.py` / `.ipynb` |

### Agent 侧兜底 (SKILL.md 定义)

| Exit Code | 含义 | Agent 响应 |
|-----------|------|-----------|
| 0 | 全部完成 | 读取报告，呈现摘要 |
| 1 | 路径无效 | 告知用户验证路径 |
| 2 | 部分跳过 | 呈现报告，注明跳过项 |
| >2 | 脚本崩溃 | 展示 stderr，建议排查方式 |

---

## 七、报告输出格式

### 7.1 输出路径

```
<target_path>/ai-quality-report-<YYYYMMDD-HHMMSS>.md
```

### 7.2 Markdown 报告结构

1. **标题区** — 工具名、项目路径、扫描时间、文件统计
2. **总分总览** — 五维状态表 + 综合评分 (0-100)
3. **严重问题 (🔴)** — 逐条列出，附带代码片段和修复建议
4. **警告 (🟡)** — 同上
5. **信息 (🔵)** — 同上
6. **跳过文件清单** — 含跳过原因
7. **脚注** — 工具版本号

### 7.3 综合评分算法

```python
# 总分 100，五项各 20
score = 100
for checker in results:
    if checker.status == "fail":
        critical_count = len([f for f in checker.findings if f.severity == Severity.CRITICAL])
        warning_count = len([f for f in checker.findings if f.severity == Severity.WARNING])
        score -= (critical_count * 5 + warning_count * 2)
    elif checker.status == "skipped":
        score -= 10  # 跳过的检查视为信息缺失
score = max(0, min(100, score))
```

---

## 八、SKILL.md 核心设计

### Frontmatter

```yaml
---
name: ai-quality-sentinel
description: Use when user asks to check AI/ML project code quality,
  validate deep learning model output correctness, scan for dead code or
  hardcoded values in PyTorch/TensorFlow/JAX projects, verify metric
  calculation correctness, or audit training scripts for robustness.
  Triggers: "/ai-quality-sentinel", "check my code", "quality scan",
  "AI code review", "verify my metrics", "model output validation",
  "检查代码质量", "AI代码审查".
---
```

### Agent 执行契约

1. 从用户输入解析目标路径
2. 执行 `python scripts/sentinel.py <target_path>`
3. 读取生成的报告文件 `<target_path>/ai-quality-report-*.md`
4. **只呈现报告中的发现** — 不编造、不润色、不猜测
5. 提供后续选项：①解释具体发现 ②协助修复问题

### 异常处理指引

见§6中 Exit Code 表格。

---

## 九、评审评分自检

| 评审维度 | 满分 | 设计保障措施 | 预估得分 |
|---------|------|------------|---------|
| 运行稳定性与鲁棒性 | 30 | 4层降级策略、全局异常兜底、编码容错、文件量上限、检查器隔离 | 25-28 |
| 作品创新性和应用价值 | 30 | 首个面向AI/LLM/CV的专用质量审计工具、Oracle Problem→Metamorphic Testing、5项闭环检查 | 25-27 |
| 结果质量 | 20 | 统一Finding结构、逐行定位、代码片段快照、可操作修复建议 | 16-18 |
| 技术设计与场景编排 | 10 | SKILL.md+Python分层、4检查器并行、AST为主回退正则为辅 | 8-9 |
| 工程规范与文档完整性 | 5 | README完整、docstring+注释、清晰目录结构、统一数据契约 | 4-5 |
| 安全合规指标 | 5 | 纯静态分析(不执行用户代码)、不联网、不修改文件、只读访问 | 5 |
| **总计** | **100** | | **83-92** |

---

## 十、不做什么（范围边界）

- ❌ 不执行用户代码（安全 + 稳定性）
- ❌ 不修改用户代码（纯检测工具）
- ❌ 不支持非 Python 语言（聚焦 AI 生态）
- ❌ 不含自动修复功能（v1 只检测；修复留给 Agent 对话式处理）
- ❌ 不联网上传报告（纯本地工具）
- ❌ 不配置 YAML/JSON 配置文件（零门槛：一条命令）

---

## 十一、开发估算

| 模块 | 预估 Python 行数 | 复杂度 |
|------|-----------------|--------|
| `sentinel.py` | ~80 | 低 — CLI 入口 + 调度 |
| `reporter.py` | ~100 | 低 — 模板渲染 |
| `output_validator.py` | ~120 | 中 — AST 遍历 |
| `code_smell.py` | ~150 | 中高 — AST + 正则混合 |
| `metric_auditor.py` | ~100 | 中 — 模式匹配 |
| `robustness.py` | ~120 | 中 — 多规则组合 |
| `SKILL.md` | ~200 行 | 低 — 文档 |
| `README.md` | ~150 行 | 低 — 文档 |
| **总计** | **~1000 行** | 约 2-3 天完成 |
