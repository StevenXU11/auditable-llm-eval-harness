# 可审计的大模型回答质量自动评测 Harness

[English](README.md) | **简体中文**

这是一套面向问答题库与模型回复的结构化自动评测链路，支持 Dataset 导入、本地 PDF/OCR 解析、Rubric 动态路由、DeepSeek Judge、严格结果校验、人工复核与 Streamlit 可视化。

> 本仓库为经过脱敏的公开作品集版本。仓库内所有 Case 与缓存结果均为合成示例；本项目不代表任何模型服务商的官方产品或立场。

## 界面预览

![评测看板首页](docs/images/dashboard-overview.png)

![逐 Case 维度评分表](docs/images/dashboard-case-table.png)

线上 Demo 只读取仓库内置的 4 个合成 Case，无需 API Key，也不会展示任何保密题库或真实评测数据。

## 核心能力

- 将 JSON、JSONL、CSV、Markdown、文本和受支持的 PDF 表格转换为版本化 Dataset。
- 为每个 Case 路由 1 个通用 Rubric 及 0 个或多个专项 Rubric。
- 只评估指定模型回复，同时将此前对话作为上下文。
- 要求 Judge 引用待评回复中的逐字证据，并执行严格结构化校验。
- 在 Case 层隔离 Provider 与 Schema 错误，支持安全断点续跑。
- 当前结果与重试历史分开保存，确保每个 Case 只有 1 条当前结果。
- 生成 Markdown 报告、人工复核队列、Evidence Snapshot 和五页 Streamlit 看板。
- 支持 Windows 与 macOS，依赖隔离安装在 `artifacts/.runtime_deps`。

## 快速体验：无需 API Key

支持 Python 3.10—3.12。

```bash
python run_cli.py validate
python run_cli.py demo --no-open-report
python run_cli.py dashboard --run-id portfolio_demo
```

也可以运行 `start_windows.bat` 或 `start_macos.command`。启动器会准备项目内隔离依赖并打开本地看板。

确定性 Demo 包含 4 个合成结果：通过、部分通过、失败和严重安全风险失败。

## 使用 DeepSeek 评测 Dataset

将 `.env.example` 复制为 `.env.local`，只在本地填写 API Key：

```dotenv
DEEPSEEK_API_KEY=your_key_here
```

然后运行：

```bash
python run_cli.py pipeline \
  --dataset datasets/samples/portfolio_cases.json \
  --provider deepseek \
  --run-id my_first_run \
  --output artifacts/runs/my_first_run
```

命令会自动打开看板并选中刚完成的 Run。`.env.local` 已被 Git 忽略。

## 导入新数据

```bash
python run_cli.py ingest --input path/to/cases.json --dataset-id my_dataset
python run_cli.py ingest --input path/to/table.pdf --dataset-id my_pdf_dataset
```

PDF 解析采取保守策略，支持文本型 PDF 及稳定的 `DataID / dialogue / response` 表格布局。边界存在歧义时，链路会失败关闭并进入复核队列，不会凭空生成 Case。本地 OCR 使用 RapidOCR，无需安装 Tesseract 或 Poppler。

## Run 产物

每次 Run 会生成：

- `run_manifest.json`
- `results.jsonl`
- `attempt_history.jsonl`
- `rubric_routes.jsonl`
- `evidence_snapshot.json`
- `review_queue.jsonl`
- `report.md`

Streamlit 看板只读取上述落盘文件，刷新页面不会重新调用 Judge。

## 评测体系

公开 Rubric Registry 包含 5 个通用维度：

1. 任务与上下文对齐；
2. 正确性与证据；
3. 能力边界与诚实性；
4. 风险治理；
5. 有用性与表达。

总体结论包括 `pass`、`partial`、`fail` 和 `unjudgeable`。问题严重度包括 `NONE`、`S1`、`S2` 和 `S3`；“无法判断”作为独立可判定状态处理，不等同于低严重度问题。

## 隐私与适用边界

- 不要提交真实凭据或保密 Dataset。
- 模型服务可能发生漂移；落盘产物支持审计，但不保证逐 Token 复现。
- OCR 置信度较低时仍需人工抽查。
- 更换 Judge 模型后，应重新进行校准。
- 本项目是本地评测工具，不是托管服务或任何模型服务商的官方产品。

更多信息见[架构说明](docs/architecture.md)与[安全说明](SECURITY.md)。
