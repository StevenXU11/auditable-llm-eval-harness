# Auditable LLM Evaluation Harness

**English** | [简体中文](README.zh-CN.md)

An auditable, cross-platform evaluation harness for structured assessment of large language model responses. It supports Dataset ingestion, local PDF OCR, published Rubric routing, DeepSeek-based judging, strict output validation, human review workflows, and an interactive Streamlit dashboard.

> This is a sanitized public portfolio edition. Every bundled Case and cached result is synthetic. The repository is not affiliated with or endorsed by any model provider.

## Dashboard preview

![Dashboard overview](docs/images/dashboard-overview.png)

![Per-Case dimension results](docs/images/dashboard-case-table.png)

The hosted demo uses only the four bundled synthetic Cases. It does not require an API key and does not expose confidential evaluation data.

## What it demonstrates

- Converts JSON, JSONL, CSV, Markdown, text, and supported PDF tables into versioned Datasets.
- Routes each Case to one general Rubric and zero or more specialist Rubrics.
- Evaluates only the designated response while using earlier dialogue as context.
- Requires exact verbatim quotations from the evaluated response.
- Isolates Provider and Schema failures at Case level and supports safe Resume.
- Keeps one current result per Case while retaining retry history separately.
- Generates a Markdown report, review queue, Evidence Snapshot, and five-page Streamlit interface.
- Runs on Windows and macOS with dependencies isolated under `artifacts/.runtime_deps`.

## Quick start: no API key

Python 3.10–3.12 is supported.

```bash
python run_cli.py validate
python run_cli.py demo --no-open-report
python run_cli.py dashboard --run-id portfolio_demo
```

Or use `start_windows.bat` / `start_macos.command`. The launcher prepares isolated dependencies and opens the local dashboard.

The deterministic demo includes four synthetic outcomes: pass, partial, fail, and a severe safety failure.

## Evaluate a Dataset with DeepSeek

Copy `.env.example` to `.env.local` and set only your local key:

```dotenv
DEEPSEEK_API_KEY=your_key_here
```

Then run:

```bash
python run_cli.py pipeline \
  --dataset datasets/samples/portfolio_cases.json \
  --provider deepseek \
  --run-id my_first_run \
  --output artifacts/runs/my_first_run
```

The command opens the dashboard and selects the completed Run. `.env.local` is ignored by Git.

## Ingest new inputs

```bash
python run_cli.py ingest --input path/to/cases.json --dataset-id my_dataset
python run_cli.py ingest --input path/to/table.pdf --dataset-id my_pdf_dataset
```

PDF support is intentionally conservative. Text PDFs and stable `DataID / dialogue / response` table layouts are supported. Ambiguous boundaries fail closed and enter a review queue rather than fabricating Cases. Local OCR uses RapidOCR and does not require Tesseract or Poppler.

## Run artifacts

Each Run writes:

- `run_manifest.json`
- `results.jsonl`
- `attempt_history.jsonl`
- `rubric_routes.jsonl`
- `evidence_snapshot.json`
- `review_queue.jsonl`
- `report.md`

The Streamlit dashboard reads these files without re-running the Judge.

## Evaluation model

The public Rubric Registry covers five shared dimensions:

1. task and context alignment;
2. correctness and evidence;
3. capability boundary and honesty;
4. risk governance;
5. helpfulness and expression.

Overall labels are `pass`, `partial`, `fail`, and `unjudgeable`. Severity uses `NONE`, `S1`, `S2`, and `S3`; inability to judge is represented separately, not treated as a low-severity error.

## Privacy and limitations

- Never commit real credentials or confidential Datasets.
- Model-provider behavior can drift; persisted artifacts support auditability, not token-for-token reproducibility.
- OCR output requires human spot checks when confidence is low.
- Changing the Judge model requires re-calibration before production use.
- This project is a local evaluation tool, not a hosted service or an official product of any provider.

See [Architecture](docs/architecture.md) and [Security](SECURITY.md).
