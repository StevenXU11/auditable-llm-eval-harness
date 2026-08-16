# Architecture

The public portfolio edition implements a one-way evaluation pipeline:

```text
Input files -> Dataset/Case normalization -> Rubric routing
            -> immutable Evidence Snapshot -> Judge + validation
            -> results.jsonl / review_queue.jsonl / report.md
            -> read-only Streamlit dashboard
```

## Trust boundaries

- Input files, web content, and model output are untrusted data.
- API credentials are loaded from process environment variables or `.env.local` and are never written to Run artifacts.
- The dashboard reads persisted Run files and never invokes the Judge on refresh.
- `results.jsonl` contains one current record per Case; `attempt_history.jsonl` preserves technical retry history.
- A failed Case is isolated from the rest of the batch.
- Judge quotations must be exact substrings of the response under evaluation.

## Public-edition scope

This repository contains only synthetic demonstration Cases. It does not include the source material, annotations, evidence, prompts, or cached results from any private evaluation project.
