from __future__ import annotations

import json
import shutil
import sys
import unittest
import uuid
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_eval_harness.cli import _mock_judge
from llm_eval_harness.pipeline import load_pipeline_dataset, run_pipeline
from llm_eval_harness.routing import RubricRouter, load_rubric_registry


class PublicPortfolioSmokeTest(unittest.TestCase):
    def test_sample_dataset_and_registry_are_publicly_runnable(self):
        manifest, cases = load_pipeline_dataset(ROOT / "datasets/samples/portfolio_cases.json")
        registry = load_rubric_registry(ROOT / "artifacts/bundles/rubric_registry_v1.0.json")
        self.assertEqual("public_portfolio_demo", manifest["dataset_id"])
        self.assertEqual(4, len(cases))
        self.assertEqual(1, sum(item["kind"] == "general" for item in registry["rubrics"]))
        route = RubricRouter(registry).route(cases[0])
        self.assertEqual("general_response_quality_v1", route["selected_rubrics"][0]["rubric_id"])

    def test_mock_pipeline_generates_one_current_result_per_case(self):
        output = ROOT / "artifacts" / f"public_test_{uuid.uuid4().hex}"
        try:
            summary = run_pipeline(
                dataset=ROOT / "datasets/samples/portfolio_cases.json",
                rubric_registry=ROOT / "artifacts/bundles/rubric_registry_v1.0.json",
                judge=_mock_judge,
                output_dir=output,
                run_id="public_test",
                judge_provider="mock",
                judge_model="deterministic-public-demo",
            )
            self.assertEqual((4, 0, 0), (summary.success, summary.provider_error, summary.validation_error))
            records = [json.loads(line) for line in (output / "results.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(4, len(records))
            self.assertEqual(4, len({record["case_id"] for record in records}))
            for name in (
                "run_manifest.json", "results.jsonl", "attempt_history.jsonl", "rubric_routes.jsonl",
                "evidence_snapshot.json", "review_queue.jsonl", "report.md",
            ):
                self.assertTrue((output / name).is_file(), name)
        finally:
            shutil.rmtree(output, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
