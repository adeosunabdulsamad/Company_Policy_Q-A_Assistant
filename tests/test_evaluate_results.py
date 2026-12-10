import csv
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from evaluate_results import (
    evaluate_response,
    load_policy_sections,
    load_questions,
    main,
)


ROOT = Path(__file__).resolve().parents[1]


class EvaluationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.policy_sections = load_policy_sections(ROOT / "policies")

    def test_reads_all_fifteen_questions(self) -> None:
        questions = load_questions(ROOT / "test_questions.csv")

        self.assertEqual(len(questions), 15)
        self.assertEqual(questions[0]["id"], "1")
        self.assertEqual(questions[-1]["id"], "15")

    def test_correct_answer_requires_expected_facts_and_citation(self) -> None:
        question = "How many days of annual leave do I get after my probation ends?"
        payload = {
            "question": question,
            "answered": True,
            "answer": (
                "Full-time employees receive 20 working days of paid annual leave "
                "per year after completing probation."
            ),
            "citations": [
                {
                    "doc_id": "01_annual_leave_policy",
                    "section": "3",
                    "quote": (
                        "Full-time employees receive **20 working days** of paid "
                        "annual leave per calendar year after completing probation."
                    ),
                }
            ],
        }

        result = evaluate_response("1", question, payload, None, self.policy_sections)

        self.assertEqual(result["outcome"], "CORRECTLY ANSWERED")
        self.assertEqual(result["notes"], "")

    def test_request_failure_is_explained_in_notes(self) -> None:
        question = "How much paternity leave do I get?"

        result = evaluate_response(
            "9",
            question,
            None,
            "HTTP 500: provider unavailable",
            self.policy_sections,
        )

        self.assertEqual(result["outcome"], "FAILED")
        self.assertEqual(result["answered"], "")
        self.assertIn("HTTP 500", result["notes"])

    def test_partial_answer_explains_missing_facts(self) -> None:
        question = (
            "I stayed in a hotel costing NGN 70,000 per night on a domestic work "
            "trip. Is that within the limit, and who needs to approve my claim?"
        )
        payload = {
            "question": question,
            "answered": True,
            "answer": (
                "NGN 70,000 is within the NGN 80,000 domestic hotel limit. "
                "The claim needs line manager approval."
            ),
            "citations": [
                {
                    "doc_id": "04_business_travel_policy",
                    "section": "4",
                    "quote": (
                        "- Domestic hotels: maximum **NGN 80,000 per night**."
                    ),
                },
                {
                    "doc_id": "05_expense_reimbursement_policy",
                    "section": "3",
                    "quote": (
                        "- Items up to NGN 50,000: line manager approval.\n"
                        "- Items **above NGN 50,000**: line manager **and** Finance approval."
                    ),
                },
            ],
        }

        result = evaluate_response("11", question, payload, None, self.policy_sections)

        self.assertEqual(result["outcome"], "CORRECTLY ANSWERED")
        self.assertEqual(result["notes"], "")

    def test_incorrect_result_keeps_cloudflare_answer(self) -> None:
        question = "What percentage of my salary does the company contribute to my pension?"
        answer = "The company contributes 10% of your salary."
        payload = {
            "question": question,
            "answered": True,
            "answer": answer,
            "citations": [],
        }

        result = evaluate_response("13", question, payload, None, self.policy_sections)

        self.assertEqual(result["outcome"], "FAILED")
        self.assertEqual(result["answer"], answer)
        self.assertIn("do not cover pension contributions", result["notes"])

    def test_correct_refusal_uses_correct_outcome(self) -> None:
        question = "Can I bring my dog to the office?"
        payload = {
            "question": question,
            "answered": False,
            "answer": "The policy documents do not contain information about this.",
            "citations": [],
        }

        result = evaluate_response("14", question, payload, None, self.policy_sections)

        self.assertEqual(result["outcome"], "CORRECTLY REFUSED")

    def test_wrong_refusal_uses_incorrect_outcome(self) -> None:
        question = "How much paternity leave do I get?"
        answer = "The policy documents do not contain information about this."
        payload = {
            "question": question,
            "answered": False,
            "answer": answer,
            "citations": [],
        }

        result = evaluate_response("9", question, payload, None, self.policy_sections)

        self.assertEqual(result["outcome"], "FAILED")
        self.assertEqual(result["answer"], answer)

    def test_main_writes_all_fifteen_failed_requests_with_notes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "results.csv"
            output = io.StringIO()
            with patch(
                "evaluate_results.request_answer",
                return_value=(None, "HTTP 500: provider unavailable"),
            ), patch(
                "evaluate_results.OUTPUT_CSV", output_path
            ), redirect_stdout(output):
                exit_code = main()

            with output_path.open(encoding="utf-8", newline="") as result_file:
                rows = list(csv.DictReader(result_file))

        self.assertEqual(exit_code, 0)
        self.assertEqual(len(rows), 15)
        self.assertTrue(all(row["outcome"] == "FAILED" for row in rows))
        self.assertTrue(all("HTTP 500" in row["notes"] for row in rows))
        self.assertTrue(
            all(
                row["outcome"]
                in {"CORRECTLY ANSWERED", "CORRECTLY REFUSED", "FAILED"}
                for row in rows
            )
        )
        self.assertIn(
            "Correctly answered: 0; Correctly refused: 0; Failed: 15.",
            output.getvalue(),
        )


if __name__ == "__main__":
    unittest.main()
