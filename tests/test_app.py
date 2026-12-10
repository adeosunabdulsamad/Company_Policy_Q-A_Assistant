import unittest

from app import create_app


class FakeAssistant:
    def ask(self, question: str) -> dict:
        self.last_question = question
        return {
            "answered": True,
            "answer": "Employees receive 20 working days.",
            "citations": [
                {
                    "doc_id": "01_annual_leave_policy",
                    "section": "3",
                    "quote": "Full-time employees receive 20 working days.",
                }
            ],
        }


class FailingAssistant:
    def __init__(self, message: str) -> None:
        self.message = message

    def ask(self, question: str) -> dict:
        raise RuntimeError(self.message)


class ApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = create_app(FakeAssistant()).test_client()

    def test_health_returns_contract_response(self) -> None:
        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json(), {"status": "ok"})
        self.assertEqual(response.content_type, "application/json")

    def test_ask_preserves_question_and_citation_shape(self) -> None:
        question = "  How much annual leave do I get?  "
        response = self.client.post("/ask", json={"question": question})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.get_json(),
            {
                "question": question,
                "answered": True,
                "answer": "Employees receive 20 working days.",
                "citations": [
                    {
                        "doc_id": "01_annual_leave_policy",
                        "section": "3",
                        "quote": "Full-time employees receive 20 working days.",
                    }
                ],
            },
        )

    def test_invalid_questions_return_json_422(self) -> None:
        for payload in ({}, {"question": ""}, {"question": "x" * 1001}):
            with self.subTest(payload=payload):
                response = self.client.post("/ask", json=payload)

                self.assertEqual(response.status_code, 422)
                self.assertIn("error", response.get_json())
                self.assertEqual(response.content_type, "application/json")

    def test_non_json_request_returns_json_error(self) -> None:
        response = self.client.post("/ask", data="question")

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.content_type, "application/json")
        self.assertIn("error", response.get_json())

    def test_assistant_error_message_is_returned(self) -> None:
        message = "Cloudflare Workers AI returned invalid citation."
        client = create_app(FailingAssistant(message)).test_client()

        response = client.post("/ask", json={"question": "How much leave?"})

        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.get_json(), {"error": message})


if __name__ == "__main__":
    unittest.main()
