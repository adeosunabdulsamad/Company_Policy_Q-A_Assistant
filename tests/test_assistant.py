import json
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from assistant import AssistantError, ModelResponseError, PolicyAssistant, Settings


ROOT = Path(__file__).resolve().parents[1]
SOURCE_ID = "01_annual_leave_policy#3"
QUOTE = "Full-time employees receive **20 working days** of paid annual leave per calendar year after completing probation."


class FakeIndex:
    def __init__(self, score: float) -> None:
        self.score = score

    def upsert(self, **kwargs: object) -> None:
        self.records = kwargs["vectors"]

    def query(self, **kwargs: object) -> SimpleNamespace:
        self.last_query = kwargs
        return SimpleNamespace(
            matches=[
                SimpleNamespace(
                    score=self.score,
                    metadata={"source_id": SOURCE_ID},
                )
            ]
        )

    def describe_index_stats(self, **kwargs: object) -> SimpleNamespace:
        self.last_stats_options = kwargs
        return SimpleNamespace(
            namespaces={
                "test-namespace": SimpleNamespace(
                    vector_count=len(self.records)
                )
            }
        )


class FakePinecone:
    def __init__(self, match_score: float) -> None:
        self.index = FakeIndex(match_score)
        self.created = False

    def has_index(self, name: str) -> bool:
        self.last_index_name = name
        return self.created

    def create_index(self, **kwargs: object) -> None:
        self.index_config = kwargs
        self.created = True

    def describe_index(self, name: str) -> SimpleNamespace:
        self.last_index_name = name
        return SimpleNamespace(
            dimension=3,
            status=SimpleNamespace(ready=True),
        )

    def Index(self, name: str) -> FakeIndex:
        self.last_index_name = name
        return self.index


class FakeCloudflareAI:
    def __init__(
        self, content_mode: str = "string"
    ) -> None:
        self.content_mode = content_mode
        self.embeddings = self
        self.chat = self
        self.completions = self

    def create(self, **kwargs: Any) -> SimpleNamespace:
        if "input" in kwargs:
            return SimpleNamespace(
                data=[
                    SimpleNamespace(embedding=[1.0, 0.0, 0.0])
                    for _ in kwargs["input"]
                ]
            )
        self.last_completion = kwargs
        request_payload = json.loads(kwargs["messages"][1]["content"])
        evidence_id = next(
            evidence["evidence_id"]
            for policy_section in request_payload["policy_sections"]
            for evidence in policy_section["evidence"]
            if "20 working days" in evidence["text"]
        )
        if self.content_mode == "unknown_evidence":
            evidence_id = "E999"
        citation = (
            evidence_id
            if self.content_mode == "string_evidence"
            else {"evidence_id": evidence_id}
        )
        answer_content = json.dumps(
            {
                "answered": True,
                "answer": "Full-time employees receive 20 working days.",
                "citations": [citation],
            }
        )
        if self.content_mode == "fenced_json":
            answer_content = f"```json\n{answer_content}\n```"
        elif self.content_mode == "text_parts":
            answer_content = [
                SimpleNamespace(type="text", text=answer_content)
            ]
        elif self.content_mode == "json_object":
            answer_content = json.loads(answer_content)
        elif self.content_mode in ("none", "length"):
            answer_content = None
        elif self.content_mode == "truncated_json":
            answer_content = '{"answered": true,'
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=answer_content,
                        refusal=None,
                    ),
                    finish_reason=(
                        "length"
                        if self.content_mode in ("length", "truncated_json")
                        else "stop"
                    ),
                )
            ]
        )


def make_assistant(
    match_score: float = 0.9,
    content_mode: str = "string",
) -> PolicyAssistant:
    settings = Settings(
        cloudflare_api_token="test-token",
        cloudflare_account_id="test-account",
        pinecone_api_key="test-key",
        pinecone_index_name="test-index",
        cloudflare_chat_model="test-chat-model",
        cloudflare_embedding_model="test-embedding-model",
        pinecone_cloud="aws",
        pinecone_region="us-east-1",
        pinecone_namespace="test-namespace",
        retrieval_top_k=5,
        retrieval_score_threshold=0.25,
        provider_timeout_ms=12000,
        policies_dir=ROOT / "policies",
    )
    return PolicyAssistant(
        settings,
        ai_client=FakeCloudflareAI(content_mode),
        pinecone_client=FakePinecone(match_score),
    )


class AssistantTests(unittest.TestCase):
    def test_provider_timeout_defaults_to_one_minute(self) -> None:
        environment = {
            "CLOUDFLARE_API_TOKEN": "test-token",
            "CLOUDFLARE_ACCOUNT_ID": "test-account",
            "PINECONE_API_KEY": "test-key",
        }

        with patch.dict(os.environ, environment, clear=True):
            settings = Settings.from_environment()

        self.assertEqual(settings.provider_timeout_ms, 100000)
        self.assertEqual(
            settings.cloudflare_chat_model, "@cf/zai-org/glm-4.7-flash"
        )

    def test_environment_rejects_example_credentials(self) -> None:
        environment = {
            "CLOUDFLARE_API_TOKEN": "your_cloudflare_api_token",
            "CLOUDFLARE_ACCOUNT_ID": "account-id",
            "PINECONE_API_KEY": "your_pinecone_api_key",
        }

        with patch.dict(os.environ, environment, clear=True):
            with self.assertRaisesRegex(
                AssistantError,
                "CLOUDFLARE_API_TOKEN, PINECONE_API_KEY",
            ):
                Settings.from_environment()

    def test_answer_uses_verified_policy_citation(self) -> None:
        assistant = make_assistant()

        result = assistant.ask("How much annual leave do I get?")

        self.assertTrue(result["answered"])
        self.assertEqual(result["citations"][0]["doc_id"], "01_annual_leave_policy")
        self.assertEqual(result["citations"][0]["section"], "3")
        self.assertEqual(result["citations"][0]["quote"], QUOTE)
        self.assertNotIn("response_format", assistant.ai.last_completion)
        self.assertIn(
            "Return only a JSON object",
            assistant.ai.last_completion["messages"][0]["content"],
        )
        self.assertEqual(
            assistant.ai.last_completion["max_completion_tokens"], 4096
        )

    def test_unknown_evidence_reference_fails_explicitly(self) -> None:
        assistant = make_assistant(content_mode="unknown_evidence")

        with self.assertRaisesRegex(ModelResponseError, "citation reference"):
            assistant.ask("How much annual leave do I get?")

    def test_string_evidence_citation_is_mapped_to_policy_quote(self) -> None:
        assistant = make_assistant(content_mode="string_evidence")

        result = assistant.ask("How much annual leave do I get?")

        self.assertEqual(result["citations"][0]["quote"], QUOTE)

    def test_text_content_parts_are_supported(self) -> None:
        assistant = make_assistant(content_mode="text_parts")

        result = assistant.ask("How much annual leave do I get?")

        self.assertTrue(result["answered"])

    def test_structured_json_content_is_supported(self) -> None:
        assistant = make_assistant(content_mode="json_object")

        result = assistant.ask("How much annual leave do I get?")

        self.assertTrue(result["answered"])

    def test_fenced_json_content_is_supported(self) -> None:
        assistant = make_assistant(content_mode="fenced_json")

        result = assistant.ask("How much annual leave do I get?")

        self.assertTrue(result["answered"])

    def test_empty_model_content_reports_safe_response_metadata(self) -> None:
        assistant = make_assistant(content_mode="none")

        with self.assertRaisesRegex(
            ModelResponseError,
            "content_type=NoneType, finish_reason='stop'",
        ):
            assistant.ask("How much annual leave do I get?")

    def test_output_limit_is_reported_as_a_specific_error(self) -> None:
        for content_mode in ("length", "truncated_json"):
            with self.subTest(content_mode=content_mode):
                assistant = make_assistant(content_mode=content_mode)
                with self.assertRaisesRegex(
                    ModelResponseError, "output token limit"
                ):
                    assistant.ask("How much annual leave do I get?")

    def test_low_retrieval_score_returns_contract_refusal(self) -> None:
        assistant = make_assistant(match_score=0.1)

        result = assistant.ask("Can I bring my dog to the office?")

        self.assertFalse(result["answered"])
        self.assertEqual(
            result["answer"],
            "The policy documents do not contain information about this.",
        )
        self.assertEqual(result["citations"], [])


if __name__ == "__main__":
    unittest.main()
