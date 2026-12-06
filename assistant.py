import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from openai import OpenAI
from pinecone import Pinecone, ServerlessSpec

MAX_COMPLETION_TOKENS = 4096


class AssistantError(Exception):
    pass


class ModelResponseError(AssistantError):
    pass


@dataclass(frozen=True)
class Settings:
    cloudflare_api_token: str
    cloudflare_account_id: str
    pinecone_api_key: str
    pinecone_index_name: str
    cloudflare_chat_model: str
    cloudflare_embedding_model: str
    pinecone_cloud: str
    pinecone_region: str
    pinecone_namespace: str
    retrieval_top_k: int
    retrieval_score_threshold: float
    provider_timeout_ms: int
    policies_dir: Path

    @classmethod
    def from_environment(cls) -> "Settings":
        required = (
            "CLOUDFLARE_API_TOKEN",
            "CLOUDFLARE_ACCOUNT_ID",
            "PINECONE_API_KEY",
        )
        missing = [
            name
            for name in required
            if not os.getenv(name)
            or os.getenv(name, "").strip().casefold().startswith(
                ("your_", "replace_me", "<")
            )
        ]
        if missing:
            raise AssistantError(
                "Set valid values for these required environment variables: "
                + ", ".join(missing)
            )

        root = Path(__file__).resolve().parent
        policies_dir = Path(os.getenv("POLICIES_DIR", "policies"))
        if not policies_dir.is_absolute():
            policies_dir = root / policies_dir

        settings = cls(
            cloudflare_api_token=os.environ["CLOUDFLARE_API_TOKEN"],
            cloudflare_account_id=os.environ["CLOUDFLARE_ACCOUNT_ID"],
            pinecone_api_key=os.environ["PINECONE_API_KEY"],
            pinecone_index_name=os.getenv(
                "PINECONE_INDEX_NAME", "company-policy-assistant-cloudflare"
            ),
            cloudflare_chat_model=os.getenv(
                "CLOUDFLARE_CHAT_MODEL", "@cf/zai-org/glm-4.7-flash"
            ),
            cloudflare_embedding_model=os.getenv(
                "CLOUDFLARE_EMBEDDING_MODEL", "@cf/baai/bge-base-en-v1.5"
            ),
            pinecone_cloud=os.getenv("PINECONE_CLOUD", "aws"),
            pinecone_region=os.getenv("PINECONE_REGION", "us-east-1"),
            pinecone_namespace=os.getenv(
                "PINECONE_NAMESPACE", "company-policies"
            ),
            retrieval_top_k=int(os.getenv("RETRIEVAL_TOP_K", "5")),
            retrieval_score_threshold=float(
                os.getenv("RETRIEVAL_SCORE_THRESHOLD", "0.25")
            ),
            provider_timeout_ms=int(os.getenv("PROVIDER_TIMEOUT_MS", "100000")),
            policies_dir=policies_dir,
        )
        if settings.retrieval_top_k < 1:
            raise AssistantError("RETRIEVAL_TOP_K must be at least 1.")
        if not -1 <= settings.retrieval_score_threshold <= 1:
            raise AssistantError(
                "RETRIEVAL_SCORE_THRESHOLD must be between -1 and 1."
            )
        if settings.provider_timeout_ms < 1:
            raise AssistantError("PROVIDER_TIMEOUT_MS must be greater than 0.")
        return settings


@dataclass(frozen=True)
class PolicyChunk:
    source_id: str
    doc_id: str
    section: str
    content: str


def load_policy_chunks(policies_dir: Path) -> list[PolicyChunk]:
    heading_pattern = re.compile(r"(?m)^##\s+(\d+)\.\s+(.+?)\s*$")
    chunks: list[PolicyChunk] = []

    for policy_path in sorted(policies_dir.glob("*.md")):
        content = policy_path.read_text(encoding="utf-8")
        headings = list(heading_pattern.finditer(content))
        for index, heading in enumerate(headings):
            end = headings[index + 1].start() if index + 1 < len(headings) else len(content)
            section_content = content[heading.start() : end].strip()
            section = heading.group(1)
            chunks.append(
                PolicyChunk(
                    source_id=f"{policy_path.stem}#{section}",
                    doc_id=policy_path.stem,
                    section=section,
                    content=section_content,
                )
            )

    if not chunks:
        raise AssistantError(f"No numbered policy sections found in {policies_dir}.")
    return chunks


def _read_field(value: Any, name: str) -> Any:
    if isinstance(value, dict):
        return value.get(name)
    return getattr(value, name, None)


def _extract_text_content(content: Any) -> str | None:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return None

    text_parts = []
    for part in content:
        if isinstance(part, str):
            text_parts.append(part)
            continue
        if _read_field(part, "type") in ("text", "output_text"):
            text = _read_field(part, "text")
            if isinstance(text, str):
                text_parts.append(text)
    return "".join(text_parts) if text_parts else None


class PolicyAssistant:
    def __init__(
        self,
        settings: Settings,
        ai_client: Any | None = None,
        pinecone_client: Any | None = None,
    ) -> None:
        self.settings = settings
        self.ai = (
            ai_client
            if ai_client is not None
            else OpenAI(
                api_key=settings.cloudflare_api_token,
                base_url=(
                    "https://api.cloudflare.com/client/v4/accounts/"
                    f"{settings.cloudflare_account_id}/ai/v1"
                ),
                timeout=settings.provider_timeout_ms / 1000,
                max_retries=0,
            )
        )
        self.pinecone = (
            pinecone_client
            if pinecone_client is not None
            else Pinecone(api_key=settings.pinecone_api_key)
        )
        self.chunks = load_policy_chunks(settings.policies_dir)
        self.index: Any | None = None
        self._indexed = False

    @classmethod
    def from_environment(cls) -> "PolicyAssistant":
        return cls(Settings.from_environment())

    def _embed(self, texts: list[str]) -> list[list[float]]:
        response = self.ai.embeddings.create(
            model=self.settings.cloudflare_embedding_model,
            input=texts,
            timeout=self.settings.provider_timeout_ms / 1000,
        )
        data = _read_field(response, "data")
        if not isinstance(data, list) or len(data) != len(texts):
            raise AssistantError(
                "Cloudflare Workers AI returned an unexpected embeddings response."
            )

        vectors: list[list[float]] = []
        for item in data:
            embedding = _read_field(item, "embedding")
            if not isinstance(embedding, list) or not embedding:
                raise AssistantError(
                    "Cloudflare Workers AI returned an invalid embedding."
                )
            vectors.append(embedding)
        return vectors

    def _ensure_index(self, dimension: int) -> None:
        name = self.settings.pinecone_index_name
        if not self.pinecone.has_index(name):
            self.pinecone.create_index(
                name=name,
                dimension=dimension,
                metric="cosine",
                timeout=max(1, self.settings.provider_timeout_ms // 1000),
                spec=ServerlessSpec(
                    cloud=self.settings.pinecone_cloud,
                    region=self.settings.pinecone_region,
                ),
            )

            deadline = time.monotonic() + 30
            while True:
                description = self.pinecone.describe_index(name)
                status = _read_field(description, "status")
                if _read_field(status, "ready"):
                    break
                if time.monotonic() >= deadline:
                    raise AssistantError(
                        f"Pinecone index {name!r} did not become ready in time."
                    )
                time.sleep(1)
        else:
            description = self.pinecone.describe_index(name)

        actual_dimension = _read_field(description, "dimension")
        if actual_dimension != dimension:
            raise AssistantError(
                f"Pinecone index {name!r} has dimension {actual_dimension}; "
                f"the configured embedding model produces {dimension}."
            )
        self.index = self.pinecone.Index(name)

    def _prepare_index(self) -> None:
        if self._indexed:
            return

        vectors = self._embed([chunk.content for chunk in self.chunks])
        dimension = len(vectors[0])
        if any(len(vector) != dimension for vector in vectors):
            raise AssistantError(
                "Cloudflare Workers AI returned embeddings with inconsistent dimensions."
            )

        self._ensure_index(dimension)
        if self.index is None:
            raise AssistantError("Pinecone index initialization failed.")

        records = [
            {
                "id": chunk.source_id,
                "values": vector,
                "metadata": {
                    "source_id": chunk.source_id,
                    "doc_id": chunk.doc_id,
                    "section": chunk.section,
                    "content": chunk.content,
                },
            }
            for chunk, vector in zip(self.chunks, vectors)
        ]
        for start in range(0, len(records), 100):
            self.index.upsert(
                vectors=records[start : start + 100],
                namespace=self.settings.pinecone_namespace,
                timeout=max(1, self.settings.provider_timeout_ms // 1000),
                total_timeout=max(1, self.settings.provider_timeout_ms // 1000),
            )
        deadline = time.monotonic() + 30
        while True:
            stats = self.index.describe_index_stats(
                timeout=max(1, self.settings.provider_timeout_ms // 1000)
            )
            namespaces = _read_field(stats, "namespaces")
            namespace_stats = _read_field(
                namespaces, self.settings.pinecone_namespace
            )
            vector_count = _read_field(namespace_stats, "vector_count")
            if isinstance(vector_count, int) and vector_count >= len(records):
                break
            if time.monotonic() >= deadline:
                raise AssistantError(
                    "Pinecone did not make all policy sections searchable in time."
                )
            time.sleep(1)
        self._indexed = True

    def prepare(self) -> None:
        self._prepare_index()

    def _complete(self, question: str, retrieved: list[PolicyChunk]) -> dict[str, Any]:
        sources = []
        evidence_by_id: dict[str, tuple[PolicyChunk, str]] = {}
        for chunk in retrieved:
            evidence = []
            for line in chunk.content.splitlines():
                quote = re.sub(r"^[-*]\s+", "", line.strip())
                if not quote or quote.startswith("#"):
                    continue
                evidence_id = f"E{len(evidence_by_id) + 1}"
                evidence_by_id[evidence_id] = (chunk, quote)
                evidence.append({"evidence_id": evidence_id, "text": quote})
            if evidence:
                sources.append(
                    {"source_id": chunk.source_id, "evidence": evidence}
                )
        if not evidence_by_id:
            raise AssistantError(
                "Retrieved policy sections contain no citation evidence."
            )

        response = self.ai.chat.completions.create(
            model=self.settings.cloudflare_chat_model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Answer the user's question using only the supplied policy "
                        "sections. If they do not contain the answer, set answered "
                        "to false and provide no citations. Do not guess. Every factual "
                        "claim must be supported by a citation. Cite only the fewest "
                        "sections needed. Select citation evidence_id values exactly "
                        "from the supplied evidence; do not copy or invent quotes. "
                        "Keep the answer to 1-3 short sentences. Return only a JSON "
                        "object, without Markdown fences or surrounding text, with "
                        "exactly these fields: answered (boolean), answer (string), "
                        "and citations (array of evidence_id strings)."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {"question": question, "policy_sections": sources},
                        ensure_ascii=False,
                    ),
                },
            ],
            max_completion_tokens=MAX_COMPLETION_TOKENS,
            timeout=self.settings.provider_timeout_ms / 1000,
        )
        choices = _read_field(response, "choices")
        if not isinstance(choices, list) or not choices:
            raise ModelResponseError(
                "Cloudflare Workers AI returned no chat completion."
            )
        finish_reason = _read_field(choices[0], "finish_reason")
        if finish_reason == "length":
            raise ModelResponseError(
                "Cloudflare stopped generation at the output token limit "
                f"(finish_reason='length', "
                f"max_completion_tokens={MAX_COMPLETION_TOKENS}) before completing "
                "the answer. Shorten the requested answer or policy context."
            )
        message = _read_field(choices[0], "message")
        raw_content = _read_field(message, "content")
        if isinstance(raw_content, dict):
            result = raw_content
        else:
            content = _extract_text_content(raw_content)
            if content is None:
                refusal_present = bool(_read_field(message, "refusal"))
                raise ModelResponseError(
                    "Cloudflare Workers AI returned no text content "
                    f"(content_type={type(raw_content).__name__}, "
                    f"finish_reason={finish_reason!r}, "
                    f"refusal_present={refusal_present})."
                )
            json_content = content.strip()
            fenced_json = re.fullmatch(
                r"```(?:json)?\s*(.*?)\s*```",
                json_content,
                flags=re.IGNORECASE | re.DOTALL,
            )
            if fenced_json:
                json_content = fenced_json.group(1).strip()
            try:
                result = json.loads(json_content)
            except json.JSONDecodeError as error:
                raise ModelResponseError(
                    "Cloudflare Workers AI returned invalid JSON "
                    f"(finish_reason={finish_reason!r}, "
                    f"content_length={len(content)})."
                ) from error

        if (
            not isinstance(result, dict)
            or not isinstance(result.get("answered"), bool)
            or not isinstance(result.get("answer"), str)
            or not isinstance(result.get("citations"), list)
        ):
            raise ModelResponseError(
                "Cloudflare Workers AI returned an invalid answer structure."
            )

        if not result["answered"]:
            return {
                "answered": False,
                "answer": "The policy documents do not contain information about this.",
                "citations": [],
            }
        if not result["answer"].strip() or not result["citations"]:
            raise ModelResponseError(
                "Cloudflare Workers AI marked the question answered without an "
                "answer and citations."
            )

        citations = []
        used_evidence_ids = set()
        for citation in result["citations"]:
            if isinstance(citation, str):
                evidence_id = citation.strip()
            elif isinstance(citation, dict):
                evidence_id = citation.get("evidence_id")
            else:
                raise ModelResponseError(
                    "Cloudflare Workers AI returned an invalid citation."
                )
            if not isinstance(evidence_id, str):
                raise ModelResponseError(
                    "Cloudflare Workers AI returned a citation reference that does "
                    "not match supplied policy evidence."
                )
            evidence = evidence_by_id.get(evidence_id)
            if evidence is None:
                raise ModelResponseError(
                    "Cloudflare Workers AI returned a citation reference that does "
                    "not match supplied policy evidence."
                )
            if evidence_id in used_evidence_ids:
                continue
            used_evidence_ids.add(evidence_id)
            chunk, quote = evidence
            if quote not in chunk.content:
                raise AssistantError(
                    "Selected citation evidence is not present in the retrieved policy text."
                )
            citations.append(
                {"doc_id": chunk.doc_id, "section": chunk.section, "quote": quote}
            )

        return {
            "answered": True,
            "answer": result["answer"].strip(),
            "citations": citations,
        }

    def ask(self, question: str) -> dict[str, Any]:
        self._prepare_index()
        if self.index is None:
            raise AssistantError("Pinecone index is unavailable.")

        query_vector = self._embed([question])[0]
        response = self.index.query(
            vector=query_vector,
            top_k=self.settings.retrieval_top_k,
            include_metadata=True,
            namespace=self.settings.pinecone_namespace,
            timeout=max(1, self.settings.provider_timeout_ms // 1000),
        )
        matches = _read_field(response, "matches")
        if not isinstance(matches, list):
            raise AssistantError("Pinecone returned an unexpected query response.")

        chunks_by_id = {chunk.source_id: chunk for chunk in self.chunks}
        retrieved: list[PolicyChunk] = []
        for match in matches:
            score = _read_field(match, "score")
            metadata = _read_field(match, "metadata")
            source_id = _read_field(metadata, "source_id")
            if (
                isinstance(score, (int, float))
                and score >= self.settings.retrieval_score_threshold
                and source_id in chunks_by_id
            ):
                retrieved.append(chunks_by_id[source_id])

        if not retrieved:
            return {
                "answered": False,
                "answer": "The policy documents do not contain information about this.",
                "citations": [],
            }
        return self._complete(question, retrieved)
