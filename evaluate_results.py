from __future__ import annotations

import csv
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent
QUESTION_COUNT = 15
RESULT_FIELDS = (
    "id",
    "question",
    "answered",
    "answer",
    "citations",
    "outcome",
    "notes",
)
API_URL = "http://127.0.0.1:8000/ask"
INPUT_CSV = ROOT / "test_questions.csv"
OUTPUT_CSV = ROOT / "results.csv"
REQUEST_TIMEOUT_SECONDS = 100

CORRECTLY_ANSWERED = "CORRECTLY ANSWERED"
CORRECTLY_REFUSED = "CORRECTLY REFUSED"
FAILED = "FAILED"


@dataclass(frozen=True)
class Rubric:
    expected_answered: bool
    required_facts: tuple[tuple[str, ...], ...] = ()
    required_citations: tuple[str, ...] = ()
    topic: str = "the policy documents"


RUBRICS = {
    "1": Rubric(
        True,
        (("20 working days", "twenty working days", "20 days"),),
        ("01_annual_leave_policy#3",),
        "annual leave entitlement",
    ),
    "2": Rubric(
        True,
        (
            ("up to 5 unused days", "5 unused days", "5 days"),
            ("31 march", "march 31"),
        ),
        ("01_annual_leave_policy#5",),
        "annual leave carry-over",
    ),
    "3": Rubric(
        True,
        ((
            "more than 2 consecutive working days",
            "over 2 consecutive working days",
            "more than two consecutive working days",
            "over two consecutive working days",
        ),),
        ("02_sick_leave_policy#3",),
        "medical-certificate requirements",
    ),
    "4": Rubric(
        True,
        (
            (
                "at least 2 days per week",
                "2 days per week",
                "two days per week",
                "at least two days weekly",
            ),
            ("tuesday",),
            ("thursday",),
        ),
        ("03_remote_and_hybrid_work_policy#1",),
        "hybrid office days",
    ),
    "5": Rubric(
        True,
        ((
            "21 days before departure",
            "21 days before travel",
            "at least 21 days in advance",
            "21 days in advance",
        ),),
        ("04_business_travel_policy#2",),
        "international travel notice",
    ),
    "6": Rubric(
        True,
        (("within 30 days", "30 days of the expense", "30 days"),),
        ("05_expense_reimbursement_policy#2",),
        "expense-claim deadline",
    ),
    "7": Rubric(
        True,
        (
            ("it support", "report to it", "notify it support"),
            ("within 24 hours", "24 hours", "within one day"),
        ),
        ("06_it_equipment_and_security_policy#2",),
        "lost-device reporting",
    ),
    "8": Rubric(
        True,
        (("ngn 400,000", "400,000", "400000", "400k"),),
        ("07_learning_and_development_policy#1",),
        "annual learning budget",
    ),
    "9": Rubric(
        True,
        (
            ("10 working days", "ten working days", "10 days"),
            ("full pay", "fully paid", "full salary"),
        ),
        ("08_parental_leave_policy#2",),
        "paternity leave entitlement",
    ),
    "10": Rubric(
        True,
        (
            ("declare the gift", "disclose the gift", "report the gift", "declare"),
            ("5 working days", "five working days"),
            (
                "compliance decides",
                "compliance decision",
                "compliance determines",
                "compliance will decide",
            ),
        ),
        ("09_code_of_conduct_gifts_policy#2",),
        "supplier-gift rules",
    ),
    "11": Rubric(
        True,
        (
            ("ngn 80,000", "80,000", "80000"),
            ("within the limit", "under the limit", "below the limit"),
            ("line manager",),
            ("finance",),
        ),
        ("04_business_travel_policy#4", "05_expense_reimbursement_policy#3"),
        "hotel limit and expense approvals",
    ),
    "12": Rubric(
        True,
        (
            ("ngn 150,000", "150,000", "150000", "50% of 300,000", "half of 300,000"),
            ("within 12 months", "12 months", "within a year", "within one year"),
            ("unused annual leave", "unused leave"),
            ("basic daily rate", "basic daily pay"),
        ),
        ("07_learning_and_development_policy#4", "01_annual_leave_policy#6"),
        "training repayment and unused leave",
    ),
    "13": Rubric(False, topic="pension contributions"),
    "14": Rubric(False, topic="bringing a dog to the office"),
    "15": Rubric(False, topic="employee stock-option vesting"),
}


def normalize_answer(text: str) -> str:
    text = re.sub(r",(?=\d)", "", text.casefold())
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text).split())


def normalize_quote(text: str) -> str:
    text = re.sub(r"\*\*|__|~~|`|[#-]", "", text.casefold())
    return " ".join(text.split())


def load_questions(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames or not {"id", "question"}.issubset(reader.fieldnames):
            raise ValueError("The question CSV must contain id and question columns.")

        questions = []
        seen_ids = set()
        for line_number, row in enumerate(reader, start=2):
            question_id = (row.get("id") or "").strip()
            question = (row.get("question") or "").strip()
            if not question_id or not question:
                raise ValueError(
                    f"Question CSV row {line_number} has a missing id or question."
                )
            if question_id in seen_ids:
                raise ValueError(f"Question CSV contains duplicate id {question_id!r}.")
            seen_ids.add(question_id)
            questions.append({"id": question_id, "question": question})

    if len(questions) != QUESTION_COUNT:
        raise ValueError(
            f"Expected {QUESTION_COUNT} test questions, found {len(questions)}."
        )
    return questions


def load_policy_sections(policy_dir: Path) -> dict[str, str]:
    heading_pattern = re.compile(r"(?m)^##\s+(\d+)\.\s+.+$")
    sections: dict[str, str] = {}
    for policy_path in sorted(policy_dir.glob("*.md")):
        content = policy_path.read_text(encoding="utf-8")
        headings = list(heading_pattern.finditer(content))
        for index, heading in enumerate(headings):
            end = headings[index + 1].start() if index + 1 < len(headings) else len(content)
            source_id = f"{policy_path.stem}#{heading.group(1)}"
            sections[source_id] = content[heading.start() : end]
    if not sections:
        raise ValueError(f"No numbered policy sections found in {policy_dir}.")
    return sections


def _http_error_detail(error: HTTPError) -> str:
    body = error.read().decode("utf-8", errors="replace")
    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        detail = body.strip()
    else:
        detail = payload.get("error", "") if isinstance(payload, dict) else ""
    suffix = f": {detail[:300]}" if isinstance(detail, str) and detail else ""
    return f"HTTP {error.code}{suffix}"


def request_answer(url: str, question: str, timeout: float) -> tuple[Any, str | None]:
    request = Request(
        url,
        data=json.dumps({"question": question}).encode("utf-8"),
        headers={"Accept": "application/json", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            status = response.status
            body = response.read()
    except HTTPError as error:
        return None, _http_error_detail(error)
    except URLError as error:
        return None, f"Connection failed: {error.reason}"
    except TimeoutError:
        return None, f"Request timed out after {timeout:g} seconds."

    if status != 200:
        return None, f"HTTP {status}"
    try:
        return json.loads(body.decode("utf-8")), None
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        return None, f"Response was not valid JSON: {error}"


def _response_citations(
    raw_citations: list[Any],
    policy_sections: dict[str, str],
) -> tuple[list[str], list[str]]:
    citation_ids = []
    issues = []
    for index, citation in enumerate(raw_citations, start=1):
        if not isinstance(citation, dict):
            issues.append(f"Citation {index} is not an object.")
            continue
        doc_id = citation.get("doc_id")
        section = citation.get("section")
        quote = citation.get("quote")
        if not all(isinstance(value, str) and value for value in (doc_id, section, quote)):
            issues.append(f"Citation {index} is missing a string field.")
            continue

        citation_id = f"{doc_id}#{section}"
        citation_ids.append(citation_id)
        policy_text = policy_sections.get(citation_id)
        if policy_text is None:
            issues.append(f"Citation {citation_id} does not identify a policy section.")
        elif normalize_quote(quote) not in normalize_quote(policy_text):
            issues.append(f"Citation {citation_id} quote does not match the policy.")
    return citation_ids, issues


def _failure_row(
    question_id: str,
    question: str,
    note: str,
    answered: str = "",
    answer: str = "",
    citations: str = "",
) -> dict[str, str]:
    return {
        "id": question_id,
        "question": question,
        "answered": answered,
        "answer": answer,
        "citations": citations,
        "outcome": FAILED,
        "notes": note,
    }


def evaluate_response(
    question_id: str,
    question: str,
    payload: Any,
    request_error: str | None,
    policy_sections: dict[str, str],
) -> dict[str, str]:
    if request_error:
        return _failure_row(question_id, question, f"Request failed: {request_error}")
    if not isinstance(payload, dict):
        return _failure_row(question_id, question, "API response was not a JSON object.")

    answered = payload.get("answered")
    answer = payload.get("answer")
    raw_citations = payload.get("citations")
    result_answered = str(answered).lower() if isinstance(answered, bool) else ""
    result_answer = answer if isinstance(answer, str) else ""
    if payload.get("question") != question:
        return _failure_row(
            question_id,
            question,
            "API response question did not match.",
            result_answered,
            result_answer,
        )
    if not isinstance(answered, bool) or not isinstance(answer, str) or not answer.strip():
        return _failure_row(
            question_id,
            question,
            "API response is missing a valid answered flag or answer.",
            result_answered,
            result_answer,
        )
    if not isinstance(raw_citations, list):
        return _failure_row(
            question_id,
            question,
            "API response citations field was not a list.",
            result_answered,
            result_answer,
        )

    citation_ids, citation_issues = _response_citations(raw_citations, policy_sections)
    result_citations = ";".join(dict.fromkeys(citation_ids))
    rubric = RUBRICS.get(question_id)
    if rubric is None:
        return _failure_row(
            question_id,
            question,
            f"No evaluation rubric is configured for question {question_id}.",
            result_answered,
            answer,
            result_citations,
        )

    if not answered:
        if rubric.expected_answered:
            return _failure_row(
                question_id,
                question,
                f"Wrong refusal: the policies cover {rubric.topic}.",
                result_answered,
                answer,
                result_citations,
            )
        refusal_phrases = (
            "do not contain",
            "does not contain",
            "do not cover",
            "does not cover",
            "not covered",
            "no information",
            "not addressed",
            "not specified",
        )
        if citation_ids or citation_issues:
            note = "A refusal must have no citations."
        elif not any(phrase in normalize_answer(answer) for phrase in refusal_phrases):
            note = "The refusal did not explain that the policy documents lack coverage."
        else:
            return {
                "id": question_id,
                "question": question,
                "answered": result_answered,
                "answer": answer,
                "citations": "",
                "outcome": CORRECTLY_REFUSED,
                "notes": "",
            }
        return _failure_row(
            question_id, question, note, result_answered, answer, result_citations
        )

    if not rubric.expected_answered:
        return {
            "id": question_id,
            "question": question,
            "answered": result_answered,
            "answer": answer,
            "citations": result_citations,
            "outcome": FAILED,
            "notes": f"The policies do not cover {rubric.topic}; the assistant should have refused.",
        }

    normalized_answer = normalize_answer(answer)
    matched_facts = [
        any(normalize_answer(variant) in normalized_answer for variant in fact_group)
        for fact_group in rubric.required_facts
    ]
    missing_facts = [
        fact_group[0]
        for fact_group, matched in zip(rubric.required_facts, matched_facts)
        if not matched
    ]
    missing_citations = sorted(set(rubric.required_citations) - set(citation_ids))
    issues = list(citation_issues)
    if missing_citations:
        issues.append("Missing required citation(s): " + ", ".join(missing_citations))

    if not missing_facts and not issues:
        outcome = CORRECTLY_ANSWERED
        notes = ""
    else:
        outcome = CORRECTLY_ANSWERED if any(matched_facts) else FAILED
        details = []
        if missing_facts:
            details.append("Missing key detail(s): " + ", ".join(missing_facts))
        details.extend(issues)
        notes = "; ".join(details) if outcome == FAILED else ""

    return {
        "id": question_id,
        "question": question,
        "answered": result_answered,
        "answer": result_answer,
        "citations": result_citations,
        "outcome": outcome,
        "notes": notes,
    }


def write_results(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    try:
        questions = load_questions(INPUT_CSV)
        policy_sections = load_policy_sections(ROOT / "policies")
    except (OSError, ValueError) as error:
        print(f"Evaluation could not start: {error}", file=sys.stderr)
        return 2

    rows = []
    for index, item in enumerate(questions, start=1):
        payload, request_error = request_answer(
            API_URL, item["question"], REQUEST_TIMEOUT_SECONDS
        )
        row = evaluate_response(
            item["id"],
            item["question"],
            payload,
            request_error,
            policy_sections,
        )
        rows.append(row)
        print(f"[{index}/{QUESTION_COUNT}] {item['id']}: {row['outcome']}")

    try:
        write_results(OUTPUT_CSV, rows)
    except OSError as error:
        print(f"Could not write {OUTPUT_CSV}: {error}", file=sys.stderr)
        return 2

    correctly_answered = sum(
        row["outcome"] == CORRECTLY_ANSWERED for row in rows
    )
    correctly_refused = sum(
        row["outcome"] == CORRECTLY_REFUSED for row in rows
    )
    failed = sum(row["outcome"] == FAILED for row in rows)
    print(
        f"Wrote {len(rows)} rows to {OUTPUT_CSV}. "
        f"Correctly answered: {correctly_answered}; "
        f"Correctly refused: {correctly_refused}; Failed: {failed}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
