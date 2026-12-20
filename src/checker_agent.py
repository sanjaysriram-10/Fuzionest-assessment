"""Agent 2 - Verification Agent: checks every claim against the same chunks."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from .answerer_agent import build_context
from .config import ABSTENTION

SYSTEM_PROMPT = f"""You are a strict fact-checking agent for HR policy answers.
You receive policy excerpts, a question and an answer. Do this:
1. Split the answer into individual factual claims.
2. For each claim, decide whether an excerpt EXPLICITLY states it. A claim that merely
   sounds reasonable or is common HR practice is NOT supported.
3. Check numbers, durations and eligibility conditions match the excerpts exactly.
4. Check each citation names the page of an excerpt that really contains the claim.
5. List claims that lack a citation.
6. If the answer says "{ABSTENTION}" check the excerpts really lack the answer; if they
   contain it, status is NEEDS_REVISION and the feedback must say what the excerpts state.

Return ONLY a JSON object with these keys:
"verification_status": "PASS" or "NEEDS_REVISION",
"supported_claims": [strings], "unsupported_claims": [strings],
"incorrect_claims": [strings], "missing_citations": [strings],
"feedback_for_answerer": string (specific, actionable; empty if PASS).
PASS is allowed only if unsupported_claims, incorrect_claims and missing_citations are all empty."""

# Used when the answer is a pure abstention. An abstention is not a claim from the
# document, so we only ask whether the excerpts really lack the answer.
ABSTENTION_PROMPT = """You verify an abstention. An answering agent said the policy excerpts
do not contain the answer to the question. Decide whether the excerpts explicitly contain
information that answers the question (even partly).
Return ONLY JSON: {"answerable": true or false, "feedback": "what the excerpts state, if answerable"}"""

_CITATION = re.compile(r"\[BLDE[^\]]*\]")


@dataclass
class VerificationResult:
    verification_status: str
    supported_claims: list[str] = field(default_factory=list)
    unsupported_claims: list[str] = field(default_factory=list)
    incorrect_claims: list[str] = field(default_factory=list)
    missing_citations: list[str] = field(default_factory=list)
    feedback_for_answerer: str = ""

    @property
    def passed(self) -> bool:
        return self.verification_status == "PASS"


def _as_list(value) -> list[str]:
    if not value:
        return []
    if isinstance(value, str):
        return [value]
    return [str(v) for v in value]


def parse_checker_output(raw: str) -> dict:
    """Parse JSON from the model, tolerating code fences or extra text."""
    text = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            return json.loads(m.group(0))
        raise


def _is_pure_abstention(answer: str) -> bool:
    """True when the answer is exactly the fixed abstention sentence."""
    return answer.strip().strip('"').strip() == ABSTENTION


class CheckerAgent:
    def __init__(self, llm) -> None:
        self.llm = llm

    def _ask_json(self, system: str, user: str) -> dict | None:
        """Call the LLM in JSON mode; retry once if the output is malformed."""
        for _ in range(2):
            raw = self.llm.chat(system, user, json_mode=True)
            try:
                return parse_checker_output(raw)
            except (json.JSONDecodeError, ValueError):
                continue
        return None

    def verify(self, question: str, chunks: list[dict], answer: str) -> VerificationResult:
        # A pure abstention is checked differently: is the answer really absent?
        if _is_pure_abstention(answer):
            return self._verify_abstention(question, chunks)

        user = (f"POLICY EXCERPTS:\n{build_context(chunks)}\n\nQUESTION: {question}\n\n"
                f"ANSWER TO CHECK:\n{answer}\n\nReturn the JSON verdict.")
        data = self._ask_json(SYSTEM_PROMPT, user)
        if data is None:
            return VerificationResult(
                "NEEDS_REVISION",
                feedback_for_answerer="The verifier output was unreadable; re-check that every "
                                      "statement is supported and cited.")

        result = VerificationResult(
            verification_status=str(data.get("verification_status", "")).upper().strip(),
            supported_claims=_as_list(data.get("supported_claims")),
            unsupported_claims=_as_list(data.get("unsupported_claims")),
            incorrect_claims=_as_list(data.get("incorrect_claims")),
            missing_citations=_as_list(data.get("missing_citations")),
            feedback_for_answerer=str(data.get("feedback_for_answerer") or ""),
        )
        self._apply_citation_rules(result, chunks, answer)
        # Never trust a PASS that contradicts the lists (or an unknown status).
        if (result.unsupported_claims or result.incorrect_claims or result.missing_citations
                or result.verification_status != "PASS"):
            result.verification_status = "NEEDS_REVISION"
            if not result.feedback_for_answerer:
                result.feedback_for_answerer = "Fix the unsupported, incorrect or uncited statements."
        return result

    def _verify_abstention(self, question: str, chunks: list[dict]) -> VerificationResult:
        """An abstention is correct only if the excerpts truly lack the answer."""
        user = (f"POLICY EXCERPTS:\n{build_context(chunks)}\n\nQUESTION: {question}\n\n"
                "Do the excerpts explicitly contain information that answers the question?")
        data = self._ask_json(ABSTENTION_PROMPT, user)
        if data is None:
            return VerificationResult(
                "NEEDS_REVISION",
                feedback_for_answerer="Verifier output unreadable; re-check whether the "
                                      "excerpts answer the question.")
        if str(data.get("answerable")).lower() == "false":
            return VerificationResult(
                "PASS",
                supported_claims=["The excerpts contain no information that answers the question."])
        return VerificationResult(
            "NEEDS_REVISION",
            feedback_for_answerer=str(
                data.get("feedback")
                or "The excerpts do contain relevant information; answer from it with citations."))

    @staticmethod
    def _apply_citation_rules(result: VerificationResult, chunks: list[dict], answer: str) -> None:
        """Deterministic check: citations must exactly match retrieved chunk citations."""
        allowed = {c["metadata"]["citation"] for c in chunks}
        found = _CITATION.findall(answer)
        bad = sorted({c for c in found if c not in allowed})
        for c in bad:
            result.missing_citations.append(f"Invalid citation not matching any retrieved page: {c}")
        abstains = ABSTENTION.lower() in answer.lower()
        if not found and not abstains:
            result.missing_citations.append("The answer contains no citations.")
        if bad or (not found and not abstains):
            result.feedback_for_answerer = (
                result.feedback_for_answerer + " Use only these citations exactly: "
                + "; ".join(sorted(allowed))).strip()