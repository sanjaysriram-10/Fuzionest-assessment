"""Coordinates Agent 1 and Agent 2 with at most two revision rounds."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

from .answerer_agent import AnsweringAgent
from .checker_agent import CheckerAgent, VerificationResult
from .config import DOCUMENT_TITLE, MAX_REVISIONS, TOP_K
from .retriever import retrieve
from .vector_store import EmbedFn

LINE = "=" * 50


@dataclass
class RunResult:
    question: str
    chunks: list[dict]
    final_answer: str
    verified: bool
    revisions_used: int
    final_verification: VerificationResult
    sources: list[str] = field(default_factory=list)


class Orchestrator:
    def __init__(self, collection, embed_fn: EmbedFn, llm,
                 printer: Callable[[str], None] = print) -> None:
        self.collection, self.embed_fn = collection, embed_fn
        self.answerer, self.checker = AnsweringAgent(llm), CheckerAgent(llm)
        self.out = printer

    def _banner(self, title: str) -> None:
        self.out(f"\n{LINE}\n{title}\n{LINE}")

    def _show_verification(self, title: str, v: VerificationResult) -> None:
        self._banner(title)
        self.out(f"Status: {v.verification_status}")
        for label, items in (("Unsupported claims", v.unsupported_claims),
                             ("Incorrect claims", v.incorrect_claims),
                             ("Missing citations", v.missing_citations)):
            if items:
                self.out(f"\n{label}:")
                for it in items:
                    self.out(f"  - {it}")
        if v.feedback_for_answerer and not v.passed:
            self.out(f"\nFeedback:\n{v.feedback_for_answerer}")

    def ask(self, question: str) -> RunResult:
        question = question.strip()
        if not question:
            raise ValueError("Question must not be empty.")
        self._banner("USER QUESTION")
        self.out(question)

        # Retrieval happens ONCE; both agents reuse these exact chunks.
        chunks = retrieve(self.collection, question, self.embed_fn, TOP_K)
        self._banner("RETRIEVED DOCUMENT CONTEXT")
        for i, c in enumerate(chunks, start=1):
            m = c["metadata"]
            self.out(f"[Retrieved chunk {i}] {m['page_label']} | section: {m['section']} "
                     f"| id: {m['chunk_id']} | distance: {c['distance']:.3f}\n{c['text']}\n")

        answer = self.answerer.answer(question, chunks)
        self._banner("AGENT 1 – INITIAL ANSWER")
        self.out(answer)
        verdict = self.checker.verify(question, chunks, answer)
        self._show_verification("AGENT 2 – VERIFICATION", verdict)

        revisions = 0
        while not verdict.passed and revisions < MAX_REVISIONS:
            revisions += 1
            answer = self.answerer.revise(question, chunks, answer, verdict.feedback_for_answerer)
            self._banner(f"AGENT 1 – REVISED ANSWER (round {revisions} of {MAX_REVISIONS})")
            self.out(answer)
            verdict = self.checker.verify(question, chunks, answer)
            title = ("AGENT 2 – FINAL VERIFICATION" if verdict.passed or revisions == MAX_REVISIONS
                     else f"AGENT 2 – VERIFICATION (after revision {revisions})")
            self._show_verification(title, verdict)

        if verdict.passed:
            final = answer
        else:
            issues = verdict.unsupported_claims + verdict.incorrect_claims + verdict.missing_citations
            final = ("WARNING: This answer could NOT be fully verified against the policy "
                     f"document after {MAX_REVISIONS} revision rounds. Treat it with caution.\n"
                     f"Unresolved issues: {'; '.join(issues) or verdict.feedback_for_answerer}\n\n"
                     f"{answer}")
        sources = self._sources(answer, chunks)
        self._banner("FINAL ANSWER" + ("" if verdict.passed else " (UNVERIFIED)"))
        self.out(final)
        self._banner("SOURCES")
        for s in sources:
            self.out(s)
        return RunResult(question, chunks, final, verdict.passed, revisions, verdict, sources)

    @staticmethod
    def _sources(answer: str, chunks: list[dict]) -> list[str]:
        cited = [c for c in chunks if c["metadata"]["citation"] in answer]
        if not cited:
            pages = sorted({c["metadata"]["page_label"] for c in chunks})
            return [f"{DOCUMENT_TITLE} - no supporting passage cited "
                    f"(pages searched: {', '.join(pages)})"]
        seen, out = set(), []
        for c in cited:
            m = c["metadata"]
            if m["page_label"] not in seen:
                seen.add(m["page_label"])
                out.append(f"{DOCUMENT_TITLE}, Leave Policy, {m['page_label']}")
        return out
