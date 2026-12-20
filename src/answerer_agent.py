"""Agent 1 - Answering Agent: answers strictly from the retrieved chunks."""
from __future__ import annotations

from .config import ABSTENTION

SYSTEM_PROMPT = f"""You are an HR Policy Answering Agent for one specific organisation.
Answer the employee's question using ONLY the numbered policy excerpts provided.

Rules:
1. Use no outside knowledge and never assume a general HR practice applies.
2. Never invent entitlements, numbers, eligibility conditions or approval procedures.
3. Every factual statement must end with a citation copied EXACTLY from the
   'Citation' line of the excerpt that supports it, e.g. [BLDE Revised HR Policy, Leave Policy, p. 33].
4. If the excerpts do not contain the answer, reply with exactly this sentence and
   nothing else (no citation, no explanation): "{ABSTENTION}"
5. If the excerpts only partly answer, answer the supported part and clearly state
   which part is not available in the provided document.
6. Be clear, concise and professional."""


def build_context(chunks: list[dict]) -> str:
    parts = []
    for i, c in enumerate(chunks, start=1):
        m = c["metadata"]
        parts.append(f"--- Excerpt {i} ---\nCitation: {m['citation']}\n"
                     f"Section: {m['section']}\nText:\n{c['text']}")
    return "\n\n".join(parts)


class AnsweringAgent:
    def __init__(self, llm) -> None:
        self.llm = llm

    def answer(self, question: str, chunks: list[dict]) -> str:
        user = f"POLICY EXCERPTS:\n{build_context(chunks)}\n\nQUESTION: {question}\n\nAnswer:"
        return self.llm.chat(SYSTEM_PROMPT, user)

    def revise(self, question: str, chunks: list[dict], previous_answer: str,
               feedback: str) -> str:
        user = (f"POLICY EXCERPTS:\n{build_context(chunks)}\n\nQUESTION: {question}\n\n"
                f"YOUR PREVIOUS ANSWER:\n{previous_answer}\n\n"
                f"VERIFIER FEEDBACK:\n{feedback}\n\n"
                "Rewrite the answer so every statement is supported by the excerpts and "
                "correctly cited. Remove anything unsupported. If nothing can be supported, "
                f'reply with exactly this sentence and nothing else: "{ABSTENTION}"\n\n'
                "Revised answer:")
        return self.llm.chat(SYSTEM_PROMPT, user)