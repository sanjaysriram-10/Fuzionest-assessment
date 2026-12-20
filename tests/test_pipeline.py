"""Offline tests: mocked LLM and a tiny hash-based embedder (no API key, no model download)."""
import json
import math
import re

import httpx
import pytest

from src import config
from src.checker_agent import CheckerAgent
from src.chunking import Chunk, chunk_pages, estimate_tokens
from src.config import ABSTENTION, ConfigError, DocumentNotFoundError
from src.document_loader import PageText, detect_policy_page, load_pages
from src.llm import GroqLLM, LLMError
from src.orchestrator import Orchestrator
from src.retriever import retrieve
from src.vector_store import ensure_collection

CIT33 = "[BLDE Revised HR Policy, Leave Policy, p. 33]"


def fake_embed(texts):
    """Deterministic bag-of-words embedding so similarity behaves sensibly."""
    out = []
    for t in texts:
        v = [0.0] * 128
        for w in re.findall(r"[a-z]+", t.lower()):
            v[hash(w) % 128] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        out.append([x / n for x in v])
    return out


def make_chunks():
    texts = [
        (33, "Casual leave. Employees may take casual leave for urgent personal work."),
        (34, "Earned leave. Earned leave accrues for completed years of service."),
        (35, "Maternity leave. Women employees may avail maternity leave as per rules."),
        (36, "Leave encashment. Encashment is permitted subject to approval of the management."),
    ]
    return [Chunk(f"chunk_{i:03d}", t, "BLDE Revised HR Policy", p, p, "Leave Policy")
            for i, (p, t) in enumerate(texts, 1)]


class ScriptedLLM:
    """Returns queued responses in call order and records calls."""
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def chat(self, system, user, json_mode=False):
        self.calls.append(json_mode)
        return self.responses.pop(0)


def verdict(status, **kw):
    base = {"verification_status": status, "supported_claims": [], "unsupported_claims": [],
            "incorrect_claims": [], "missing_citations": [], "feedback_for_answerer": ""}
    base.update(kw)
    return json.dumps(base)


@pytest.fixture
def collection(tmp_path):
    col, _ = ensure_collection(make_chunks(), "hash1", fake_embed, tmp_path)
    return col


# ---------- document / chunking ----------
def test_pdf_missing_raises(tmp_path):
    with pytest.raises(DocumentNotFoundError):
        load_pages(tmp_path / "nope.pdf")


def test_printed_page_detection():
    n, text = detect_policy_page("Leave Policy\nSome text.\n33")
    assert n == 33 and "33" not in text.splitlines()[-1]
    assert detect_policy_page("Leave Policy\nNo number here.")[0] is None


def test_chunk_metadata_and_size():
    body = " ".join(f"Sentence number {i} describes a leave rule." for i in range(300))
    chunks = chunk_pages([PageText(1, 33, "LEAVE RULES\n" + body), PageText(2, None, "Next page text.")])
    assert len(chunks) > 2
    assert all(estimate_tokens(c.text) <= config.CHUNK_MAX_TOKENS for c in chunks)
    assert chunks[0].section == "LEAVE RULES" and chunks[0].policy_page == 33
    assert chunks[-1].policy_page is None and "working PDF p. 2" in chunks[-1].citation
    assert len({c.chunk_id for c in chunks}) == len(chunks)


# ---------- vector store / retrieval ----------
def test_collection_created_then_reused(tmp_path):
    chunks = make_chunks()
    col, rebuilt = ensure_collection(chunks, "h", fake_embed, tmp_path)
    assert rebuilt and col.count() == 4
    col, rebuilt = ensure_collection(chunks, "h", fake_embed, tmp_path)
    assert not rebuilt and col.count() == 4          # no duplicates
    col, rebuilt = ensure_collection(chunks, "changed", fake_embed, tmp_path)
    assert rebuilt and col.count() == 4              # document changed -> rebuilt
    col, rebuilt = ensure_collection(chunks, "changed", fake_embed, tmp_path, force=True)
    assert rebuilt


def test_retrieval_top3_with_page_metadata(collection):
    res = retrieve(collection, "maternity leave for women employees", fake_embed)
    assert len(res) == 3
    assert res[0]["metadata"]["pdf_page"] == 35
    assert res[0]["metadata"]["citation"] == "[BLDE Revised HR Policy, Leave Policy, p. 35]"


def test_empty_question_rejected(collection):
    with pytest.raises(ValueError):
        retrieve(collection, "   ", fake_embed)
    with pytest.raises(ValueError):
        Orchestrator(collection, fake_embed, ScriptedLLM([]), printer=lambda s: None).ask("")


# ---------- agents / orchestration ----------
def run(collection, responses, question="What is casual leave?"):
    llm = ScriptedLLM(responses)
    orch = Orchestrator(collection, fake_embed, llm, printer=lambda s: None)
    return orch.ask(question), llm


def test_pass_first_time(collection):
    ans = f"Casual leave is for urgent personal work. {CIT33}"
    # citation page depends on retrieval; patch answer after we know the top chunk
    res, llm = run(collection, [ans, verdict("PASS")])
    assert res.verified and res.revisions_used == 0 and len(llm.calls) == 2


def test_unsupported_claim_triggers_revision_then_pass(collection):
    bad = f"Casual leave is 20 days a year. {CIT33}"
    good = f"Casual leave is for urgent personal work. {CIT33}"
    res, _ = run(collection, [
        bad, verdict("NEEDS_REVISION", unsupported_claims=["20 days a year"],
                     feedback_for_answerer="Remove the 20 days claim."),
        good, verdict("PASS")])
    assert res.verified and res.revisions_used == 1 and "20 days" not in res.final_answer


def test_max_two_revisions_then_cautious_answer(collection):
    fail = verdict("NEEDS_REVISION", unsupported_claims=["x"], feedback_for_answerer="fix")
    a = f"Claim. {CIT33}"
    res, llm = run(collection, [a, fail, a, fail, a, fail])
    assert res.revisions_used == 2 and not res.verified
    assert len(llm.calls) == 6                      # 1 answer + 2 revisions + 3 checks
    assert "could NOT be fully verified" in res.final_answer


def test_abstention_passes_for_unanswerable(collection):
    q = "What is the annual performance bonus amount provided to employees?"
    res, _ = run(collection, [ABSTENTION, json.dumps({"answerable": False})], q)
    assert res.verified and ABSTENTION in res.final_answer


def test_checker_downgrades_inconsistent_pass(collection):
    chunks = retrieve(collection, "casual leave", fake_embed)
    llm = ScriptedLLM([verdict("PASS", unsupported_claims=["made up"])])
    r = CheckerAgent(llm).verify("q", chunks, f"Something. {CIT33}")
    assert r.verification_status == "NEEDS_REVISION"


def test_checker_flags_missing_and_invalid_citations(collection):
    chunks = retrieve(collection, "casual leave", fake_embed)
    r = CheckerAgent(ScriptedLLM([verdict("PASS")])).verify("q", chunks, "No citation here.")
    assert not r.passed and r.missing_citations
    r = CheckerAgent(ScriptedLLM([verdict("PASS")])).verify(
        "q", chunks, "Fact. [BLDE Revised HR Policy, Leave Policy, p. 99]")
    assert not r.passed


def test_checker_handles_malformed_json(collection):
    chunks = retrieve(collection, "casual leave", fake_embed)
    r = CheckerAgent(ScriptedLLM(["not json", "still not json"])).verify("q", chunks, "x")
    assert not r.passed


# ---------- LLM / config errors ----------
def test_missing_api_key(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "")
    with pytest.raises(ConfigError):
        GroqLLM()


def test_api_failure_becomes_friendly_error():
    import groq

    class Boom:
        class chat:
            class completions:
                @staticmethod
                def create(**kw):
                    raise groq.APIConnectionError(request=httpx.Request("POST", "http://x"))

    with pytest.raises(LLMError, match="internet"):
        GroqLLM(client=Boom(), model="m").chat("s", "u")

def test_wrong_abstention_is_rejected(collection):
    good = f"Casual leave is for urgent personal work. {CIT33}"
    res, _ = run(collection, [ABSTENTION, json.dumps({"answerable": True, "feedback": "Casual leave text exists."}),
                              good, verdict("PASS")])
    assert res.verified and res.revisions_used == 1
