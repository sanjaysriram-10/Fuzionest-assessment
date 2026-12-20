# HR Policy Assistant – Multi-Agent RAG System

## 1. Project overview
A command-line assistant that answers employee questions about the **Leave Policy of BLDE (Deemed to be University)** using Retrieval-Augmented Generation (RAG) and **two cooperating LLM agents**: one answers, one fact-checks. Everything is plain Python – no LangChain or agent framework – so each step can be explained.

## 2. Problem statement
LLMs answer fluently but can invent policy details (leave days, eligibility rules). In HR, a wrong answer has real consequences. The system must answer *only* from the policy text, cite pages, and say "not available" when the document is silent.

## 3. Objectives
- Retrieve the 3 most relevant policy chunks for any question.
- Generate an answer grounded only in those chunks, with page citations.
- Have an independent verifier check every claim against the same chunks.
- Revise (max 2 rounds) until verified; never label an unverified answer as verified.
- Abstain clearly when the document has no answer.

## 4. Technology stack
| Component | Technology |
|---|---|
| Language | Python 3.12 |
| PDF processing | pypdf |
| Embeddings | sentence-transformers, `all-MiniLM-L6-v2` |
| Vector DB | ChromaDB (persistent, cosine similarity) |
| LLM | Groq API (model set in `.env`) |
| Config | python-dotenv |
| Interface | CLI |

## 5. System architecture
```
PDF -> page text (pypdf) -> clean -> sentence-aware chunks (+page/section metadata)
    -> MiniLM embeddings -> ChromaDB (database/)
Question -> embed -> top-3 chunks (retrieved ONCE)
    -> Agent 1 answers with citations
    -> Agent 2 verifies every claim against the same 3 chunks
         PASS -> final answer
         NEEDS_REVISION -> feedback -> Agent 1 revises -> Agent 2 re-checks (max 2 rounds)
    -> final answer + sources + full agent conversation printed
```

## 6. The two agents
**Agent 1 – Answering Agent (`src/answerer_agent.py`)** receives the question and the three chunks, and must answer only from them, copying the citation string of the supporting chunk (e.g. `[BLDE Revised HR Policy, Leave Policy, p. 34]`). If the chunks lack the answer it replies with a fixed abstention sentence.

**Agent 2 – Verification Agent (`src/checker_agent.py`)** splits the answer into claims, checks each against the chunks (numbers and eligibility conditions included), checks citations, and returns JSON: `verification_status` (PASS / NEEDS_REVISION), `supported_claims`, `unsupported_claims`, `incorrect_claims`, `missing_citations`, `feedback_for_answerer`. Safeguards in code: a PASS is downgraded if any problem list is non-empty, and citations are also checked **deterministically** (they must exactly match a retrieved chunk's citation).

## 7. Ingestion and chunking
`document_loader.py` extracts text per page, cleans whitespace, and detects the **printed page number** from a number-only line at the top/bottom of the page. If it cannot be detected reliably, the working-PDF page is used and labelled `working PDF p. N` – a printed page is never invented. `chunking.py` detects headings (ALL-CAPS, numbered, or short lines ending in `:`), splits into sentences, and packs them into ~500-token chunks (max ~600) with ~75 tokens of sentence overlap. Tokens are estimated (~1.3 × words). Each chunk stores `source_document, pdf_page, policy_page, section, chunk_id` (+ a ready-made citation). Chunking is per page so every chunk has exactly one page number.

## 8. Embeddings and vector database
Chunks are embedded with `all-MiniLM-L6-v2` (normalised) and stored in a persistent ChromaDB collection in `database/`. The collection stores the PDF's SHA-256 hash: on restart the existing collection is **reused** (no duplicates); if the PDF changed, or you choose menu option 3, it is **rebuilt**.

## 9. Verification and revision
Retrieval happens once. Both agents always see the same chunks. After each failed check, Agent 1 receives the verifier's feedback and rewrites its answer. After 2 revision rounds, if still failing, the final output starts with a WARNING and lists unresolved issues.

## 10. Folder structure
```
Fuzionest-Policy-Assistant/
├── documents/hr_policy.pdf      (you provide – see below)
├── database/                    (ChromaDB files, auto-created)
├── scripts/extract_leave_pages.py
├── src/ config, document_loader, chunking, embeddings, vector_store,
│        retriever, llm, answerer_agent, checker_agent, orchestrator
├── tests/test_pipeline.py
├── main.py  requirements.txt  .env  .env.example  .gitignore  README.md
```

## 11. Installation (Windows + VS Code)
```powershell
cd Fuzionest-Policy-Assistant
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1        # if blocked: Set-ExecutionPolicy -Scope Process Bypass
pip install -r requirements.txt
```
(Use your existing environment instead if you prefer; just run `pip install -r requirements.txt`.)

**Prepare the PDF.** Download the full policy from  
https://bldedu.ac.in/wp-content/uploads/2020/12/BLDEDU-Revised-HR-Policy-2020.pdf then:
```powershell
python scripts/extract_leave_pages.py "C:\path\to\BLDEDU-Revised-HR-Policy-2020.pdf"
```
This finds the physical pages whose printed numbers are 33–36 and writes `documents/hr_policy.pdf`, printing the physical→printed mapping. If footers are not detectable, pass physical pages explicitly: `--pdf-start N --pdf-end N+3`. Open the result and confirm it starts with "LEAVE POLICY".

## 12. Environment variables
Edit `.env` (never commit it):
```
GROQ_API_KEY=<your key from https://console.groq.com>
GROQ_MODEL=<a model listed at https://console.groq.com/docs/models>
```
The key is never printed. Missing values give a clear error before any API call.

## 13. Running
```powershell
python main.py          # interactive menu
python -m pytest -q     # offline tests (mocked LLM, no API credits)
```
First run downloads the embedding model (~90 MB) and builds the database.

## 14. Demonstration questions
Verify these against `documents/hr_policy.pdf` before recording. In the published PDF the relevant text is on printed pages 33–36 as follows:
1. **Purpose/applicability** – *"What is the purpose of the leave policy and who does it apply to?"* Objective and Applicability are in section 1–2 on p. 33 (permanent and probation teaching/non-teaching staff and contract faculty; excludes part-time employees and consultants).
2. **Specific leave condition** – *"How many days of casual leave can an employee take at a time, and can it be combined with other leave?"* Casual-leave rules are on p. 34 (not more than five days at a time; cannot be combined with other leave; can be combined with Special Casual Leave). Alternative: *"What are the eligibility conditions for study leave?"* (p. 35–36).
3. **Unanswerable** – *"What is the annual performance bonus amount provided to employees?"* Expected: the system states the information is not available in the provided document.

Note: maternity leave rules are on printed pp. 37–38, **outside** the four-page working document, so the system should abstain on detailed maternity questions.

## 15. Sample terminal output (format only)
The text below shows the layout; real output is generated live and varies by model.
```
==================================================
USER QUESTION
==================================================
<your question>
==================================================
RETRIEVED DOCUMENT CONTEXT
==================================================
[Retrieved chunk 1] p. 34 | section: ... | id: chunk_00X | distance: 0.xxx
...
==================================================
AGENT 1 – INITIAL ANSWER
==================================================
...
==================================================
AGENT 2 – VERIFICATION
==================================================
Status: PASS | NEEDS_REVISION
==================================================
FINAL ANSWER
==================================================
==================================================
SOURCES
==================================================
```

## 16. Limitations and future work
- Only four pages are indexed; questions about other policy sections get an abstention.
- The verifier is itself an LLM; it can err. Deterministic citation checks reduce, but do not remove, this risk.
- Token counts are estimated, not measured with the model tokenizer.
- Tables in PDFs (e.g. the entitlement table) may extract imperfectly; the policy itself contains some internal inconsistencies (e.g. different casual-leave limits), which the assistant reports as written.
- Future: multi-document support, hybrid keyword + vector search, reranking, evaluation set, web UI.

## 17. Source and attribution
BLDE (Deemed to be University) – *Revised HR Policy 2020*, Leave and Attendance Policy (printed pp. 33–42; this project uses pp. 33–36).  
https://bldedu.ac.in/wp-content/uploads/2020/12/BLDEDU-Revised-HR-Policy-2020.pdf  
The document belongs to its publisher and is used here for educational/assessment purposes.
