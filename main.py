"""CLI entry point for the HR Policy Assistant."""
from __future__ import annotations

import sys

from src import config
from src.config import ConfigError, DocumentNotFoundError
from src.llm import GroqLLM, LLMError

BANNER = "=" * 50


def _setup_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def load_collection(force: bool = False):
    from src.embeddings import embed_texts
    from src.vector_store import ingest
    print("Loading embedding model and vector database (first run downloads the model)...")
    collection, rebuilt = ingest(embed_texts, force=force)
    print(f"Vector database {'(re)built' if rebuilt else 'loaded from disk'}: "
          f"{collection.count()} chunks.")
    return collection


def ask_question(collection) -> None:
    from src.embeddings import embed_texts
    from src.orchestrator import Orchestrator
    question = input("\nEnter your policy question: ").strip()
    if not question:
        print("Please enter a question.")
        return
    Orchestrator(collection, embed_texts, GroqLLM()).ask(question)


def system_info(collection) -> None:
    import platform
    print(f"\nPython: {platform.python_version()}")
    print(f"Document: {config.PDF_PATH} ({'found' if config.PDF_PATH.exists() else 'MISSING'})")
    print(f"Embedding model: {config.EMBEDDING_MODEL}")
    print(f"Vector DB: {config.DB_DIR} (chunks: {collection.count() if collection else 'not loaded yet'})")
    try:
        _, model = config.get_groq_settings()
        print(f"LLM: Groq, model '{model}', API key configured")
    except ConfigError as e:
        print(f"LLM: not configured - {e}")
    print(f"Top-k retrieval: {config.TOP_K} | Max revision rounds: {config.MAX_REVISIONS}")


def main() -> None:
    _setup_console()
    collection = None
    while True:
        print(f"\n{BANNER}\nHR POLICY ASSISTANT\nMulti-Agent RAG System\n{BANNER}")
        print("1. Ask a policy question\n2. View system information\n"
              "3. Rebuild the vector database\n4. Exit")
        choice = input("Choose an option (1-4): ").strip()
        try:
            if choice == "1":
                if collection is None:
                    collection = load_collection()
                ask_question(collection)
            elif choice == "2":
                system_info(collection)
            elif choice == "3":
                collection = load_collection(force=True)
            elif choice == "4":
                print("Goodbye.")
                return
            else:
                print("Invalid option. Enter 1, 2, 3 or 4.")
        except (DocumentNotFoundError, ConfigError, LLMError, ValueError) as e:
            print(f"\nError: {e}")
        except KeyboardInterrupt:
            print("\nCancelled.")


if __name__ == "__main__":
    main()
