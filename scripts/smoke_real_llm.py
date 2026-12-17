"""Check classic and agentic RAG end to end against a real LLM.

Unit tests use scripted fakes, so they cannot tell whether a real model
follows the planner's JSON protocol, cites its evidence, or stops in time.
This script ingests a small fictional corpus (facts no model can know from
pretraining) into a temporary Chroma store and asks questions whose answers
are checked by keyword. Run it before a release, and with ``--repeat`` to
measure how reliable a small local model is:

    uv run --all-extras python scripts/smoke_real_llm.py \\
        --chat-model llama3.1:8b --embedding-model nomic-embed-text --repeat 3

It exits with status 1 when a case passes less often than ``--min-pass-rate``.
"""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

from raglight import RAGPipeline
from raglight.agentic import AgenticPipeline
from raglight.agentic.errors import AgenticExecutionError
from raglight.contracts import LLM, EmbeddingModel
from raglight.integrations import default_registries
from raglight.integrations.chroma import ChromaVectorStore
from raglight.models import FolderSource, In, RAGResponse, RetrievalFilter

CORPUS = {
    "gateway.md": (
        "# Orbis gateway\n\n"
        "The Orbis gateway listens on port 8443 and terminates TLS. "
        "It forwards every request to the Quillon ledger service.\n"
    ),
    "ledger.md": (
        "# Quillon ledger service\n\n"
        "The Quillon ledger service stores the Orbis audit logs in a Postgres "
        "database named vault_audit. Quillon is maintained by the Kestrel team.\n"
    ),
    "teams.md": (
        "# Team directory\n\n"
        "The Kestrel team is reachable on call through the #kestrel-pager "
        "channel. The Billing team answers in #billing-help.\n"
    ),
    "billing.md": (
        "# Billing\n\n"
        "Orbis invoices are generated on the 3rd business day of each month "
        "by the Billing team.\n"
    ),
}

# Each inner tuple lists accepted spellings of one required fact.
Expected = tuple[tuple[str, ...], ...]


@dataclass(frozen=True)
class Case:
    name: str
    mode: str  # "classic", "classic-stream", or "agentic"
    question: str
    expected: Expected
    scope_files: tuple[str, ...] | None = None


CASES = (
    Case(
        "classic: single fact",
        "classic",
        "Which port does the Orbis gateway listen on?",
        (("8443",),),
    ),
    Case(
        "classic: async stream",
        "classic-stream",
        "When are Orbis invoices generated?",
        (("3rd", "third"),),
    ),
    Case(
        "agentic: multi-hop",
        "agentic",
        "Which team maintains the service that stores the Orbis audit logs, "
        "and which channel reaches that team on call?",
        (("kestrel",), ("kestrel-pager",)),
    ),
    Case(
        "agentic: scoped",
        "agentic",
        "Which database holds the Orbis audit logs?",
        (("vault_audit",),),
        scope_files=("gateway.md", "ledger.md", "teams.md"),
    ),
)


@dataclass
class Outcome:
    case: str
    passed: bool
    seconds: float
    problems: list[str] = field(default_factory=list)
    steps: int | None = None


@dataclass
class Report:
    outcomes: list[Outcome]

    def pass_rates(self) -> dict[str, float]:
        rates: dict[str, float] = {}
        for name in dict.fromkeys(outcome.case for outcome in self.outcomes):
            runs = [outcome for outcome in self.outcomes if outcome.case == name]
            rates[name] = sum(outcome.passed for outcome in runs) / len(runs)
        return rates


def missing_facts(answer: str, expected: Expected) -> list[str]:
    lowered = answer.lower()
    return [
        " / ".join(spellings)
        for spellings in expected
        if not any(spelling.lower() in lowered for spelling in spellings)
    ]


def write_corpus(directory: Path) -> None:
    for name, text in CORPUS.items():
        (directory / name).write_text(text, encoding="utf-8")


async def run_case(
    case: Case,
    *,
    classic: RAGPipeline,
    agentic: AgenticPipeline,
    corpus: Path,
    max_steps: int,
) -> Outcome:
    scope: RetrievalFilter | None = None
    allowed: set[str] | None = None
    if case.scope_files is not None:
        allowed = {str(corpus / name) for name in case.scope_files}
        scope = In("source", sorted(allowed))

    started = perf_counter()
    problems: list[str] = []
    steps: int | None = None
    response: RAGResponse | None = None
    try:
        if case.mode == "classic":
            response = await classic.agenerate(case.question, retrieval_filter=scope)
            answer = response.answer
        elif case.mode == "classic-stream":
            chunks = [
                chunk
                async for chunk in classic.astream(
                    case.question, retrieval_filter=scope
                )
            ]
            answer = "".join(chunks)
        else:
            response = await agentic.agenerate(case.question, retrieval_filter=scope)
            answer = response.answer
            steps = int(response.metadata.get("steps", 0))
            if not response.metadata.get("cited_sources"):
                problems.append(f"the answer cites no evidence: {answer[:300]!r}")
            if steps > max_steps:
                problems.append(f"used {steps} steps for a limit of {max_steps}")
    except AgenticExecutionError as error:
        return Outcome(
            case.name,
            False,
            perf_counter() - started,
            [f"{type(error).__name__}: {error}"],
        )

    missing = missing_facts(answer, case.expected)
    if missing:
        problems.append("missing " + ", ".join(missing) + f" in {answer[:200]!r}")
    if allowed is not None and response is not None:
        leaked = {
            str(source.metadata.get("source")) for source in response.sources
        } - allowed
        if leaked:
            problems.append("out-of-scope sources " + ", ".join(sorted(leaked)))
    return Outcome(case.name, not problems, perf_counter() - started, problems, steps)


def run_suite(
    llm: LLM,
    embeddings: EmbeddingModel,
    *,
    search_type: str = "hybrid",
    max_steps: int = 6,
    repeat: int = 1,
    cases: Sequence[Case] = CASES,
    log: Callable[[str], None] = print,
) -> Report:
    """Ingest the corpus once, then run every case ``repeat`` times."""

    with TemporaryDirectory() as directory:
        root = Path(directory)
        corpus = root / "corpus"
        corpus.mkdir()
        write_corpus(corpus)
        store = ChromaVectorStore(
            collection_name="raglight-smoke",
            embeddings_model=embeddings,
            persist_directory=str(root / "store"),
            search_type=search_type,
        )
        classic = RAGPipeline(
            llm=llm,
            embeddings=embeddings,
            vector_store=store,
            document_processors=default_registries.document_processors,
        )
        ingestion = classic.ingest([FolderSource(path=corpus)], replace_on=["source"])
        if ingestion.failures:
            first = ingestion.failures[0]
            raise RuntimeError(
                f"corpus ingestion failed ({ingestion.failed_count} files): "
                f"{Path(first.path).name}: {first.error}"
            )
        if ingestion.processed_count != len(CORPUS):
            raise RuntimeError(f"corpus ingestion failed: {ingestion.to_dict()}")
        agentic = AgenticPipeline(
            llm=llm,
            embeddings=embeddings,
            vector_store=store,
            max_steps=max_steps,
        )

        outcomes: list[Outcome] = []
        for run in range(1, repeat + 1):
            for case in cases:
                outcome = asyncio.run(
                    run_case(
                        case,
                        classic=classic,
                        agentic=agentic,
                        corpus=corpus,
                        max_steps=max_steps,
                    )
                )
                outcomes.append(outcome)
                status = "PASS" if outcome.passed else "FAIL"
                steps = "" if outcome.steps is None else f", {outcome.steps} steps"
                log(
                    f"[{run}/{repeat}] {status} {case.name} "
                    f"({outcome.seconds:.1f}s{steps})"
                )
                for problem in outcome.problems:
                    log(f"      - {problem}")
        return Report(outcomes)


def build_models(args: argparse.Namespace) -> tuple[LLM, EmbeddingModel]:
    if args.provider == "ollama":
        from raglight.integrations.ollama import OllamaEmbeddings, OllamaLLM

        options: Mapping[str, Any] = {"num_ctx": args.num_ctx}
        return (
            OllamaLLM(
                model_name=args.chat_model,
                api_base=args.api_base,
                options=dict(options),
                preload_model=False,
            ),
            OllamaEmbeddings(model_name=args.embedding_model, api_base=args.api_base),
        )
    from raglight.integrations.openai import OpenAIEmbeddings, OpenAILLM

    return (
        OpenAILLM(model_name=args.chat_model, api_base=args.api_base),
        OpenAIEmbeddings(model_name=args.embedding_model, api_base=args.api_base),
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check RAGLight classic and agentic RAG against a real LLM."
    )
    parser.add_argument("--provider", choices=("ollama", "openai"), default="ollama")
    parser.add_argument("--chat-model", default="llama3.1:8b")
    parser.add_argument("--embedding-model", default="nomic-embed-text")
    parser.add_argument(
        "--api-base",
        default=None,
        help="Provider URL; defaults to the integration's own default.",
    )
    parser.add_argument("--num-ctx", type=int, default=16384, help="Ollama only.")
    parser.add_argument(
        "--search-type", choices=("semantic", "bm25", "hybrid"), default="hybrid"
    )
    parser.add_argument("--max-steps", type=int, default=6)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--min-pass-rate", type=float, default=1.0)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    llm, embeddings = build_models(args)
    try:
        report = run_suite(
            llm,
            embeddings,
            search_type=args.search_type,
            max_steps=args.max_steps,
            repeat=args.repeat,
        )
    except Exception as error:  # noqa: BLE001 - a CLI reports, not raises
        print(f"Smoke run aborted: {type(error).__name__}: {error}", file=sys.stderr)
        print(
            "Check that the provider is reachable and both models are available.",
            file=sys.stderr,
        )
        return 2

    print("\nPass rate per case:")
    failing = False
    for name, rate in report.pass_rates().items():
        flag = "" if rate >= args.min_pass_rate else "  <- below --min-pass-rate"
        failing |= rate < args.min_pass_rate
        print(f"  {rate:6.0%}  {name}{flag}")
    return 1 if failing else 0


if __name__ == "__main__":
    sys.exit(main())
