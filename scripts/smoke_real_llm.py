"""Check classic and agentic RAG end to end against a real LLM.

Unit tests use scripted fakes, so they cannot tell whether a real model
follows the planner's JSON protocol, cites the right evidence, or stops in
time. This script ingests a corpus into a Chroma store and asks questions
whose answers are checked by keyword, by the file the answer cites, and, for
trap questions, by answers that must not appear. Two corpora are available:

- ``fictional`` (default): four short files with invented facts no model can
  know from pretraining. Fast; a temporary store is used.
- ``raglight``: RAGLight's own ``src/raglight``, ``docs``, and ``examples``,
  about a hundred files with many look-alike names. Expected values are read
  from the code at start-up, so the cases follow the code. The index is kept
  in ``.raglight-smoke/`` and later runs only reindex changed files.

    uv run --all-extras python scripts/smoke_real_llm.py \\
        --chat-model qwen3.5:4b --corpus raglight --repeat 3

It exits with status 1 when a case passes less often than ``--min-pass-rate``,
and 2 when the provider is unreachable.
"""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
import inspect
from pathlib import Path
import re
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
from raglight.models import (
    DEFAULT_IGNORED_DIRECTORIES,
    FolderSource,
    In,
    RAGResponse,
    RetrievalFilter,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STORE = PROJECT_ROOT / ".raglight-smoke"
IGNORED_DIRECTORIES = (*DEFAULT_IGNORED_DIRECTORIES, "defaultDb")

FICTIONAL_FILES = {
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

# Each inner tuple lists accepted spellings of one fact.
Expected = tuple[tuple[str, ...], ...]


@dataclass(frozen=True)
class Case:
    """One question and what a correct run must show.

    ``evidence_files`` are paths relative to the corpus root: an agentic
    answer must cite, and a classic answer must retrieve, at least one of
    them. ``forbidden`` facts must not appear (trap questions). ``scope``
    restricts retrieval to these files or directories; no source outside it
    may come back. ``cites`` requires an agentic answer to cite something.
    """

    name: str
    mode: str  # "classic", "classic-stream", or "agentic"
    question: str
    expected: Expected = ()
    evidence_files: tuple[str, ...] = ()
    forbidden: Expected = ()
    scope: tuple[str, ...] | None = None
    cites: bool = True


@dataclass(frozen=True)
class Corpus:
    name: str
    root: Path
    folders: tuple[str, ...]
    cases: tuple[Case, ...]


FICTIONAL_CASES = (
    Case(
        "classic: single fact",
        "classic",
        "Which port does the Orbis gateway listen on?",
        (("8443",),),
        evidence_files=("gateway.md",),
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
        evidence_files=("ledger.md", "teams.md"),
    ),
    Case(
        "agentic: scoped",
        "agentic",
        "Which database holds the Orbis audit logs?",
        (("vault_audit",),),
        evidence_files=("ledger.md",),
        scope=("gateway.md", "ledger.md", "teams.md"),
    ),
)

_NUMBER_WORDS = {
    1: "one",
    2: "two",
    3: "three",
    4: "four",
    5: "five",
    6: "six",
    7: "seven",
    8: "eight",
    9: "nine",
    10: "ten",
}


def number_spellings(value: int) -> tuple[str, ...]:
    """Spell an integer the ways a model may write it."""

    grouped = f"{value:,}"
    spellings = [str(value), grouped, f"{value:_}", grouped.replace(",", " ")]
    if value in _NUMBER_WORDS:
        spellings.append(_NUMBER_WORDS[value])
    return tuple(dict.fromkeys(spellings))


def raglight_corpus() -> Corpus:
    """Questions about RAGLight's own code, with answers read from that code."""

    from raglight.agentic.errors import AgentStepLimitError
    from raglight.agentic.planner import DEFAULT_MAX_CONTEXT_CHARS
    from raglight.models.history import DEFAULT_MAX_HISTORY_TURNS

    max_steps = (
        inspect.signature(AgenticPipeline.__init__).parameters["max_steps"].default
    )
    step_error_parent = AgentStepLimitError.__mro__[1].__name__
    context_chars = number_spellings(DEFAULT_MAX_CONTEXT_CHARS)
    context_question = (
        "What is the default value of max_context_chars for the agentic planner?"
    )
    cases = (
        Case(
            "classic: planner context budget",
            "classic",
            context_question,
            (context_chars,),
            evidence_files=(
                "src/raglight/agentic/planner.py",
                "src/raglight/agentic/pipeline.py",
                "docs/public-api.md",
                "docs/migration-v3-to-v4.md",
            ),
        ),
        Case(
            "classic: history window (stream)",
            "classic-stream",
            "By default, how many recent conversation turns does a session send "
            "to the LLM?",
            (number_spellings(DEFAULT_MAX_HISTORY_TURNS),),
        ),
        Case(
            "agentic: default max_steps",
            "agentic",
            "What is the default max_steps of AgenticPipeline?",
            (number_spellings(max_steps),),
            evidence_files=(
                "src/raglight/agentic/pipeline.py",
                "docs/public-api.md",
                "docs/migration-v3-to-v4.md",
            ),
        ),
        Case(
            "agentic: ingestion metadata",
            "agentic",
            "Which metadata fields does directory ingestion add to every chunk?",
            (("source",), ("chunk_index",), ("content_hash",)),
            evidence_files=("src/raglight/pipeline/ingestion.py", "docs/public-api.md"),
        ),
        Case(
            "agentic: hybrid fusion (multi-hop)",
            "agentic",
            "In hybrid search mode, how are the semantic and BM25 rankings merged, "
            "and which base class implements it for both Chroma and Qdrant?",
            (("reciprocal rank fusion", "rrf"), ("VectorStoreAdapter",)),
            evidence_files=("src/raglight/integrations/vectorstores/_base.py",),
        ),
        Case(
            "agentic: step limit error (multi-hop)",
            "agentic",
            "Which exception does AgenticPipeline raise when the agent runs out of "
            "steps, and which exception class does that one inherit from?",
            (("AgentStepLimitError",), (step_error_parent,)),
            evidence_files=(
                "src/raglight/agentic/errors.py",
                "docs/error-handling.md",
                "docs/public-api.md",
            ),
        ),
        Case(
            "agentic: removed v3 server (trap)",
            "agentic",
            "What is the default port of the RAGLight REST API server?",
            forbidden=(("8000",), ("8080",), ("5000",), ("8001",), ("3000",)),
            cites=False,
        ),
        Case(
            "agentic: scope holds (trap)",
            "agentic",
            context_question,
            forbidden=(context_chars,),
            scope=("examples",),
            cites=False,
        ),
    )
    return Corpus("raglight", PROJECT_ROOT, ("src/raglight", "docs", "examples"), cases)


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


def present_facts(answer: str, forbidden: Expected) -> list[str]:
    lowered = answer.lower()
    return [
        spelling
        for spellings in forbidden
        for spelling in spellings
        if spelling.lower() in lowered
    ]


def relative_source(document_source: object, root: Path) -> str:
    path = Path(str(document_source))
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def evaluate(
    case: Case,
    answer: str,
    response: RAGResponse | None,
    *,
    root: Path,
    allowed: set[str] | None,
    max_steps: int,
) -> tuple[list[str], int | None]:
    """Return the problems of one answer and the agent's step count."""

    problems: list[str] = []
    steps: int | None = None
    quoted = repr(answer[:300])
    if case.mode == "agentic" and response is not None:
        steps = int(response.metadata.get("steps", 0))
        if steps > max_steps:
            problems.append(f"used {steps} steps for a limit of {max_steps}")
        cited = list(response.metadata.get("cited_sources", []))
        if case.cites and not cited:
            problems.append(f"the answer cites no evidence: {quoted}")
        candidates = [response.sources[number - 1] for number in cited]
        kind = "cited"
    else:
        candidates = list(response.sources) if response is not None else []
        kind = "retrieved"

    missing = missing_facts(answer, case.expected)
    if missing:
        problems.append("missing " + ", ".join(missing) + f" in {quoted}")
    present = present_facts(answer, case.forbidden)
    if present:
        problems.append("states " + ", ".join(present) + f" in {quoted}")
    if case.evidence_files and response is not None:
        found = {
            relative_source(document.metadata.get("source"), root)
            for document in candidates
        }
        if not found & set(case.evidence_files):
            problems.append(
                f"no {kind} source from {', '.join(case.evidence_files)}; "
                f"got {', '.join(sorted(found)[:5]) or 'none'}"
            )
    if allowed is not None and response is not None:
        leaked = {
            str(document.metadata.get("source")) for document in response.sources
        } - allowed
        if leaked:
            problems.append(
                "out-of-scope sources "
                + ", ".join(sorted(relative_source(s, root) for s in leaked))
            )
    return problems, steps


def scope_files(root: Path, scope: Sequence[str]) -> set[str]:
    """Resolve scope entries to the ingested file paths they cover."""

    extensions = set(default_registries.document_processors.names)
    files: set[str] = set()
    for entry in scope:
        path = root / entry
        candidates = [path] if path.is_file() else path.rglob("*")
        for candidate in candidates:
            relative_parts = candidate.relative_to(root).parts
            if (
                candidate.is_file()
                and candidate.suffix.lower().removeprefix(".") in extensions
                and not set(relative_parts) & set(IGNORED_DIRECTORIES)
            ):
                files.add(str(candidate))
    return files


async def run_case(
    case: Case,
    *,
    classic: RAGPipeline,
    agentic: AgenticPipeline,
    root: Path,
    max_steps: int,
) -> Outcome:
    scope: RetrievalFilter | None = None
    allowed: set[str] | None = None
    if case.scope is not None:
        allowed = scope_files(root, case.scope)
        scope = In("source", sorted(allowed))

    started = perf_counter()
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
    except AgenticExecutionError as error:
        return Outcome(
            case.name,
            False,
            perf_counter() - started,
            [f"{type(error).__name__}: {error}"],
        )

    problems, steps = evaluate(
        case, answer, response, root=root, allowed=allowed, max_steps=max_steps
    )
    return Outcome(case.name, not problems, perf_counter() - started, problems, steps)


def _collection_name(corpus: str, embeddings: EmbeddingModel) -> str:
    model = str(getattr(embeddings, "model_name", type(embeddings).__name__))
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", model).strip("-")[:40] or "embeddings"
    return f"smoke-{corpus}-{slug}"


def run_suite(
    llm: LLM,
    embeddings: EmbeddingModel,
    *,
    corpus: str = "fictional",
    store_dir: Path | None = None,
    search_type: str = "hybrid",
    max_steps: int = 6,
    repeat: int = 1,
    cases: Sequence[Case] | None = None,
    log: Callable[[str], None] = print,
) -> Report:
    """Index the corpus, then run every case ``repeat`` times.

    Indexing keeps one collection per corpus and embedding model, replaces
    changed files, skips unchanged ones, and prunes deleted ones, so a
    persistent ``store_dir`` makes later runs start quickly.
    """

    with ExitStack() as stack:
        if corpus == "fictional":
            # A persistent index needs stable source paths to recognise
            # unchanged files, so the corpus then lives next to the index.
            if store_dir is None:
                root = Path(stack.enter_context(TemporaryDirectory())).resolve()
            else:
                root = (store_dir / "fictional-corpus").resolve()
                root.mkdir(parents=True, exist_ok=True)
            for name, text in FICTIONAL_FILES.items():
                (root / name).write_text(text, encoding="utf-8")
            selected = Corpus("fictional", root, (".",), FICTIONAL_CASES)
        elif corpus == "raglight":
            selected = raglight_corpus()
        else:
            raise ValueError(f"unknown corpus: {corpus}")
        if store_dir is None:
            store_dir = Path(stack.enter_context(TemporaryDirectory()))
        root = selected.root

        store = ChromaVectorStore(
            collection_name=_collection_name(selected.name, embeddings),
            embeddings_model=embeddings,
            persist_directory=str(store_dir),
            search_type=search_type,
        )
        classic = RAGPipeline(
            llm=llm,
            embeddings=embeddings,
            vector_store=store,
            document_processors=default_registries.document_processors,
        )
        started = perf_counter()
        ingestion = classic.ingest(
            [
                FolderSource(
                    path=(root / folder).resolve(),
                    ignored_directories=IGNORED_DIRECTORIES,
                )
                for folder in selected.folders
            ],
            replace_on=["source"],
            skip_unchanged=True,
            prune=True,
        )
        if ingestion.failures:
            first = ingestion.failures[0]
            raise RuntimeError(
                f"corpus ingestion failed ({ingestion.failed_count} files): "
                f"{Path(first.path).name}: {first.error}"
            )
        unchanged = sum(skip.reason == "unchanged" for skip in ingestion.skipped)
        if ingestion.processed_count + unchanged == 0:
            raise RuntimeError(f"corpus ingestion found no files under {root}")
        log(
            f"Corpus {selected.name}: indexed {ingestion.processed_count} files "
            f"({ingestion.indexed_count} chunks), {unchanged} unchanged, "
            f"{len(ingestion.pruned_sources)} pruned "
            f"in {perf_counter() - started:.1f}s"
        )
        agentic = AgenticPipeline(
            llm=llm,
            embeddings=embeddings,
            vector_store=store,
            max_steps=max_steps,
        )

        selected_cases = selected.cases if cases is None else tuple(cases)
        outcomes: list[Outcome] = []
        for run in range(1, repeat + 1):
            for case in selected_cases:
                outcome = asyncio.run(
                    run_case(
                        case,
                        classic=classic,
                        agentic=agentic,
                        root=root,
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
        "--corpus", choices=("fictional", "raglight"), default="fictional"
    )
    parser.add_argument(
        "--store-dir",
        type=Path,
        default=None,
        help=(
            "Where to keep the index. Defaults to a temporary directory for the "
            f"fictional corpus and {DEFAULT_STORE.name}/ for raglight."
        ),
    )
    parser.add_argument(
        "--search-type", choices=("semantic", "bm25", "hybrid"), default="hybrid"
    )
    parser.add_argument("--max-steps", type=int, default=6)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--min-pass-rate", type=float, default=1.0)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    store_dir = args.store_dir
    if store_dir is None and args.corpus == "raglight":
        store_dir = DEFAULT_STORE
    llm, embeddings = build_models(args)
    try:
        report = run_suite(
            llm,
            embeddings,
            corpus=args.corpus,
            store_dir=store_dir,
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
