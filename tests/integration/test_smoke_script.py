"""Offline checks of the real-LLM smoke script's harness."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

from raglight.models import Document, RAGResponse

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "smoke_real_llm.py"
spec = importlib.util.spec_from_file_location("smoke_real_llm", SCRIPT)
assert spec and spec.loader
smoke = importlib.util.module_from_spec(spec)
sys.modules["smoke_real_llm"] = smoke
spec.loader.exec_module(smoke)

ALL_FACTS = "Kestrel team, #kestrel-pager, port 8443, the 3rd, vault_audit"


class Embeddings:
    def embed_documents(self, texts):
        return [[1.0, float(len(text))] for text in texts]

    def embed_query(self, text):
        return [1.0, float(len(text))]


class CooperativeLLM:
    """Retrieve once, then answer with every corpus fact, citing all evidence."""

    def generate(self, input):
        memory = input.get("memory")
        if memory is None:
            return ALL_FACTS
        if not memory["evidence"]:
            return json.dumps(
                {
                    "type": "tool",
                    "tool_name": "retrieve",
                    "arguments": {"query": "Orbis"},
                }
            )
        cited = ", ".join(str(item["citation"]) for item in memory["evidence"])
        return json.dumps({"type": "final", "answer": f"{ALL_FACTS} [{cited}]"})

    def generate_streaming(self, input):
        yield from self.generate(input).split(" ")


class UnhelpfulLLM(CooperativeLLM):
    def generate(self, input):
        if input.get("memory") is None:
            return "I do not know."
        return json.dumps({"type": "final", "answer": "I do not know."})


class SmokeScriptTests(unittest.TestCase):
    def test_a_model_that_retrieves_cites_and_answers_passes_every_case(self):
        logs = []
        report = smoke.run_suite(CooperativeLLM(), Embeddings(), log=logs.append)

        self.assertEqual(
            {case.name: 1.0 for case in smoke.FICTIONAL_CASES}, report.pass_rates()
        )
        self.assertTrue(logs[0].startswith("Corpus fictional: indexed 4 files"))
        self.assertTrue(all(line.startswith("[1/1] PASS") for line in logs[1:]))

    def test_wrong_answers_and_missing_citations_fail_with_reasons(self):
        logs = []
        report = smoke.run_suite(
            UnhelpfulLLM(), Embeddings(), repeat=2, log=logs.append
        )

        self.assertEqual(
            {case.name: 0.0 for case in smoke.FICTIONAL_CASES}, report.pass_rates()
        )
        self.assertEqual(2 * len(smoke.FICTIONAL_CASES), len(report.outcomes))
        agentic = next(o for o in report.outcomes if o.case == "agentic: multi-hop")
        self.assertTrue(
            any(p.startswith("the answer cites no evidence") for p in agentic.problems)
        )
        self.assertTrue(any("missing kestrel" in p for p in agentic.problems))

    def test_spellings_of_a_fact_are_alternatives(self):
        expected = (("3rd", "third"), ("billing",))

        self.assertEqual([], smoke.missing_facts("The THIRD day, Billing", expected))
        self.assertEqual(["billing"], smoke.missing_facts("the 3rd day", expected))

    def test_a_persistent_store_only_reindexes_what_changed(self):
        with tempfile.TemporaryDirectory() as store:
            first, second = [], []
            smoke.run_suite(
                UnhelpfulLLM(),
                Embeddings(),
                store_dir=Path(store),
                cases=(),
                log=first.append,
            )
            smoke.run_suite(
                UnhelpfulLLM(),
                Embeddings(),
                store_dir=Path(store),
                cases=(),
                log=second.append,
            )

        self.assertIn("indexed 4 files", first[0])
        self.assertIn("indexed 0 files (0 chunks), 4 unchanged", second[0])


class EvaluationTests(unittest.TestCase):
    root = Path("/corpus")

    def response(self, *sources, cited=(), steps=2):
        return RAGResponse(
            answer="unused",
            trace_id="trace",
            sources=[Document(name, {"source": f"/corpus/{name}"}) for name in sources],
            metadata={"cited_sources": list(cited), "steps": steps},
        )

    def evaluate(self, case, answer, response, allowed=None):
        problems, _ = smoke.evaluate(
            case, answer, response, root=self.root, allowed=allowed, max_steps=6
        )
        return problems

    def test_an_agentic_answer_must_cite_one_of_the_evidence_files(self):
        case = smoke.Case("c", "agentic", "q", evidence_files=("docs/a.md",))
        response = self.response("docs/a.md", "src/b.py", cited=[2])

        self.assertEqual(
            ["no cited source from docs/a.md; got src/b.py"],
            self.evaluate(case, "answer", response),
        )
        self.assertEqual(
            [], self.evaluate(case, "answer", self.response("docs/a.md", cited=[1]))
        )

    def test_a_classic_answer_must_retrieve_one_of_the_evidence_files(self):
        case = smoke.Case("c", "classic", "q", evidence_files=("docs/a.md",))

        self.assertEqual([], self.evaluate(case, "x", self.response("x", "docs/a.md")))
        self.assertTrue(self.evaluate(case, "x", self.response("src/b.py")))

    def test_trap_answers_and_out_of_scope_sources_fail(self):
        case = smoke.Case(
            "c", "agentic", "q", forbidden=(("8000",),), scope=("docs",), cites=False
        )
        problems = self.evaluate(
            case,
            "It listens on 8000.",
            self.response("docs/a.md", "src/b.py"),
            allowed={"/corpus/docs/a.md"},
        )

        self.assertEqual(
            ["states 8000 in 'It listens on 8000.'", "out-of-scope sources src/b.py"],
            problems,
        )

    def test_numbers_are_accepted_in_common_spellings(self):
        self.assertEqual(
            ("24000", "24,000", "24_000", "24 000"), smoke.number_spellings(24000)
        )
        self.assertEqual(("6", "six"), smoke.number_spellings(6))


class RaglightCorpusTests(unittest.TestCase):
    def test_cases_follow_the_code_and_point_at_existing_files(self):
        from raglight.agentic.planner import DEFAULT_MAX_CONTEXT_CHARS

        corpus = smoke.raglight_corpus()

        for folder in corpus.folders:
            self.assertTrue((corpus.root / folder).is_dir(), folder)
        for case in corpus.cases:
            with self.subTest(case=case.name):
                self.assertTrue(case.expected or case.forbidden)
                for path in case.evidence_files:
                    self.assertTrue((corpus.root / path).is_file(), path)
                    self.assertTrue(
                        any(path.startswith(folder) for folder in corpus.folders)
                    )
                if case.scope is not None:
                    self.assertTrue(smoke.scope_files(corpus.root, case.scope))
        budget = next(c for c in corpus.cases if "context budget" in c.name)
        self.assertIn(str(DEFAULT_MAX_CONTEXT_CHARS), budget.expected[0])

    def test_scoped_trap_files_never_mention_the_answer(self):
        from raglight.agentic.planner import DEFAULT_MAX_CONTEXT_CHARS

        corpus = smoke.raglight_corpus()
        trap = next(c for c in corpus.cases if c.scope is not None)
        for path in smoke.scope_files(corpus.root, trap.scope):
            text = Path(path).read_text(encoding="utf-8")
            self.assertNotIn("max_context_chars", text, path)
            self.assertNotIn(str(DEFAULT_MAX_CONTEXT_CHARS), text, path)


if __name__ == "__main__":
    unittest.main()
