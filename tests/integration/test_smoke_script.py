"""Offline checks of the real-LLM smoke script's harness."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import unittest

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
    """Retrieve once, then answer with every corpus fact and a citation."""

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
        return json.dumps({"type": "final", "answer": ALL_FACTS + " [1]"})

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

        self.assertEqual({case.name: 1.0 for case in smoke.CASES}, report.pass_rates())
        self.assertTrue(all(line.startswith("[1/1] PASS") for line in logs))

    def test_wrong_answers_and_missing_citations_fail_with_reasons(self):
        logs = []
        report = smoke.run_suite(
            UnhelpfulLLM(), Embeddings(), repeat=2, log=logs.append
        )

        self.assertEqual({case.name: 0.0 for case in smoke.CASES}, report.pass_rates())
        self.assertEqual(2 * len(smoke.CASES), len(report.outcomes))
        agentic = next(o for o in report.outcomes if o.case == "agentic: multi-hop")
        self.assertTrue(
            any(p.startswith("the answer cites no evidence") for p in agentic.problems)
        )
        self.assertTrue(any("missing kestrel" in p for p in agentic.problems))

    def test_spellings_of_a_fact_are_alternatives(self):
        expected = (("3rd", "third"), ("billing",))

        self.assertEqual([], smoke.missing_facts("The THIRD day, Billing", expected))
        self.assertEqual(["billing"], smoke.missing_facts("the 3rd day", expected))


if __name__ == "__main__":
    unittest.main()
