# Testing strategy

RAGLight uses test-driven development for behavior changes. Tests document
observable contracts and protect refactoring; they should not merely reproduce
the implementation.

## Red, green, refactor

1. Write a test for one behavior.
2. Run it and confirm it fails for the intended reason.
3. Add the smallest implementation that makes it pass.
4. Improve names and structure while the test remains green.
5. Add the next behavior as another failing example.

For a bug, first reproduce the bug in a regression test. A test that already
passes before the fix does not prove the regression.

## Test pyramid

### Unit tests

Required for every behavior change. Unit tests isolate one unit, are fast, and
replace external clients with fakes or mocks. Examples include response-model
validation, registry behavior, configuration validation, and session history.

### Contract tests

Required for every implementation of an extension contract. A shared suite
must exercise the same behavior for every LLM, embeddings implementation, and
vector store. Provider-specific tests supplement rather than replace the shared
contract.

### Integration tests

Required when behavior crosses component boundaries. Prefer an in-memory or
fake implementation. Examples include pipeline plus fake LLM and vector store,
or ingestion plus an in-memory store.

### End-to-end tests

Required for new or changed critical public workflows. Exercise only public
entry points. Representative workflows are:

- ingest documents, retrieve context, and generate a structured response;
- retrieve equally relevant documents under two scopes and prove isolation;
- create two sessions and prove their histories are isolated;
- select an agent tool, observe its result, and produce a bounded final answer;
- upload, ingest, stream an answer, and inspect sources through the server;
- later, complete the same workflow through the dedicated frontend.

End-to-end does not mean live cloud access. Default E2E tests use deterministic
fakes and an in-process HTTP client. Live-provider smoke tests are opt-in and
must be labeled, documented, and excluded from required offline CI.

### Live-model smoke test

Fakes cannot show whether a real model follows the planner's JSON protocol,
cites its evidence, or stops within `max_steps`. `scripts/smoke_real_llm.py`
ingests a small fictional corpus into a temporary Chroma store and checks, by
keyword, classic `agenerate` and `astream` answers, a multi-hop agentic
question, and a scoped agentic question whose sources must stay in scope:

```bash
make smoke-real-llm SMOKE_ARGS="--chat-model llama3.1:8b --repeat 3"
# any OpenAI-compatible endpoint:
make smoke-real-llm SMOKE_ARGS="--provider openai --chat-model gpt-4.1-mini \
    --embedding-model text-embedding-3-small"
```

`--corpus raglight` asks eight questions about RAGLight's own `src/raglight`,
`docs`, and `examples` instead: about a hundred files with look-alike names,
multi-hop questions, a question about the removed v3 server whose remembered
answer must not appear, and a question scoped to `examples/` that must not leak
an answer from elsewhere. Expected values are read from the code at start-up,
and an agentic answer must cite the file that holds the fact. Its index is kept
in `.raglight-smoke/`, so later runs only reindex changed files:

```bash
make smoke-real-llm SMOKE_ARGS="--chat-model qwen3.5:4b --corpus raglight"
```

It prints a pass rate per case and exits with status 1 when a case falls below
`--min-pass-rate` (default 1.0), or 2 when the provider is unreachable. It is
never part of `make check`. Its harness is covered offline by
`tests/integration/test_smoke_script.py`.

## Choosing coverage

| Change | Unit | Contract | Integration | E2E |
| --- | --- | --- | --- | --- |
| Pure internal refactor | existing | if contract touched | if boundary touched | no |
| New provider | yes | required | registration/loading | optional live smoke |
| Pipeline behavior | required | as applicable | required | public workflow |
| HTTP endpoint | validation | no | application mapping | required |
| Bug fix | regression | if contract bug | if cross-component | if public regression |
| Documentation only | not applicable | no | no | no |

## Test quality

- Name tests after behavior and outcome.
- Assert public outputs or state, not private call order, unless interaction is
  the contract.
- Keep one reason to fail per test.
- Avoid shared mutable state and order dependence.
- Test errors and boundary cases, not only happy paths.
- Do not weaken an assertion to make an implementation pass.

Coverage is a diagnostic, not a substitute for behavioral tests. CI may enforce
changed-code coverage once a trustworthy baseline exists; it must not reward
tests that execute code without meaningful assertions.

Security-sensitive retrieval tests must include the negative property: a
document outside the supplied scope is absent even when it is equally or more
relevant. Every built-in semantic store runs the same filter scenarios, and
`MatchNone` tests assert that no backend search was issued.
