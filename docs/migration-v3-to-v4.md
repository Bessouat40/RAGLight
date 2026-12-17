# Migrating from RAGLight v3 to v4

RAGLight v4 intentionally replaces the overlapping v3 construction APIs with
one pipeline API. Implemented replacements are executable today; later
capabilities are labeled as planned.

## Construction

### Replace `Builder` with component injection

v3:

```python
from raglight.rag.builder import Builder

pipeline = (
    Builder()
    .with_embeddings("openai", model_name="text-embedding-3-small")
    .with_vector_store("qdrant", collection_name="docs")
    .with_llm("openai", model_name="gpt-4.1-mini")
    .build_rag(k=5)
)
```

v4:

```python
from raglight import PipelineConfig, RAGPipeline
from raglight.integrations.openai import OpenAIEmbeddings, OpenAILLM
from raglight.integrations.qdrant import QdrantVectorStore

embeddings = OpenAIEmbeddings(model_name="text-embedding-3-small")
pipeline = RAGPipeline(
    llm=OpenAILLM(model_name="gpt-4.1-mini"),
    embeddings=embeddings,
    vector_store=QdrantVectorStore(
        collection_name="docs",
        embeddings_model=embeddings,
    ),
    config=PipelineConfig(top_k=5),
)
```

The v4 pipeline receives ready component instances. Selecting and configuring
provider SDKs is not pipeline behavior.

### Replace implementation inheritance with structural contracts

Custom v3 components commonly inherited from an abstract base class. In v4,
implement the matching protocol methods directly:

```python
from raglight.contracts import LLM


class MyLLM:
    def generate(self, input: dict) -> str:
        return "custom answer"

    def generate_streaming(self, input: dict):
        yield self.generate(input)


custom_llm: LLM = MyLLM()
```

The annotation is optional and no registration or inheritance is required.
The legacy ABCs were removed. See the [complete custom-component
example](../examples/extending/custom_components.py) for
LLM, embeddings, vector-store, reranker, and document-processor contracts.

Custom vector stores implement the v4 scoped-retrieval keyword even when they
do not support filtering yet:

```python
from raglight.models import Document, RetrievalFilter


class MyVectorStore:
    def similarity_search(
        self,
        question: str,
        k: int = 5,
        *,
        retrieval_filter: RetrievalFilter | None = None,
    ) -> list[Document]:
        if retrieval_filter is not None:
            raise NotImplementedError("scoped retrieval is not supported")
        return []
```

Unrestricted pipeline calls remain compatible with older structural adapters
because RAGLight omits the keyword when its value is `None`. Supplying a scope
to an older adapter fails instead of silently searching every document.

### Replace the two-config constructor

v3:

```python
pipeline = RAGPipeline(rag_config, vector_store_config)
```

v4 applications either inject components, as above, or use the explicit
serializable registry path:

```python
from raglight import PipelineConfig, RAGPipeline
from raglight.integrations import default_registries

pipeline = RAGPipeline.from_config(
    PipelineConfig.from_file("raglight.toml"),
    registries=default_registries,
)
```

Unlike v3 settings and builder branches, each configured component has a
registry name and provider-owned options. Custom factories may register a name,
but custom component instances should normally be injected directly.

`RAGConfig`, `VectorStoreConfig`, and `AgenticRAGConfig` are not carried into
the standard v4 API as separate overlapping configuration objects.

## Agentic pipelines

Standard RAG and agentic execution have separate v4 entry points. Do not turn a
standard pipeline into an agent with a mode flag.

v3:

```python
from raglight.rag.simple_agentic_rag_api import AgenticRAGPipeline

agent = AgenticRAGPipeline(agentic_config, vector_store_config)
```

v4:

```python
from raglight.agentic import AgenticPipeline

agent = AgenticPipeline(
    llm=my_llm,
    embeddings=my_embeddings,
    vector_store=my_vector_store,
    tools=my_tools,
    max_steps=4,
)
```

`AgenticPipeline` reuses the v4 component contracts and `RAGResponse`, but it
does not inherit from `RAGPipeline`. Retrieval is a built-in agent tool;
optional reranking runs inside that tool. Custom tools implement `AgentTool`,
and callers can replace the default LLM planner by injecting any structural
`Agent` implementation. Agent decisions are bounded by `max_steps`, which
defaults to 6. The default planner keeps its working memory within
`max_context_chars` (24,000 by default). Classic and agentic sessions send
only their last `max_history_turns` turns (10 by default) to the LLM; pass
`max_history_turns=None` to keep sending the full history.
With the default planner, budget at least two steps for a tool call followed by
a final answer. Invalid decisions also consume steps, and a tool cannot run on
the last step.

Use `agent.create_session(...)` instead of storing history on a shared agentic
pipeline. Use `await agent.agenerate(...)` for asynchronous tools and install
`raglight[agentic-mcp]` only when adapting tools from a connected MCP client.
There is no v3 agent configuration compatibility object or mode flag.

## Imports

| v3 import or concept | v4 replacement |
| --- | --- |
| `raglight.rag.simple_rag_api.RAGPipeline` | `raglight.RAGPipeline` |
| `raglight.rag.rag.RAG` | `raglight.RAGPipeline` |
| `raglight.rag.builder.Builder` | direct component injection |
| `raglight.rag.simple_agentic_rag_api.AgenticRAGPipeline` | `raglight.agentic.AgenticPipeline` |
| `raglight.config.agentic_rag_config.AgenticRAGConfig` | agentic constructor arguments or configuration under `raglight.agentic` |
| `raglight.config.rag_config.RAGConfig` | `raglight.PipelineConfig` when configuration files are required |
| `raglight.config.vector_store_config.VectorStoreConfig` | integration constructor arguments or `PipelineConfig` |
| `raglight.llm.llm.LLM` | `raglight.contracts.LLM` |
| `raglight.embeddings.embeddings_model.EmbeddingsModel` | `raglight.contracts.EmbeddingModel` |
| `raglight.vectorstore.vector_store.VectorStore` | `raglight.contracts.VectorStore` |
| root concrete-provider imports | `raglight.integrations.<provider>` |
| `Settings.*` provider constants | integration names in configuration, or direct integration constructors |

## Generation results

v3 returns generated text directly:

```python
answer = pipeline.generate(question)
```

v4 returns a structured response:

```python
response = pipeline.generate(question)
answer = response.answer
sources = response.sources
events = response.events
timings = response.timings
trace_id = response.trace_id
```

Use `response.to_dict()` when a transport-friendly representation is needed.
Execution events report completed retrieval, optional reranking, and generation
stages without exposing implementation logs.

Enable the v4 reformulation stage explicitly with
`PipelineConfig(reformulate_queries=True)`. It runs only when history is present
and adds a `reformulation` event plus `metadata["retrieval_query"]`.

Native Langfuse tracing is injected instead of being stored in the RAG config:

```python
from raglight.integrations.langfuse import LangfuseTracer

pipeline = RAGPipeline(
    llm=llm,
    embeddings=embeddings,
    vector_store=vector_store,
    tracer=LangfuseTracer(),
)
```

## Conversation history

v3 stores history on the pipeline. A shared pipeline can therefore mix state
between users.

v4 pipelines are stateless and accept explicit history:

```python
response = pipeline.generate(
    question,
    history=[{"role": "user", "content": "..."}],
)
```

Use a session when RAGLight should retain completed turns for one conversation:

```python
session = pipeline.create_session(session_id="user-123")
response = session.generate("Remember this conversation")
chunks = session.stream("Continue it")
```

Each session owns its history and can share the configured pipeline with other
sessions. Generation failures and incomplete streams do not commit partial
turns. Use `session.history` for a detached snapshot and `session.clear()` to
reset the messages without changing the session identifier.

## Directory ingestion

v3 commonly exposes the underlying vector store:

```python
pipeline.vector_store.ingest(data_path="./docs")
```

v4 owns ingestion at the application boundary:

```python
from raglight import RAGPipeline
from raglight.integrations import default_registries
from raglight.models import FolderSource

pipeline = RAGPipeline(
    llm=llm,
    embeddings=embeddings,
    vector_store=vector_store,
    document_processors=default_registries.document_processors,
)

result = pipeline.ingest([FolderSource(path="./docs")])
```

This keeps document processing and persistence orchestration out of the public
vector-store implementation. The result explicitly reports processed,
indexed, skipped, and failed files; adapter-level `ingest(...)` and
`custom_processors` constructor arguments were removed. Register a custom
processor under its file extension in the injected processor registry.
Existing `ingest(...)` calls still append. To replace the old chunks when
reindexing the same path, pass `replace_on=["source"]`. For a custom identity,
populate those fields in `Document.metadata` and pass their names instead.
To skip files whose content and chunk settings are unchanged, also pass
`skip_unchanged=True`. Custom stores used for ingestion must implement
`get_documents` from `BrowsableVectorStore`, plus `add_documents`,
`replace_documents`, and `delete_documents` (returning the number of deleted
chunks) on `IngestionVectorStore`. Pass `prune=True` to `ingest` to delete
chunks of files removed from a folder, or call `pipeline.delete(match=...)`. Retrieval-only stores are
unchanged; with them, agents only get the `retrieve` tool.

## CLI and REST API

The v3 CLI and REST API server are replaced by `raglight serve`
(`pip install "raglight[server]"`), configured by one settings file and
protected by API keys. Its endpoints and payloads differ from v3; see
[Running the RAGLight server](server.md).

## Compatibility

v4 does not provide compatibility shims for v3 deep imports, builders,
settings, delivery applications, or agentic orchestration. Migrate to public
v4 imports before upgrading.
