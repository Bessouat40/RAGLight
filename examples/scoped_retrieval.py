"""Apply the same metadata scope to classic and agentic RAG."""

from collections.abc import Iterator
from tempfile import TemporaryDirectory

from raglight import RAGPipeline
from raglight.agentic import AgentContext, AgentDecision, AgenticPipeline
from raglight.integrations.chroma import ChromaVectorStore
from raglight.models import And, Document, Eq


class DemoEmbeddings:
    """Give all documents the same relevance so only the filter separates them."""

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]


class DemoLLM:
    """Stand in for a real model; this example checks retrieval, not generation."""

    def generate(self, input: dict[str, object]) -> str:
        return "See the retrieved sources."

    def generate_streaming(self, input: dict[str, object]) -> Iterator[str]:
        yield self.generate(input)


class RetrieveOnce:
    def decide(self, context: AgentContext) -> AgentDecision:
        if not context.steps:
            return AgentDecision.call_tool(
                "retrieve", {"query": context.question, "top_k": 3}
            )
        observation = context.steps[-1].observation
        if observation is None or observation.is_error:
            raise RuntimeError("Scoped retrieval failed")
        return AgentDecision.final(observation.content or "No matching documents.")


def main() -> None:
    embeddings = DemoEmbeddings()
    llm = DemoLLM()
    question = "How do I deploy?"
    scope = And(Eq("workspace_id", "acme"), Eq("type", "documentation"))

    with TemporaryDirectory() as directory:
        store = ChromaVectorStore(
            collection_name="scoped-retrieval-example",
            embeddings_model=embeddings,
            persist_directory=directory,
            search_type="semantic",
        )
        store.add_documents(
            [
                Document(
                    "Deploy with the Acme release workflow.",
                    {
                        "workspace_id": "acme",
                        "type": "documentation",
                        "source": "acme-deploy.md",
                    },
                ),
                Document(
                    "Deploy with the other workspace's release workflow.",
                    {
                        "workspace_id": "other",
                        "type": "documentation",
                        "source": "other-deploy.md",
                    },
                ),
                Document(
                    "The next deployment is on the roadmap.",
                    {
                        "workspace_id": "acme",
                        "type": "roadmap",
                        "source": "acme-roadmap.md",
                    },
                ),
            ]
        )
        classic = RAGPipeline(llm=llm, embeddings=embeddings, vector_store=store)
        agentic = AgenticPipeline(
            llm=llm,
            embeddings=embeddings,
            vector_store=store,
            agent=RetrieveOnce(),
            max_steps=2,
        )

        for label, pipeline in (("Classic", classic), ("Agentic", agentic)):
            response = pipeline.generate(question, retrieval_filter=scope)
            print(f"{label} answer: {response.answer}")
            print(
                f"{label} sources: {[doc.metadata['source'] for doc in response.sources]}"
            )


if __name__ == "__main__":
    main()
