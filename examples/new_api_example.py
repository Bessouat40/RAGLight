from raglight import (
    RAGPipeline,
    RAGConfig,
    Settings,
    VectorStoreConfig,
    FolderSource,
    GitHubSource,
)

Settings.setup_logging()

knowledge_base = [
    FolderSource(path="<path to your folder with files to ingest>/knowledge_base"),
    GitHubSource(url="https://github.com/Bessouat40/RAGLight"),
]

vector_store_config = VectorStoreConfig(
    embedding_model=Settings.DEFAULT_EMBEDDINGS_MODEL,
    provider=Settings.HUGGINGFACE,
    # api_base = ... # If you have a custom client URL
    database=Settings.CHROMA,
    persist_directory="./defaultDb",
    collection_name=Settings.DEFAULT_COLLECTION_NAME,
)

config = RAGConfig(
    llm=Settings.DEFAULT_LLM,
    provider=Settings.OLLAMA,
    # api_base = ... # If you have a custom client URL
    # k = Settings.DEFAULT_K,
    # cross_encoder_model = Settings.DEFAULT_CROSS_ENCODER_MODEL,
    # system_prompt = Settings.DEFAULT_SYSTEM_PROMPT,
    knowledge_base=knowledge_base,
)

pipeline = RAGPipeline(config, vector_store_config)
