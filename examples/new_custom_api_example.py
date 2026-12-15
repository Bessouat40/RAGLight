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

MyCustomLLM = ...
MyEmbeddings = ...
MyVectorStore = ...
MyCrossEncoderModel = ...

vector_store_config = VectorStoreConfig(
    custom_embedding_model=MyEmbeddings(...),
    custom_database=MyVectorStore(...),
)

config = RAGConfig(
    custom_llm=MyCustomLLM(...),
    custom_cross_encoder_model=MyCrossEncoderModel(...),
    # k = Settings.DEFAULT_K,
    # system_prompt = Settings.DEFAULT_SYSTEM_PROMPT,
    knowledge_base = knowledge_base
)

pipeline = RAGPipeline(
    llm=MyCustomLLM(...),
    embeddings=MyEmbeddings(...),
    vector_store=MyVectorStore(...),
)

pipeline = RAGPipeline(config, vector_store_config)