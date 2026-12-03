import os
import re
import uuid

from bs4 import BeautifulSoup
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGEngine, PGVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sqlalchemy.exc import ProgrammingError

# Chunking: ~1000 characters is roughly 250 tokens, well inside the context
# window of small embedding models, and small enough that 4 retrieved chunks
# fit comfortably in the prompt of a small LLM.
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

# Many embedding models are trained with task prefixes, and retrieval quality
# drops without them. bge-*-en-v1.5 models want an instruction in front of the
# query and nothing in front of the documents. Other models differ (e.g. nomic:
# "search_document: " / "search_query: ", e5: "passage: " / "query: ").
DOC_PREFIX = os.environ.get("EMBEDDING_DOC_PREFIX", "")
QUERY_PREFIX = os.environ.get(
    "EMBEDDING_QUERY_PREFIX", "Represent this sentence for searching relevant passages: "
)


def base_url(service_url):
    """OpenAI base url of a service: the run status may report host:port only."""
    if not service_url.startswith("http"):
        service_url = f"http://{service_url}"
    return service_url.rstrip("/") + "/v1"


class PrefixedEmbeddings(OpenAIEmbeddings):
    """OpenAI-compatible embeddings which add the task prefixes."""

    def embed_documents(self, texts, **kwargs):
        return super().embed_documents([DOC_PREFIX + t for t in texts], **kwargs)

    async def aembed_documents(self, texts, **kwargs):
        return await super().aembed_documents([DOC_PREFIX + t for t in texts], **kwargs)

    def embed_query(self, text, **kwargs):
        return super().embed_documents([QUERY_PREFIX + text], **kwargs)[0]

    async def aembed_query(self, text, **kwargs):
        return (await super().aembed_documents([QUERY_PREFIX + text], **kwargs))[0]


def get_embeddings():
    return PrefixedEmbeddings(
        model=os.environ["EMBEDDING_MODEL_NAME"],
        base_url=base_url(os.environ["EMBEDDING_SERVICE_URL"]),
        api_key="ignored",
        # send plain text: the default sends OpenAI (tiktoken) token ids,
        # which only make sense for OpenAI hosted models
        check_embedding_ctx_length=False,
        chunk_size=16,
    )


def get_engine():
    url = "postgresql+psycopg://{}:{}@{}:{}/{}".format(
        os.environ["DB_USERNAME"],
        os.environ["DB_PASSWORD"],
        os.environ["DB_HOST"],
        os.environ["DB_PORT"],
        os.environ["DB_DATABASE"],
    )
    return PGEngine.from_connection_string(url=url)


def html_to_text(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        soup = BeautifulSoup(f.read(), "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    text = soup.get_text(separator="\n")
    # NUL is not accepted by Postgres text columns
    text = text.replace("\x00", " ")
    # collapse the whitespace left over by the pdf -> html conversion
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def process(input):
    """Split the text of an html artifact in chunks and store them, with
    their embeddings, in the vector store."""
    source = input.name
    print(f"Processing artifact {source}")

    text = html_to_text(input.download(overwrite=True))
    if not text:
        raise ValueError(f"No text found in artifact {source}")

    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    # ids are derived from source + position: running again on the same
    # document updates its chunks instead of duplicating them
    docs = [
        Document(
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source}#{i}")),
            page_content=chunk,
            metadata={"source": source, "chunk": i},
        )
        for i, chunk in enumerate(splitter.split_text(text))
    ]
    print(f"Split {len(text)} characters in {len(docs)} chunks")

    embeddings = get_embeddings()
    engine = get_engine()
    table_name = f"{os.environ['EMBEDDING_MODEL_NAME']}_docs"

    # the vector size depends on the model: ask the service instead of hardcoding it
    vector_size = len(embeddings.embed_query("test"))
    try:
        engine.init_vectorstore_table(table_name=table_name, vector_size=vector_size)
        print(f"Created table {table_name} with vector size {vector_size}")
    except ProgrammingError:
        print(f"Table {table_name} already exists. Skipping creation.")

    store = PGVectorStore.create_sync(engine=engine, table_name=table_name, embedding_service=embeddings)
    store.add_documents(documents=docs)

    print(f"Stored {len(docs)} chunks in {table_name}")
    return len(docs)
