import json
import os

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_postgres import PGEngine, PGVectorStore
from langgraph.graph import START, StateGraph
from typing_extensions import List, TypedDict

# Must match the prefixes used by the embedder (see embedder.py)
DOC_PREFIX = os.environ.get("EMBEDDING_DOC_PREFIX", "")
QUERY_PREFIX = os.environ.get(
    "EMBEDDING_QUERY_PREFIX", "Represent this sentence for searching relevant passages: "
)


def base_url(service_url):
    """OpenAI base url of a service: the run status may report host:port only."""
    if not service_url.startswith("http"):
        service_url = f"http://{service_url}"
    return service_url.rstrip("/") + "/v1"

PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an assistant for question-answering tasks. "
            "Use only the following pieces of retrieved context to answer the question. "
            "If the answer is not in the context, just say that you don't know. "
            "Keep the answer concise.\n\nContext:\n{context}",
        ),
        ("human", "{question}"),
    ]
)


class State(TypedDict):
    question: str
    context: List[Document]
    answer: str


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


def init(context):
    chat_model_name = os.environ["CHAT_MODEL_NAME"]
    chat_service_url = os.environ["CHAT_SERVICE_URL"]
    embedding_model_name = os.environ["EMBEDDING_MODEL_NAME"]
    embedding_service_url = os.environ["EMBEDDING_SERVICE_URL"]

    embeddings = PrefixedEmbeddings(
        model=embedding_model_name,
        base_url=base_url(embedding_service_url),
        api_key="ignored",
        check_embedding_ctx_length=False,
    )

    pg_engine = PGEngine.from_connection_string(
        url="postgresql+psycopg://{}:{}@{}:{}/{}".format(
            os.environ["DB_USERNAME"],
            os.environ["DB_PASSWORD"],
            os.environ["DB_HOST"],
            os.environ["DB_PORT"],
            os.environ["DB_DATABASE"],
        )
    )

    vector_store = PGVectorStore.create_sync(
        engine=pg_engine,
        table_name=f"{embedding_model_name}_docs",
        embedding_service=embeddings,
    )

    llm = ChatOpenAI(
        model=chat_model_name,
        base_url=base_url(chat_service_url),
        api_key="ignored",
        temperature=0,
        max_tokens=512,
    )

    def retrieve(state: State):
        retrieved_docs = vector_store.similarity_search(state["question"], k=4)
        return {"context": retrieved_docs}

    def generate(state: State):
        docs_content = "\n\n".join(doc.page_content for doc in state["context"])
        messages = PROMPT.invoke({"question": state["question"], "context": docs_content})
        response = llm.invoke(messages)
        return {"answer": response.content}

    graph_builder = StateGraph(State).add_sequence([retrieve, generate])
    graph_builder.add_edge(START, "retrieve")
    graph = graph_builder.compile()

    setattr(context, "graph", graph)


def serve(context, event):
    graph = context.graph
    context.logger.info(f"Received event: {event}")

    if isinstance(event.body, bytes):
        body = json.loads(event.body)
    else:
        body = event.body

    question = body["question"]
    response = graph.invoke({"question": question})
    return {
        "answer": response["answer"],
        "sources": sorted({d.metadata.get("source", "") for d in response["context"]}),
    }
