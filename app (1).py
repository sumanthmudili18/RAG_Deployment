
import os
import faiss
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel, Field

from langserve import add_routes

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)

from langchain_community.vectorstores import FAISS
from langchain_community.docstore.in_memory import InMemoryDocstore


# =====================================================
# API KEY
# =====================================================

GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY")


# =====================================================
# LLM
# =====================================================

llm = ChatGoogleGenerativeAI(
    model="gemma-4-31b-it",
    api_key=GOOGLE_API_KEY,
    temperature=0,
)


# =====================================================
# KNOWLEDGE BASE
# Replace this with your own documents
# =====================================================

big_paragraph = """
The Internet is a global system of interconnected computer networks.
The origins of the Internet date back to packet switching research in
the 1960s. The ARPANET was the primary precursor network.
Commercialization happened in the mid-1990s.
"""

documents = [Document(page_content=big_paragraph)]


# =====================================================
# SPLIT DOCUMENTS
# =====================================================

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
)

chunks = splitter.split_documents(documents)


# =====================================================
# EMBEDDINGS
# =====================================================

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=GOOGLE_API_KEY,
)

dimension = len(embeddings.embed_query("hello"))

index = faiss.IndexFlatL2(dimension)

vector_store = FAISS(
    embedding_function=embeddings,
    index=index,
    docstore=InMemoryDocstore(),
    index_to_docstore_id={},
)

vector_store.add_documents(chunks)

retriever = vector_store.as_retriever(search_kwargs={"k": 2})


# =====================================================
# PROMPT
# =====================================================

prompt = ChatPromptTemplate.from_template(
"""
You are a helpful assistant.

Use ONLY the retrieved context.

If the answer is not available in the context,
reply:

I don't know.

Context:
{context}

Question:
{question}

Answer:
"""
)


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


rag_chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough(),
    }
    | prompt
    | llm
    | StrOutputParser()
)


# =====================================================
# INPUT MODEL
# =====================================================

class RAGInput(BaseModel):
    input: str = Field(description="Ask a question")


def get_question(x):
    if isinstance(x, dict):
        return x["input"]
    return x.input


from langchain_core.runnables import RunnableLambda

deployment_chain = (
    RunnableLambda(get_question)
    | rag_chain
).with_types(
    input_type=RAGInput,
    output_type=str,
)


# =====================================================
# FASTAPI
# =====================================================

app = FastAPI(title="RAG API")

add_routes(
    app,
    deployment_chain,
    path="/rag",
    playground_type="default",
)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
