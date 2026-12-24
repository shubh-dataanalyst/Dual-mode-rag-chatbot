import os
from langchain.document_loaders import WebBaseLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma
from langchain.llms import Cohere
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain, StuffDocumentsChain, RetrievalQAWithSourcesChain
from langchain_cohere import ChatCohere

retriever = None  # Global retriever cache

def load_urls_and_build_retriever(urls):
    loader = WebBaseLoader(urls)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = splitter.split_documents(docs)

    embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_store = Chroma.from_documents(chunks, embedding=embedding_model)

    global retriever
    retriever = vector_store.as_retriever(search_kwargs={"k": 5})
    return True

def ask_question(question):
    global retriever
    if retriever is None:
        raise ValueError("Retriever is not initialized. Call load_urls first.")

    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template="""
You are an AI assistant. Use ONLY the following context to answer the question.
If the answer cannot be found, say "I don't know." Do NOT make up answers.

CONTEXT:
{context}

QUESTION:
{question}

=========
FINAL ANSWER:
"""
    )

    llm = ChatCohere(
    cohere_api_key=os.getenv("COHERE_API_KEY"),
    model="command-a-plus-05-2026"
)

    llm_chain = LLMChain(llm=llm, prompt=prompt)
    combine_chain = StuffDocumentsChain(llm_chain=llm_chain, document_variable_name="context")

    qa_chain = RetrievalQAWithSourcesChain(
        combine_documents_chain=combine_chain,
        retriever=retriever,
        return_source_documents=True
    )

    response = qa_chain({"question": question})

    return {
        "answer": response["answer"],
        # "sources": [doc.page_content[:300] for doc in response["source_documents"]]
    }
