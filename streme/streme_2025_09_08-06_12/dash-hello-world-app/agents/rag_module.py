# rag_module.py
from langchain.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain_groq import ChatGroq
import os
from dotenv import load_dotenv

load_dotenv()

class RAGHelper:
    def __init__(self, file_path: str, model: str = "llama-3.1-8b-instant"):
        if file_path.endswith(".pdf"):
            loader = PyPDFLoader(file_path)
        else:
            loader = TextLoader(file_path)

        docs = loader.load()
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        chunks = splitter.split_documents(docs)

        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        vectorstore = FAISS.from_documents(chunks, embeddings)
        retriever = vectorstore.as_retriever(search_type="mmr", search_kwargs={"k": 5})

        llm = ChatGroq(model=model, api_key=os.getenv("GROQ_API_KEY"))
        self.qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)

    def query(self, question: str) -> str:
        return self.qa_chain.run(question)
