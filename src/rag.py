import os
import glob
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma


CHROMA_DB_PATH = os.path.join(os.path.dirname(__file__), "..", ".chroma")


def load_and_index_syllabus(api_key: str):
    syllabus_dir = os.path.join(os.path.dirname(__file__), "..", "data", "syllabus")
    files = glob.glob(os.path.join(syllabus_dir, "*.txt"))
    if not files:
        raise FileNotFoundError(f"No syllabus files found in {syllabus_dir}")

    documents = []
    for file_path in files:
        loader = TextLoader(file_path, encoding="utf-8")
        documents.extend(loader.load())

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    splits = text_splitter.split_documents(documents)

    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001", google_api_key=api_key)

    vectorstore = Chroma.from_documents(
        documents=splits,
        embedding=embeddings,
        persist_directory=CHROMA_DB_PATH,
        collection_name="syllabus",
    )
    return vectorstore


def get_syllabus_retriever(api_key: str):
    if not os.path.exists(CHROMA_DB_PATH) or not os.listdir(CHROMA_DB_PATH):
        return load_and_index_syllabus(api_key)

    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001", google_api_key=api_key)
    return Chroma(
        persist_directory=CHROMA_DB_PATH,
        embedding_function=embeddings,
        collection_name="syllabus",
    )


def retrieve_syllabus(query: str, api_key: str, k: int = 3) -> str:
    retriever = get_syllabus_retriever(api_key)
    docs = retriever.similarity_search(query, k=k)
    if not docs:
        return "No relevant syllabus information found."
    return "\n\n".join([doc.page_content for doc in docs])
