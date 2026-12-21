from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


def create_vector_store(pages):
    documents = []

    for page in pages:
        documents.append({
            "text": page["text"],
            "page": page["page"]
        })

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    from langchain_core.documents import Document

    docs = [
        Document(
            page_content=item["text"],
            metadata={"page": item["page"]}
        )
        for item in documents
    ]

    chunks = splitter.split_documents(docs)

    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vector_store = FAISS.from_documents(
        chunks,
        embedding_model
    )

    return vector_store
