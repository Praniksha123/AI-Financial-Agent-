from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.document_loaders import TextLoader

loader = TextLoader("finance_docs.txt")
docs = loader.load()

embeddings = HuggingFaceEmbeddings()
db = FAISS.from_documents(docs, embeddings)

def get_knowledge(query):
    docs = db.similarity_search(query)
    return docs[0].page_content