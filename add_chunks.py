from dotenv import load_dotenv
load_dotenv()

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from db import vectorstore


data = PyMuPDFLoader("genai.pdf")
print("Data Loading...")
docs = data.load()
print("Data loaded...")

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap = 100
)

print("Creating Chunks...")
chunks = splitter.split_documents(docs)
print("Chunks Created...")


print("Adding Chunks...")
vectorstore.add_documents(chunks)
print("Chunks uploaded...")

