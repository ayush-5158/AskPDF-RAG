# This file will be database for pinecone, so we can directly use vectorstore from this file by importing
# in app.py

from dotenv import load_dotenv
load_dotenv()
import os
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone
from langchain_mistralai import MistralAIEmbeddings

pc = Pinecone()

embedding_model = MistralAIEmbeddings(model="mistral-embed")

index = pc.Index(os.getenv("PINECONE_INDEX_NAME"))

vectorstore = PineconeVectorStore(
    index= index,
    embedding=embedding_model
)