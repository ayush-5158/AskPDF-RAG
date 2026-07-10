# This file will create index for pinecone (index can be understood as we create db in postgresql eg:library_db)

from dotenv import load_dotenv
load_dotenv()
import os
from pinecone import Pinecone,ServerlessSpec


pc = Pinecone()
index_name = os.getenv("PINECONE_INDEX_NAME")

if index_name not in pc.list_indexes().names():
    pc.create_index(
        name=index_name,
        dimension=1024,
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1"
        )
    )
    print("✅ Index created successfully.")

else:
    print("✅ Index already exists.")
