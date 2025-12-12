import chromadb

def get_faces_collection():
    client = chromadb.PersistentClient(path="./chroma_db")
    return client.get_or_create_collection(name='faces')