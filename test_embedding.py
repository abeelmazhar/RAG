from langchain_ollama import OllamaEmbeddings
import time

embeddings = OllamaEmbeddings(model="nomic-embed-text")

print("Creating embedding...")

start = time.time()

vector = embeddings.embed_query("Hello World")

end = time.time()

print("Done!")
print(f"Vector length: {len(vector)}")
print(f"Time taken: {end - start:.2f} seconds")