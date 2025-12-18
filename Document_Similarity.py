from langchain_huggingface import HuggingFaceEmbeddings
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from dotenv import load_dotenv

load_dotenv()

embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

document = [
"Virat Kohli is an Indian cricketer known for his aggressive batting and leadership.",
"MS Dhoni is a former Indian captain famous for his calm demeanor and finishing skills.",
"Sachin Tendulkar, also known as the 'God of Crirket', holds many batting records.",
"Rohit Sharma is known for his elegant batting and record-breaking double centuries."
"Jasprit Bumrah is an Indian fast bowler known for his unorthodox action and yorkers."
]

Query = "Tell me about Virat Kohli"
doc_embeds = embedding.embed_documents(document)
query_embed = embedding.embed_query(Query)

scores = (cosine_similarity([query_embed], doc_embeds))[0]
index , scores = (sorted(list(enumerate(scores)), key=lambda x:x[1])[-1])
print(Query)
print(document[index])
print(f"Similarity Score: {scores}")