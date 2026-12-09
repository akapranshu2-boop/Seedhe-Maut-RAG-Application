import requests
import os
import json
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import joblib


def create_embedding(text_list):
    r = requests.post("http://localhost:11434/api/embed", json={
        "model": "bge-m3",
        "input": text_list
    }) 

    embedding = r.json()["embeddings"]
    return embedding

jsons = os.listdir("new_jsons")
print(jsons)
my_dicts = []
chunk_id = 0

for json_file in jsons:
    with open(f"new_jsons/{json_file}", "r") as f:
        data = json.load(f)
    print(f"Creating embeddings for {json_file}")    
    embeddings = create_embedding([c['text'] for c in data["chunks"]])   

    for i, chunk in enumerate(data["chunks"]):
        chunk['embedding'] = embeddings[i]
        chunk['chunk_id'] = chunk_id
        chunk["title"] = data.get("title", json_file)
        chunk_id += 1
        my_dicts.append(chunk)

df = pd.DataFrame.from_records(my_dicts)
# save this dataframe
joblib.dump(df, "embeddings.joblib")

incoming_query = input("Ask a Question: ")
question_embedding = create_embedding([incoming_query])[0]

# Find similarities of question_embedding with other embeddings 
similarities = cosine_similarity(np.vstack(df['embedding']), [question_embedding]).flatten()
print(similarities)
top_results = 3
max_indx = similarities.argsort()[::-1][0:top_results]
print(max_indx)
new_df = df.iloc[max_indx]
print(new_df[["title", "start", "end", "text"]])
