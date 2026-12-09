import requests
import os
import json
import pandas as pd


def create_embedding(text_list):
    r = requests.post("http://localhost:11434/api/embed", json={
        "model": "bge-m3",
        "input": text_list
    }) 

    embedding = r.json()["embeddings"]
    return embedding

jsons = os.listdir("jsons")
print(jsons)
my_dicts = []

for json_file in jsons:
    with open(f"jsons/{json_file}", "r") as f:
        data = json.load(f)
    embeddings = create_embedding([c['text'] for c in data["chunks"]])   

    for i, chunk in enumerate(data["chunks"]):
        chunk['embedding'] = embeddings[i]
        my_dicts.append(chunk)
    break

# print(my_dicts)

df = pd.DataFrame.from_records(my_dicts)
print(df)
# a = create_embedding("Tera Bhai Seedhe Maut, TBSM4L")
# print(a)