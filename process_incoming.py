import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import joblib
import requests
# from openai import OpenAI
# from config import api_key

# client = OpenAI(api_key = api_key)

df = joblib.load("embeddings.joblib")

def create_embedding(text_list):
    r = requests.post("http://localhost:11434/api/embed", json={
        "model": "bge-m3",
        "input": text_list
    }) 

    embedding = r.json()["embeddings"]
    return embedding

def inference(prompt):
    r = requests.post("http://localhost:11434/api/generate", json={
            #"model": "deepseek-r1",
            "model": "llama3.2:3b",
            "prompt": prompt,
            "stream": False
        })

    response = r.json()
    print(response)
    return response

# def inference_openai(prompt):
#     print("Thinking...")
#     response = client.responses.create(
#     model="gpt-5",
#     input = prompt
#     )

#     return response.output_text


incoming_query = input("Ask a Question: ")
question_embedding = create_embedding([incoming_query])[0]

# Find similarities of question_embedding with other embeddings 
similarities = cosine_similarity(np.vstack(df['embedding']), [question_embedding]).flatten()
# print(similarities)
top_results = 5
max_indx = similarities.argsort()[::-1][0:top_results]
# print(max_indx)
new_df = df.iloc[max_indx]

print("Original columns:", df.columns.tolist())
print("Selected columns:", new_df.columns.tolist())
# print(new_df[["title","id", "text"]])

def seconds_to_timestamp(seconds):
    minutes = int(seconds // 60)
    remaining_seconds = int(seconds % 60)
    return f"{minutes:02d}:{remaining_seconds:02d}"

new_df = new_df.copy()

new_df["start"] = new_df["start"].apply(seconds_to_timestamp)
new_df["end"] = new_df["end"].apply(seconds_to_timestamp)

prompt = f'''I am a core Seedhe maut listener. Here are video subtitle chunks containing video title, item id, text, start time in MM:SS and end time in MM:SS:

{new_df[["title", "chunk_id", "text", "start", "end"]].to_json(orient="records")}

----------------------
"{incoming_query}"
Find all songs where Seedhe Maut talks about money, success and fame(in which video and at what timestamp). And guide the user to go to that particular video. If user asks unrelated questions, politely tell them that you can only answer questions related to Seedhe Maut songs and their lyrics.

'''
with open("prompt.txt", "w") as f:
    f.write(prompt)

response = inference(prompt)["response"]
print(response)

# response = inference_openai(prompt)
# print(response)

with open("response.txt", "w") as f:
    f.write(response)

# for index, item in new_df.iterrows():
#     print(index, item["title"], item['id'], item['text'], item['start'], item['end'])