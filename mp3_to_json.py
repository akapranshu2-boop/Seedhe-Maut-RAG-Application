import whisper 
import json
import os

model = whisper.load_model("large-v2")

audios = os.listdir("audios")

for audio in audios:
    result = model.transcribe(f"audios/{audio}",
                              language="hi",
                              task="translate",
                              word_timestamps=False,)

    song_title = os.path.splitext(audio)[0]
    chunks = []
    for segment in result["segments"]:
        chunks.append({
            "id": segment["id"],
            "start": segment["start"],
            "end": segment["end"],
            "text": segment["text"],
            "title": song_title
        })

    chunks_with_metadata = {"title": song_title, "chunks": chunks, "text": result["text"]}

    with open(f"jsons/{audio}.json", "w") as f:
        json.dump(chunks_with_metadata, f)
