
# Converts the videos to mp3
import os
import subprocess

files = os.listdir("SM Videos")

for file in files:
    print(file)
    video_title = file.split("_2160p.mp4")[0]
    print(video_title)
    subprocess.run(["ffmpeg", "-i", f"SM Videos/{file}", f"audios/{video_title}.mp3"])
