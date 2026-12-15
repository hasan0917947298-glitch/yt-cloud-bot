import os
import json
import asyncio
import subprocess
import requests
from duckduckgo_search import DDGS
from openai import OpenAI
import edge_tts

# Exact Model: deepseek/deepseek-v4.1-flash-1214:free
client = OpenAI(
    base_url="https://openrouter.ai",
    api_key=os.environ.get("OPENROUTER_API_KEY"),
)
MODEL_NAME = "deepseek/deepseek-v4.1-flash-1214:free"

def research_topic(niche="Dark Psychology & Human Behavior"):
    print(f"Researching trending topics in: {niche}")
    results = DDGS().text(f"interesting psychological facts {niche} 2026", max_results=5)
    return "\n".join([r['body'] for r in results])

def generate_video_plan(research_data):
    print("DeepSeek V4.1 Flash (1214) script aur 5 scenes ka plan bana raha hai...")
    prompt = f"""
    You are an elite faceless English YouTube Shorts creator. Based on this research:
    {research_data}

    Create a viral 45-second English YouTube Short plan. Return ONLY valid JSON in this exact format:
    {{
      "title": "Catchy YouTube Title with #Shorts",
      "description": "Engaging SEO description with hashtags",
      "scenes": [
        {{"narration": "Hook sentence 1...", "image_prompt": "Cinematic dark moody photorealistic scene, 8k, dramatic lighting, vertical 9:16"}},
        {{"narration": "Sentence 2...", "image_prompt": "Cinematic dark moody photorealistic scene, 8k, dramatic lighting, vertical 9:16"}},
        {{"narration": "Sentence 3...", "image_prompt": "Cinematic dark moody photorealistic scene, 8k, dramatic lighting, vertical 9:16"}},
        {{"narration": "Sentence 4...", "image_prompt": "Cinematic dark moody photorealistic scene, 8k, dramatic lighting, vertical 9:16"}},
        {{"narration": "Strong closing sentence...", "image_prompt": "Cinematic dark moody photorealistic scene, 8k, dramatic lighting, vertical 9:16"}}
      ]
    }}
    """
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"}
    )
    return json.loads(response.choices[0].message.content)

def download_image(prompt, filename):
    url = f"https://pollinations.ai{requests.utils.quote(prompt)}?width=1080&height=1920&model=flux&nologo=true"
    res = requests.get(url, timeout=60)
    with open(filename, "wb") as f:
        f.write(res.content)

async def make_audio(text, filename):
    communicate = edge_tts.Communicate(text, "en-US-ChristopherNeural", rate="+5%")
    await communicate.save(filename)

def get_audio_duration(filename):
    cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", filename]
    return float(subprocess.check_output(cmd).decode().strip())

def build_scene_clip(img_path, aud_path, out_clip):
    dur = get_audio_duration(aud_path)
    frames = int(dur * 30)
    cmd = [
        "ffmpeg", "-y", "-loop", "1", "-i", img_path, "-i", aud_path,
        "-vf", f"scale=1080:1920,zoompan=z='min(zoom+0.001,1.15)':d={frames}:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s=1080x1920",
        "-c:v", "libx264", "-t", str(dur), "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", out_clip
    ]
    subprocess.run(cmd, check=True)

if __name__ == "__main__":
    data = research_topic()
    plan = generate_video_plan(data)
    
    clip_files = []
    for i, scene in enumerate(plan["scenes"]):
        print(f"Scene {i+1} bana raha hoon...")
        img_f = f"img_{i}.jpg"
        aud_f = f"aud_{i}.mp3"
        clip_f = f"clip_{i}.mp4"
        
        download_image(scene["image_prompt"], img_f)
        asyncio.run(make_audio(scene["narration"], aud_f))
        build_scene_clip(img_f, aud_f, clip_f)
        clip_files.append(clip_f)

    with open("list.txt", "w") as f:
        for c in clip_files:
            f.write(f"file '{c}'\n")
            
    subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", "list.txt", "-c", "copy", "final_video.mp4"], check=True)
    with open("metadata.json", "w") as f:
        json.dump({"title": plan["title"], "description": plan["description"]}, f)
    print("DONE! Final video aur metadata tayyar hain.")
