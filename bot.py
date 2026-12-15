import os
import re
import json
import math
import wave
import base64
import random
import asyncio
import subprocess
from io import BytesIO
import numpy as np
import requests
import edge_tts
from PIL import Image, ImageDraw, ImageFont

# ================= CONFIG =================
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
PIXABAY_API_KEY = os.environ.get("PIXABAY_API_KEY", "").strip()
CF_ACCOUNT_ID = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
CF_API_TOKEN = os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()

MODE = os.environ.get("VIDEO_MODE", "short").strip().lower()
if os.path.exists("command.txt"):
    cmd_txt = open("command.txt", "r", encoding="utf-8").read().strip().lower()
    if "long" in cmd_txt and os.environ.get("GITHUB_EVENT_NAME") != "workflow_dispatch":
        MODE = "long"

IS_SHORT = (MODE != "long")
W, H = (1080, 1920) if IS_SHORT else (1920, 1080)
FPS = 24
SR = 44100
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

os.makedirs("output", exist_ok=True)
os.makedirs("work", exist_ok=True)
os.makedirs("assets/sfx", exist_ok=True)
os.makedirs("assets/emojis", exist_ok=True)

# ================= 1. AUTO-GENERATED SFX (ZERO DOWNLOADS) =================
def save_wav(path, samples):
    samples = np.clip(samples, -1.0, 1.0)
    pcm = (samples * 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())

def generate_sfx_assets():
    t = np.linspace(0, 0.08, int(SR * 0.08), False)
    tick = np.sin(2 * np.pi * 1100 * t) * np.exp(-t * 55) * 0.55
    save_wav("assets/sfx/tick.wav", tick)

    t = np.linspace(0, 0.7, int(SR * 0.7), False)
    ding = (np.sin(2 * np.pi * 880 * t) + 0.5 * np.sin(2 * np.pi * 1318.5 * t)) * np.exp(-t * 5.5) * 0.45
    save_wav("assets/sfx/ding.wav", ding)

    t = np.linspace(0, 0.11, int(SR * 0.11), False)
    freq = np.linspace(380, 920, len(t))
    pop = np.sin(2 * np.pi * np.cumsum(freq) / SR) * np.exp(-t * 32) * 0.6
    save_wav("assets/sfx/pop.wav", pop)

    t = np.linspace(0, 0.35, int(SR * 0.35), False)
    noise = np.random.normal(0, 1, len(t))
    env = np.sin(np.pi * t / 0.35) ** 2
    kernel = np.ones(18) / 18
    whoosh = np.convolve(noise, kernel, mode="same") * env * 0.5
    save_wav("assets/sfx/whoosh.wav", whoosh)

    t = np.linspace(0, 0.8, int(SR * 0.8), False)
    f_boom = 130 * np.exp(-t * 3.5) + 38
    boom = np.tanh(np.sin(2 * np.pi * np.cumsum(f_boom) / SR) * 2.2) * np.exp(-t * 3.2) * 0.65
    save_wav("assets/sfx/boom.wav", boom)

    dur = 16.0
    t = np.linspace(0, dur, int(SR * dur), False)
    notes = [110.0, 110.0, 130.81, 146.83]
    bg = np.zeros_like(t)
    beat_len = 0.5
    total_beats = int(dur / beat_len)
    for b in range(total_beats):
        f = notes[(b // 4) % len(notes)]
        s_idx = int(b * beat_len * SR)
        e_idx = min(len(t), int((b + 1) * beat_len * SR))
        bt = np.linspace(0, beat_len, e_idx - s_idx, False)
        pulse = np.sin(2 * np.pi * f * bt) * np.exp(-bt * 4.5) * 0.16
        hihat = np.random.normal(0, 0.03, len(bt)) * np.exp(-bt * 40)
        bg[s_idx:e_idx] += pulse + hihat
    save_wav("assets/sfx/bg_music.wav", bg)

def load_wav(path):
    with wave.open(path, "rb") as wf:
        frames = wf.readframes(wf.getnframes())
        return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0

# ================= 2. MEMORY (NO REPEAT TOPICS) =================
def load_used_topics():
    if os.path.exists("used_topics.json"):
        try:
            return json.load(open("used_topics.json", "r", encoding="utf-8"))
        except Exception:
            pass
    return []

def save_used_topics(topics):
    with open("used_topics.json", "w", encoding="utf-8") as f:
        json.dump(topics[-150:], f, indent=2)

# ================= 3. GEMINI AI BRAIN =================
def get_ranked_gemini_models():
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY empty hai! GitHub Secrets check karo.")
    url = f"https://generativelanguage.googleapis.com/v1beta/models?key={GEMINI_API_KEY}"
    r = requests.get(url, timeout=30)
    if not r.ok:
        raise RuntimeError(f"Gemini ListModels Error {r.status_code}: {r.text}")

    models = r.json().get("models", [])
    bad_words = ("tts", "image", "audio", "live", "robotics", "computer", "embedding", "aqa", "vision")
    valid = [
        m["name"] for m in models
        if "generateContent" in m.get("supportedGenerationMethods", [])
        and "gemini" in m.get("name", "").lower()
        and not any(b in m.get("name", "").lower() for b in bad_words)
    ]
    print("Available Gemini models:", valid)

    priority = ["gemini-3", "gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash", "flash", "gemini"]
    ranked = []
    for pref in priority:
        for name in valid:
            if pref in name.lower() and name not in ranked:
                ranked.append(name)
    if not ranked:
        raise RuntimeError(f"Koi valid Gemini text model nahi mila: {valid}")
    return ranked

def generate_quiz_plan(used_topics):
    num_rounds = 3 if IS_SHORT else 12
    used_str = ", ".join(used_topics[-25:]) if used_topics else "None"

    prompt = f"""
You are a viral YouTube producer creating an All-Ages English interactive visual brain-challenge video.
Mode: {"YouTube Short (45-55 seconds total, 3 rapid escalating levels: Easy, Medium, Impossible)" if IS_SHORT else "YouTube Long Video (8-10 minutes, 12 engaging visual/escape riddles)"}.

Avoid repeating these recent topics: {used_str}

Create {num_rounds} exciting, creative visual riddles / 3-door escape puzzles / spot-the-trap challenges that kids, teens, and adults ALL love.
Keep narration punchy, high-energy, and dramatic. Start Round 1 with an instant hook (NO "Welcome back to the channel").

Return STRICT JSON matching this exact schema:
{{
  "title": "Catchy viral YouTube title under 65 chars",
  "description": "Engaging YouTube description with hashtags",
  "tags": ["riddles", "brain test", "escape puzzle", "quiz"],
  "rounds": [
    {{
      "level": "LEVEL 1: EASY",
      "is_intense": false,
      "hook_question": "Short punchy on-screen question (max 12 words)",
      "spoken_setup": "Energetic spoken setup (18-28 words, dramatic and clear)",
      "options": ["A: Door 1 - Lasers", "B: Door 2 - Lions", "C: Door 3 - Ice"],
      "correct_index": 1,
      "spoken_reveal": "Fast explanation why B is right (12-18 words)",
      "emoji": "🤯",
      "image_prompt": "Vibrant 3D stylized cinematic illustration of three glowing mystery doors in a dark corridor, colorful neon lighting, sharp focus, no text",
      "pixabay_query": "neon mystery door"
    }}
  ],
  "outro_line": "Comment your score out of {num_rounds} below!"
}}
"""
    candidates = get_ranked_gemini_models()
    last_err = None
    for model_name in candidates:
        print("Trying Gemini model:", model_name)
        url = f"https://generativelanguage.googleapis.com/v1beta/{model_name}:generateContent?key={GEMINI_API_KEY}"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.95, "responseMimeType": "application/json"}
        }
        try:
            resp = requests.post(url, json=payload, timeout=90)
            if not resp.ok:
                last_err = f"{model_name} -> {resp.status_code}: {resp.text[:300]}"
                print("Skipping model:", last_err)
                continue
            raw = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
            raw = re.sub(r"^```json\s*|\s*```$", "", raw.strip())
            print("SUCCESS using model:", model_name)
            return json.loads(raw)
        except Exception as e:
            last_err = f"{model_name} -> {e}"
            print("Skipping model due to exception:", last_err)

    raise RuntimeError(f"Saare Gemini models fail ho gaye! Last error: {last_err}")

# ================= 4. VISUALS & EMOJI FETCHERS =================
def fetch_twemoji(emoji_char):
    try:
        codes = [f"{ord(c):x}" for c in emoji_char if ord(c) != 0xFE0F]
        code_str = "-".join(codes)
        cache_path = f"assets/emojis/{code_str}.png"
        if not os.path.exists(cache_path):
            url = f"https://cdn.jsdelivr.net/gh/twitter/twemoji@14.0.2/assets/72x72/{code_str}.png"
            r = requests.get(url, timeout=10)
            if r.status_code == 200:
                open(cache_path, "wb").write(r.content)
        if os.path.exists(cache_path):
            return Image.open(cache_path).convert("RGBA")
    except Exception:
        pass
    return None

def make_gradient_bg(w, h):
    c1 = np.array([random.randint(15, 45), random.randint(10, 35), random.randint(45, 95)], dtype=np.float32)
    c2 = np.array([random.randint(60, 120), random.randint(15, 50), random.randint(80, 140)], dtype=np.float32)
    y_grad = np.linspace(0, 1, h)[:, None, None]
    arr = (c1 * (1 - y_grad) + c2 * y_grad).astype(np.uint8)
    arr = np.repeat(arr, w, axis=1)
    return Image.fromarray(arr, "RGB")

def generate_scene_image(prompt_text, pixabay_query, out_path):
    if CF_ACCOUNT_ID and CF_API_TOKEN:
        try:
            url = f"https://api.cloudflare.com/client/v4/accounts/{CF_ACCOUNT_ID}/ai/run/@cf/black-forest-labs/flux-1-schnell"
            headers = {"Authorization": f"Bearer {CF_API_TOKEN}"}
            r = requests.post(url, headers=headers, json={"prompt": prompt_text, "steps": 4}, timeout=45)
            if r.status_code == 200:
                ctype = r.headers.get("content-type", "")
                if "application/json" in ctype:
                    b64 = r.json()["result"]["image"]
                    img = Image.open(BytesIO(base64.b64decode(b64))).convert("RGB")
                else:
                    img = Image.open(BytesIO(r.content)).convert("RGB")
                img.save(out_path)
                return
            else:
                print(f"Cloudflare status {r.status_code}: {r.text[:200]}")
        except Exception as e:
            print("Cloudflare fallback triggered:", e)

    if PIXABAY_API_KEY:
        try:
            r = requests.get(
                "https://pixabay.com/api/",
                params={"key": PIXABAY_API_KEY, "q": pixabay_query, "image_type": "photo", "per_page": 5},
                timeout=15
            )
            hits = r.json().get("hits", [])
            if hits:
                img_url = random.choice(hits)["largeImageURL"]
                img = Image.open(BytesIO(requests.get(img_url, timeout=15).content)).convert("RGB")
                img.save(out_path)
                return
        except Exception as e:
            print("Pixabay fallback triggered:", e)

    make_gradient_bg(1024, 1024).save(out_path)

# ================= 5. EDGE-TTS WITH WORD TIMESTAMPS =================
async def _tts_async(text, out_mp3):
    voice = "en-US-AndrewNeural"
    try:
        comm = edge_tts.Communicate(text, voice, rate="+8%", boundary="WordBoundary")
    except TypeError:
        comm = edge_tts.Communicate(text, voice, rate="+8%")

    words = []
    with open(out_mp3, "wb") as f:
        async for chunk in comm.stream():
            if chunk["type"] == "audio":
                f.write(chunk["data"])
            elif chunk["type"] == "WordBoundary":
                s = chunk["offset"] / 10_000_000.0
                d = chunk["duration"] / 10_000_000.0
                words.append((chunk["text"], s, s + max(0.08, d)))
    return words

def create_voice(text, out_mp3, out_pcm):
    words = asyncio.run(_tts_async(text, out_mp3))
    subprocess.run(
        ["ffmpeg", "-y", "-i", out_mp3, "-f", "s16le", "-ac", "1", "-ar", str(SR), out_pcm],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True
    )
    pcm = np.fromfile(out_pcm, dtype=np.int16).astype(np.float32) / 32768.0
    dur = len(pcm) / SR
    if not words:
        raw_words = text.split()
        step = dur / max(1, len(raw_words))
        words = [(w, i * step, (i + 1) * step) for i, w in enumerate(raw_words)]
    return pcm, dur, words

# ================= 6. PRO VIDEO RENDERER =================
def wrap_text(draw, text, font, max_w):
    lines, cur = [], []
    for word in text.split():
        test = " ".join(cur + [word])
        bbox = draw.textbbox((0, 0), test, font=font)
        if bbox[2] - bbox[0] <= max_w:
            cur.append(word)
        else:
            if cur:
                lines.append(" ".join(cur))
            cur = [word]
    if cur:
        lines.append(" ".join(cur))
    return lines

def fit_cover(img, target_w, target_h):
    iw, ih = img.size
    scale = max(target_w / iw, target_h / ih)
    nw, nh = int(iw * scale), int(ih * scale)
    resized = img.resize((nw, nh), Image.BILINEAR)
    left = (nw - target_w) // 2
    top = (nh - target_h) // 2
    return resized.crop((left, top, left + target_w, top + target_h))

def draw_rounded_box(draw, xy, radius, fill, outline=None, width=4):
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)

def render_segment(idx, rdata, sfx_bank, extra_outro=None):
    print(f"Rendering Round {idx + 1}: {rdata['level']}...")
    img_path = f"work/scene_{idx}.png"
    generate_scene_image(rdata["image_prompt"], rdata.get("pixabay_query", "mystery"), img_path)
    scene_raw = Image.open(img_path).convert("RGB")
    emoji_img = fetch_twemoji(rdata.get("emoji", "🤯"))

    reveal_text = rdata["spoken_reveal"]
    if extra_outro:
        reveal_text = f"{reveal_text} {extra_outro}"

    pcm_setup, dur_setup, words_setup = create_voice(
        rdata["spoken_setup"], f"work/s_{idx}.mp3", f"work/s_{idx}.pcm"
    )
    pcm_rev, dur_rev, words_rev = create_voice(
        reveal_text, f"work/r_{idx}.mp3", f"work/r_{idx}.pcm"
    )

    think_dur = 5.0
    total_dur = dur_setup + think_dur + dur_rev + 0.5
    total_samples = int(total_dur * SR)
    total_frames = int(total_dur * FPS)

    mix = np.zeros(total_samples, dtype=np.float32)
    def add_sfx(wav, start_s, gain=1.0):
        s = int(start_s * SR)
        e = min(total_samples, s + len(wav))
        if e > s:
            mix[s:e] += wav[:e - s] * gain

    add_sfx(sfx_bank["whoosh"], 0.0, 0.7)
    add_sfx(pcm_setup, 0.05, 1.0)
    if rdata.get("is_intense"):
        add_sfx(sfx_bank["boom"], 0.15, 0.75)

    t_opts = dur_setup * 0.55
    add_sfx(sfx_bank["pop"], t_opts, 0.7)

    t_think_start = dur_setup + 0.15
    for sec in range(5):
        add_sfx(sfx_bank["tick"], t_think_start + sec * 1.0, 0.85)

    t_reveal = t_think_start + think_dur
    add_sfx(sfx_bank["ding"], t_reveal, 0.9)
    add_sfx(sfx_bank["pop"], t_reveal + 0.1, 0.7)
    add_sfx(pcm_rev, t_reveal + 0.2, 1.0)

    seg_wav = f"work/seg_audio_{idx}.wav"
    save_wav(seg_wav, np.tanh(mix))

    all_words = words_setup + [(w, s + t_reveal + 0.2, e + t_reveal + 0.2) for (w, s, e) in words_rev]

    base_bg = fit_cover(scene_raw, int(W * 1.25), int(H * 1.25))
    dark_overlay = Image.new("RGBA", base_bg.size, (0, 0, 0, 95))
    base_bg = Image.alpha_composite(base_bg.convert("RGBA"), dark_overlay).convert("RGB")

    f_badge = ImageFont.truetype(FONT_PATH, 44 if IS_SHORT else 36)
    f_title = ImageFont.truetype(FONT_PATH, 54 if IS_SHORT else 46)
    f_opt = ImageFont.truetype(FONT_PATH, 42 if IS_SHORT else 36)
    f_cap = ImageFont.truetype(FONT_PATH, 68 if IS_SHORT else 56)

    seg_mp4 = f"work/seg_{idx}.mp4"
    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-i", seg_wav,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ac", "2", "-ar", str(SR),
        "-shortest", seg_mp4
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    zoom_in = (idx % 2 == 0)
    for f_num in range(total_frames):
        t = f_num / FPS
        prog = t / total_dur

        z = (1.0 + 0.16 * prog) if zoom_in else (1.16 - 0.16 * prog)
        cw, ch = int(W * 1.25 / z), int(H * 1.25 / z)
        cx, cy = base_bg.width // 2, base_bg.height // 2

        slide_x = int((1.0 - min(1.0, t / 0.25)) ** 2 * W * 0.35)
        shake_x, shake_y = 0, 0
        if (0 <= t - t_reveal <= 0.25) or (rdata.get("is_intense") and t <= 0.35):
            shake_x = random.randint(-14, 14)
            shake_y = random.randint(-14, 14)

        crop_box = (
            max(0, min(base_bg.width - cw, cx - cw // 2 + shake_x)),
            max(0, min(base_bg.height - ch, cy - ch // 2 + shake_y)),
            max(cw, min(base_bg.width, cx + cw // 2 + shake_x)),
            max(ch, min(base_bg.height, cy + ch // 2 + shake_y))
        )
        frame = base_bg.crop(crop_box).resize((W, H), Image.BILINEAR).convert("RGBA")
        if slide_x > 0:
            shifted = Image.new("RGBA", (W, H), (10, 10, 18, 255))
            shifted.paste(frame, (slide_x, 0))
            frame = shifted

        if 0 <= t - t_reveal <= 0.12:
            alpha = int(160 * (1.0 - (t - t_reveal) / 0.12))
            frame = Image.alpha_composite(frame, Image.new("RGBA", (W, H), (255, 255, 255, alpha)))

        draw = ImageDraw.Draw(frame)

        badge_col = (220, 38, 38, 235) if rdata.get("is_intense") else (37, 99, 235, 235)
        bx = W // 2
        by = 110 if IS_SHORT else 70
        draw_rounded_box(draw, [bx - 240, by - 36, bx + 240, by + 36], 24, badge_col, outline=(255, 255, 255, 220), width=3)
        draw.text((bx, by), rdata["level"], font=f_badge, fill=(255, 255, 255), anchor="mm")

        qy = 250 if IS_SHORT else 180
        q_lines = wrap_text(draw, rdata["hook_question"], f_title, W - 140)
        box_h = len(q_lines) * 65 + 44
        draw_rounded_box(draw, [60, qy, W - 60, qy + box_h], 28, (15, 18, 30, 215), outline=(250, 204, 21, 230), width=4)
        for li, line in enumerate(q_lines):
            draw.text((W // 2, qy + 52 + li * 62), line, font=f_title, fill=(255, 255, 255), anchor="mm")

        if t >= t_opts:
            opt_start_y = (qy + box_h + 70) if IS_SHORT else (qy + box_h + 45)
            card_h = 105 if IS_SHORT else 82
            gap = 28 if IS_SHORT else 20
            for oi, opt_text in enumerate(rdata["options"][:3]):
                pop_t = t - (t_opts + oi * 0.12)
                if pop_t < 0:
                    continue
                is_correct = (oi == rdata["correct_index"])
                if t >= t_reveal:
                    bg_c = (22, 163, 74, 240) if is_correct else (55, 65, 81, 160)
                    out_c = (134, 239, 172, 255) if is_correct else (100, 100, 110, 180)
                else:
                    bg_c = (24, 28, 48, 225)
                    out_c = (96, 165, 250, 220)
                oy = opt_start_y + oi * (card_h + gap)
                draw_rounded_box(draw, [90, oy, W - 90, oy + card_h], 22, bg_c, outline=out_c, width=4)
                draw.text((135, oy + card_h // 2), opt_text, font=f_opt, fill=(255, 255, 255), anchor="lm")

        if t_think_start <= t < t_reveal:
            rem = max(0.0, 1.0 - (t - t_think_start) / think_dur)
            bar_y = H - 360 if IS_SHORT else H - 180
            bar_w = W - 220
            draw_rounded_box(draw, [110, bar_y, 110 + bar_w, bar_y + 38], 19, (30, 30, 45, 220), outline=(255, 255, 255, 180), width=3)
            fill_col = (34, 197, 94, 255) if rem > 0.5 else ((250, 204, 21, 255) if rem > 0.25 else (239, 68, 68, 255))
            if int(bar_w * rem) > 20:
                draw_rounded_box(draw, [114, bar_y + 4, 114 + int((bar_w - 8) * rem), bar_y + 34], 15, fill_col)
            sec_left = math.ceil(t_reveal - t)
            draw.text((W // 2, bar_y - 38), f"TIME: {sec_left}s", font=f_title, fill=(250, 204, 21), anchor="mm")

        if emoji_img is not None and t >= t_reveal:
            ep = min(1.0, (t - t_reveal) / 0.25)
            scale = 1.0 + 0.35 * math.sin(ep * math.pi)
            esize = int((170 if IS_SHORT else 140) * scale)
            e_res = emoji_img.resize((esize, esize), Image.BILINEAR)
            ex = W - esize - 90
            ey = (H - 440) if IS_SHORT else (H - 250)
            frame.paste(e_res, (ex, ey), e_res)

        active_word = None
        for w_txt, ws, we in all_words:
            if ws <= t <= we + 0.08:
                active_word = w_txt.upper()
                break
        if active_word:
            cy_cap = H - 220 if IS_SHORT else H - 95
            draw.text((W // 2 + 4, cy_cap + 4), active_word, font=f_cap, fill=(0, 0, 0, 240), anchor="mm")
            draw.text((W // 2, cy_cap), active_word, font=f_cap, fill=(250, 204, 21, 255), anchor="mm")

        proc.stdin.write(frame.convert("RGB").tobytes())

    proc.stdin.close()
    proc.wait()
    return seg_mp4

# ================= 7. MAIN PIPELINE =================
def main():
    print(f"Starting Bot in [{MODE.upper()}] mode...")
    generate_sfx_assets()
    sfx_bank = {k: load_wav(f"assets/sfx/{k}.wav") for k in ["tick", "ding", "pop", "whoosh", "boom"]}

    used = load_used_topics()
    plan = generate_quiz_plan(used)
    print("Generated Title:", plan["title"])

    seg_files = []
    rounds = plan["rounds"]
    for i, rdata in enumerate(rounds):
        extra_outro = plan.get("outro_line") if (i == len(rounds) - 1) else None
        seg_mp4 = render_segment(i, rdata, sfx_bank, extra_outro=extra_outro)
        seg_files.append(seg_mp4)
        used.append(rdata["hook_question"])

    with open("work/concat.txt", "w") as cf:
        for sf in seg_files:
            cf.write(f"file '{os.path.abspath(sf)}'\n")

    raw_video = "work/raw_concat.mp4"
    subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", "work/concat.txt", "-c", "copy", raw_video], check=True)

    final_video = "output/final_video.mp4"
    subprocess.run([
        "ffmpeg", "-y",
        "-i", raw_video,
        "-stream_loop", "-1", "-i", "assets/sfx/bg_music.wav",
        "-filter_complex", "[1:a]volume=0.22[bg];[0:a][bg]amix=inputs=2:duration=first:dropout_transition=2[aout]",
        "-map", "0:v", "-map", "[aout]",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", final_video
    ], check=True)

    with open("output/metadata.json", "w", encoding="utf-8") as mf:
        json.dump({
            "title": plan["title"],
            "description": plan["description"],
            "tags": plan["tags"]
        }, mf, indent=2)

    save_used_topics(used)
    print("DONE! Video saved at:", final_video)

if __name__ == "__main__":
    main()
