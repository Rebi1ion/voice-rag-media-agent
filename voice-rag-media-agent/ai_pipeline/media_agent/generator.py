import asyncio
import os
import uuid
import httpx
import numpy as np
from PIL import Image, ImageDraw
from moviepy import ImageClip

MEDIA_DIR = "generated_media"
os.makedirs(MEDIA_DIR, exist_ok=True)

HF_API_TOKEN = os.getenv("HF_API_TOKEN", "")
HF_IMAGE_MODEL = os.getenv(
    "HF_IMAGE_MODEL",
    "https://api-inference.huggingface.co/models/black-forest-labs/FLUX.1-schnell",
)


async def generate_image_file(prompt: str) -> str:
    file_id = uuid.uuid4().hex[:8]
    filename = f"img_{file_id}.png"
    filepath = os.path.join(MEDIA_DIR, filename)

    headers = {"Authorization": f"Bearer {HF_API_TOKEN}"} if HF_API_TOKEN else {}
    try:
        async with httpx.AsyncClient(timeout=45.0) as http:
            response = await http.post(HF_IMAGE_MODEL, headers=headers, json={"inputs": prompt})
            if response.status_code == 200:
                with open(filepath, "wb") as f:
                    f.write(response.content)
                return f"/media/{filename}"
    except Exception:
        pass

    img = Image.new("RGB", (1024, 576), color=(24, 34, 56))
    draw = ImageDraw.Draw(img)
    draw.text((40, 260), f"Visual: {prompt[:70]}...", fill=(255, 255, 255))
    img.save(filepath)
    return f"/media/{filename}"


def _render_ken_burns_video(image_path: str, output_path: str, duration: float = 5.0):
    clip = ImageClip(image_path).with_duration(duration)
    w, h = clip.size

    def zoom_effect(get_frame, t):
        frame = get_frame(t)
        scale = 1.0 + 0.15 * (t / duration)
        pil_img = Image.fromarray(frame)
        new_w, new_h = int(w * scale), int(h * scale)
        resized = pil_img.resize((new_w, new_h), Image.Resampling.LANCZOS)
        left = (new_w - w) // 2
        top = (new_h - h) // 2
        return np.array(resized.crop((left, top, left + w, top + h)))

    animated_clip = clip.transform(zoom_effect)
    animated_clip.write_videofile(output_path, fps=24, codec="libx264", audio=False, logger=None)
    clip.close()
    animated_clip.close()


async def generate_video_file(image_url: str) -> str:
    image_path = os.path.join(MEDIA_DIR, os.path.basename(image_url))
    video_filename = f"vid_{uuid.uuid4().hex[:8]}.mp4"
    video_path = os.path.join(MEDIA_DIR, video_filename)
    await asyncio.to_thread(_render_ken_burns_video, image_path, video_path, 5.0)
    return f"/media/{video_filename}"
