import numpy as np


def draw_overlay(
    frame: np.ndarray,
    step: int,
    action_name: str,
    environment_index: int = 0,
    status: str | None = None,
) -> np.ndarray:
    from PIL import Image, ImageDraw, ImageFont

    image = Image.fromarray(np.asarray(frame, dtype=np.uint8), "RGB")
    draw = ImageDraw.Draw(image)

    try:
        font = ImageFont.truetype("arial.ttf", 18)
    except OSError:
        font = ImageFont.load_default()

    top_text = f"env {environment_index}  step {int(step)}"
    bottom_text = str(action_name)

    if status:
        bottom_text = f"{bottom_text}  {status}"

    draw.rectangle((0, 0, image.width, 26), fill=(15, 15, 20))
    draw.rectangle(
        (0, max(0, image.height - 26), image.width, image.height),
        fill=(15, 15, 20),
    )
    draw.text((8, 4), top_text, font=font, fill=(230, 230, 230))
    draw.text(
        (8, max(0, image.height - 23)),
        bottom_text,
        font=font,
        fill=(120, 220, 255),
    )

    return np.asarray(image)
