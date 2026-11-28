from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytesseract
from PIL import Image

try:
    import ollama
except ImportError:
    ollama = None  # type: ignore[assignment]

PAGE_NUMBER_VLM_PROMPT = (
    "Look at this small cropped image of a Chinese/Vietnamese printed book page. "
    "What is the page number shown? Reply with ONLY the Arabic numeral (e.g. '219'), "
    "nothing else."
)


def normalize_page_digits(text: str) -> str:
    """Strip all non-digit characters so only Arabic numerals remain."""
    return re.sub(r"[^0-9]", "", text or "")


def parse_page_number(raw: str) -> int | None:
    """Parse normalized digits into an int, or None if empty."""
    digits = normalize_page_digits(raw)
    return int(digits) if digits else None


def _to_pil_image(image: str | Path | np.ndarray | Image.Image) -> Image.Image:
    """Convert a path, NumPy array, or PIL Image to an RGB PIL Image."""
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, (str, Path)):
        return Image.open(image).convert("RGB")
    if isinstance(image, np.ndarray):
        if image.ndim == 2:
            return Image.fromarray(image).convert("RGB")
        return Image.fromarray(image).convert("RGB")
    raise TypeError(f"Unsupported image type: {type(image)!r}")


def _to_png_bytes(image: str | Path | bytes | np.ndarray | Image.Image) -> bytes:
    """Convert an image source to PNG bytes for Ollama VLM."""
    if isinstance(image, bytes):
        return image
    pil = _to_pil_image(image)
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return buf.getvalue()


class PageNumberTesseractOCR:
    """Tesseract OCR wrapper specialized for extracting page numbers from cropped regions."""

    def __init__(
        self,
        lang: str = "chi_tra+chi_sim+vie",
        config: str = "--psm 7",
    ) -> None:
        self.lang = lang
        self.config = config
        self.raw_text: str = ""
        self.text: str = ""

    def run(self, image: str | Path | np.ndarray | Image.Image) -> str:
        """Run Tesseract on a cropped image and return digits-only string."""
        pil = _to_pil_image(image)
        self.raw_text = pytesseract.image_to_string(
            pil,
            lang=self.lang,
            config=self.config,
        ).strip()
        self.text = normalize_page_digits(self.raw_text)
        return self.text


class PageNumberVLMOCR:
    """Ollama VLM wrapper specialized for extracting page numbers from cropped regions."""

    DEFAULT_OPTIONS: dict[str, Any] = {
        "temperature": 0.1,
        "top_p": 0.9,
        "num_predict": 64,
    }

    def __init__(
        self,
        model: str = "qwen3-vl:2b-instruct",
        prompt: str = PAGE_NUMBER_VLM_PROMPT,
        options: dict[str, Any] | None = None,
        host: str | None = None,
    ) -> None:
        self.model = model
        self.prompt = prompt
        self.options = {**self.DEFAULT_OPTIONS, **(options or {})}
        self.host = host
        self.raw_response: Any = None
        self.raw_text: str = ""
        self.text: str = ""

    def run(self, image: str | Path | bytes | np.ndarray | Image.Image) -> str:
        """Run VLM on a cropped image and return digits-only string."""
        if ollama is None:
            raise ImportError(
                "The 'ollama' package is required to use PageNumberVLMOCR. "
                "Install it with: pip install ollama"
            )
        image_bytes = _to_png_bytes(image)
        client = ollama.Client(host=self.host) if self.host else ollama
        response = client.chat(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": self.prompt,
                    "images": [image_bytes],
                }
            ],
            options=self.options,
        )
        self.raw_response = response
        self.raw_text = (response.message.content or "").strip()
        self.text = normalize_page_digits(self.raw_text)
        return self.text
