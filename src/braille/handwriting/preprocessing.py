"""Shared handwriting image validation and single-glyph normalization."""

from pathlib import Path

import cv2
import numpy as np


def prepare_handwriting_image(image: str | Path | np.ndarray) -> np.ndarray:
    """Load grayscale/BGR/BGRA uint8 input as RGB and reject blank/invalid crops."""
    if isinstance(image, (str, Path)):
        path = Path(image)
        if not path.is_file():
            raise ValueError("Không đọc được ảnh chữ viết tay. Hãy chọn JPG hoặc PNG hợp lệ.")
        loaded = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if loaded is None:
            raise ValueError("Không đọc được ảnh chữ viết tay. Hãy chọn JPG hoặc PNG hợp lệ.")
        image = loaded
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Ảnh đầu vào rỗng hoặc không hợp lệ.")
    if image.dtype != np.uint8:
        raise ValueError("Ảnh chữ viết tay cần ở định dạng 8 bit; hãy lưu lại thành JPG/PNG 8 bit.")
    if image.ndim == 2:
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.ndim == 3 and image.shape[2] == 3:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    elif image.ndim == 3 and image.shape[2] == 4:
        alpha = image[:, :, 3:4].astype(np.float32) / 255.0
        bgr = np.rint(image[:, :, :3] * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    else:
        raise ValueError("Ảnh cần có một kênh xám, ba kênh BGR hoặc bốn kênh BGRA.")
    height, width = rgb.shape[:2]
    if min(height, width) < 8:
        raise ValueError("Vùng chữ quá nhỏ. Hãy chọn ảnh có chiều rộng và cao ít nhất 8 pixel.")
    if height * width > 20_000_000:
        raise ValueError("Ảnh quá lớn. Hãy cắt sát một dòng chữ và giữ ảnh dưới 20 triệu pixel.")
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if int(gray.max()) - int(gray.min()) < 5 or float(gray.std()) < 1.0:
        raise ValueError("Ảnh trống hoặc không có nét chữ rõ. Hãy chọn lại vùng chứa chữ.")
    return np.ascontiguousarray(rgb)


def is_light_background(gray: np.ndarray) -> bool:
    """Infer ink polarity from the outer border so dark-paper glyphs are also normalized cleanly."""
    border = np.concatenate((gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]))
    return float(np.median(border)) >= 128.0


def preprocess_letter(image: str | Path | np.ndarray) -> np.ndarray:
    """Crop one glyph, fit its longest side to 20, and center on black 28×28.

    Output foreground is white. Keep every component so dotted i/j retain their
    detached marks. Input is one letter, never an entire cursive word.
    """
    rgb = prepare_handwriting_image(image)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    threshold_type = cv2.THRESH_BINARY_INV if is_light_background(gray) else cv2.THRESH_BINARY
    _, mask = cv2.threshold(gray, 0, 255, threshold_type | cv2.THRESH_OTSU)
    if not np.any(mask):
        raise ValueError("Không tìm thấy nét chữ. Hãy viết một chữ cái a–z.")
    x, y, width, height = cv2.boundingRect(mask)
    scale = 20.0 / max(width, height)
    resized = cv2.resize(mask[y:y + height, x:x + width],
                         (max(1, round(width * scale)), max(1, round(height * scale))),
                         interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    normalized = np.zeros((28, 28), dtype=np.uint8)
    top, left = (28 - resized.shape[0]) // 2, (28 - resized.shape[1]) // 2
    normalized[top:top + resized.shape[0], left:left + resized.shape[1]] = resized
    return normalized


