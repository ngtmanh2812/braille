"""Streamlit view for Braille image recognition."""

from dataclasses import replace

import cv2
import numpy as np
import streamlit as st

from braille.recognition.grid_alignment import GridConfig
from braille.recognition.pipeline import PipelineConfig, run_pipeline


def _decode_uploaded_bgr(raw_bytes: bytes) -> np.ndarray | None:
    """Decode uploaded JPG/PNG bytes to BGR uint8, compositing alpha onto white."""
    raw = np.frombuffer(raw_bytes, dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
    if image is None or image.size == 0:
        return None
    if image.dtype != np.uint8:
        image = ((image >> 8) if image.dtype == np.uint16
                 else cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)).astype(np.uint8)
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 4:
        alpha = image[:, :, 3:4].astype(np.float32) / 255.0
        return np.rint(image[:, :, :3] * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)
    if image.ndim == 3 and image.shape[2] == 3:
        return image
    return None


def render_recognition_tab() -> None:
    st.subheader("Nhận diện ảnh Braille thành chữ")
    config = PipelineConfig.from_settings()
    defaults = config.preprocessing
    uploaded = st.file_uploader("Tải ảnh Braille (JPG hoặc PNG)", type=["jpg", "jpeg", "png"])
    methods = ["otsu", "global", "adaptive"]
    default_method_index = methods.index(defaults.threshold_method) if defaults.threshold_method in methods else 0
    method = st.selectbox("Phương pháp phân ngưỡng", methods, index=default_method_index)
    threshold_value = defaults.threshold_value
    if method == "global":
        threshold_value = st.slider("Ngưỡng Global", 0, 255, threshold_value)
    denoise = st.checkbox("Khử nhiễu Gaussian blur", value=defaults.denoise)

    morphology = defaults.morphology
    grid_config = config.grid
    with st.expander("Tùy chọn nâng cao", expanded=False):
        morph_options = ["none", "open", "close"]
        default_morph_index = morph_options.index(defaults.morphology) if defaults.morphology in morph_options else 0
        morphology = st.selectbox("Phép toán hình thái (Morphology)", morph_options, index=default_morph_index)
        grid_modes = ["estimated", "fixed"]
        default_grid_index = grid_modes.index(config.grid.mode) if config.grid.mode in grid_modes else 0
        grid_mode = st.selectbox("Chế độ căn lưới", grid_modes, index=default_grid_index)
        if grid_mode == "fixed":
            dot_spacing = st.number_input("Khoảng cách chấm (pixel)", min_value=3.0, value=float(config.grid.dot_spacing or 18.0), step=1.0)
            cell_stride = st.number_input("Bước ô Braille (pixel)", min_value=6.0, value=float(config.grid.cell_stride or dot_spacing * 3.0), step=1.0)
            grid_config = replace(config.grid, mode="fixed", dot_spacing=float(dot_spacing), cell_stride=float(cell_stride))
        else:
            grid_config = replace(config.grid, mode="estimated")

    if uploaded is not None:
        image = _decode_uploaded_bgr(uploaded.getvalue())
        if image is None:
            st.error("Không đọc được tệp ảnh đã tải lên. Vui lòng thử lại với tệp JPG hoặc PNG hợp lệ.")
        else:
            try:
                result = run_pipeline(image, replace(
                    config,
                    preprocessing=replace(
                        defaults,
                        threshold_method=method,
                        threshold_value=threshold_value,
                        denoise=denoise,
                        morphology=morphology,
                    ),
                    grid=grid_config if isinstance(grid_config, GridConfig) else config.grid,
                ))
            except ValueError as exc:
                st.error(f"Xử lý ảnh thất bại: {exc}")
            else:
                left, middle, right = st.columns(3)
                left.image(cv2.cvtColor(result.debug_images["original"], cv2.COLOR_BGR2RGB), caption="Ảnh gốc", use_container_width=True)
                middle.image(result.debug_images["binary"], caption="Mặt nạ chấm nhị phân", use_container_width=True)
                right.image(cv2.cvtColor(result.debug_images["annotated"], cv2.COLOR_BGR2RGB), caption="Chấm và ô nhận diện", use_container_width=True)
                st.subheader("Văn bản dự đoán")
                st.code(result.text or "(không phát hiện được ô Braille nào)", language=None)
                st.write(f"Unicode Braille: {result.braille or '—'}")
                st.write(f"Phát hiện {len(result.dots)} chấm trong {len(result.cells)} ô · {result.processing_time_ms:.2f} ms")
                st.download_button("Tải kết quả TXT", data=(result.text + "\n").encode("utf-8"),
                                   file_name="braille_prediction.txt", mime="text/plain")
