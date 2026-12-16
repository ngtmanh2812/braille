"""Streamlit view for text-to-Braille conversion."""

import cv2
import streamlit as st

from braille.translation.decoder import encode_text
from braille.translation.renderer import render_braille


def render_translation_tab() -> None:
    st.subheader("Chuyển chữ Latin thành Braille")
    text = st.text_input("Nhập chữ cần chuyển", value="abc", max_chars=100, key="latin_text",
                         help="Hỗ trợ chữ thường a–z, tối đa 100 ký tự. Chưa hỗ trợ dấu cách, chữ hoa, số hoặc tiếng Việt có dấu.")
    if not text:
        st.info("Nhập một hoặc nhiều chữ cái thường, ví dụ: abc, hello, braille.")
    else:
        try:
            braille = encode_text(text)
            image, _ = render_braille(text)
        except ValueError as exc:
            st.error(str(exc))
        else:
            st.write("Kết quả Unicode Braille:")
            st.code(braille, language=None)
            st.image(image, caption=f"Ảnh Braille của: {text}")
            st.caption("Ảnh tổng hợp chấm đen trên nền trắng. Bạn có thể tải PNG rồi upload ở tab nhận diện ảnh để thử lại.")
            success, png = cv2.imencode(".png", image)
            if success:
                st.download_button("Tải ảnh PNG", data=png.tobytes(), file_name="braille.png", mime="image/png")
            else:
                st.error("Không thể tạo tệp PNG từ ảnh Braille.")
            st.download_button("Tải Braille TXT", data=(braille + "\n").encode("utf-8"),
                               file_name="braille_unicode.txt", mime="text/plain")
