"""Streamlit entry point for the three Braille workflows."""

import streamlit as st

from apps.views.handwriting import render_handwriting_tab
from apps.views.recognition import render_recognition_tab
from apps.views.translation import render_translation_tab


def main() -> None:
    st.set_page_config(page_title="Braille Recognition", page_icon="⠃", layout="wide")
    st.title("Braille Recognition")
    st.caption("Nhận diện ảnh Braille, chuyển chữ Latin sang Braille hoặc đọc một dòng chữ viết tay.")
    recognition, translation, handwriting = st.tabs([
        "Ảnh Braille → Chữ", "Chữ → Braille", "Chữ viết tay → Braille",
    ])
    with recognition:
        render_recognition_tab()
    with translation:
        render_translation_tab()
    with handwriting:
        render_handwriting_tab()


if __name__ == "__main__":
    main()
