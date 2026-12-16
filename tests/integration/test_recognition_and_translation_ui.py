"""Integration tests for Braille recognition and translation Streamlit tabs."""

from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np
import streamlit as st
from streamlit.testing.v1 import AppTest

from braille.translation.renderer import render_braille


def test_recognition_tab_handles_transparent_png_upload_in_vietnamese(monkeypatch):
    gray, _ = render_braille("abc")
    bgra = np.zeros((*gray.shape, 4), dtype=np.uint8)
    bgra[:, :, 3] = np.where(gray < 128, 255, 0).astype(np.uint8)
    ok, png = cv2.imencode(".png", bgra)
    assert ok
    upload = SimpleNamespace(getvalue=lambda: png.tobytes())
    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: upload)

    app = AppTest.from_string(
        "from apps.views.recognition import render_recognition_tab\nrender_recognition_tab()\n",
        default_timeout=10,
    ).run()
    assert not app.exception
    assert not app.error
    assert app.code[0].value == "abc"


def test_translation_tab_renders_unicode_braille():
    app = AppTest.from_string(
        "from apps.views.translation import render_translation_tab\nrender_translation_tab()\n",
        default_timeout=10,
    ).run()
    assert not app.exception
    assert app.code[0].value == "⠁⠃⠉"
