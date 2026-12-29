import cv2
import numpy as np
import streamlit as st

from scanner import detect_document


st.set_page_config(
    page_title="Vehicle Plate Scanner",
    page_icon="📄",
    layout="wide",
)

st.title("Vehicle Plate Scanner")
st.write(
    "Upload a vehicle photo or use your camera to capture a clear view of "
    "its license plate."
)

input_mode = st.radio(
    "Choose an image source",
    ("Upload image", "Use camera"),
    horizontal=True,
)

if input_mode == "Upload image":
    image_file = st.file_uploader(
        "Choose a photo",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
    )
else:
    image_file = st.camera_input("Take a picture")

if image_file is None:
    st.info("Choose an image to get started.")
else:
    image_bytes = np.frombuffer(image_file.getvalue(), dtype=np.uint8)
    original = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)

    if original is None:
        st.error("Could not read that image. Try a JPG or PNG file.")
    else:
        original_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
        annotated, edged, scanned = detect_document(original)

        original_column, contour_column, edges_column = st.columns(3)
        with original_column:
            st.subheader("Original")
            st.image(original_rgb, width="stretch")
        with contour_column:
            st.subheader("Detected contour")
            st.image(
                cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                width="stretch",
            )
        with edges_column:
            st.subheader("Edges")
            st.image(edged, width="stretch")

        if scanned is None:
            st.warning(
                "No document outline was detected. Try a sharper photo with "
                "the document against a contrasting background."
            )
        else:
            st.subheader("Scanned result")
            st.image(scanned, width="stretch")

            encoded, png_bytes = cv2.imencode(".png", scanned)
            if not encoded:
                st.error("Could not prepare the scan for download.")
            else:
                st.download_button(
                    "Download scanned image",
                    data=png_bytes.tobytes(),
                    file_name="scanned.png",
                    mime="image/png",
                    type="primary",
                )
