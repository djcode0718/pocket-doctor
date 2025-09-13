# frontend/app.py
import sys
import os
import logging

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
from backend.core import process_query
from PIL import Image
import io

# Configure debug logging
logging.basicConfig(level=logging.DEBUG, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("mediscan.frontend")

st.set_page_config(page_title="MediScanAI", layout="centered")

st.title("MediScanAI — Quick Demo")
st.markdown("Enter symptoms/disease/drug details. Optionally upload a pill photo (strap).")

with st.form("query_form"):
    user_text = st.text_area("Describe your symptoms or what you want to know:", height=120)
    uploaded = st.file_uploader("Upload pill image (optional)", type=["jpg", "jpeg", "png"])
    submit = st.form_submit_button("Analyze")

if submit:
    if not user_text and not uploaded:
        st.warning("Please provide text or an image.")
    else:
        image_bytes = None
        if uploaded is not None:
            img_bytes = uploaded.read()
            image_bytes = img_bytes
            logger.debug("Uploaded image size (bytes): %d", len(img_bytes))
            # show preview
            try:
                st.image(Image.open(io.BytesIO(img_bytes)), caption="Uploaded image", use_column_width=True)
            except Exception as e:
                logger.error("Error displaying uploaded image: %s", e)

        logger.debug("User text being sent to backend: %s", user_text)

        with st.spinner("Processing..."):
            try:
                result = process_query(user_text, image_bytes)
            except Exception as e:
                st.error(f"Processing failed: {e}")
                logger.error("process_query failed with error: %s", e, exc_info=True)
                result = None

        if result:
            st.subheader("Summary")
            st.write(result.get("readable", ""))

            st.subheader("Structured Result")
            st.json(result.get("structured", {}))

            st.subheader("Top retrieved items (sample)")
            retrieved = result.get("retrieved", {})
            for key, items in retrieved.items():
                st.markdown(f"**{key}**")
                if not items:
                    st.write("No items retrieved.")
                else:
                    for it in items[:5]:
                        st.write(it)
