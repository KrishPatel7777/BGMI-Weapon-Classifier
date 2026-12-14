import sys
import tempfile
from pathlib import Path

import streamlit as st
import pandas as pd

# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_PATH = PROJECT_ROOT / "src"

sys.path.insert(0, str(SRC_PATH))

from predict import predict_weapon


# --------------------------------------------------
# STREAMLIT PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="BGMI Weapon Classifier",
    page_icon="🎯",
    layout="wide"
)


# --------------------------------------------------
# APPLICATION HEADER
# --------------------------------------------------

st.title("🎯 BGMI Weapon Classifier")

st.markdown(
    """
    Identify weapons from BGMI images using a deep
    learning model powered by EfficientNetB0.

    Upload an image and let the model predict
    which weapon appears in it.
    """
)

st.divider()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("⚙️ Prediction Settings")

top_k = st.sidebar.slider(
    "Number of predictions",
    min_value=1,
    max_value=10,
    value=5,
    step=1
)

st.sidebar.divider()

st.sidebar.markdown(
    """
    ### About the model

    - Architecture: EfficientNetB0
    - Learning method: Transfer Learning
    - Weapon classes: 66
    - Input dimensions: 224 × 224
    - Top-1 validation accuracy: 54.17%
    - Top-5 validation accuracy: 76.39%
    """
)

st.sidebar.caption(
    "Experimental model. Predictions may be incorrect."
)


# --------------------------------------------------
# IMAGE UPLOAD
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload a weapon image",
    type=["jpg", "jpeg", "png", "webp"],
    help="Upload an image containing a BGMI weapon."
)


# --------------------------------------------------
# IMAGE PREVIEW AND PREDICTION
# --------------------------------------------------

if uploaded_file is not None:

    col1, col2 = st.columns([1, 1])

    with col1:

        st.subheader("Uploaded Image")

        st.image(
            uploaded_file,
            caption=uploaded_file.name,
            width=350
        )

    with col2:

        st.subheader("Prediction")

        st.write(
            "Select the number of results from the sidebar "
            "and click the button below."
        )

        predict_button = st.button(
            "🔍 Predict Weapon",
            type="primary",
            use_container_width=True
        )

        if predict_button:

            temp_path = None

            try:

                # Save uploaded image temporarily
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=Path(uploaded_file.name).suffix
                ) as temp_file:

                    temp_file.write(uploaded_file.getvalue())
                    temp_path = temp_file.name

                # Run prediction
                with st.spinner("Analyzing image..."):

                    results = predict_weapon(
                        temp_path,
                        top_k=top_k
                    )

                if not results:

                    st.warning("No predictions were returned.")

                else:

                    best_prediction = results[0]

                    st.success(
                        f"Predicted Weapon: {best_prediction['weapon']}"
                    )

                    st.metric(
                        label="Top Prediction Confidence",
                        value=f"{best_prediction['confidence']:.2f}%"
                    )

                    st.divider()

                    st.subheader("Prediction Rankings")

                    # Prepare prediction results
                    results_df = pd.DataFrame(results)

                    results_df = results_df.rename(
                        columns={
                            "rank": "Rank",
                            "weapon": "Weapon",
                            "confidence": "Confidence"
                        }
                    )

                    # Do not multiply confidence by 100 again
                    results_df["Confidence"] = (
                        results_df["Confidence"].round(2).astype(str) + "%"
                    )

                    st.dataframe(
                        results_df,
                        use_container_width=True,
                        hide_index=True
                    )

                    # Confidence comparison chart
                    chart_data = pd.DataFrame({
                        "Weapon": [item["weapon"] for item in results],
                        "Confidence": [
                            item["confidence"] for item in results
                        ]
                    })

                    st.subheader("Confidence Comparison")

                    st.bar_chart(
                        chart_data,
                        x="Weapon",
                        y="Confidence"
                    )

            except Exception as error:

                st.error(f"Prediction failed: {error}")

            finally:

                # Remove temporary uploaded image
                if temp_path and Path(temp_path).exists():
                    Path(temp_path).unlink()

else:

    st.info(
        "👆 Upload a weapon image to get started."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "BGMI Weapon Classifier | "
    "Deep Learning Project | EfficientNetB0 | "
    "Only for Learning"
)
