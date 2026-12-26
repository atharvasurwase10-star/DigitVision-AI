
import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px

from PIL import Image
from pathlib import Path
from streamlit_drawable_canvas import st_canvas

from model import load_models
from utils import preprocess_image, predict_digit


# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="DigitVision AI",
    page_icon="🔢",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent


# =====================================
# CUSTOM CSS
# =====================================

st.markdown("""
<style>

.stApp {
    background-color: #0B1120;
    color: #F8FAFC;
}

[data-testid="stSidebar"] {
    background-color: #111827;
}

[data-testid="stMetric"] {
    background-color: #172033;
    border: 1px solid #334155;
    padding: 20px;
    border-radius: 14px;
}

[data-testid="stMetricValue"] {
    color: #38BDF8;
}

.stButton > button {
    background: linear-gradient(90deg, #2563EB, #7C3AED);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 600;
    width: 100%;
    padding: 12px;
}

.hero {
    padding: 30px;
    border-radius: 18px;
    background: linear-gradient(120deg, #172554, #312E81);
    margin-bottom: 25px;
}

.hero h1 {
    font-size: 42px;
    color: white;
    margin-bottom: 5px;
}

.hero p {
    color: #CBD5E1;
    font-size: 17px;
}

.prediction-card {
    background-color: #172033;
    border: 1px solid #334155;
    border-radius: 16px;
    padding: 24px;
    text-align: center;
}

.prediction-digit {
    font-size: 85px;
    font-weight: bold;
    color: #38BDF8;
}

</style>
""", unsafe_allow_html=True)


# =====================================
# LOAD MODELS
# =====================================

@st.cache_resource
def initialize_models():
    return load_models()


cnn_model, rnn_model, config = initialize_models()


# =====================================
# SIDEBAR
# =====================================

with st.sidebar:

    st.title("DigitVision AI")

    st.caption("Deep Learning Recognition System")

    page = st.radio(
        "Navigation",
        [
            "Home",
            "Digit Recognition",
            "Model Performance",
            "Experiment Analysis",
            "About Project"
        ]
    )

    st.divider()

    st.subheader("Model Statistics")

    st.metric(
        "CNN Accuracy",
        f"{config['CNN']['test_accuracy']:.2%}"
    )

    st.metric(
        "RNN Accuracy",
        f"{config['RNN']['test_accuracy']:.2%}"
    )

    st.divider()

    st.caption("Developed by Atharva Surwase")

    st.caption("PyTorch | CNN | LSTM | Streamlit")


# =====================================
# PREDICTION DISPLAY FUNCTION
# =====================================

def display_prediction(model, model_name, tensor):

    digit, confidence, probabilities = predict_digit(
        model, tensor
    )

    st.markdown(
        f"""
        <div class="prediction-card">
            <h3>{model_name}</h3>
            <div class="prediction-digit">{digit}</div>
            <p>Predicted Digit</p>
            <h3>{confidence:.2%} Confidence</h3>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.progress(float(confidence))

    probability_df = pd.DataFrame({
        "Digit": [str(i) for i in range(10)],
        "Probability": probabilities * 100
    })

    fig = px.bar(
        probability_df,
        x="Digit",
        y="Probability",
        color="Probability",
        color_continuous_scale="Blues",
        template="plotly_dark"
    )

    fig.update_layout(
        title="Prediction Probabilities",
        height=320,
        coloraxis_showscale=False,
        paper_bgcolor="#172033",
        plot_bgcolor="#172033",
        yaxis_range=[0, 100]
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    return digit, confidence


# =====================================
# HOME PAGE
# =====================================

if page == "Home":

    st.markdown("""
    <div class="hero">
        <h1>DigitVision AI</h1>
        <p>
        Intelligent handwritten digit recognition
        using Convolutional and Recurrent Neural Networks.
        </p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("CNN Accuracy", "99.39%")
    c2.metric("RNN Accuracy", "98.84%")
    c3.metric("Dataset Images", "70,000")
    c4.metric("Digit Classes", "10")

    st.divider()

    st.subheader("Project Overview")

    st.write("""
    DigitVision AI recognizes handwritten digits from
    0 to 9 using two optimized deep learning architectures.

    The models were trained on the MNIST dataset and
    evaluated using accuracy, precision, recall,
    F1-score and confusion matrices.
    """)

    left, right = st.columns(2)

    with left:

        st.subheader("Convolutional Neural Network")

        st.info("""
        • Three convolutional layers

        • Batch normalization

        • Max pooling

        • Dropout regularization

        • Spatial feature extraction
        """)

    with right:

        st.subheader("Recurrent Neural Network")

        st.info("""
        • Two LSTM layers

        • 256 hidden units

        • Sequential feature extraction

        • Dropout regularization

        • Fully connected classification
        """)


# =====================================
# DIGIT RECOGNITION PAGE
# =====================================

elif page == "Digit Recognition":

    st.title("Handwritten Digit Recognition")

    st.caption("Draw or upload a digit to generate predictions.")

    model_choice = st.radio(
        "Select Prediction Model",
        ["CNN", "RNN (LSTM)", "Compare Both"],
        horizontal=True
    )

    input_method = st.radio(
        "Input Method",
        ["Draw Digit", "Upload Image"],
        horizontal=True
    )

    image = None

    if input_method == "Draw Digit":

        col1, col2 = st.columns([1, 2])

        with col1:

            stroke_width = st.slider(
                "Brush Thickness",
                10, 35, 20
            )

            canvas_result = st_canvas(
                fill_color="black",
                stroke_width=stroke_width,
                stroke_color="#FFFFFF",
                background_color="#000000",
                width=280,
                height=280,
                drawing_mode="freedraw",
                update_streamlit=True,
                return_image_data=True,
                key="digit_canvas"
)

            if canvas_result.image_data is not None:

                image = Image.fromarray(
                    canvas_result.image_data.astype(
                        np.uint8
                    )
                ).convert("RGB")

        with col2:

            st.info("""
            Drawing Instructions

            1. Draw a single digit from 0 to 9.
            2. Keep the digit reasonably large.
            3. Use the canvas toolbar to clear the drawing.
            4. Click Recognize Digit.
            """)

    else:

        uploaded_file = st.file_uploader(
            "Upload a handwritten digit image",
            type=["png", "jpg", "jpeg"]
        )

        if uploaded_file is not None:

            image = Image.open(
                uploaded_file
            ).convert("RGB")

            st.image(
                image,
                caption="Uploaded Image",
                width=250
            )

    if st.button("Recognize Digit"):

        if image is None:

            st.warning("Please draw or upload a digit.")

        else:

            try:

                processed_image, tensor = preprocess_image(
                    image
                )

                st.subheader("Image Preprocessing")

                c1, c2 = st.columns(2)

                with c1:

                    st.image(
                        image,
                        caption="Original Image",
                        width=200
                    )

                with c2:

                    st.image(
                        processed_image.resize(
                            (200, 200),
                            Image.Resampling.NEAREST
                        ),
                        caption="Processed 28 × 28 Image"
                    )

                st.divider()

                st.subheader("Prediction Results")

                if model_choice == "CNN":

                    display_prediction(
                        cnn_model, "CNN", tensor
                    )

                elif model_choice == "RNN (LSTM)":

                    display_prediction(
                        rnn_model, "RNN (LSTM)", tensor
                    )

                else:

                    left, right = st.columns(2)

                    with left:

                        cnn_digit, cnn_conf = display_prediction(
                            cnn_model, "CNN", tensor
                        )

                    with right:

                        rnn_digit, rnn_conf = display_prediction(
                            rnn_model, "RNN (LSTM)", tensor
                        )

                    if cnn_digit == rnn_digit:

                        st.success(
                            f"Both models predict digit {cnn_digit}."
                        )

                    else:

                        st.warning(
                            "The models disagree. "
                            "Try drawing a clearer digit."
                        )

                st.caption(
                    "Confidence represents the model's "
                    "softmax score, not guaranteed correctness."
                )

            except Exception as e:

                st.error(f"Unable to process image: {e}")


# =====================================
# MODEL PERFORMANCE PAGE
# =====================================

elif page == "Model Performance":

    st.title("Model Performance Dashboard")

    c1, c2 = st.columns(2)

    c1.metric("Optimized CNN", "99.39%")
    c2.metric("Optimized RNN", "98.84%")

    results_path = (
        BASE_DIR / "results" /
        "final_model_comparison.csv"
    )

    if results_path.exists():

        df = pd.read_csv(results_path)

        st.subheader("Performance Metrics")

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        metrics = [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score"
        ]

        metrics_df = df.melt(
            id_vars="Model",
            value_vars=metrics,
            var_name="Metric",
            value_name="Score"
        )

        fig = px.bar(
            metrics_df,
            x="Metric",
            y="Score",
            color="Model",
            barmode="group",
            template="plotly_dark",
            title="Classification Metrics Comparison"
        )

        fig.update_yaxes(range=[0.95, 1.0])

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        c1, c2 = st.columns(2)

        with c1:

            fig = px.bar(
                df,
                x="Model",
                y="Training Time (s)",
                color="Model",
                template="plotly_dark",
                title="Training Time Comparison"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        with c2:

            fig = px.bar(
                df,
                x="Model",
                y="Parameters",
                color="Model",
                template="plotly_dark",
                title="Model Complexity"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    else:

        st.warning("Performance results file not found.")

    st.subheader("Per-Class Accuracy")

    class_path = (
        BASE_DIR / "results" /
        "class_wise_accuracy.csv"
    )

    if class_path.exists():

        class_df = pd.read_csv(class_path)

        fig = px.bar(
            class_df,
            x="Digit",
            y=["CNN", "RNN"],
            barmode="group",
            template="plotly_dark"
        )

        fig.update_yaxes(range=[0.90, 1.0])

        st.plotly_chart(
            fig,
            use_container_width=True
        )


# =====================================
# EXPERIMENT ANALYSIS PAGE
# =====================================

elif page == "Experiment Analysis":

    st.title("Hyperparameter Experiment Analysis")

    experiment_path = (
        BASE_DIR / "results" /
        "hyperparameter_experiments.csv"
    )

    if experiment_path.exists():

        experiments = pd.read_csv(experiment_path)

        st.dataframe(
            experiments,
            use_container_width=True,
            hide_index=True
        )

        fig = px.bar(
            experiments,
            x="Experiment",
            y="Best Validation Accuracy",
            color="Experiment",
            template="plotly_dark",
            title="Architecture Experiment Comparison"
        )

        fig.update_yaxes(range=[0.95, 1.0])

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:

        st.warning("Experiment results file not found.")

    validation_path = (
        BASE_DIR / "results" /
        "validation_comparison.csv"
    )

    if validation_path.exists():

        st.subheader("Baseline vs Optimized Models")

        validation_df = pd.read_csv(validation_path)

        fig = px.bar(
            validation_df,
            x="Model",
            y="Validation Accuracy (%)",
            color="Model",
            template="plotly_dark"
        )

        fig.update_yaxes(range=[95, 100])

        st.plotly_chart(
            fig,
            use_container_width=True
        )


# =====================================
# ABOUT PROJECT PAGE
# =====================================

elif page == "About Project":

    st.title("About DigitVision AI")

    st.subheader("Project Objective")

    st.write("""
    Develop and compare CNN and RNN architectures
    for handwritten digit classification with an
    accuracy target greater than 95%.
    """)

    st.subheader("Technology Stack")

    st.write("""
    - Python
    - PyTorch
    - Torchvision
    - NumPy
    - Pandas
    - Scikit-learn
    - SciPy
    - Pillow
    - Plotly
    - Streamlit
    """)

    st.subheader("Final Conclusion")

    st.success("""
    The optimized CNN achieved 99.39% test accuracy,
    while the optimized LSTM achieved 98.84%.
    Both models exceeded the project's accuracy target.
    """)

    st.subheader("Developer")

    st.write("**Atharva Surwase**")

    st.write("Artificial Intelligence and Data Science")


# =====================================
# FOOTER
# =====================================

st.divider()

st.markdown(
    """
    <div style="text-align:center;color:#94A3B8;">
        DigitVision AI | Deep Learning Project |
        Developed by Atharva Surwase
    </div>
    """,
    unsafe_allow_html=True
)
