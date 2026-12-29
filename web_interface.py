# Import required libraries
import os
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from source_verification import verify_article_source
from text_cleaning import clean_text

# Page configuration
st.set_page_config(
    page_title="Fake News Detection",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown(
    """
<style>
/* Base variables for consistent theming */
:root {
    --primary: #1e3d59;     /* Dark blue for header/accents */
    --secondary: #ff6b6b;   /* Coral for highlights/buttons */
    --dark: #040f1a;        /* Very dark blue for backgrounds */
    --light: #f5f7f9;       /* Light gray for main background */
    --white: #ffffff;       /* White for text on dark backgrounds */
    --text-dark: #333333;   /* Dark gray for text on light backgrounds */
    --accent: #4ecdc4;      /* Teal for secondary accents */
}

/* Main container styling */
.main {
    padding: 2rem;
    max-width: 1200px !important;
    margin: 0 auto;
    background-color: var(--light);
}

/* Header styling with improved padding */
.stHeader {
    background-color: var(--primary);
    padding: 2rem;
    border-radius: 12px;
    margin-bottom: 2.5rem;
    box-shadow: 0 4px 12px rgba(0,0,0,0.15);
}

.stHeader h1 {
    color: var(--white) !important;
    font-size: 2.2rem;
    font-weight: 700;
    margin: 0;
}

/* Result card with more breathing room */
.result-card {
    background-color: var(--white);
    padding: 2.5rem;
    border-radius: 12px;
    box-shadow: 0 4px 12px rgba(0,0,0,0.1);
    margin-bottom: 2.5rem;
}

/* Button styling with proper contrast */
.stButton > button {
    color: var(--white) !important;
    background-color: #E6F2FF !important;
    font-size: 16px !important;
    border-radius: 8px !important;
    font-weight: 500 !important;
    padding: 0.75rem 1.5rem !important;
    border: none !important;
    transition: all 0.3s !important;
    margin-top: 1rem !important;
    margin-bottom: 1.5rem !important;
}

.stButton > button:hover {
    background-color: var(--secondary) !important;
    transform: translateY(-2px) !important;
    box-shadow: 0 4px 8px rgba(0,0,0,0.1) !important;
}

/* Consistent form styling */
div[data-testid="stSelectbox"] label, 
.stTextArea label {
    color: var(--text-dark) !important;
    font-weight: 600;
    font-size: 1.1rem;
    margin-bottom: 0.5rem;
}

div[data-testid="stSelectbox"] div[data-baseweb="select"] {
    background-color: var(--white);
    border-radius: 8px;
    border: 1px solid #e0e0e0;
}

.stTextArea textarea {
    width: 100% !important;
    border-radius: 8px !important;
    padding: 12px;
    font-size: 1.1rem;
    border: 1px solid #e0e0e0 !important;
    background-color: var(--white);
    color: var(--text-dark) !important;
}

/* Disabled textarea styling */
.stTextArea textarea:disabled {
    background-color: #f8f9fa !important;
    color: #6c757d !important;
}

/* Typography with consistent spacing */
h1, h2, h3, h4, h5, h6 {
    margin-top: 1.5rem;
    margin-bottom: 1rem;
    color: var(--primary) !important;
    line-height: 1.3;
}

h1 { font-size: 2rem; font-weight: 700; }
h2 { font-size: 1.8rem; font-weight: 600; }
h3 { font-size: 1.5rem; font-weight: 600; }
h4 { font-size: 1.3rem; font-weight: 600; }

p, li {
    font-size: 1.1rem;
    line-height: 1.6;
    color: var(--text-dark) !important;
    margin-bottom: 1rem;
}

/* Sidebar improvements */
[data-testid="stSidebar"] {
    padding: 2rem 1.5rem;
    background-color: var(--light);
    border-right: 1px solid #e0e0e0;
}

[data-testid="stSidebar"] h1 {
    font-size: 1.5rem;
    margin-bottom: 1.5rem;
}

/* Tab consistency */
div[data-testid="stTabs"] {
    margin-top: 1rem;
}

div[data-testid="stTabs"] > div[data-testid="stTabsContent"] {
    padding: 1.5rem;
    background-color: var(--white);
    border-radius: 0 0 8px 8px;
    border: 1px solid #e0e0e0;
    border-top: none;
}

div[data-testid="stTabs"] button[role="tab"] {
    padding: 0.75rem 1rem;
    font-weight: 500;
}

/* Dataframe styling */
.dataframe {
    border-collapse: collapse;
    width: 100%;
    margin: 1rem 0;
}

.dataframe th {
    background-color: #f8f9fa;
    padding: 0.75rem;
    text-align: left;
    border-bottom: 2px solid #dee2e6;
}

.dataframe td {
    padding: 0.75rem;
    border-bottom: 1px solid #dee2e6;
}

/* Expander styling */
.streamlit-expanderHeader {
    font-weight: 600;
    color: var(--primary) !important;
}

/* Horizontal rule styling */
hr {
    margin: 2rem 0;
    border: 0;
    border-top: 1px solid #e0e0e0;
}

/* Fix for selectbox text color */
div[data-testid="stSelectbox"] div[data-baseweb="select"] span {
    color: var(--text-dark) !important;
}

div[data-testid="stSelectbox"] div[data-baseweb="select"] [data-baseweb="tag"] {
    color: var(--text-dark) !important;
    background-color: var(--white);
}

div[data-testid="stSelectbox"] [role="listbox"] [aria-selected="true"] {
    color: var(--text-dark) !important;
    background-color: #f8f9fa;
}

/* Consistent column spacing */
div[data-testid="column"] {
    padding: 0.5rem;
}

/* Chart styling */
div[data-testid="stArrow"] {
    display: none;
}

/* Tooltip styling improvements */
div[data-baseweb="tooltip"] {
    background-color: var(--dark);
    padding: 0.5rem 0.75rem;
    border-radius: 4px;
    font-size: 0.875rem;
}

/* Consistent margins for widgets */
div[data-testid="stVerticalBlock"] > div {
    margin-bottom: 1rem;
}

/* Fix vertical spacing between components */
.stTextArea {
    margin-bottom: 0.5rem !important;
}

/* Make button look better */
.stButton > button {
    margin-top: 0.5rem !important;
    margin-bottom: 1rem !important;
}

/* Remove the whitespace in the text area */
.stTextArea > div {
    margin-bottom: 0 !important;
}

/* Fix extra padding in the card div */
.result-card {
    padding-top: 1.5rem !important;
    margin-top: 0 !important;
}

/* Remove extra vertical padding in columns */
[data-testid="column"] {
    padding-top: 0 !important;
    padding-bottom: 0 !important;
}

/* Remove default margins from streamlit containers */
[data-testid="stVerticalBlock"] > div {
    margin-bottom: 0 !important; 
}

/* Fix the empty container issue */
.element-container {
    margin-bottom: 0 !important;
}

/* Fix spinner position */
.stSpinner {
    margin-bottom: 0 !important;
}

/* Fix any gap between spinner and result */
.stSpinner + div {
    margin-top: 0 !important;
}

/* Hide any empty containers without content */
.element-container:empty {
    display: none !important;
}

/* Remove extra padding from result container */
.block-container {
    padding-top: 5rem !important; /* clear the Streamlit toolbar */
    padding-bottom: 0 !important;
}

/* Style the expander to match other containers */
.streamlit-expanderHeader {
    background-color: white !important;
    border-radius: 8px !important;
    margin-top: 1rem !important;
    margin-bottom: 0 !important;
    box-shadow: 0 2px 5px rgba(0,0,0,0.05) !important;
}

/* Fix expander content padding */
.streamlit-expanderContent {
    background-color: white !important;
    border-bottom-left-radius: 8px !important;
    border-bottom-right-radius: 8px !important;
    padding: 1rem !important;
}
</style>
""",
    unsafe_allow_html=True,
)

# The optional source check runs only when a Groq API key is configured
SOURCE_CHECK = bool(os.getenv("GROQ_API_KEY"))

# Header
st.markdown(
    "<div class='stHeader'><h1>📰 Fake News Detection System</h1></div>",
    unsafe_allow_html=True,
)


# Load the saved models
@st.cache_resource(show_spinner="Loading the three models. The first visit takes a little longer...")
def load_models():
    try:
        # TensorFlow is slow to import, so load it after the page header is visible
        from model_loader import load_saved_model, load_tokenizer

        folder = Path(__file__).parent / "multi_source_model"
        lstm_model = load_saved_model(f"{folder}/lstm_fake_news_model.keras")
        cnn_model = load_saved_model(f"{folder}/cnn_fake_news_model.keras")
        bilstm_model = load_saved_model(f"{folder}/bilstm_fake_news_model.keras")

        # Load the tokenizer
        tokenizer = load_tokenizer(f"{folder}/tokenizer.pickle")

        return {
            "lstm": lstm_model,
            "cnn": cnn_model,
            "bilstm": bilstm_model,
            "tokenizer": tokenizer,
        }
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None


# Function to make predictions
def predict_news(text, models_dict, max_length=200):
    from tensorflow.keras.preprocessing.sequence import pad_sequences

    # Clean and preprocess text
    cleaned_text = clean_text(text)

    # Tokenize and pad
    tokenizer = models_dict["tokenizer"]
    sequence = tokenizer.texts_to_sequences([cleaned_text])
    padded = pad_sequences(
        sequence, maxlen=max_length, padding="post", truncating="post"
    )

    # Get predictions from each model
    results = {}
    for model_name, model in models_dict.items():
        if model_name != "tokenizer":
            pred = float(model.predict(padded, verbose=0)[0][0])
            results[model_name] = {
                "probability": pred,
                "prediction": "FAKE" if pred > 0.5 else "REAL",
            }

    # Create ensemble prediction
    if len(results) > 0:
        probs = [results[m]["probability"] for m in results]
        ensemble_prob = sum(probs) / len(probs)
        results["ensemble"] = {
            "probability": ensemble_prob,
            "prediction": "FAKE" if ensemble_prob > 0.5 else "REAL",
        }

    return results


# Function to create probability visualization
def create_prob_chart(results):
    models = list(results.keys())
    probs = [results[m]["probability"] for m in models]
    colors = [
        "salmon" if results[m]["prediction"] == "FAKE" else "lightgreen" for m in models
    ]

    fig, ax = plt.subplots(figsize=(6, 3))
    bars = ax.barh(models, probs, color=colors)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Probability of being fake news")
    ax.set_title("Model Predictions")
    ax.axvline(x=0.5, color="gray", linestyle="--", alpha=0.7)

    # Add probability values to bars
    for i, bar in enumerate(bars):
        ax.text(
            bar.get_width() + 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{probs[i]:.4f}",
            va="center",
        )

    plt.tight_layout()
    return fig


# Function to create confidence meter visualization
def create_confidence_meter(ensemble_prob):
    # Create a gauge chart showing confidence
    fig, ax = plt.subplots(figsize=(6, 3))

    # Create color gradient
    cmap = sns.color_palette("RdYlGn_r", 100)

    # Plot the gauge
    ax.barh(0, 1, color="lightgray", alpha=0.3, height=0.5)
    ax.barh(0, ensemble_prob, color=cmap[int(ensemble_prob * 99)], height=0.5)

    # Add a marker for the 0.5 threshold
    ax.axvline(x=0.5, color="gray", linestyle="--", alpha=0.7)

    # Remove y-axis ticks and labels
    ax.set_yticks([])
    ax.set_yticklabels([])

    # Set x-axis limits and labels
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])

    # Add title
    ax.set_title("Confidence Meter: Probability of Fake News")

    plt.tight_layout()
    return fig


# Ensemble confusion matrix on the 8,818 articles from unseen sources
# (training/evaluate.py)
def create_confusion_matrix():
    cm = np.array([[5478, 777], [218, 2345]])

    fig, ax = plt.subplots(figsize=(6, 3))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Real", "Fake"],
        yticklabels=["Real", "Fake"],
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Ensemble Confusion Matrix")

    plt.tight_layout()
    return fig


# Main sidebar
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Model Testing", "About"])


# Model Testing Page
if page == "Model Testing":
    # Load models
    models_dict = load_models()

    if models_dict is None:
        st.error(
            "Failed to load models. Please check if model files exist in the correct location."
        )
        st.stop()

    st.header("Test News Article")

    # Choose input method
    col1, col2 = st.columns([1, 3])

    with col1:
        st.markdown(
            '<p style="font-size:16px; font-weight:600; margin-top:1rem;">Input Method:</p>',
            unsafe_allow_html=True,
        )

    with col2:
        input_method = st.selectbox(
            "Input method", ["Try examples", "Enter text"], label_visibility="collapsed"
        )

    # Add session state initialization for tracking analysis state
    if "analyzed" not in st.session_state:
        st.session_state.analyzed = False
        st.session_state.results = None
        st.session_state.source_info = None

    # Example news articles
    # Both examples were written for this demo; they are not real articles
    example_real = (
        "The city council voted on Tuesday to approve a budget of 42 million dollars for road "
        "repairs and public transport over the next two years. The plan passed by nine votes to "
        "four after a three hour meeting. Council members who supported the measure said the "
        "money would pay for resurfacing on 18 main streets and for new buses on the busiest "
        "routes. Opponents said the spending should have been delayed until a review of last "
        "year's contracts was finished. A spokeswoman for the transport department said work "
        "would begin in March and that residents would be told about closures in advance. The "
        "council will publish a progress report in September, officials said."
    )
    example_fake = (
        "SHOCKING: Doctors are FURIOUS about this one kitchen trick they never wanted you to "
        "see! The elites and the corrupt mainstream media have been hiding the truth for years. "
        "Drinking coffee mixed with lemon juice melts all body fat overnight, and Big Pharma is "
        "terrified that ordinary Americans will find out. Wake up, people! They are lying to you "
        "so they can keep making billions from your sickness. A brave insider has finally "
        "exposed the whole evil scheme, and now the globalists want this story banned. Share "
        "this with everyone you love before they delete it forever!"
    )

    # Define callback function to run analysis
    def run_analysis():
        # Callbacks run before the script body, so read the text box's current
        # value here; news_text still holds the text from the previous run.
        if input_method == "Enter text":
            st.session_state.news_text = st.session_state.input_text
        st.session_state.empty_input = not st.session_state.news_text.strip()
        st.session_state.analyzed = not st.session_state.empty_input
        if st.session_state.empty_input:
            return
        st.session_state.analyzed_text = st.session_state.news_text
        # Get predictions
        st.session_state.results = predict_news(st.session_state.news_text, models_dict)
        # Get article source verification
        st.session_state.source_info = (
            verify_article_source(st.session_state.news_text) if SOURCE_CHECK else None
        )

    # Store text in session state
    if input_method == "Enter text":
        st.markdown(
            '<div style="margin-bottom: 0.5rem;"><p style="font-size:16px; font-weight:600;">Enter news text to analyze:</p></div>',
            unsafe_allow_html=True,
        )
        st.session_state.news_text = st.text_area(
            "News text", height=150, label_visibility="collapsed", key="input_text"
        )

        # Process button for text input
        if st.button("Analyze Text", key="analyze_input_text", on_click=run_analysis):
            pass
    else:
        col1, col2 = st.columns([1, 3])
        with col1:
            st.markdown(
                '<p style="font-size:16px; font-weight:600; margin-top:1rem;">Select an example:</p>',
                unsafe_allow_html=True,
            )
        with col2:
            example_option = st.selectbox(
                "Example",
                ["News report style", "Clickbait style"],
                label_visibility="collapsed",
            )

        st.session_state.news_text = (
            example_real if example_option == "News report style" else example_fake
        )

        st.markdown(
            '<div style="margin-bottom: 0.5rem;"><p style="font-size:16px; font-weight:600;">Example news text:</p></div>',
            unsafe_allow_html=True,
        )
        st.text_area(
            "Example text",
            st.session_state.news_text,
            height=150,
            disabled=True,
            label_visibility="collapsed",
        )

        # Process button for example text
        if st.button(
            "Analyze Example", key="analyze_example_text", on_click=run_analysis
        ):
            pass

    # Add a small margin before results
    st.markdown('<div style="margin-top: 1rem;"></div>', unsafe_allow_html=True)

    if st.session_state.get("empty_input"):
        st.warning("Please enter some news text to analyze.")

    # Display results section if analysis has been run
    # Hide the old verdict once the text changes, so it never sits next to other text
    if (
        st.session_state.analyzed
        and st.session_state.analyzed_text == st.session_state.news_text
    ):
        results = st.session_state.results
        source_info = st.session_state.source_info

        # Add a visible divider
        st.markdown(
            "<hr style='height:2px;border-width:0;color:#3d85c6;background-color:#3d85c6;margin-top:0.5rem;margin-bottom:1.5rem;'>",
            unsafe_allow_html=True,
        )

        # Instead of using a container div, just display results directly
        # Overall result based on ensemble
        ensemble_prob = results["ensemble"]["probability"]
        ensemble_pred = results["ensemble"]["prediction"]

        # Display prediction with appropriate color
        if ensemble_pred == "REAL":
            st.markdown(
                f"<h2 style='color:#28a745'>✅ Verdict: Likely REAL news ({(1 - ensemble_prob):.2%} confidence)</h2>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"<h2 style='color:#dc3545'>⚠️ Verdict: Likely FAKE news ({ensemble_prob:.2%} confidence)</h2>",
                unsafe_allow_html=True,
            )

        # The models were trained on articles with at least 20 meaningful words
        if len(clean_text(st.session_state.news_text).split()) < 20:
            st.warning(
                "This text is very short. The models were trained on full articles, "
                "so this verdict is not reliable."
            )

        if source_info:
            # Add source verification section
            st.markdown("<hr>", unsafe_allow_html=True)
            st.subheader("Source Verification")

            # Create a badge based on the confidence level
            confidence_badge = {
                "high": '<span style="background-color:#28a745;color:white;padding:5px 10px;border-radius:10px;font-size:0.9em;">High Confidence</span>',
                "medium": '<span style="background-color:#ffc107;color:black;padding:5px 10px;border-radius:10px;font-size:0.9em;">Medium Confidence</span>',
                "low": '<span style="background-color:#dc3545;color:white;padding:5px 10px;border-radius:10px;font-size:0.9em;">Low Confidence</span>',
            }

            # Create authenticity badge
            authenticity_badge = {
                "Likely authentic": '<span style="background-color:#28a745;color:white;padding:5px 10px;border-radius:10px;font-size:0.9em;">Likely Authentic</span>',
                "Potentially misleading": '<span style="background-color:#dc3545;color:white;padding:5px 10px;border-radius:10px;font-size:0.9em;">Potentially Misleading</span>',
                "Cannot determine": '<span style="background-color:#6c757d;color:white;padding:5px 10px;border-radius:10px;font-size:0.9em;">Cannot Determine</span>',
            }

            if source_info["source_found"]:
                st.markdown(
                    f"<p style='font-size:1.1rem;'>🔍 <strong>Source identified by AI:</strong> {confidence_badge[source_info['confidence']]}</p>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f"<p style='font-size:1.1rem;'>{source_info['source']}</p>",
                    unsafe_allow_html=True,
                )

                # If we have authenticity assessment information
                if (
                    "authenticity" in source_info
                    and source_info["authenticity"] in authenticity_badge
                ):
                    st.markdown(
                        f"<p style='font-size:1.1rem;'>⚖️ <strong>Authenticity assessment:</strong> {authenticity_badge[source_info['authenticity']]}</p>",
                        unsafe_allow_html=True,
                    )

                # If we have red flags
                if (
                    "red_flags" in source_info
                    and source_info["red_flags"] != "None detected"
                ):
                    st.markdown(
                        f"<p style='font-size:1.1rem;'>🚩 <strong>Red flags detected:</strong></p>",
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        f"<p>{source_info['red_flags']}</p>",
                        unsafe_allow_html=True,
                    )

                # Add detailed reasoning in expander
                if "details" in source_info and source_info["details"]:
                    with st.expander("See detailed analysis"):
                        st.markdown(
                            f"<p>{source_info['details']}</p>",
                            unsafe_allow_html=True,
                        )
            else:
                st.markdown(
                    "<p style='font-size:1.1rem;'>⚠️ <strong>Source could not be verified</strong></p>",
                    unsafe_allow_html=True,
                )
                with st.expander("See details"):
                    st.markdown(
                        f"<p><em>{source_info['details']}</em></p>",
                        unsafe_allow_html=True,
                    )

        col3, col4 = st.columns(2)
        with col3:
            # Display confidence meter
            st.subheader("Confidence Meter")
            st.pyplot(create_confidence_meter(ensemble_prob))
        with col4:
            # Display individual model results
            st.subheader("Model Predictions")
            st.pyplot(create_prob_chart(results))

        # Create a dataframe for the detailed results
        model_names = []
        predictions = []
        probabilities = []

        for model_name, result in results.items():
            model_names.append(model_name.upper())
            predictions.append(result["prediction"])
            probabilities.append(f"{result['probability']:.4f}")

        # Create and display the dataframe
        results_df = pd.DataFrame(
            {
                "Model": model_names,
                "Prediction": predictions,
                "Probability of being fake": probabilities,
            }
        )

        st.dataframe(
            results_df,
            height=200,
            width="stretch",
        )

        # Show additional information about the analysis
        with st.expander("See text preprocessing details"):
            st.write("Original text:")
            st.text_area(
                "Original text",
                st.session_state.news_text,
                height=150,
                key="original_text",
                label_visibility="hidden",
            )

            st.write("Preprocessed text:")
            st.text_area(
                "Preprocessed text",
                clean_text(st.session_state.news_text),
                height=150,
                key="preprocessed_text",
                label_visibility="hidden",
            )

    # Display model performance
    st.header("Model Performance")
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Model Comparison")
        # Accuracy on sources never used in training (training/evaluate.py)
        model_names = ["LSTM", "CNN", "BiLSTM", "Ensemble"]
        real_correct = [87.3, 84.3, 87.1, 87.6]
        fake_correct = [89.9, 90.0, 91.5, 91.5]

        fig, ax = plt.subplots(figsize=(6, 3.16))
        x = np.arange(len(model_names))
        for offset, values, label, color in (
            (-0.2, real_correct, "Real articles", "#4e79a7"),
            (0.2, fake_correct, "Fake articles", "#e15759"),
        ):
            bars = ax.bar(x + offset, values, 0.38, label=label, color=color)
            ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
        ax.set_xticks(x, model_names)
        ax.set_ylim(0, 125)
        ax.set_yticks(range(0, 101, 25))
        ax.set_ylabel("Correct (%)")
        ax.set_title("Accuracy on Unseen Sources")
        ax.legend(loc="upper center", ncols=2, fontsize=8, frameon=False)

        plt.tight_layout()
        st.pyplot(fig)

    with col2:
        st.subheader("Confusion Matrix")
        st.pyplot(create_confusion_matrix())

    st.caption(
        "Measured on 8,818 articles from 10 news outlets and 62 unreliable sites "
        "that were never used in training. About 1 in 8 real articles is still "
        "labelled fake, so do not treat a verdict as proof."
    )


# About Page
elif page == "About":
    st.header("About This Application")

    st.markdown("""
    ## Fake News Detection System
    
    This application uses deep learning models to detect fake news articles. The system employs three different neural network architectures:
    
    1. **LSTM (Long Short-Term Memory):** Good at capturing long-term dependencies in text.
    2. **CNN (Convolutional Neural Network):** Effective at identifying local patterns like n-grams.
    3. **BiLSTM (Bidirectional LSTM):** Processes text in both forward and backward directions for better context understanding.
    
    ### How It Works
    
    1. Text preprocessing: Removes website boilerplate, stopwords, punctuation, and non-alphabetic characters
    2. Text tokenization: Converts words to numerical sequences
    3. Model prediction: Each model evaluates the text independently
    4. Ensemble decision: Combines all model predictions for better accuracy
    
    ### Dataset
    
    The models were trained on about 196,000 articles: real news from Reuters, Indian newspapers and more than 130 other outlets, and fake news from sites known to be unreliable. Articles are labelled by their source, not fact-checked one by one.
    
    ### Model Performance
    
    On sources never used in training, the ensemble correctly identifies 87.6% of real articles (10 news outlets) and 91.5% of fake ones (62 unreliable sites), an average of 89.5%.
    
    **Limitation:** the models judge writing style and topic; they do not check facts. About 1 in 8 real articles from new outlets is labelled fake, and US outlets such as NPR, CNN and The New York Times are the weakest area. Do not treat a verdict as proof.
        """)

    st.markdown("### Model Architecture")

    # Display model architectures
    architectures = {
        "LSTM": """
        ```
        Embedding Layer (100 dimensions)
        SpatialDropout1D(0.3)
        LSTM(64)
        Dropout(0.2)
        Dense(16, activation="relu")
        Dense(1, activation="sigmoid")
        ```
        """,
        "CNN": """
        ```
        Embedding Layer (100 dimensions)
        SpatialDropout1D(0.3)
        Conv1D(filters=128, kernel_size=5, activation='relu')
        GlobalMaxPooling1D()
        Dense(64, activation='relu')
        Dropout(0.3)
        Dense(1, activation='sigmoid')
        ```
        """,
        "BiLSTM": """
        ```
        Embedding Layer (100 dimensions)
        SpatialDropout1D(0.3)
        Bidirectional(LSTM(64))
        Dropout(0.2)
        Dense(32, activation='relu')
        Dropout(0.2)
        Dense(1, activation='sigmoid')
        ```
        """,
    }

    tabs = st.tabs(["LSTM", "CNN", "BiLSTM"])

    for i, (model_name, architecture) in enumerate(architectures.items()):
        with tabs[i]:
            st.markdown(f"#### {model_name} Architecture")
            st.markdown(architecture)
