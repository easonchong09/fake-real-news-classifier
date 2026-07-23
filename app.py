
import html
import re
from pathlib import Path

import joblib
import numpy as np
import streamlit as st


# ---------------------------------------------------------
# Application configuration
# ---------------------------------------------------------

st.set_page_config(
    page_title="Fake and Real News Classifier",
    page_icon="📰",
    layout="centered"
)


# ---------------------------------------------------------
# Text-cleaning function
# ---------------------------------------------------------

def clean_text_for_modelling(text):
    """
    Apply the same lightweight cleaning used during training.
    """

    text = str(text)
    text = html.unescape(text)

    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # Remove URLs
    text = re.sub(
        r"http\S+|www\.\S+",
        " ",
        text
    )

    # Remove common Reuters source marker
    text = re.sub(
        r"\bREUTERS\b",
        " ",
        text,
        flags=re.IGNORECASE
    )

    # Remove non-printable characters
    text = re.sub(
        r"[\x00-\x1F\x7F-\x9F]",
        " ",
        text
    )

    # Standardise whitespace
    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


# ---------------------------------------------------------
# Load model
# ---------------------------------------------------------

@st.cache_resource
def load_model():
    """
    Load the trained classification pipeline once.
    """

    model_file = Path(
        "fake_real_news_classifier.joblib"
    )

    if not model_file.exists():
        raise FileNotFoundError(
            "The trained model file could not be found."
        )

    return joblib.load(model_file)


try:
    model = load_model()

except Exception as error:
    st.error(
        f"Unable to load the trained model: {error}"
    )
    st.stop()


# ---------------------------------------------------------
# Helper function for score display
# ---------------------------------------------------------

def obtain_model_score(model, text):
    """
    Return probabilities when supported or a decision score
    for classifiers such as LinearSVC.
    """

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(
            [text]
        )[0]

        return {
            "score_type": "probability",
            "fake_score": float(probabilities[0]),
            "real_score": float(probabilities[1])
        }

    if hasattr(model, "decision_function"):
        decision_score = model.decision_function(
            [text]
        )

        decision_score = float(
            np.ravel(decision_score)[0]
        )

        return {
            "score_type": "decision_score",
            "decision_score": decision_score
        }

    return {
        "score_type": "unavailable"
    }


# ---------------------------------------------------------
# User interface
# ---------------------------------------------------------

st.title("📰 Fake and Real News Classifier")

st.write(
    """
    Enter a news headline and article body below. The system
    will classify the submitted text as **Fake News** or
    **Real News** based on patterns learned from the training
    dataset.
    """
)

st.info(
    """
    This application is a machine-learning demonstration.
    It does not verify claims against external evidence and
    should not be treated as a professional fact-checking tool.
    """
)

news_title = st.text_input(
    "News title",
    placeholder="Enter the article headline"
)

news_article = st.text_area(
    "News article",
    height=250,
    max_chars=10000,
    placeholder="Paste or type the news article here"
)

character_count = len(
    news_title + news_article
)

st.caption(
    f"Characters entered: {character_count:,}"
)

predict_button = st.button(
    "Classify News",
    type="primary",
    use_container_width=True
)


# ---------------------------------------------------------
# Prediction
# ---------------------------------------------------------

if predict_button:

    combined_input = (
        f"{news_title} {news_article}"
    ).strip()

    if not combined_input:
        st.warning(
            "Please enter a title or article body before classification."
        )

    elif len(combined_input.split()) < 5:
        st.warning(
            "Please provide more text so that the model has "
            "enough information for classification."
        )

    else:
        cleaned_input = clean_text_for_modelling(
            combined_input
        )

        if not cleaned_input:
            st.warning(
                "No usable text remained after cleaning."
            )

        else:
            prediction = model.predict(
                [cleaned_input]
            )[0]

            score_information = obtain_model_score(
                model,
                cleaned_input
            )

            if prediction == 1:
                st.success(
                    "Prediction: Real News"
                )
            else:
                st.error(
                    "Prediction: Fake News"
                )

            if (
                score_information["score_type"]
                == "probability"
            ):
                fake_probability = (
                    score_information["fake_score"]
                )

                real_probability = (
                    score_information["real_score"]
                )

                st.subheader(
                    "Prediction probabilities"
                )

                probability_col1, probability_col2 = (
                    st.columns(2)
                )

                with probability_col1:
                    st.metric(
                        "Fake News",
                        f"{fake_probability * 100:.2f}%"
                    )

                with probability_col2:
                    st.metric(
                        "Real News",
                        f"{real_probability * 100:.2f}%"
                    )

            elif (
                score_information["score_type"]
                == "decision_score"
            ):
                decision_score = (
                    score_information["decision_score"]
                )

                st.subheader(
                    "Model decision score"
                )

                st.metric(
                    "Decision score",
                    f"{decision_score:.4f}"
                )

                st.caption(
                    """
                    A positive score favours the real-news class,
                    while a negative score favours the fake-news
                    class. This score is not a probability.
                    """
                )

            with st.expander(
                "View cleaned model input"
            ):
                st.write(cleaned_input)


# ---------------------------------------------------------
# Limitations
# ---------------------------------------------------------

st.divider()

st.subheader("Important limitations")

st.write(
    """
    - The model learns statistical patterns from the Kaggle
      training dataset.
    - It does not search the internet or check authoritative
      sources.
    - Predictions may be influenced by publisher style,
      wording, topic and source-specific formatting.
    - New articles from different time periods or publishers
      may produce less reliable results.
    """
)
