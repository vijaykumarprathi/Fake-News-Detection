"""
Streamlit web application for the Fake News Detection System.

Connects to the pre-trained TF-IDF + Logistic Regression pipeline saved at
`model/fake_news_model.pkl` and logs real user predictions in SQLite at
`database/predictions.db`.
"""

from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
import sqlite3
import joblib
import pandas as pd
import streamlit as st

# Project directory and artifact paths
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "fake_news_model.pkl"
DATABASE_DIR = BASE_DIR / "database"
DB_PATH = DATABASE_DIR / "predictions.db"

# Input validation thresholds
MIN_CHAR_LENGTH = 30
MIN_WORD_COUNT = 5

# Class mapping matching train_model.py (0 = Fake, 1 = Real)
LABEL_NAMES = {0: "FAKE", 1: "REAL"}


@contextmanager
def _db_connection(db_path: Path = DB_PATH):
    """Context manager that commits/rolls back and reliably closes SQLite connections."""
    conn = sqlite3.connect(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path = DB_PATH) -> None:
    """Create the database directory and prediction_history table if needed."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with _db_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                article_preview TEXT NOT NULL,
                article_text TEXT NOT NULL,
                prediction TEXT NOT NULL,
                confidence REAL NOT NULL,
                word_count INTEGER NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )


def save_prediction(
    article_text: str,
    prediction: str,
    confidence: float,
    db_path: Path = DB_PATH,
) -> None:
    """Insert a verified prediction record into SQLite."""
    preview = article_text[:140] + ("..." if len(article_text) > 140 else "")
    word_count = len(article_text.split())
    created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with _db_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO prediction_history (
                article_preview,
                article_text,
                prediction,
                confidence,
                word_count,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (preview, article_text, prediction, round(confidence, 2), word_count, created_at),
        )


def fetch_history(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Fetch all prediction records ordered from newest to oldest."""
    with _db_connection(db_path) as conn:
        return pd.read_sql_query(
            """
            SELECT
                id AS ID,
                created_at AS Timestamp,
                prediction AS Prediction,
                ROUND(confidence, 2) AS "Confidence (%)",
                word_count AS Words,
                article_preview AS "Article Preview"
            FROM prediction_history
            ORDER BY id DESC
            """,
            conn,
        )


def clear_history(db_path: Path = DB_PATH) -> int:
    """Delete all rows from prediction_history and return deleted row count."""
    with _db_connection(db_path) as conn:
        cursor = conn.execute("DELETE FROM prediction_history")
        return cursor.rowcount


@st.cache_resource(show_spinner="Loading trained classification pipeline...")
def load_trained_pipeline(model_path_str: str):
    """Load the pre-trained joblib pipeline without retraining."""
    model_path = Path(model_path_str)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model file not found at '{model_path}'. "
            "Please run `python train_model.py` first."
        )
    return joblib.load(model_path)


def validate_article_input(raw_text: str) -> tuple[bool, str, str]:
    """Validate that article text is non-empty and sufficiently informative."""
    cleaned = " ".join(raw_text.split())
    if not cleaned:
        return False, "Please enter or paste a news article before clicking Detect News.", ""

    word_count = len(cleaned.split())
    if len(cleaned) < MIN_CHAR_LENGTH or word_count < MIN_WORD_COUNT:
        return (
            False,
            (
                f"Input is too short for reliable classification "
                f"({len(cleaned)} characters, {word_count} words). "
                f"Please provide at least {MIN_CHAR_LENGTH} characters and {MIN_WORD_COUNT} words."
            ),
            cleaned,
        )
    return True, "", cleaned


def predict_news(pipeline, text: str) -> dict:
    """Run inference on validated text and return label plus class probabilities."""
    pred_class = int(pipeline.predict([text])[0])
    probabilities = pipeline.predict_proba([text])[0]
    classes = list(pipeline.classes_)

    fake_idx = classes.index(0)
    real_idx = classes.index(1)
    pred_idx = classes.index(pred_class)

    return {
        "label": LABEL_NAMES.get(pred_class, str(pred_class)),
        "confidence": float(probabilities[pred_idx] * 100.0),
        "fake_prob": float(probabilities[fake_idx] * 100.0),
        "real_prob": float(probabilities[real_idx] * 100.0),
        "word_count": len(text.split()),
        "char_count": len(text),
    }


def inject_custom_styles() -> None:
    """Apply clean, theme-aware responsive styling."""
    st.markdown(
        """
        <style>
        .hero-box {
            padding: 1.4rem 1.6rem;
            border-radius: 14px;
            border: 1px solid rgba(128, 128, 128, 0.25);
            background: linear-gradient(135deg, rgba(37, 99, 235, 0.10), rgba(16, 185, 129, 0.08));
            margin-bottom: 1.25rem;
        }
        .hero-title {
            font-size: 1.9rem;
            font-weight: 700;
            margin-bottom: 0.35rem;
        }
        .hero-subtitle {
            font-size: 1rem;
            opacity: 0.88;
            margin-bottom: 0;
        }
        .result-card {
            padding: 1.25rem 1.4rem;
            border-radius: 12px;
            margin-top: 1rem;
            margin-bottom: 1rem;
        }
        .result-real {
            border: 1px solid rgba(16, 185, 129, 0.45);
            background-color: rgba(16, 185, 129, 0.10);
        }
        .result-fake {
            border: 1px solid rgba(239, 68, 68, 0.45);
            background-color: rgba(239, 68, 68, 0.10);
        }
        .badge {
            display: inline-block;
            padding: 0.28rem 0.75rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.9rem;
            letter-spacing: 0.04em;
        }
        .badge-real {
            background-color: #10b981;
            color: #ffffff;
        }
        .badge-fake {
            background-color: #ef4444;
            color: #ffffff;
        }
        .disclaimer-box {
            padding: 0.9rem 1.1rem;
            border-radius: 10px;
            border-left: 4px solid #f59e0b;
            background-color: rgba(245, 158, 11, 0.10);
            font-size: 0.92rem;
            margin-top: 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_disclaimer() -> None:
    """Render the mandatory fact-verification disclaimer."""
    st.markdown(
        """
        <div class="disclaimer-box">
            <strong>Disclaimer:</strong> Predictions are generated by a machine learning model
            trained on historical news text patterns (TF-IDF + Logistic Regression). They represent
            statistical likelihoods—<strong>not independent fact-checking or authoritative verification</strong>.
            Always cross-check important claims with trusted journalism and primary sources.
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_home_tab(pipeline, model_error: str | None) -> None:
    """Render the Home page introduction and interactive news detection workspace."""
    st.subheader("Home — Welcome to the Fake News Detection Dashboard")
    st.write(
        "Paste a news headline or full article below to analyze its writing patterns using "
        "a trained **TF-IDF Vectorizer + Logistic Regression** pipeline. Every valid check "
        "is logged automatically in a local **SQLite** database so you can review your history."
    )

    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Classifier", "Logistic Regression")
    col_b.metric("Text Features", "TF-IDF Vectorizer")
    col_c.metric("Storage", "SQLite (Local)")

    st.divider()
    st.markdown("### Analyze a News Article")

    if model_error:
        st.error(model_error)
        render_disclaimer()
        return

    article_input = st.text_area(
        label="Enter or paste news headline / article text",
        height=240,
        placeholder=(
            "Paste the news headline and article body here (minimum 30 characters and 5 words)..."
        ),
        key="news_article_input",
    )

    btn_col, info_col = st.columns([1, 3])
    with btn_col:
        detect_clicked = st.button("Detect News", type="primary", width="stretch")
    with info_col:
        trimmed = " ".join(article_input.split())
        st.caption(
            f"Current input: {len(trimmed)} characters | {len(trimmed.split()) if trimmed else 0} words"
        )

    if detect_clicked:
        is_valid, validation_msg, cleaned_text = validate_article_input(article_input)
        if not is_valid:
            st.warning(validation_msg)
        else:
            try:
                result = predict_news(pipeline, cleaned_text)
                save_prediction(cleaned_text, result["label"], result["confidence"])
                st.session_state["last_result"] = result
            except sqlite3.Error as db_exc:
                st.error(f"Prediction succeeded, but saving to SQLite failed: {db_exc}")
            except Exception as exc:
                st.error(f"An error occurred while analyzing the article: {exc}")

    last_result = st.session_state.get("last_result")
    if last_result:
        is_real = last_result["label"] == "REAL"
        card_class = "result-real" if is_real else "result-fake"
        badge_class = "badge-real" if is_real else "badge-fake"

        st.markdown(
            f"""
            <div class="result-card {card_class}">
                <span class="badge {badge_class}">{last_result['label']}</span>
                <h4 style="margin-top: 0.7rem; margin-bottom: 0.3rem;">
                    Prediction: {last_result['label']} ({last_result['confidence']:.2f}% confidence)
                </h4>
                <p style="margin-bottom: 0;">
                    Analyzed {last_result['word_count']} words ({last_result['char_count']} characters).
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        prob_col1, prob_col2 = st.columns(2)
        with prob_col1:
            st.metric("REAL Probability", f"{last_result['real_prob']:.2f}%")
            st.progress(min(max(last_result["real_prob"] / 100.0, 0.0), 1.0))
        with prob_col2:
            st.metric("FAKE Probability", f"{last_result['fake_prob']:.2f}%")
            st.progress(min(max(last_result["fake_prob"] / 100.0, 0.0), 1.0))

    render_disclaimer()


def render_history_tab() -> None:
    """Render SQLite prediction history with filtering and confirmed clearing."""
    st.subheader("Prediction History (SQLite)")

    try:
        history_df = fetch_history()
    except sqlite3.Error as exc:
        st.error(f"Could not read prediction history from SQLite: {exc}")
        return

    total_count = len(history_df)
    real_count = int((history_df["Prediction"] == "REAL").sum()) if total_count else 0
    fake_count = int((history_df["Prediction"] == "FAKE").sum()) if total_count else 0

    m1, m2, m3 = st.columns(3)
    m1.metric("Total Predictions", total_count)
    m2.metric("Predicted REAL", real_count)
    m3.metric("Predicted FAKE", fake_count)

    if total_count == 0:
        st.info(
            "No predictions have been recorded yet. Submit a valid news article on the "
            "**Home & Detector** tab to create your first entry."
        )
        return

    filter_choice = st.selectbox(
        "Filter by prediction label",
        options=["All", "REAL", "FAKE"],
        index=0,
    )
    filtered_df = (
        history_df
        if filter_choice == "All"
        else history_df[history_df["Prediction"] == filter_choice]
    )

    st.dataframe(filtered_df, width="stretch", hide_index=True)

    st.divider()
    if st.button("Clear History", type="secondary"):
        st.session_state["confirm_clear_history"] = True

    if st.session_state.get("confirm_clear_history", False):
        st.warning(
            "Are you sure you want to permanently delete all prediction history records? "
            "This action cannot be undone."
        )
        confirm_col, cancel_col, _ = st.columns([1, 1, 3])
        with confirm_col:
            if st.button("Yes, Delete All", type="primary", width="stretch"):
                try:
                    deleted = clear_history()
                    st.session_state["confirm_clear_history"] = False
                    st.session_state.pop("last_result", None)
                    st.success(f"Cleared {deleted} record(s) from prediction history.")
                    st.rerun()
                except sqlite3.Error as exc:
                    st.error(f"Failed to clear SQLite history: {exc}")
        with cancel_col:
            if st.button("Cancel", width="stretch"):
                st.session_state["confirm_clear_history"] = False
                st.rerun()


def render_how_it_works_tab() -> None:
    """Explain the end-to-end NLP and ML classification workflow."""
    st.subheader("How It Works")
    st.markdown(
        """
        This application classifies news text by passing it through a saved Scikit-learn
        pipeline (`model/fake_news_model.pkl`) without retraining on the fly:

        1. **Input Normalization & Validation**
           Extra whitespace is cleaned and short or empty inputs (under 30 characters or 5 words)
           are rejected before inference.
        2. **TF-IDF Vectorization (`TfidfVectorizer`)**
           The trained vectorizer converts words into numerical weights (Term Frequency–Inverse
           Document Frequency), down-weighting common English stop words and overly frequent terms.
           During training, the vectorizer was fitted **only on the 80% training split** to
           prevent data leakage.
        3. **Classification (`LogisticRegression`)**
           The Logistic Regression classifier evaluates the TF-IDF feature vector and outputs
           class probabilities for **REAL (`1`)** and **FAKE (`0`)**.
        4. **Confidence & SQLite Logging**
           The predicted label and confidence percentage are shown immediately in the dashboard
           and stored in `database/predictions.db` using Python's built-in `sqlite3` module.
        """
    )


def render_about_tab() -> None:
    """Display project architecture, dataset details, real metrics, and disclaimer."""
    st.subheader("About This Project")
    st.markdown(
        """
        **Fake News Detection System Using Machine Learning** is a Python mini project built to
        demonstrate how classic Natural Language Processing and supervised classification can be
        deployed in an interactive web dashboard.

        #### Technology Stack
        - **Python** — Core programming language
        - **Streamlit** — Interactive web dashboard
        - **Pandas** — Dataset loading, cleaning, and history display
        - **Scikit-learn & Joblib** — `TfidfVectorizer` + `LogisticRegression` pipeline (`model/fake_news_model.pkl`)
        - **SQLite (`sqlite3`)** — Local relational database (`database/predictions.db`)

        #### Dataset & Measured Evaluation Results (`train_model.py`)
        - **Source:** Kaggle Fake and Real News Dataset (`Fake.csv` + `True.csv`)
        - **Cleaned Dataset Size:** `38,656` unique articles (`21,195` Real, `17,461` Fake)
        - **Split:** `80%` training (`30,924` articles) / `20%` stratified testing (`7,732` articles)
        - **Measured Test Accuracy:** `98.07%` (`0.9807`)
        - **Measured Test Macro F1-score:** `98.05%` (`0.9805`)

        #### Known Limitations
        - Models trained on a specific historical corpus may reflect style patterns (e.g., phrasing
          or wire-service formatting) from that dataset and may perform differently on new topics,
          short social posts, or breaking news.
        """
    )
    render_disclaimer()


def main() -> None:
    """Initialize state, load artifacts safely, and render the Streamlit dashboard."""
    st.set_page_config(
        page_title="Fake News Detection System",
        page_icon="📰",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_styles()

    db_error = None
    try:
        init_db()
    except sqlite3.Error as exc:
        db_error = f"Database initialization error: {exc}"

    pipeline = None
    model_error = None
    try:
        pipeline = load_trained_pipeline(str(MODEL_PATH))
    except Exception as exc:
        model_error = f"Unable to load trained model: {exc}"

    # Sidebar status summary
    with st.sidebar:
        st.header("System Status")
        if model_error:
            st.error("Model: Not Loaded")
        else:
            st.success("Model: Ready (`fake_news_model.pkl`)")

        if db_error:
            st.error("Database: Error")
        else:
            st.success("Database: Connected (`predictions.db`)")

        st.markdown("---")
        st.markdown("**Quick Guide**")
        st.caption(
            "1. Open **Home & Detector**\n"
            "2. Paste a news article (30+ chars, 5+ words)\n"
            "3. Click **Detect News**\n"
            "4. Review logs in **Prediction History**"
        )

    st.markdown(
        """
        <div class="hero-box">
            <div class="hero-title">📰 Fake News Detection System</div>
            <p class="hero-subtitle">
                Machine Learning news classifier powered by TF-IDF, Logistic Regression, Streamlit, and SQLite
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if db_error:
        st.error(db_error)

    home_tab, history_tab, how_tab, about_tab = st.tabs(
        [
            "🏠 Home & Detector",
            "📜 Prediction History",
            "⚙️ How It Works",
            "ℹ️ About Project",
        ]
    )

    with home_tab:
        render_home_tab(pipeline, model_error)
    with history_tab:
        render_history_tab()
    with how_tab:
        render_how_it_works_tab()
    with about_tab:
        render_about_tab()


if __name__ == "__main__":
    main()
