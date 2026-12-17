# Fake News Detection System Using Machine Learning

A beginner-friendly Python mini project that classifies news articles as real or fake using Natural Language Processing (TF-IDF Vectorization) and Machine Learning (Logistic Regression), served through a Streamlit web interface with SQLite prediction logging.

## Planned Tech Stack

- **Language:** Python
- **Web UI:** Streamlit
- **Data Processing:** Pandas
- **Machine Learning:** Scikit-learn (`TfidfVectorizer` + `LogisticRegression`), `joblib`
- **Database:** SQLite (`sqlite3`, built into Python's standard library)

## Project Structure

```text
fake_news_detection/
├── dataset/
│   ├── Fake.csv            # Fake news articles (Kaggle dataset)
│   └── True.csv            # Real news articles (Kaggle dataset)
├── model/
│   └── fake_news_model.pkl # Saved TF-IDF + Logistic Regression pipeline
├── database/
│   └── predictions.db      # SQLite database storing user prediction history
├── app.py                  # Streamlit web dashboard
├── train_model.py          # Data loading, stratified training, evaluation, and saving script
├── requirements.txt        # Python package dependencies
└── README.md               # Project overview, setup steps, and documentation
```

## Environment Setup & Launch

1. Install dependencies (if not already installed):
   ```powershell
   pip install -r requirements.txt
   ```
2. (Optional — only if retraining is needed) Train and evaluate the model:
   ```powershell
   python train_model.py
   ```
3. Launch the Streamlit web application:
   ```powershell
   python -m streamlit run app.py
   ```

## Current Status

- **Dataset Integration:** Verified `Fake.csv` and `True.csv` (`38,656` cleaned unique articles).
- **Model Training:** Trained `TfidfVectorizer` + `LogisticRegression` on an 80/20 stratified split (`98.07%` test accuracy) and saved to `model/fake_news_model.pkl`.
- **Web Application:** Complete Streamlit dashboard with SQLite prediction logging in `app.py`.
