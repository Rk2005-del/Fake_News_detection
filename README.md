# Fake News Detection Using Machine Learning

## Project Overview

This project implements a Machine Learning-based Fake News Detection system that classifies news articles into two categories: **Fake News** and **Real News**.

The system uses Natural Language Processing (NLP) techniques, particularly TF-IDF (Term Frequency–Inverse Document Frequency), to convert textual news data into numerical features. Multiple machine learning classification algorithms are trained and evaluated to identify the best-performing model.

## Objectives

- Detect potentially fake and real news articles using Machine Learning.
- Convert textual data into numerical representations using TF-IDF.
- Compare multiple classification algorithms.
- Perform hyperparameter tuning using GridSearchCV.
- Evaluate model performance using classification metrics.
- Save the trained model for future predictions and deployment.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- NLTK (if used during preprocessing)
- Matplotlib
- Seaborn
- Joblib
- Jupyter Notebook / Google Colab

## Project Workflow

1. Data Collection
2. Data Cleaning and Preprocessing
3. Exploratory Data Analysis (EDA)
4. Text Vectorization using TF-IDF
5. Model Training
6. Hyperparameter Tuning
7. Model Evaluation
8. Best Model Selection
10. Prediction on New News Articles

## TF-IDF Feature Extraction

TF-IDF is used to convert news articles into numerical feature vectors.

The following configuration was used:

```python
TfidfVectorizer(
    max_features=20000,
    stop_words='english',
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    sublinear_tf=True
)
```

### Parameter Explanation

| Parameter | Description |
|---|---|
| max_features=20000 | Limits vocabulary to 20,000 features |
| stop_words='english' | Removes common English stopwords |
| ngram_range=(1,2) | Considers unigrams and bigrams |
| min_df=2 | Ignores terms appearing in fewer than 2 documents |
| max_df=0.95 | Ignores terms appearing in more than 95% of documents |
| sublinear_tf=True | Applies logarithmic term-frequency scaling |

The vectorizer is fitted only on training data to prevent data leakage.

## Machine Learning Models

Three classification algorithms were implemented and compared:

### 1. Logistic Regression
A linear classification algorithm used to predict whether a news article belongs to the fake or real category.

### 2. Multinomial Naive Bayes
A probabilistic classification algorithm based on Bayes' theorem, commonly used for text classification.

### 3. Linear Support Vector Machine (SVM)
A linear classification algorithm that finds an optimal decision boundary between fake and real news classes.

## Hyperparameter Tuning

GridSearchCV was used to find the best hyperparameters for each model.

Configuration:

- Cross-validation: 5-fold
- Scoring metric: Macro F1-score
- Parallel processing: All available CPU cores (`n_jobs=-1`)

The best estimator from each model was stored for comparison.

## Model Evaluation

Models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Classification Report
- Confusion Matrix

The evaluation process helps identify how effectively the model classifies fake and real news.

## Model Performance

The selected Linear SVM model achieved the following initial results:

| Metric | Score |
|---|---:|
| Training Accuracy | 99.70% |
| Testing Accuracy | 97.10% |

**Note:** These are the observed accuracy scores from the current experiment. Accuracy alone does not establish reliable fake-news verification. Class-wise precision, recall, F1-score and external validation are also important.

## Model Saving

The trained model and TF-IDF vectorizer are saved using Joblib.

```python
joblib.dump(best_model, "best_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")
```

These files allow predictions on new news articles without retraining the model.

## Making Predictions

Load the saved model and vectorizer:

```python
import joblib

model = joblib.load("best_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")
```

Create a prediction function:

```python
def predict_message(message):

    message_vec = vectorizer.transform([message])

    prediction = model.predict(message_vec)

    return prediction[0]
```

Test the model:

```python
test_news = [
    "Scientists have discovered a new species of marine animal.",
    "The government announced new economic policies."
]

for news in test_news:

    prediction = predict_message(news)

    print("News:", news)
    print("Prediction:", prediction)
```

**Important:** The numerical labels must be mapped to Fake and Real using the original dataset's label definitions.

## Project Structure

```text
Fake-News-Detection/
│
├── dataset/
│   └── WELFake_Dataset.csv
│
├── notebooks/
│   └── fake_news_detection.ipynb
│
├── models/
│   ├── best_model.pkl
│   └── tfidf_vectorizer.pkl
│
├── README.md
├── requirements.txt

```

## Installation and Setup

Clone the repository:

```bash
git clone <your-repository-url>
```

Navigate to the project directory:

```bash
cd Fake-News-Detection
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the notebook to reproduce the training and evaluation process.

## Limitations

- The model learns statistical and linguistic patterns from the training dataset.
- It does not independently verify factual claims.
- Performance may decrease on unseen topics, domains or writing styles.
- TF-IDF does not fully capture contextual meaning.
- Predictions should not be considered definitive proof that a news article is true or false.

## Future Improvements

- Experiment with contextual NLP models such as BERT and RoBERTa.
- Integrate a fact-checking engine to retrieve supporting and contradicting evidence.
- Build a REST API using FastAPI.
- Develop a user interface using Streamlit or React.
- Add source credibility analysis.
- Evaluate the system using independent external datasets.

## Conclusion

This project demonstrates how Natural Language Processing and traditional Machine Learning algorithms can be combined to build a Fake News Classification system.

By comparing Logistic Regression, Multinomial Naive Bayes and Linear SVM with TF-IDF feature extraction, the project identifies a promising classification model and demonstrates its use on previously unseen text.

The project also provides a foundation for developing a more advanced AI-powered fact-checking system.

---

**Author:** [Your Name]

**Domain:** Machine Learning | Natural Language Processing | Text Classification
