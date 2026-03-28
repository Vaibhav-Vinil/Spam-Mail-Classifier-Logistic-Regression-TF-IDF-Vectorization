# Spam Mail Prediction using Machine Learning

## Overview

This project implements a Machine Learning model to classify emails as either **Spam** or **Ham** (not spam). The classification is achieved using a **Logistic Regression** model trained on numerical features extracted from the email text using **TF-IDF Vectorization**.

- **Dataset**: `mail_data.csv` (contains 5,572 labeled emails)

## Workflow

1. **Data Collection & Pre-Processing**:
   - The data is loaded from `mail_data.csv` into a Pandas DataFrame.
   - Missing or null values are handled.
   - **Label Encoding**: 
     - Spam emails are encoded as `0`.
     - Ham emails are encoded as `1`.

2. **Data Splitting**:
   - The dataset is split into training data (80%) and testing data (20%).

3. **Feature Extraction**:
   - The raw text messages are converted into numerical feature vectors that the machine learning model can understand using `TfidfVectorizer`.
   - Text is converted to lowercase and English stop words are ignored.

4. **Model Training**:
   - A **Logistic Regression** model is instantiated and trained on the feature vectors derived from the training data.

5. **Model Evaluation**:
   - The trained model is evaluated by predicting labels on both the training and testing datasets.
   - **Training Data Accuracy**: ~96.7%
   - **Test Data Accuracy**: ~96.6%

6. **Predictive System**:
   - The project includes a predictive system where a raw text email can be inputted, transformed into a feature vector using the fitted vectorizer, and passed through the model to predict whether it is 'Spam' or 'Ham'.

## Technologies and Libraries Used

- **Python**
- **Pandas**: For data manipulation and analysis.
- **NumPy**: For numerical computations.
- **Scikit-learn (sklearn)**: 
  - `train_test_split`: To split the dataset.
  - `TfidfVectorizer`: To convert text to feature vectors.
  - `LogisticRegression`: The classification algorithm.
  - `accuracy_score`: To evaluate the model's accuracy.

