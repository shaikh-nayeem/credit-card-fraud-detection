# Credit Card Fraud Detection

Machine learning model that flags fraudulent card transactions. It compares **Logistic Regression** and **Random Forest** on a highly imbalanced dataset and uses **SMOTE** to balance the training data.

University assignment for the Machine Learning course, built in Python on Google Colab.

## Dataset

- `credit_card_fraud_10k.csv` from Kaggle: 10,000 transactions with amount, hour, merchant category and other features
- Only **151 of 10,000 (1.5%) are fraud**, so plain accuracy is misleading

The CSV is not included in this repo. Download it from Kaggle and upload it when the notebook asks.

## Method

1. One-hot encode `merchant_category`
2. Split 70% train / 30% test (`random_state=42`)
3. Scale features with `StandardScaler`
4. Balance the training set with **SMOTE** (test set left untouched)
5. Train Logistic Regression and Random Forest
6. Compare accuracy, precision, recall, F1 and the confusion matrix

## Results (test set: 3,000 transactions, 54 fraud)

| Model | Accuracy | Fraud precision | Fraud recall | Fraud F1 |
|---|---|---|---|---|
| Logistic Regression | 96.8% | 0.35 | **0.91** | 0.51 |
| Random Forest | **99.0%** | **0.85** | 0.54 | **0.66** |

- **Logistic Regression** catches more fraud (91% recall) but raises many false alarms.
- **Random Forest** is more precise (85%) but misses about half of the fraud cases.
- For fraud, missing a case usually costs more than a false alarm, so recall matters most. A next step is tuning the Random Forest decision threshold to raise its recall.

<img src="images/confusion_matrix.png" width="420" alt="Random Forest confusion matrix">

Random Forest: 29 of 54 fraud cases caught, 5 false alarms out of 2,946 normal transactions.

## Run it

1. Open `fraud_detection.ipynb` in [Google Colab](https://colab.research.google.com/) or Jupyter.
2. Install the packages: `pip install -r requirements.txt`
3. Run all cells and upload `credit_card_fraud_10k.csv` when asked.

## Tech used

Python, pandas, NumPy, scikit-learn, imbalanced-learn (SMOTE), Matplotlib, Seaborn, Google Colab
