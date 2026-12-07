import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report, PrecisionRecallDisplay
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

data = pd.read_csv('sms-spam-collection.csv')
spam_rows = data[data['label'] == 'spam']
ham_rows = data[data['label'] == 'ham']

spam_labels = data[data['label'] == 'spam']['label']
ham_labels = data[data['label'] == 'ham']['label']

spam_messages = data[data['label'] == 'spam']['message']
ham_messages = data[data['label'] == 'ham']['message']

print(f"Number of spam messages: {spam_rows.shape[0]}")
print(f"Number of ham messages: {ham_rows.shape[0]}")

# Split the data for training and testing
X = data['message']
# y = data['label'].map({'ham': 0, 'spam': 1})
y = data['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

pipe = Pipeline([
    ('tfidf', TfidfVectorizer()),
    ('logreg', LogisticRegression())
])

pipe.fit(X_train, y_train)

print(pipe.score(X_test, y_test))

y_pred = pipe.predict(X_test)
print(f"Accuracy score for 1 = {accuracy_score(y_pred=y_pred, y_true=y_test)}")
print(f"Precision score for 1 = {precision_score(y_pred=y_pred, y_true=y_test, pos_label='spam')}")
print(f"Recall score for 1 = {recall_score(y_pred=y_pred, y_true=y_test, pos_label='spam')}")
print(f"F1 score for 1 = {f1_score(y_pred=y_pred, y_true=y_test, pos_label='spam')}")
print(f"Confusion Matrix for 1 : \n{confusion_matrix(y_test, y_pred)}")
# print(f"Classification Report for 1 : \n{classification_report(y_test, y_pred)}")

# print(pipe.classes_)
# 
PrecisionRecallDisplay.from_estimator(pipe, X_test, y_test)
plt.show()
# 
# Inspecting false positives and false negatives
results = pd.DataFrame({
    'message': X_test,
    'true': y_test.values,
    'pred': y_pred
})
# print(results)

false_positives = results[(results['true'] == 'ham') & (results['pred'] == 'spam')]
false_negatives = results[(results['true'] == 'spam') & (results['pred'] == 'ham')]

print("False positives for Model 1:")
for fp in false_positives['message']:
    print(fp)

print("============================")
print("False negatives for Model 1:")
for fn in false_negatives['message']:
    print(fn)


X_train_2, X_test_2, y_train_2, y_test_2 = train_test_split(X, y, test_size=0.1, stratify=y, random_state=42)

pipe2 = Pipeline([
    ('tfidf', TfidfVectorizer()),
    ('logreg', LogisticRegression())
])

# tfidf2 = TfidfVectorizer()
# X_vec = tfidf2.fit_transform(X)
pipe2.fit(X_train_2, y_train_2)
# logreg2 = LogisticRegression()
# logreg2.fit(X_train_2, y_train_2)
# print(logreg2.score(X_test_2, y_test_2))
# 
# y_pred_2 = logreg2.predict(X_test_2)

print(pipe2.score(X_test_2, y_test_2))

y_pred_2 = pipe2.predict(X_test_2)
print(f"Accuracy score for 2 = {accuracy_score(y_pred=y_pred_2, y_true=y_test_2)}")
print(f"Precision score for 2 = {precision_score(y_pred=y_pred_2, y_true=y_test_2, pos_label='spam')}")
print(f"Recall score for 2 = {recall_score(y_pred=y_pred_2, y_true=y_test_2, pos_label='spam')}")
print(f"F1 score for 2 = {f1_score(y_pred=y_pred_2, y_true=y_test_2, pos_label='spam')}")
print(f"Confusion Matrix for 2 : \n{confusion_matrix(y_test_2, y_pred_2)}")
# print(f"Classification Report for 2 : \n{classification_report(y_test_2, y_pred_2)}")

PrecisionRecallDisplay.from_estimator(pipe2, X_test_2, y_test_2)
plt.show()
# Inspecting false positives and false negatives
results_2 = pd.DataFrame({
    'message': X_test_2,
    'true': y_test_2.values,
    'pred': y_pred_2
})
# print(results)

false_positives_2 = results_2[(results_2['true'] == 'ham') & (results_2['pred'] == 'spam')]
false_negatives_2 = results_2[(results_2['true'] == 'spam') & (results_2['pred'] == 'ham')]

print("False positives for Model 2:")
for fp in false_positives_2['message']:
    print(fp)

print("============================")
print("False negatives for Model 2:")
for fn in false_negatives_2['message']:
    print(fn)

# For sanity check, cross-validation
print(f"Cross-val for Model 1: {cross_val_score(pipe, X, y, cv=5)}")
print(f"Cross-val for Model 2: {cross_val_score(pipe2, X, y, cv=5)}")