import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report, PrecisionRecallDisplay
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier

data = pd.read_csv('sms-spam-collection.csv')
spam_rows = data[data['label'] == 'spam']
ham_rows = data[data['label'] == 'ham']

spam_labels = data[data['label'] == 'spam']['label']
ham_labels = data[data['label'] == 'ham']['label']

spam_messages = data[data['label'] == 'spam']['message']
ham_messages = data[data['label'] == 'ham']['message']

print(f"Number of spam messages: {spam_rows.shape[0]} messages")
print(f"Number of ham messages: {ham_rows.shape[0]} messages")

# Split the data for training and testing
X = data['message']
y = data['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# Majority-class Baseline
# Dummy score: 0.8663677130044843
# Spam is the minority class. A trivial "always ham" classifier reaches high accuracy, while catching zero spam.
# Precision, recall, and F1 on the spam class are the relevant metrics
dummy_clf = DummyClassifier(strategy='most_frequent')
dummy_clf.fit(X_train, y_train)
dummy_score = dummy_clf.score(X_test, y_test)
print(f"Dummy score: {dummy_score}")

# Pipeline (Logistic regression classifier + TF-IDF vectorizer)
# Accuracy score for 1 = 0.9838565022421525
# Precision score for 1 = 0.9517241379310345
# Recall score for 1 = 0.9261744966442953
# F1 score for 1 = 0.9387755102040817
# Confusion Matrix for 1 : 
# [[959   7]
#  [ 11 138]]
pipe = Pipeline([
    ('tfidf', TfidfVectorizer()),
    ('logreg', LogisticRegression(max_iter=1000, class_weight='balanced'))
])

pipe.fit(X_train, y_train) 

y_pred = pipe.predict(X_test)

print(f"Accuracy score for the pipeline = {accuracy_score(y_pred=y_pred, y_true=y_test):.3f}")
print(f"Precision score for 1 = {precision_score(y_pred=y_pred, y_true=y_test, pos_label='spam'):.3f}")
print(f"Recall score for 1 = {recall_score(y_pred=y_pred, y_true=y_test, pos_label='spam'):.3f}")
print(f"F1 score for 1 = {f1_score(y_pred=y_pred, y_true=y_test, pos_label='spam'):.3f}")
print(f"Confusion Matrix for 1 : \n{confusion_matrix(y_test, y_pred)}")

with open("metrics.txt", "w") as f:
    f.write(f"Accuracy score for the pipeline = {accuracy_score(y_pred=y_pred, y_true=y_test):.3f}\n")
    f.write(f"Precision score for the pipeline = {precision_score(y_pred=y_pred, y_true=y_test, pos_label='spam'):.3f}\n")
    f.write(f"Recall score for the pipeline = {recall_score(y_pred=y_pred, y_true=y_test, pos_label='spam'):.3f}\n")
    f.write(f"Accuracy score for the pipeline = {f1_score(y_pred=y_pred, y_true=y_test, pos_label='spam'):.3f}\n")
    f.write(f"Accuracy score for the pipeline = \n{confusion_matrix(y_pred=y_pred, y_true=y_test)}\n")

# Save pipeline
joblib.dump(pipe, "pipeline.joblib")

PrecisionRecallDisplay.from_estimator(pipe, X_test, y_test)
plt.show()

# Inspecting false positives and false negatives
results = pd.DataFrame({
    'message': X_test,
    'true': y_test.values,
    'pred': y_pred
})

true_positives = results[(results['true'] == 'spam') & (results['pred'] == 'spam')]
true_negatives = results[(results['true'] == 'ham') & (results['pred'] == 'ham')]
false_positives = results[(results['true'] == 'ham') & (results['pred'] == 'spam')]
false_negatives = results[(results['true'] == 'spam') & (results['pred'] == 'ham')]

with open('true_positives.txt', 'w', encoding='utf8') as f:
    for tp in true_positives['message'].head(7):
        f.write(tp + '\n')

with open('true_negatives.txt', 'w', encoding='utf8') as f:
    for tn in true_negatives['message'].head(7):
        f.write(tn + '\n')

# False positives: 7
with open('false_positives.txt', 'w', encoding='utf8') as f:
    for fp in false_positives['message']:
        f.write(fp + '\n')

with open('false_negatives.txt', 'w', encoding='utf8') as f:
    for fn in false_negatives['message'].head(7):
        f.write(fn + '\n')

print("False positives for Model 1:")
for fp in false_positives['message'].head(5):
    print(fp)

print("============================")
print("False negatives for Model 1:")
for fn in false_negatives['message']:
    print(fn)

# At test_size=0.1,
# Accuracy score for 2 = 0.9802867383512545
# Precision score for 2 = 0.9444444444444444
# Recall score for 2 = 0.9066666666666666
# F1 score for 2 = 0.9251700680272109
# Confusion Matrix for 2 : 
# [[479   4]
#  [  7  68]]

# X_train_2, X_test_2, y_train_2, y_test_2 = train_test_split(X, y, test_size=0.1, stratify=y, random_state=42)
# 
# pipe2 = Pipeline([
#     ('tfidf', TfidfVectorizer()),
#     ('logreg', LogisticRegression(max_iter=1000, class_weight='balanced'))
# ])
# 
# pipe2.fit(X_train_2, y_train_2)
# 
# print(pipe2.score(X_test_2, y_test_2))
# 
# y_pred_2 = pipe2.predict(X_test_2)
# print(f"Accuracy score for 2 = {accuracy_score(y_pred=y_pred_2, y_true=y_test_2)}")
# print(f"Precision score for 2 = {precision_score(y_pred=y_pred_2, y_true=y_test_2, pos_label='spam')}")
# print(f"Recall score for 2 = {recall_score(y_pred=y_pred_2, y_true=y_test_2, pos_label='spam')}")
# print(f"F1 score for 2 = {f1_score(y_pred=y_pred_2, y_true=y_test_2, pos_label='spam')}")
# print(f"Confusion Matrix for 2 : \n{confusion_matrix(y_test_2, y_pred_2)}")
# 
# PrecisionRecallDisplay.from_estimator(pipe2, X_test_2, y_test_2)
# plt.show()
# 
# # Confidence
# # spam_col_2 = list(pipe2.classes_).index('spam')
# # spam_prob_2 = pipe2.predict_proba(X_test_2)[:, spam_col_2]
# # Inspecting false positives and false negatives
# results_2 = pd.DataFrame({
#     'message': X_test_2,
#     'true': y_test_2.values,
#     'pred': y_pred_2
# })
# 
# false_positives_2 = results_2[(results_2['true'] == 'ham') & (results_2['pred'] == 'spam')]
# false_negatives_2 = results_2[(results_2['true'] == 'spam') & (results_2['pred'] == 'ham')]
# 
# print("False positives for Model 2:")
# for fp in false_positives_2['message'].head(5):
#     print(fp)
# 
# print("============================")
# print("False negatives for Model 2:")
# for fn in false_negatives_2['message'].head(5):
#     print(fn)