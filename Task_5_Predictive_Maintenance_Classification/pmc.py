from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, cross_val_predict
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from xgboost import XGBClassifier
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Read CSV file into DataFrame instance
df = pd.read_csv("ai4i2020.csv")

print(f"Shape: {df.shape}")

# Exclude columns 'UDI', 'Product ID', 'TWF', 'HDF', 'PWF', 'OSF', and 'RNF'
df_new = df.drop(columns=['UDI', 'Product ID', 'TWF', 'HDF', 'PWF', 'OSF', 'RNF'])

# Encode 'Type' column
df_new['Type'] = df_new['Type'].map({'L': 0, 'M': 1, 'H': 2})

df_low = df_new[df_new['Type'] == 0]
print(f"Low shape: {df_low.shape}")

df_med = df_new[df_new['Type'] == 1]
print(f"Medium shape: {df_med.shape}")

df_high = df_new[df_new['Type'] == 2]
print(f"High shape: {df_high.shape}")

# 339 failures
df_fail = df_new[df_new['Machine failure'] == 1]
print(f"Number of machine failures: {df_fail.shape}")

# 9661 non-failures
df_no_fail = df_new[df_new['Machine failure'] == 0]
print(f"Number of machine non-failures: {df_no_fail.shape}")

# Prepare X and y
X = df_new.drop(columns=['Machine failure'])
y = df_new['Machine failure']

# Split X and y data into training and testing data, and since the dataset is imbalanced, the split will be stratified
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=42, test_size=0.2)

# Due to  combinations like [K] in a column label like "Air temperature [K]", the square braces have to be removed 
# especially for XGBoost model
rename_map = {
    'Air temperature [K]': 'Air temperature K',
    'Process temperature [K]': 'Process temperature K',
    'Rotational speed [rpm]': 'Rotational speed rpm',
    'Torque [Nm]': 'Torque Nm',
    'Tool wear [min]': 'Tool wear min'
}
X_train = X_train.rename(columns=rename_map)
X_test = X_test.rename(columns=rename_map)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

models = {
    # Majority-class Baseline
    # predicts the majority class (non-failure "0" in this case) for every single sample, 
    # so the prediction for the sample being failure will not occur at all, 
    # which means true positive and false positive, both, equal zero
    'Dummy Classifier': DummyClassifier(strategy='most_frequent'),
    # Random forest classifier
    'Random Forest': RandomForestClassifier(class_weight='balanced', random_state=42),
    # Decision Tree classifier
    'Decision Tree': DecisionTreeClassifier(class_weight='balanced', random_state=42),
    # XGBoost classifier
    'XGBoost': XGBClassifier(scale_pos_weight=(len(y_train) - sum(y_train))/(sum(y_train)))
}

with open('metric_comparison.txt', 'w', encoding='utf8') as f:
    f.write("METRIC COMPARISON ACROSS MODELS\n")
    f.write("="*50 + "\n")

    for name, model in models.items():
        scores = cross_validate(model, X_train, y_train, cv=skf, scoring=['accuracy', 'precision', 'recall', 'f1'])

        print(f"\n{name}")
        f.write(f"\n{name}\n")

        for metric in ['test_accuracy', 'test_precision', 'test_recall', 'test_f1']:
            line = f"  {metric}: {scores[metric].mean():.3f} (+/- {scores[metric].std():.3f})"
            print(line)
            f.write(line + "\n")

        y_pred_cv = cross_val_predict(model, X_train, y_train, cv=skf)
        cm = confusion_matrix(y_train, y_pred_cv)

        print(f"   Confusion Matrix:\n{cm}")
        f.write(f"   Confusion Matrix:\n{cm}\n")

# XGBoost has the fewest false negatives "missed alarms", and the highest accuracy, precision, recall and f1-score

final_model = XGBClassifier(scale_pos_weight=(len(y_train) - sum(y_train))/(sum(y_train)))
final_model.fit(X_train, y_train)
y_pred = final_model.predict(X_test)
print(f"Accuracy score for the final model \"XGBoost classifier\" = {accuracy_score(y_true=y_test, y_pred=y_pred):.3f}")
print(f"Precision score for the final model \"XGBoost classifier\" = {precision_score(y_true=y_test, y_pred=y_pred):.3f}")
print(f"Recall score for the final model \"XGBoost classifier\" = {recall_score(y_true=y_test, y_pred=y_pred):.3f}")
print(f"F1 score for the final model \"XGBoost classifier\" = {f1_score(y_true=y_test, y_pred=y_pred):.3f}")
print(f"Confusion matrix for the final model \"XGBoost classifier\":\n{confusion_matrix(y_true=y_test, y_pred=y_pred)}")

# TP, TN, FP, FN 
results = X_test.copy()
results['true'] = y_test.values
results['pred'] = y_pred

true_positives = results[(results['true'] == 1) & (results['pred'] == 1)]
true_negatives = results[(results['true'] == 0) & (results['pred'] == 0)]
false_positives = results[(results['true'] == 0) & (results['pred'] == 1)]
false_negatives = results[(results['true'] == 1) & (results['pred'] == 0)]

true_positives.head(15).to_csv('true_positives.csv', index=False)
true_negatives.head(15).to_csv('true_negatives.csv', index=False)
false_positives.head(15).to_csv('false_positives.csv', index=False)
false_negatives.head(15).to_csv('false_negatives.csv', index=False)