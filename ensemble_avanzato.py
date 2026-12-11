import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.preprocessing import LabelEncoder, label_binarize
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, StackingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix, 
                             ConfusionMatrixDisplay, roc_curve, auc, precision_recall_curve)
from itertools import cycle
import warnings
warnings.filterwarnings('ignore')

print("Caricamento dati e inizializzazione...")
df_orig = pd.read_csv("dataset_minorenni_pulito.csv")
X_orig = df_orig.drop(columns=['diet_quality'])
y_orig = df_orig['diet_quality']

categorical_cols = X_orig.select_dtypes(include=['object']).columns
for col in categorical_cols:
    X_orig[col] = LabelEncoder().fit_transform(X_orig[col])

le_target = LabelEncoder()
y_orig_enc = le_target.fit_transform(y_orig)
classes_names = le_target.classes_
n_classes = len(classes_names)

# Binarizzazione del target per le curve ROC e PR
y_orig_bin = label_binarize(y_orig_enc, classes=np.arange(n_classes))

X_train_orig, X_test, y_train_orig, y_test = train_test_split(
    X_orig, y_orig_enc, test_size=0.2, random_state=42, stratify=y_orig_enc
)
_, _, _, y_test_bin = train_test_split(
    X_orig, y_orig_bin, test_size=0.2, random_state=42, stratify=y_orig_enc
)

df_bal = pd.read_csv("dataset_bilanciato.csv")
X_train = df_bal.drop(columns=['diet_quality'])
y_train = le_target.transform(df_bal['diet_quality'])

for col in categorical_cols:
    if X_train[col].dtype == 'object':
        X_train[col] = LabelEncoder().fit_transform(X_train[col])

# Inizializzazione modelli ottimizzati
rf = RandomForestClassifier(n_estimators=200, max_depth=None, random_state=42)
knn = KNeighborsClassifier(n_neighbors=11, weights='distance')

# ---------------------------------------------------------
# 1. VOTING CLASSIFIER
# ---------------------------------------------------------
print("\nAddestramento del Voting Classifier in corso...")
voting_clf = VotingClassifier(estimators=[('rf', rf), ('knn', knn)], voting='soft')
voting_clf.fit(X_train, y_train)
y_pred_voting = voting_clf.predict(X_test)
y_score = voting_clf.predict_proba(X_test) 

print("\n--- CLASSIFICATION REPORT: VOTING CLASSIFIER ---")
print(classification_report(y_test, y_pred_voting, target_names=classes_names))

# Matrice di Confusione - Voting
cm_voting = confusion_matrix(y_test, y_pred_voting)
disp_voting = ConfusionMatrixDisplay(confusion_matrix=cm_voting, display_labels=classes_names)
disp_voting.plot(cmap='Blues', values_format='d')
plt.title("Confusion Matrix - Voting Classifier")
plt.xticks(rotation=45)
plt.tight_layout()
print("Mostro la Matrice di Confusione del Voting Classifier (chiudi la finestra per continuare)...")
plt.show()

# Curva ROC - Voting
plt.figure(figsize=(8, 6))
colors = cycle(['blue', 'darkorange', 'green', 'red', 'purple'])
for i, color in zip(range(n_classes), colors):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, color=color, lw=1.5, label=f'Class {classes_names[i]} (AUC = {roc_auc:.2f})')

plt.plot([0, 1], [0, 1], 'k--', lw=1.5, color='red')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic Curve (Multiclass) - Voting Classifier')
plt.legend(loc="lower right")
plt.grid(True)
plt.tight_layout()
print("Mostro la Curva ROC (chiudi la finestra per continuare)...")
plt.show()

# Curva Precision-Recall - Voting
plt.figure(figsize=(8, 6))
for i, color in zip(range(n_classes), cycle(['blue', 'darkorange', 'green', 'red', 'purple'])):
    precision, recall, _ = precision_recall_curve(y_test_bin[:, i], y_score[:, i])
    plt.plot(recall, precision, color=color, lw=1.5, label=f'Class {classes_names[i]}')

plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve (Multiclass) - Voting Classifier')
plt.legend(loc="best")
plt.grid(True)
plt.tight_layout()
print("Mostro la Curva Precision-Recall (chiudi la finestra per continuare)...")
plt.show()

# Learning Curve - Voting
print("\nGenerazione Learning Curve (richiederà qualche minuto)...")
X_train_lc, _, y_train_lc, _ = train_test_split(X_train, y_train, train_size=0.2, random_state=42, stratify=y_train)

train_sizes, train_scores, test_scores = learning_curve(
    voting_clf, X_train_lc, y_train_lc, cv=3, n_jobs=-1, 
    train_sizes=np.linspace(0.1, 1.0, 5), scoring='accuracy'
)

train_scores_mean = np.mean(train_scores, axis=1)
train_scores_std = np.std(train_scores, axis=1)
test_scores_mean = np.mean(test_scores, axis=1)
test_scores_std = np.std(test_scores, axis=1)

plt.figure(figsize=(8, 6))
plt.fill_between(train_sizes, train_scores_mean - train_scores_std, train_scores_mean + train_scores_std, alpha=0.1, color="b")
plt.fill_between(train_sizes, test_scores_mean - test_scores_std, test_scores_mean + test_scores_std, alpha=0.1, color="g")
plt.plot(train_sizes, train_scores_mean, 'b-', label="Training Accuracy")
plt.plot(train_sizes, test_scores_mean, 'g-', label="Test (Cross-Validation) Accuracy")

plt.xlabel("Number of Training Samples")
plt.ylabel("Accuracy")
plt.title("Learning Curve - Voting Classifier")
plt.legend(loc="lower right")
plt.grid(True)
plt.tight_layout()
print("Mostro la Learning Curve (chiudi la finestra per continuare)...")
plt.show()

# ---------------------------------------------------------
# 2. STACKING CLASSIFIER
# ---------------------------------------------------------
print("\nAddestramento del Stacking Classifier in corso...")
stacking_clf = StackingClassifier(
    estimators=[('rf', rf), ('knn', knn)], 
    final_estimator=LogisticRegression(),
    cv=3
)
stacking_clf.fit(X_train, y_train)
y_pred_stack = stacking_clf.predict(X_test)

print("\n--- CLASSIFICATION REPORT: STACKING CLASSIFIER ---")
print(classification_report(y_test, y_pred_stack, target_names=classes_names))

# Matrice di Confusione - Stacking
cm_stack = confusion_matrix(y_test, y_pred_stack)
disp_stack = ConfusionMatrixDisplay(confusion_matrix=cm_stack, display_labels=classes_names)
disp_stack.plot(cmap='Blues', values_format='d')
plt.title("Confusion Matrix - Stacking Classifier")
plt.xticks(rotation=45)
plt.tight_layout()
print("Mostro la Matrice di Confusione dello Stacking Classifier...")
plt.show()

print("\nEsecuzione terminata.")