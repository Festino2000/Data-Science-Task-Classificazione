import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, StackingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import warnings
warnings.filterwarnings('ignore')

print("Caricamento dati...")
df_orig = pd.read_csv("dataset_minorenni_pulito.csv")
X_orig = df_orig.drop(columns=['diet_quality'])
y_orig = df_orig['diet_quality']

categorical_cols = X_orig.select_dtypes(include=['object']).columns
for col in categorical_cols:
    X_orig[col] = LabelEncoder().fit_transform(X_orig[col])

le_target = LabelEncoder()
y_orig_enc = le_target.fit_transform(y_orig)
classes_names = le_target.classes_

_, X_test, _, y_test = train_test_split(
    X_orig, y_orig_enc, test_size=0.2, random_state=42, stratify=y_orig_enc
)

df_bal = pd.read_csv("dataset_bilanciato.csv")
X_train = df_bal.drop(columns=['diet_quality'])
y_train = le_target.transform(df_bal['diet_quality'])

for col in categorical_cols:
    if X_train[col].dtype == 'object':
        X_train[col] = LabelEncoder().fit_transform(X_train[col])

# Inizializziamo i modelli con i migliori parametri trovati dalla tua Grid Search!
rf = RandomForestClassifier(n_estimators=200, max_depth=None, random_state=42)
knn = KNeighborsClassifier(n_neighbors=11, weights='distance')

print("\n1. Addestramento Voting Classifier in corso...")
voting_clf = VotingClassifier(estimators=[('rf', rf), ('knn', knn)], voting='soft')
voting_clf.fit(X_train, y_train)
y_pred_voting = voting_clf.predict(X_test)

print("\n--- CLASSIFICATION REPORT: VOTING CLASSIFIER ---")
print(classification_report(y_test, y_pred_voting, target_names=classes_names))

cm_voting = confusion_matrix(y_test, y_pred_voting)
disp_voting = ConfusionMatrixDisplay(confusion_matrix=cm_voting, display_labels=classes_names)
disp_voting.plot(cmap='Blues', values_format='d')
plt.title("Confusion Matrix - Voting Classifier")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('matrice_confusione_voting.png')
plt.close()

print("\n2. Addestramento Stacking Classifier in corso...")
stacking_clf = StackingClassifier(
    estimators=[('rf', rf), ('knn', knn)], 
    final_estimator=LogisticRegression(),
    cv=3
)
stacking_clf.fit(X_train, y_train)
y_pred_stack = stacking_clf.predict(X_test)

print("\n--- CLASSIFICATION REPORT: STACKING CLASSIFIER ---")
print(classification_report(y_test, y_pred_stack, target_names=classes_names))

cm_stack = confusion_matrix(y_test, y_pred_stack)
disp_stack = ConfusionMatrixDisplay(confusion_matrix=cm_stack, display_labels=classes_names)
disp_stack.plot(cmap='Blues', values_format='d')
plt.title("Confusion Matrix - Stacking Classifier")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('matrice_confusione_stacking.png')
plt.close()

print("\nFinito! Le matrici di confusione sono pronte da inserire nella tesina.")