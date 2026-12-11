import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report
import warnings
warnings.filterwarnings('ignore')

# 1. Caricamento e Split del Test Set (dai dati originali)
print("Preparazione Test Set...")
df_orig = pd.read_csv("dataset_minorenni_pulito.csv")
df_orig['diet_quality'] = df_orig['diet_quality'].apply(lambda x: 'Sana' if x in ['Excellent', 'Good'] else 'Inadeguata')

X_orig = df_orig.drop(columns=['diet_quality'])
y_orig = df_orig['diet_quality']

for col in X_orig.select_dtypes(include=['object']).columns:
    X_orig[col] = LabelEncoder().fit_transform(X_orig[col])

le_target = LabelEncoder()
y_orig_enc = le_target.fit_transform(y_orig)
classes_names = le_target.classes_

_, X_test, _, y_test = train_test_split(X_orig, y_orig_enc, test_size=0.2, random_state=42, stratify=y_orig_enc)

# 2. Caricamento del Training Set Bilanciato
print("Caricamento Training Set Bilanciato...")
df_bal = pd.read_csv("dataset_bilanciato.csv")
X_train = df_bal.drop(columns=['diet_quality'])
y_train = le_target.transform(df_bal['diet_quality'])

for col in X_train.select_dtypes(include=['object']).columns:
    X_train[col] = LabelEncoder().fit_transform(X_train[col])

# 3. Addestramento e valutazione
modelli = {
    "Random Forest": RandomForestClassifier(random_state=42, n_jobs=-1),
    "K-Nearest Neighbors": KNeighborsClassifier(n_jobs=-1),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Naive Bayes": GaussianNB(),
    "AdaBoost Classifier": AdaBoostClassifier(random_state=42),
    "Gradient Boosting Classifier": GradientBoostingClassifier(random_state=42)
}

print("\n--- RISULTATI MODELLI BASE (2 CLASSI) ---")
for nome, modello in modelli.items():
    modello.fit(X_train, y_train)
    y_pred = modello.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"{nome}: Accuracy = {acc:.4f}")
    print(classification_report(y_test, y_pred, target_names=classes_names)) 