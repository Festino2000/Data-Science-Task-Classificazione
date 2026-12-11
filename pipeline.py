import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')

print("1. Caricamento e Binarizzazione Target...")
df = pd.read_csv("dataset_minorenni_pulito.csv")

# Binarizzazione: Excellent/Good -> 'Sana', Resto -> 'Inadeguata'
df['diet_quality'] = df['diet_quality'].apply(
    lambda x: 'Sana' if x in ['Excellent', 'Good'] else 'Inadeguata'
)

X = df.drop(columns=['diet_quality'])
y = df['diet_quality']

# Encoding categoriche
for col in X.select_dtypes(include=['object']).columns:
    X[col] = LabelEncoder().fit_transform(X[col])

le_target = LabelEncoder()
y_enc = le_target.fit_transform(y)
classes_names = le_target.classes_

print("2. Split Train/Test (Verifica e Isolamento)...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
)

print("3. Preprocessing: Standardizzazione (Scaling)...")
# Lo scaler impara solo dal training set per evitare Data Leakage
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("4. Bilanciamento Training Set (2 Classi)...")
target_count = 50000
unique, counts = np.unique(y_train, return_counts=True)

# Crea dizionari separati: dice a SMOTE di pompare solo chi è sotto i 50k, e a UnderSampler di tagliare solo chi è sopra
under_strategy = {c: target_count for c, count in zip(unique, counts) if count > target_count}
over_strategy = {c: target_count for c, count in zip(unique, counts) if count < target_count}

over = SMOTE(sampling_strategy=over_strategy, random_state=42)
under = RandomUnderSampler(sampling_strategy=under_strategy, random_state=42)
pipeline = Pipeline(steps=[('o', over), ('u', under)])

X_train_bal, y_train_bal = pipeline.fit_resample(X_train_scaled, y_train)
# print("4. Bilanciamento Training Set (2 Classi)...")
# over = SMOTE(sampling_strategy={0: 50000, 1: 50000}, random_state=42)
# under = RandomUnderSampler(sampling_strategy={0: 50000, 1: 50000}, random_state=42)
# pipeline = Pipeline(steps=[('o', over), ('u', under)])

# X_train_bal, y_train_bal = pipeline.fit_resample(X_train_scaled, y_train)

print("5. Addestramento Modelli con limitazione Overfitting...")
# Qui applichiamo il vincolo richiesto dal prof per evitare il 100% in training
modelli = {
    "Random Forest (Regolarizzato)": RandomForestClassifier(
        max_depth=10, min_samples_split=10, random_state=42, n_jobs=-1
    ),
    "K-Nearest Neighbors (Scaled)": KNeighborsClassifier(
        n_neighbors=15, weights='uniform', n_jobs=-1
    ),
    "Gradient Boosting": GradientBoostingClassifier(
        max_depth=5, random_state=42
    )
}

print("\n--- RISULTATI POST-VERIFICA PIPELINE ---")
for nome, modello in modelli.items():
    modello.fit(X_train_bal, y_train_bal)
    
    # Valutazione su Training Set per verificare l'overfitting
    acc_train = accuracy_score(y_train_bal, modello.predict(X_train_bal))
    # Valutazione su Test Set
    y_pred = modello.predict(X_test_scaled)
    acc_test = accuracy_score(y_test, y_pred)
    
    print(f"\n{nome}:")
    print(f"Accuracy in Training: {acc_train:.4f}")
    print(f"Accuracy in Test:     {acc_test:.4f}")
    
    if nome == "Random Forest (Regolarizzato)":
        print("\nClassification Report (Test Set):")
        print(classification_report(y_test, y_pred, target_names=classes_names))