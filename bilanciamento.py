import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import ClusterCentroids
import warnings
warnings.filterwarnings('ignore')

print("Caricamento dataset...")
df = pd.read_csv("dataset_minorenni_pulito.csv")

# 1. Binarizzazione del target da 5 a 2 classi
def raggruppa_dieta(val):
    if val in ['Excellent', 'Good']:
        return 'Sana'
    else:
        return 'Inadeguata'

df['diet_quality'] = df['diet_quality'].apply(raggruppa_dieta)

# Separazione feature e target
X = df.drop(columns=['diet_quality'])
y = df['diet_quality']

# Encoding delle variabili categoriche
categorical_cols = X.select_dtypes(include=['object']).columns
for col in categorical_cols:
    X[col] = LabelEncoder().fit_transform(X[col])

le_target = LabelEncoder()
y_encoded = le_target.fit_transform(y)

# Split 80/20
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

# Definizione strategia (50.000 campioni per classe, totale 100.000)
target_count = 50000
unique, counts = np.unique(y_train, return_counts=True)

under_strategy = {c: target_count for c, count in zip(unique, counts) if count > target_count}
over_strategy = {c: target_count for c, count in zip(unique, counts) if count < target_count}

print("Avvio Undersampling con ClusterCentroids (potrebbe richiedere diversi minuti)...")
cc = ClusterCentroids(sampling_strategy=under_strategy, random_state=42)
X_train_under, y_train_under = cc.fit_resample(X_train, y_train)

print("Avvio Oversampling con SMOTE...")
smote = SMOTE(sampling_strategy=over_strategy, random_state=42)
X_train_bal, y_train_bal = smote.fit_resample(X_train_under, y_train_under)

# Ricostruzione del DataFrame bilanciato
df_train_bal = pd.DataFrame(X_train_bal, columns=X.columns)
df_train_bal['diet_quality'] = le_target.inverse_transform(y_train_bal)

# Salvataggio
df_train_bal.to_csv("dataset_bilanciato.csv", index=False)
print("Finito! Il file 'dataset_bilanciato.csv' a 2 classi è stato salvato.")