import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')

print("Caricamento dataset...")
df_orig = pd.read_csv("dataset_minorenni_pulito.csv")
X_orig = df_orig.drop(columns=['diet_quality'])
y_orig = df_orig['diet_quality']

categorical_cols = X_orig.select_dtypes(include=['object']).columns
for col in categorical_cols:
    X_orig[col] = LabelEncoder().fit_transform(X_orig[col])

le_target = LabelEncoder()
y_orig_enc = le_target.fit_transform(y_orig)

_, X_test, _, y_test = train_test_split(
    X_orig, y_orig_enc, test_size=0.2, random_state=42, stratify=y_orig_enc
)

df_bal = pd.read_csv("dataset_bilanciato.csv")
X_train = df_bal.drop(columns=['diet_quality'])
y_train = le_target.transform(df_bal['diet_quality'])

for col in categorical_cols:
    if X_train[col].dtype == 'object':
        X_train[col] = LabelEncoder().fit_transform(X_train[col])

# Campione ridotto (10%) per non far durare la Grid Search delle ore
X_train_sample, _, y_train_sample, _ = train_test_split(
    X_train, y_train, train_size=0.1, random_state=42, stratify=y_train
)

param_grids = {
    "Random Forest": {
        "model": RandomForestClassifier(random_state=42),
        "params": {"n_estimators": [100, 200], "max_depth": [None, 10]}
    },
    "K-Nearest Neighbors": {
        "model": KNeighborsClassifier(),
        "params": {"n_neighbors": [5, 11], "weights": ['uniform', 'distance']}
    }
}

results = []
print("Avvio Grid Search (richiederà qualche minuto)...")
for name, config in param_grids.items():
    grid = GridSearchCV(config["model"], config["params"], cv=5, scoring='accuracy', n_jobs=-1)
    grid.fit(X_train_sample, y_train_sample)
    
    best_model = grid.best_estimator_
    best_model.fit(X_train, y_train)
    
    y_pred = best_model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results.append({"Model": name, "Best Params": str(grid.best_params_), "Accuracy": round(acc, 4)})

results_df = pd.DataFrame(results)
print("\n--- Risultati Ottimizzazione ---")
print(results_df.to_string(index=False))