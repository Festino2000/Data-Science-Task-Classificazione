import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder

print("Caricamento dataset bilanciato a 2 classi...")
df_bal = pd.read_csv("dataset_bilanciato.csv")

# Codifica di tutte le variabili testuali in numeriche (inclusa diet_quality)
le = LabelEncoder()
for col in df_bal.select_dtypes(include=['object']).columns:
    df_bal[col] = le.fit_transform(df_bal[col])

print("Calcolo matrice di correlazione...")
corr_matrix = df_bal.corr()

plt.figure(figsize=(14, 12))
sns.heatmap(corr_matrix, annot=False, cmap='coolwarm', vmin=-1, vmax=1,
            xticklabels=corr_matrix.columns, yticklabels=corr_matrix.columns)

plt.title('Matrice di Correlazione (Dataset Bilanciato - 2 Classi)', fontsize=14, pad=15)
plt.tight_layout()
plt.savefig('matrice_correlazione_bilanciata.png', dpi=300)
plt.show()

print("Matrice di correlazione aggiornata e salvata con successo!")