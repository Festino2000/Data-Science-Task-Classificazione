import matplotlib.pyplot as plt
import pandas as pd

df_train_bal = pd.read_csv("dataset_bilanciato.csv")
counts = df_train_bal["diet_quality"].value_counts().sort_index()

plt.figure(figsize=(8, 6))

# Palette adattata per 2 classi
colori = ["#e2725b", "#f4a460"]
ax = counts.plot(kind="bar", color=colori, width=0.5)

for p in ax.patches:
    ax.annotate(
        str(int(p.get_height())),
        (p.get_x() + p.get_width() / 2.0, p.get_height()),
        ha="center",
        va="bottom",
        fontsize=10,
        xytext=(0, 3),
        textcoords="offset points",
    )

plt.title("Distribuzione di diet_quality (Dataset Bilanciato)", fontsize=12, pad=10)
plt.xlabel("Qualità della Dieta", fontsize=10)
plt.ylabel("Conteggio", fontsize=10)
plt.xticks(rotation=0, fontsize=10)
plt.tight_layout()

plt.show()
print("Grafico del dataset bilanciato a 2 classi generato con successo!")