import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

df = pd.read_csv("dataset_minorenni_pulito.csv")

# Binarizzazione del target iniziale
def raggruppa_dieta(val):
    if val in ['Excellent', 'Good']:
        return 'Sana'
    else:
        return 'Inadeguata'

df['diet_quality'] = df['diet_quality'].apply(raggruppa_dieta)

counts = df["diet_quality"].value_counts().sort_index()

plt.figure(figsize=(8, 6))

# Palette per 2 classi
colors = ["#e2725b", "#f4a460"]
ax = counts.plot(kind="bar", color=colors, edgecolor="none", width=0.5)

plt.title("Distribuzione di diet_quality (Sbilanciata)", fontsize=11, pad=10)
plt.xlabel("Qualità della Dieta", fontsize=9)
plt.ylabel("Conteggio", fontsize=9)

plt.xticks(rotation=0, fontsize=9)
plt.yticks(fontsize=9)

sns.despine(top=False, right=False)
plt.tight_layout()

plt.savefig("distribuzione_iniziale.png", dpi=300)
plt.show()

print("Grafico della distribuzione iniziale a 2 classi generato e salvato!")