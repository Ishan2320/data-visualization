import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

os.makedirs("charts", exist_ok=True)
sns.set_theme(style="whitegrid")

# Create sample dataset
rng = np.random.default_rng(42)
n = 200
hours_studied = rng.normal(5.0, 1.5, n).clip(1, 10)
quiz_score = (hours_studied * 10 + rng.normal(0, 7, n)).clip(20, 100)
sleep_hours = (8.0 - 0.2 * hours_studied + rng.normal(0, 0.8, n)).clip(4, 10)
final_score = (0.7 * quiz_score + 2.0 * sleep_hours + rng.normal(0, 5, n)).clip(0, 100)

df = pd.DataFrame({
    "hours_studied": np.round(hours_studied, 2),
    "quiz_score": np.round(quiz_score, 2),
    "sleep_hours": np.round(sleep_hours, 2),
    "final_score": np.round(final_score, 2),
})

# 1. Feature Correlation Heatmap
plt.figure(figsize=(7, 5))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("charts/feature_heatmap.png", dpi=300)
plt.close()

# 2. Visual Correlations (Pairplot)
grid = sns.pairplot(df, diag_kind="kde")
grid.savefig("charts/visual_correlations.png", dpi=250)
plt.close("all")

# 3. Distribution Curves
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
for ax, col in zip(axes.flatten(), df.columns):
    sns.histplot(df[col], kde=True, ax=ax, color="#2563eb")
    ax.set_title(f"Distribution: {col}")
plt.tight_layout()
plt.savefig("charts/distribution_curves.png", dpi=300)
plt.close()

print("All charts saved in charts/")
