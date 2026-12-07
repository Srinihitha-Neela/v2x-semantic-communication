
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ============================================
# Stage 18A - Final HIGH-risk Recall Comparison
# Values from Phase 3 final report
# ============================================

budgets = np.array([10, 20, 30, 50, 70])

learned_ml = np.array([
    22.73, 56.06, 75.76, 88.64, 93.94
])

adaptive_temporal = np.array([
    20.45, 49.24, 73.48, 87.88, 94.70
])

risk_only_oracle = np.array([
    27.27, 75.00, 98.48, 100.00, 100.00
])

# Create figure
fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)

ax.plot(
    budgets, learned_ml,
    marker="o", linewidth=2.5, markersize=8,
    color="#2563EB",
    label="Learned ML"
)

ax.plot(
    budgets, adaptive_temporal,
    marker="s", linewidth=2.5, markersize=8,
    color="#0D9488",
    label="Adaptive Temporal"
)

ax.plot(
    budgets, risk_only_oracle,
    marker="^", linewidth=2.5, markersize=8,
    color="#D97706",
    label="Risk-only"
)

# Highlight the 30% bandwidth result
ax.axvline(
    x=30, color="gray",
    linestyle="--", alpha=0.5
)

ax.annotate(
    "Learned ML: 75.76%",
    xy=(30, 75.76),
    xytext=(35, 61),
    fontsize=10,
    color="#2563EB",
    arrowprops=dict(
        arrowstyle="->",
        color="#2563EB"
    )
)

# Labels and formatting
ax.set_title(
    "HIGH-risk Recall vs Bandwidth Budget",
    fontsize=15, fontweight="bold", pad=15
)

ax.set_xlabel("Bandwidth Budget (%)", fontsize=12)
ax.set_ylabel("Pooled HIGH-risk Recall (%)", fontsize=12)

ax.set_xticks(budgets)
ax.set_ylim(0, 105)

ax.grid(True, linestyle="--", alpha=0.3)
ax.legend(loc="lower right", fontsize=10)

fig.tight_layout()

# Save in project results folder
output_dir = Path("results")
output_dir.mkdir(exist_ok=True)

output_file = output_dir / "stage18_high_risk_recall.png"

fig.savefig(
    output_file,
    dpi=300,
    bbox_inches="tight"
)

print(f"Graph saved to: {output_file.resolve()}")

plt.show()
