"""
MAP 4112 Course Project
ML-Enhanced Follow-the-Gap

Track B: Theoretical / Methodological Exploration

A simulation-based investigation of model geometry,
sensor noise, and extrapolation in learned safety boundaries.
"""

from pathlib import Path
import shutil
import json

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

# ============================================================
# 1. EXPERIMENT SETTINGS
# ============================================================

SEED = 4112
N_SAMPLES = 24000
TAU = 0.25
DECELERATION = 6.0
MAX_VELOCITY = 8.0
MAX_DISTANCE = 10.0

rng = np.random.default_rng(SEED)

FIGURES = Path("figures")
RESULTS = Path("results")

FIGURES.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 140,
    "savefig.dpi": 220,
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.15,
})

COLORS = [
    "#64748b",
    "#2563eb",
    "#0d9488",
    "#d97706",
]

# ============================================================
# 2. PHYSICS-BASED SAFETY MODEL
# ============================================================

def stopping_distance(v):
    """Stopping distance under constant braking deceleration."""
    v = np.asarray(v)
    return v * TAU + v**2 / (2 * DECELERATION)


def safety_margin(v, d):
    """Positive values represent safe states in the model."""
    return d - stopping_distance(v)


def ground_truth(X):
    """
    Class labels:
        1 = safe
        0 = unsafe
    """
    return (
        safety_margin(X[:, 0], X[:, 1]) >= 0
    ).astype(int)


def maximum_safe_speed(d):
    """Analytic speed limit under the simplified assumptions."""
    d = np.maximum(np.asarray(d), 0)

    return DECELERATION * (
        -TAU + np.sqrt(
            TAU**2 + 2 * d / DECELERATION
        )
    )


# ============================================================
# 3. GENERATE SYNTHETIC VEHICLE STATES
# ============================================================

velocity = rng.uniform(
    0, MAX_VELOCITY, N_SAMPLES
)

distance = rng.uniform(
    0, MAX_DISTANCE, N_SAMPLES
)

X = np.column_stack((velocity, distance))
y = ground_truth(X)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=SEED,
    stratify=y,
)

dataset = pd.DataFrame({
    "velocity_mps": velocity,
    "obstacle_distance_m": distance,
    "stopping_distance_m": stopping_distance(velocity),
    "safety_margin_m": safety_margin(velocity, distance),
    "safe": y,
})

dataset.to_csv(
    RESULTS / "synthetic_dataset.csv",
    index=False,
)

print("Dataset generated.")
print("Total observations:", len(X))
print("Training observations:", len(X_train))
print("Test observations:", len(X_test))
print("Safe fraction:", y.mean())


# ============================================================
# 4. DEFINE MACHINE LEARNING MODELS
# ============================================================

models = {
    "Linear logistic": make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=100,
            max_iter=3000,
            random_state=SEED,
        ),
    ),

    "Quadratic logistic": make_pipeline(
        PolynomialFeatures(
            degree=2,
            include_bias=False,
        ),
        StandardScaler(),
        LogisticRegression(
            C=100,
            max_iter=3000,
            random_state=SEED,
        ),
    ),

    "RBF SVM": make_pipeline(
        StandardScaler(),
        SVC(
            kernel="rbf",
            C=100,
            gamma="scale",
        ),
    ),

    "Small MLP": make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(32, 16),
            activation="relu",
            solver="adam",
            alpha=0.0001,
            max_iter=600,
            random_state=SEED,
        ),
    ),
}


# ============================================================
# 5. EVALUATION METRICS
# ============================================================

def evaluate(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    # Unsafe is class 0.
    # A false positive means an unsafe state predicted safe.
    false_safe_rate = fp / max(fp + tn, 1)

    # A false negative means a safe state predicted unsafe.
    false_unsafe_rate = fn / max(fn + tp, 1)

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_safe": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "recall_safe": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "f1_safe": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "false_safe_rate": false_safe_rate,
        "false_unsafe_rate": false_unsafe_rate,
    }


# ============================================================
# 6. EXPERIMENT 1: CLEAN TEST DATA
# ============================================================

trained_models = {}
clean_rows = []

for name, model in models.items():
    print(f"Training {name}...")

    model.fit(X_train, y_train)
    trained_models[name] = model

    predictions = model.predict(X_test)

    clean_rows.append({
        "model": name,
        **evaluate(y_test, predictions),
    })

clean_df = pd.DataFrame(clean_rows)

clean_df.to_csv(
    RESULTS / "clean_metrics.csv",
    index=False,
)

print("\nCLEAN TEST RESULTS")
print(clean_df.round(5).to_string(index=False))


# ============================================================
# 7. EXPERIMENT 2: SENSOR NOISE
# ============================================================

# Noise levels are illustrative simulation assumptions.
# Each pair represents velocity and distance standard deviations.
noise_levels = [
    (0.00, 0.00),
    (0.05, 0.05),
    (0.10, 0.10),
    (0.20, 0.20),
    (0.40, 0.40),
]

noise_rng = np.random.default_rng(SEED + 1)
noise_rows = []

# Use identical noise realizations for all models.
# Average over 10 independent realizations.

for sigma_v, sigma_d in noise_levels:

    for repetition in range(10):

        noisy_X = X_test.copy()

        noisy_X[:, 0] += noise_rng.normal(
            0, sigma_v, len(X_test)
        )

        noisy_X[:, 1] += noise_rng.normal(
            0, sigma_d, len(X_test)
        )

        noisy_X = np.maximum(noisy_X, 0)

        # Ground-truth labels remain unchanged.
        for name, model in trained_models.items():

            predictions = model.predict(noisy_X)

            noise_rows.append({
                "model": name,
                "sigma_velocity": sigma_v,
                "sigma_distance": sigma_d,
                "repetition": repetition,
                **evaluate(y_test, predictions),
            })

noise_df = pd.DataFrame(noise_rows)

noise_df.to_csv(
    RESULTS / "noise_metrics.csv",
    index=False,
)

noise_summary = (
    noise_df.groupby(
        ["model", "sigma_velocity"],
        as_index=False,
    )
    .mean(numeric_only=True)
)

print("\nNOISE ROBUSTNESS RESULTS")
print(
    noise_summary[
        ["model", "sigma_velocity",
         "accuracy", "false_safe_rate"]
    ].round(5).to_string(index=False)
)


# ============================================================
# 8. EXPERIMENT 3: UNSEEN VELOCITIES
# ============================================================

# Train only at velocities <= 5 m/s.
# Test only at velocities >= 6 m/s.
# The interval between 5 and 6 m/s is excluded.

train_mask = X[:, 0] <= 5
test_mask = X[:, 0] >= 6

X_low = X[train_mask]
y_low = y[train_mask]

X_high = X[test_mask]
y_high = y[test_mask]

extrapolation_rows = []
extrapolation_models = {}

for name, model in models.items():

    print(f"Extrapolation training: {name}")

    new_model = clone(model)
    new_model.fit(X_low, y_low)

    extrapolation_models[name] = new_model

    predictions = new_model.predict(X_high)

    extrapolation_rows.append({
        "model": name,
        **evaluate(y_high, predictions),
    })

extrapolation_df = pd.DataFrame(
    extrapolation_rows
)

extrapolation_df.to_csv(
    RESULTS / "extrapolation_metrics.csv",
    index=False,
)

print("\nEXTRAPOLATION RESULTS")
print(
    extrapolation_df.round(5).to_string(index=False)
)


# ============================================================
# 9. FIGURE 1: LEARNED DECISION BOUNDARIES
# ============================================================

v_grid = np.linspace(0, 8, 300)
d_grid = np.linspace(0, 10, 300)

VV, DD = np.meshgrid(v_grid, d_grid)

grid = np.column_stack([
    VV.ravel(),
    DD.ravel(),
])

fig, axes = plt.subplots(
    2, 2,
    figsize=(10, 8),
    sharex=True,
    sharey=True,
)

for ax, (name, model) in zip(
    axes.ravel(),
    trained_models.items(),
):

    Z = model.predict(grid).reshape(VV.shape)

    ax.contourf(
        VV,
        DD,
        Z,
        levels=[-0.5, 0.5, 1.5],
        colors=["#fecaca", "#bbf7d0"],
        alpha=0.75,
    )

    ax.contour(
        VV,
        DD,
        Z,
        levels=[0.5],
        colors=["#2563eb"],
        linewidths=1.8,
    )

    ax.plot(
        v_grid,
        stopping_distance(v_grid),
        "k--",
        linewidth=2,
        label="Analytic boundary",
    )

    ax.set_title(name)
    ax.set_xlabel("Velocity (m/s)")
    ax.set_ylabel("Obstacle distance (m)")
    ax.legend(loc="upper left", fontsize=8)

fig.suptitle(
    "Learned Safety Decision Boundaries",
    fontsize=15,
)

fig.tight_layout()

fig.savefig(
    FIGURES / "decision_boundaries.png",
    bbox_inches="tight",
)

plt.close(fig)


# ============================================================
# 10. FIGURE 2: CLEAN MODEL COMPARISON
# ============================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(10, 4),
)

names = clean_df["model"]

axes[0].bar(
    names,
    100 * clean_df["accuracy"],
    color=COLORS,
)

axes[0].set_title("Classification Accuracy")
axes[0].set_ylabel("Accuracy (%)")
axes[0].set_ylim(0, 105)

axes[1].bar(
    names,
    100 * clean_df["false_safe_rate"],
    color=COLORS,
)

axes[1].set_title("False-Safe Rate")
axes[1].set_ylabel("Unsafe states predicted safe (%)")

for ax in axes:
    ax.tick_params(axis="x", rotation=25)

    for container in ax.containers:
        ax.bar_label(
            container,
            fmt="%.2f",
            fontsize=9,
        )

fig.tight_layout()

fig.savefig(
    FIGURES / "model_comparison.png",
    bbox_inches="tight",
)

plt.close(fig)


# ============================================================
# 11. FIGURE 3: SENSOR NOISE ROBUSTNESS
# ============================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(10, 4),
)

for color, name in zip(COLORS, models):

    subset = noise_summary[
        noise_summary["model"] == name
    ]

    axes[0].plot(
        subset["sigma_velocity"],
        100 * subset["accuracy"],
        marker="o",
        color=color,
        label=name,
    )

    axes[1].plot(
        subset["sigma_velocity"],
        100 * subset["false_safe_rate"],
        marker="o",
        color=color,
        label=name,
    )

axes[0].set_ylabel("Accuracy (%)")
axes[1].set_ylabel("False-safe rate (%)")

axes[0].set_title("Accuracy under Noise")
axes[1].set_title("Safety Errors under Noise")

for ax in axes:
    ax.set_xlabel("Noise standard deviation*")
    ax.legend(fontsize=8)

fig.text(
    0.5,
    -0.02,
    "*Equal numerical standard deviations in m/s and m.",
    ha="center",
    fontsize=9,
)

fig.tight_layout()

fig.savefig(
    FIGURES / "noise_robustness.png",
    bbox_inches="tight",
)

plt.close(fig)


# ============================================================
# 12. FIGURE 4: EXTRAPOLATION
# ============================================================

fig, axes = plt.subplots(
    2, 2,
    figsize=(10, 8),
    sharex=True,
    sharey=True,
)

for ax, (name, model) in zip(
    axes.ravel(),
    extrapolation_models.items(),
):

    Z = model.predict(grid).reshape(VV.shape)

    ax.contourf(
        VV,
        DD,
        Z,
        levels=[-0.5, 0.5, 1.5],
        colors=["#fecaca", "#bbf7d0"],
        alpha=0.75,
    )

    ax.contour(
        VV,
        DD,
        Z,
        levels=[0.5],
        colors=["#2563eb"],
        linewidths=1.8,
    )

    ax.plot(
        v_grid,
        stopping_distance(v_grid),
        "k--",
        linewidth=2,
    )

    ax.axvline(
        5,
        color="gray",
        linestyle=":",
    )

    ax.axvspan(
        6, 8,
        color="#64748b",
        alpha=0.15,
    )

    ax.set_title(name)
    ax.set_xlabel("Velocity (m/s)")
    ax.set_ylabel("Obstacle distance (m)")

fig.suptitle(
    "Extrapolation Beyond the Training Velocity Range",
    fontsize=14,
)

fig.tight_layout()

fig.savefig(
    FIGURES / "extrapolation.png",
    bbox_inches="tight",
)

plt.close(fig)


# ============================================================
# 13. AUTOMATIC LATEX RESULTS
# ============================================================

def percentage(x):
    return f"{100 * x:.2f}\\%"


merged = clean_df.merge(
    extrapolation_df,
    on="model",
    suffixes=("_clean", "_extra"),
)

best_clean = clean_df.loc[
    clean_df["accuracy"].idxmax()
]

best_extra = extrapolation_df.loc[
    extrapolation_df["accuracy"].idxmax()
]

lowest_extra_risk = extrapolation_df.loc[
    extrapolation_df["false_safe_rate"].idxmin()
]

lines = [
    r"\begin{table}[htbp]",
    r"\centering",
    r"\small",
    r"\begin{tabular}{lrrrr}",
    r"\toprule",
    r"Model & Clean acc. & Clean FS & Extra. acc. & Extra. FS \\",
    r"\midrule",
]

for _, row in merged.iterrows():

    lines.append(
        f"{row['model']} & "
        f"{percentage(row['accuracy_clean'])} & "
        f"{percentage(row['false_safe_rate_clean'])} & "
        f"{percentage(row['accuracy_extra'])} & "
        f"{percentage(row['false_safe_rate_extra'])}"
        + r" \\"
    )

lines += [
    r"\bottomrule",
    r"\end{tabular}",
    r"\caption{Clean and extrapolation test results. "
    r"FS denotes the false-safe rate.}",
    r"\label{tab:results}",
    r"\end{table}",
    "",
    r"\subsection{Clean classification}",
    (
        f"The highest clean-test accuracy was obtained by "
        f"{best_clean['model']}, with an accuracy of "
        f"{percentage(best_clean['accuracy'])}. "
        "The decision-boundary plots provide a geometric "
        "interpretation of the classification results."
    ),
    "",
    r"\subsection{Extrapolation}",
    (
        f"The highest accuracy on unseen velocities was "
        f"obtained by {best_extra['model']} "
        f"({percentage(best_extra['accuracy'])}). "
        f"The lowest extrapolation false-safe rate was "
        f"obtained by {lowest_extra_risk['model']} "
        f"({percentage(lowest_extra_risk['false_safe_rate'])}). "
        "These results illustrate that interpolation and "
        "extrapolation are distinct evaluation problems."
    ),
    "",
    r"\subsection{Sensor noise}",
]

for name in models:

    subset = noise_summary[
        noise_summary["model"] == name
    ].sort_values("sigma_velocity")

    first = subset.iloc[0]
    last = subset.iloc[-1]

    lines.append(
        f"For {name}, the false-safe rate was "
        f"{percentage(first['false_safe_rate'])} "
        "without measurement noise and "
        f"{percentage(last['false_safe_rate'])} "
        "at the highest tested noise level."
    )

Path("results.tex").write_text(
    "\n".join(lines),
    encoding="utf-8",
)


# ============================================================
# 14. SAVE EXPERIMENT SETTINGS
# ============================================================

settings = {
    "seed": SEED,
    "n_samples": N_SAMPLES,
    "reaction_delay_seconds": TAU,
    "braking_deceleration_mps2": DECELERATION,
    "training_samples": len(X_train),
    "test_samples": len(X_test),
    "extrapolation_training_samples": len(X_low),
    "extrapolation_test_samples": len(X_high),
    "noise_repetitions": 10,
}

(RESULTS / "settings.json").write_text(
    json.dumps(settings, indent=2)
)

print("\nAll experiments completed.")
print("Figures saved to figures/")
print("Metrics saved to results/")
print("LaTeX results saved to results.tex")
