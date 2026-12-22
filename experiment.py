"""Readable models against ensembles on three datasets."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_digits, load_wine
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 139


def models():
    return {"depth 3 tree": DecisionTreeClassifier(max_depth=3, random_state=SEED),
            "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
            "random forest": RandomForestClassifier(200, random_state=SEED),
            "boosting": HistGradientBoostingClassifier(random_state=SEED)}


def run():
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    rows = []
    for data_name, loader in [("cancer", load_breast_cancer), ("wine", load_wine), ("digits", load_digits)]:
        X, y = loader(return_X_y=True)
        for name, m in models().items():
            s = cross_val_score(m, X, y, cv=cv)
            rows.append({"data": data_name, "model": name, "accuracy": s.mean(), "spread": s.std()})
    table = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    table.pivot(index="data", columns="model", values="accuracy").plot.bar(ax=ax, rot=0)
    ax.set_ylim(0, 1.05)  # start at zero, the small tree scores under 0.5 on digits
    ax.legend(fontsize=8, loc="lower right")
    return table, fig


if __name__ == "__main__":
    from report import save

    save(*run())
