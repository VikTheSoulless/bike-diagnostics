"""ЛР 7. Дерево рішень і випадковий ліс проти бази правил.

    python src/learn.py              # порівняння за рівнів шуму
    python src/learn.py --дерево     # дерево, прочитане як правила
    python src/learn.py --стрес      # причина, якої модель не бачила
    python src/learn.py --стрес-усі  # те саме для кожної причини по черзі
    python src/learn.py --графік     # docs/lab07_f1.png
    python src/learn.py --повтори    # macro-F1, середнє за п'ятьма різними шумами
"""
import sys
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

from generate import FEAT, PLAN, ROOT, build, emit, rules, tidy

HOLD = "Забруднені_колодки"
RARE = "Зношена_касета"
LEVELS = (0, 3, 6, 10, 15)
data = lru_cache(maxsize=None)(lambda sd: build(sd, seed=7))


def tree():
    return DecisionTreeClassifier(max_depth=7, random_state=42)     # глибина: див. depth()


def forest():
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=42)


def split(sd):
    d = data(sd)
    return train_test_split(d, test_size=0.3, random_state=42, stratify=d["причина"])


def depth():
    tr, _ = split(3)
    print("Глибина дерева, macro-F1 перехресної перевірки на навчальній частині:")
    print("   " + "   ".join(
        f"{k}: {cross_val_score(DecisionTreeClassifier(max_depth=k, random_state=42), tr[FEAT], tr['причина'], scoring='f1_macro', cv=5).mean():.3f}"
        for k in range(3, 11)))


def compare():
    print(f"\n{'шум':>4s}{'правила:':>11s}{'правила:':>11s}{'правила:':>10s}{'дерево:':>10s}"
          f"{'дерево:':>10s}{'дерево там, де':>18s}{'ліс:':>9s}{'recall рідкої:':>17s}")
    print(f"{'':>4s}{'покриття':>11s}{'правильно':>11s}{'macro-F1':>10s}{'правильно':>10s}"
          f"{'macro-F1':>10s}{'правила мовчать':>18s}{'macro-F1':>9s}{'дерево / ліс':>17s}")
    curve = []
    for sd in LEVELS:
        tr, te = split(sd)
        y = te["причина"]
        t, f = tree().fit(tr[FEAT], tr["причина"]), forest().fit(tr[FEAT], tr["причина"])
        pt, pf = t.predict(te[FEAT]), f.predict(te[FEAT])
        r = te["правила"].fillna("мовчить")
        silent = (r == "мовчить").values
        f1 = [f1_score(y, p, average="macro", labels=sorted(y.unique()), zero_division=0) for p in (r, pt, pf)]
        rec = [recall_score(y, p, labels=[RARE], average="macro") for p in (pt, pf)]
        s = f"{accuracy_score(y[silent], pt[silent]):.2f} ({silent.sum()})" if silent.any() else "--"
        print(f"{sd:4d}{1 - silent.mean():11.3f}{(r == y).mean():11.3f}{f1[0]:10.3f}"
              f"{accuracy_score(y, pt):10.3f}{f1[1]:10.3f}{s:>18s}{f1[2]:9.3f}{rec[0]:11.2f} / {rec[1]:.2f}")
        curve.append((sd, *f1))
    top = data(3)["причина"].value_counts(normalize=True)
    print(f"\nДля порівняння: завжди відповідати «{top.index[0]}» -- правильно {top.iloc[0]:.1%}")
    return curve


def repeats(seeds=(7, 8, 9, 10, 11)):
    """Чи не випадкова різниця: п'ять різних реалізацій шуму."""
    print(f"{'шум':>4s}{'правила':>16s}{'дерево':>16s}{'ліс':>16s}   (macro-F1, середнє ± розкид)")
    for sd in LEVELS[1:]:
        rows = []
        for s in seeds:
            d = build(sd, seed=s)
            tr, te = train_test_split(d, test_size=0.3, random_state=s, stratify=d["причина"])
            preds = [te["правила"].fillna("мовчить")] + [
                m.fit(tr[FEAT], tr["причина"]).predict(te[FEAT]) for m in (tree(), forest())]
            rows.append([f1_score(te["причина"], p, average="macro",
                                  labels=sorted(te["причина"].unique()), zero_division=0) for p in preds])
        m, e = np.mean(rows, axis=0), np.std(rows, axis=0)
        print(f"{sd:4d}" + "".join(f"{a:9.3f} ± {b:.3f}" for a, b in zip(m, e)))


def show_tree():
    tr, _ = split(3)
    clf = tree().fit(tr[FEAT], tr["причина"])
    print(export_text(clf, feature_names=FEAT, max_depth=3, decimals=2))
    print("Важливість ознак:")
    for f, v in sorted(zip(FEAT, clf.feature_importances_), key=lambda x: -x[1]):
        print(f"   {f:17s}{v:.3f}")


def stress():
    tr, _ = split(3)
    tr = tr[tr["причина"] != HOLD]
    new = tidy(emit(HOLD, 60, np.random.default_rng(99)))
    new["правила"] = [rules(r) for _, r in new.iterrows()]
    print(f"Вилучена причина: {HOLD}, 60 нових випадків")
    for name, clf in (("ДЕРЕВО", tree()), ("ЛІС", forest())):
        clf.fit(tr[FEAT], tr["причина"])
        pred, conf = clf.predict(new[FEAT]), clf.predict_proba(new[FEAT]).max(axis=1)
        print(f"{name}: правильно {(pred == HOLD).sum()} | {pd.Series(pred).value_counts().to_dict()}")
        print(f"   середня впевненість {conf.mean():.2f}; відповідей із впевненістю від 0,8: {(conf >= 0.8).sum()}")
    r = new["правила"]
    print(f"ПРАВИЛА: правильно {(r == HOLD).sum()} | змовчали {r.isna().sum()} |"
          f" хибно {(r.notna() & (r != HOLD)).sum()}")


def stress_all():
    """Те саме для кожної причини по черзі: чи завжди ліс сумнівається в невідомому."""
    full, _ = split(3)
    print(f"{'вилучена причина':22s}{'дерево: впевненість':>21s}{'від 0,8':>9s}"
          f"{'ліс: впевненість':>19s}{'від 0,8':>9s}{'правила: правильно / мовчать / хибно':>39s}")
    for hold in [c for c in PLAN if c != "Норма"]:
        tr = full[full["причина"] != hold]
        new = tidy(emit(hold, 60, np.random.default_rng(99)))
        row = f"{hold:22s}"
        for clf, w in ((tree(), 21), (forest(), 19)):
            c = clf.fit(tr[FEAT], tr["причина"]).predict_proba(new[FEAT]).max(axis=1)
            row += f"{c.mean():{w}.2f}{(c >= 0.8).sum():9d}"
        r = pd.Series([rules(x) for _, x in new.iterrows()])
        row += f"{(r == hold).sum():21d} / {r.isna().sum()} / {(r.notna() & (r != hold)).sum()}"
        print(row)


def plot(curve):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = [c[0] for c in curve]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for i, (name, color, mark) in enumerate((("база правил", "#777777", "s"), ("дерево рішень", "#1F5F99", "o"),
                                             ("випадковий ліс", "#C4622D", "^")), 1):
        y = [c[i] for c in curve]
        ax.plot(x, y, color=color, marker=mark, lw=2, ms=7, label=name)
    ax.set_xticks(x)
    ax.set_ylim(0.5, 1)
    ax.set_xlabel("рівень шуму σ")
    ax.set_ylabel("macro-F1")
    ax.grid(axis="y", color="#DDDDDD")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower left")
    (ROOT / "docs").mkdir(exist_ok=True)
    fig.savefig(ROOT / "docs" / "lab07_f1.png", dpi=150, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    if "--дерево" in sys.argv:
        show_tree()
    elif "--стрес" in sys.argv:
        stress()
    elif "--стрес-усі" in sys.argv:
        stress_all()
    elif "--повтори" in sys.argv:
        repeats()
    else:
        depth()
        curve = compare()
        if "--графік" in sys.argv:
            plot(curve)
