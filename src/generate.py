"""ЛР 7. Синтетичний набір даних: від причини до ознак, потім перевірка базою CLIPS.

    python src/generate.py               # записати data/dataset.csv і виміряти покриття правил
    python src/generate.py --випадкові   # що було б, якби розмічати випадкові входи
"""
import sys
from pathlib import Path

import clips
import numpy as np
import pandas as pd

from run_rules import RULES, assert_case, facts

ROOT = Path(__file__).resolve().parent.parent
FEAT = ["видовження", "товщина_колодки", "ресурс", "швидкостей", "новий_ланцюг",
        "проскакування", "повільне", "писк", "наліт", "зусилля"]

# Групи (гальма 43 %, перемикання 33 %, привід 24 %) -- за часткою звернень до майстерень.
# Поділ усередині груп і кількість справних велосипедів -- припущення.
PLAN = {"Зношені_колодки": 330, "Забруднені_колодки": 120,
        "Збита_індексація": 230, "Тертя_в_тросі": 120,
        "Зношений_ланцюг": 170, "Зношена_касета": 80, "Норма": 150}

# Якщо CLIPS знайшов кілька причин з однаковою впевненістю, головною вважаємо
# першу за цим списком: спершу безпека (гальма), потім дорожчий ремонт.
ПРІОРИТЕТ = ["Зношені_колодки", "Забруднені_колодки", "Зношена_касета",
             "Зношений_ланцюг", "Збита_індексація", "Тертя_в_тросі"]


def limits(speeds):
    """Пороги видовження зі словника: (замінити ланцюг, замінити й касету)."""
    return np.where(speeds <= 10, 0.75, 0.5), np.where(speeds <= 10, 1.0, 0.75)


def emit(cause, n, rng):
    """n випадків причини: ознаки, типові саме для неї."""
    def pick(values, p):
        return rng.choice(values, n, p=p)

    def yes(p):
        return (rng.random(n) < p).astype(int)

    sp = rng.choice([8, 9, 10, 11, 12], n)
    worn, critical = limits(sp)
    d = {"видовження": rng.uniform(0, 1, n) * (worn - 0.02),      # справні деталі
         "товщина_колодки": rng.uniform(1.1, 3.5, n),
         "ресурс": rng.normal(50, 25, n), "швидкостей": sp,
         "новий_ланцюг": yes(0.05), "проскакування": np.zeros(n, int),
         "повільне": np.zeros(n, int), "писк": yes(0.04),
         "наліт": np.zeros(n, int), "зусилля": yes(0.02)}
    if cause == "Зношений_ланцюг":
        d["видовження"] = rng.uniform(worn, critical)
        d["ресурс"] = rng.normal(105, 20, n)
        d["новий_ланцюг"] = np.zeros(n, int)
        d["проскакування"] = pick([0, 1, 2], [0.45, 0.15, 0.40])
    elif cause == "Зношена_касета":
        # три шляхи: запізнілий ланцюг; новий ланцюг на старій касеті; кілька улюблених зірок
        way = pick([0, 1, 2], [0.45, 0.30, 0.25])
        d["видовження"] = np.select([way == 0, way == 1],
                                    [critical + rng.uniform(0, 0.4, n), rng.uniform(0, 0.12, n)],
                                    d["видовження"])
        d["новий_ланцюг"] = (way == 1).astype(int)
        d["проскакування"] = np.select([way == 0, way == 1],
                                       [pick([0, 1, 2], [0.2, 0.4, 0.4]), pick([1, 2], [0.5, 0.5])], 1)
        d["ресурс"] = np.where(way == 1, rng.normal(8, 5, n), rng.normal(120, 25, n))
    elif cause == "Збита_індексація":
        way = pick([0, 1, 2, 3, 4], [0.35, 0.35, 0.15, 0.08, 0.07])
        d["проскакування"] = np.select([way == 0, way == 2, way == 4], [2, 2, 1], 0)
        d["повільне"] = np.select([way == 1, way == 2, way == 3], [1, 1, 2], 0)
    elif cause == "Тертя_в_тросі":
        d["повільне"] = pick([2, 1], [0.8, 0.2])
        d["ресурс"] = rng.normal(80, 25, n)
    elif cause == "Зношені_колодки":
        d["товщина_колодки"] = rng.uniform(0.1, 1.0, n)
        d["писк"], d["зусилля"], d["наліт"] = yes(0.55), yes(0.45), yes(0.05)
    elif cause == "Забруднені_колодки":
        d["писк"], d["наліт"], d["зусилля"] = yes(0.92), yes(0.60), yes(0.60)
    f = pd.DataFrame(d)
    f["причина"] = cause
    return f


def tidy(df):
    df["видовження"] = df["видовження"].clip(0, 2).round(2)
    df["товщина_колодки"] = df["товщина_колодки"].clip(0, 4).round(1)
    df["ресурс"] = df["ресурс"].clip(0, 200).round(0).astype(int)
    return df


_env, _used = None, 0


def fresh_env():
    """Середовище CLIPS; оновлюється, бо з тисячами запусків воно сповільнюється."""
    global _env, _used
    if _env is None or _used >= 100:
        _env, _used = clips.Environment(), 0
        _env.load(str(RULES))
    _used += 1
    _env.reset()
    return _env


def as_case(r):
    """Рядок набору -> опис випадку для бази CLIPS із ЛР 4."""
    return {"швидкостей": int(r["швидкостей"]), "видовження": float(r["видовження"]),
            "товщина-колодки": float(r["товщина_колодки"]),
            "новий-ланцюг": bool(r["новий_ланцюг"]),
            "проскакує-на-окремих": r["проскакування"] == 1,
            "проскакує-на-всіх": r["проскакування"] == 2,
            "повільне-в-один-бік": r["повільне"] == 1,
            "повільне-в-обидва-боки": r["повільне"] == 2,
            "писк-гальм": bool(r["писк"]), "наліт-на-роторі": bool(r["наліт"]),
            "зусилля-зросло": bool(r["зусилля"]),
            "пробіг-ланцюга": float(r["ресурс"]), "ресурс-ланцюга": 100.0}


def diagnose(r):
    """Усі діагнози CLIPS: [(причина, впевненість)], найважливіший перший, і підсумок."""
    env = fresh_env()
    assert_case(env, as_case(r))
    env.run()
    found = [(str(d["причина"]).replace("-", "_").capitalize(), float(d["впевненість"]))
             for d in facts(env, "діагноз")]
    found.sort(key=lambda x: (-x[1], ПРІОРИТЕТ.index(x[0])))
    return found, str(facts(env, "підсумок")[0]["результат"])


def rules(r):
    """Відповідь бази правил ЛР 4: причина, «Норма» або None -- база мовчить."""
    found, summary = diagnose(r)
    if found:
        return found[0][0]
    return "Норма" if summary == "несправностей-не-виявлено" else None


def add_noise(df, sd, seed):
    """Похибка sd: неточний вимірювач і sd % ознак, яких користувач не помітив."""
    if sd:
        g = np.random.default_rng(seed)
        df["видовження"] = df["видовження"] + g.normal(0, sd * 0.012, len(df))
        df["товщина_колодки"] = df["товщина_колодки"] + g.normal(0, sd * 0.04, len(df))
        for c in ("проскакування", "повільне", "писк", "наліт", "зусилля"):
            df.loc[g.random(len(df)) < sd / 100, c] = 0
    return df


def build(noise_sd=0.0, seed=0):
    rng = np.random.default_rng(20261231)
    df = pd.concat([emit(c, n, rng) for c, n in PLAN.items()], ignore_index=True)
    df = tidy(add_noise(df, noise_sd, seed))
    df["правила"] = [rules(r) for _, r in df.iterrows()]
    return df.sample(frac=1, random_state=1).reset_index(drop=True)


def coverage():
    print(f"{'шум':>4s}{'відповіли':>12s}{'з них правильно':>18s}{'усього правильно':>19s}"
          f"{'хибна «Норма»':>16s}")
    for sd in (0, 3, 6, 10, 15):
        d = build(sd, seed=7)
        ans = d["правила"].notna()
        ok = d["правила"] == d["причина"]
        missed = (d["правила"] == "Норма") & (d["причина"] != "Норма")
        print(f"{sd:4d}{ans.mean():12.1%}{ok[ans].mean():18.1%}{ok.mean():19.1%}{missed.sum():16d}")


def random_inputs(n=2000):
    """Неправильний порядок: випадкові ознаки, а мітку ставлять правила."""
    rng = np.random.default_rng(1)
    d = tidy(pd.DataFrame({
        "видовження": rng.uniform(0, 1.4, n), "товщина_колодки": rng.uniform(0, 3.5, n),
        "ресурс": rng.uniform(0, 150, n), "швидкостей": rng.choice([8, 9, 10, 11, 12], n),
        **{c: rng.integers(0, k, n) for c, k in (("новий_ланцюг", 2), ("проскакування", 3),
           ("повільне", 3), ("писк", 2), ("наліт", 2), ("зусилля", 2))}}))
    out = [diagnose(r) for _, r in d.iterrows()]
    print(f"випадкових входів: {n}")
    print(f"   без мітки: {np.mean([not f and s != 'несправностей-не-виявлено' for f, s in out]):.1%}")
    print(f"   мітка «Норма»: {np.mean([s == 'несправностей-не-виявлено' for _, s in out]):.1%}")
    print(f"   дві й більше причин одразу: {np.mean([len(f) > 1 for f, _ in out]):.1%}")


if __name__ == "__main__" and "--випадкові" in sys.argv:
    random_inputs()
elif __name__ == "__main__":
    data = build(3, seed=7)
    (ROOT / "data").mkdir(exist_ok=True)
    data.to_csv(ROOT / "data" / "dataset.csv", index=False)
    print(f"записів: {len(data)}, ознак: {len(FEAT)}, класів: {data['причина'].nunique()}")
    print(data["причина"].value_counts().to_string(), "\n")
    coverage()
