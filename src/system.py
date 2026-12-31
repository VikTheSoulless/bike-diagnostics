"""ЛР 8. Гібридна система: правила CLIPS + випадковий ліс + онтологія.

    python src/system.py --приклад      # два випадки з повним поясненням
    python src/system.py --поріг        # вибір порога впевненості
    python src/system.py --політики     # три політики на двох наборах
    python src/system.py --питання      # десять типових запитань
    python src/system.py --межі         # упевнені помилки та дві несправності одразу
"""
import sys
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_predict

from generate import FEAT, PLAN, diagnose, emit, rules, tidy
from inference import BackwardChainer
from learn import HOLD, forest, split
from onto_check import check, closure
from query import answer as sparql
from run_rules import facts, run_case

REFUSE = "ПОТРІБНА_ДІАГНОСТИКА"
ПОРІГ = 0.70                    # див. --поріг
ПОЛІТИКИ = ("правила-перші", "модель-перша", "вето-правил")
ОБРАНА = "вето-правил"
ШУМ = 6
СИМПТОМИ = {"проскакування": "Проскакування", "повільне": "Повільне_перемикання",
            "писк": "Писк_гальм", "наліт": "Наліт_на_роторі", "зусилля": "Зростання_зусилля"}


def symptoms(case):
    return [name for f, name in СИМПТОМИ.items() if case.get(f)]


def combine(policy, rule, model, conf, limit=ПОРІГ):
    """Арбітраж: (висновок, хто відповів). rule = None -- правила мовчать."""
    sure = model is not None and conf >= limit
    if policy == "правила-перші":
        return (rule, "правила") if rule else (model, "модель") if sure else (REFUSE, "відмова")
    if policy == "модель-перша":
        return (model, "модель") if sure else (rule, "правила") if rule else (REFUSE, "відмова")
    if rule and rule == model:
        return rule, "правила + модель"
    if rule:
        return REFUSE, "відмова"
    return (model, "модель") if sure else (REFUSE, "відмова")


@lru_cache(maxsize=1)
def model():
    tr, _ = split(ШУМ)
    return forest().fit(tr[FEAT], tr["причина"])


# ---------- єдиний вхід ----------
@dataclass
class Verdict:
    cause: str
    who: str
    why: list = field(default_factory=list)
    actions: list = field(default_factory=list)


def clips_case(c):
    """Опис випадку -> факти CLIPS. Чого немає в описі, того система не знає."""
    out = {}
    for a, b in (("швидкостей", "швидкостей"), ("видовження", "видовження"),
                 ("товщина_колодки", "товщина-колодки")):
        if c.get(a) is not None:
            out[b] = c[a]
    for a, b, v in (("новий_ланцюг", "новий-ланцюг", 1), ("проскакування", "проскакує-на-окремих", 1),
                    ("проскакування", "проскакує-на-всіх", 2), ("повільне", "повільне-в-один-бік", 1),
                    ("повільне", "повільне-в-обидва-боки", 2), ("писк", "писк-гальм", 1),
                    ("наліт", "наліт-на-роторі", 1), ("зусилля", "зусилля-зросло", 1)):
        if c.get(a) is not None:
            out[b] = c[a] == v
    return out


def chain(cause, c):
    """Ланцюжок правил із ЛР 5 для висновку бази."""
    known = clips_case(c)
    bc = BackwardChainer(lambda p, _: known.get(p, False if p != "видовження" else None))
    goal = cause.replace("_", "-").lower()
    return bc.how(goal) if bc.prove(goal) else "ланцюжок не відтворено"


def shap_text(c, cause):
    """Внески ознак для передбаченого класу; сума має збігтися з імовірністю."""
    import shap
    row = pd.DataFrame([c])[FEAT]
    ex = shap.TreeExplainer(model())
    k = list(model().classes_).index(cause)
    v = np.array(ex.shap_values(row))[0, :, k]
    base = ex.expected_value[k]
    lines = [f"  базове {base:.3f} + внески {v.sum():+.3f} = {base + v.sum():.3f};"
             f" імовірність моделі {model().predict_proba(row)[0][k]:.3f}"]
    for f, x in sorted(zip(FEAT, v), key=lambda t: -abs(t[1]))[:5]:
        lines.append(f"    {f:16s} = {row[f].iloc[0]:<5g} {x:+.3f}")
    return "\n".join(lines)


def decide(c, policy=ОБРАНА, explain=True):
    """Єдиний вхід: опис випадку -> висновок, хто його дав і чому."""
    env = run_case(clips_case(c))
    found = sorted(((str(d["причина"]).replace("-", "_").capitalize(), float(d["впевненість"]))
                    for d in facts(env, "діагноз")), key=lambda x: -x[1])
    need = [str(m["параметр"]) for m in facts(env, "потрібен_замір")]
    if all(c.get(f) is not None for f in FEAT):
        found, summary = diagnose(c)
        rule = found[0][0] if found else "Норма" if summary == "несправностей-не-виявлено" else None
        proba = model().predict_proba(pd.DataFrame([c])[FEAT])[0]
        mdl, conf = str(model().classes_[proba.argmax()]), float(proba.max())
    else:                                       # модель не вміє працювати з прогалинами
        rule, mdl, conf = found[0][0] if found else None, None, 0.0

    v = Verdict(*combine(policy, rule, mdl, conf))
    v.why.append(f"правила: {rule or 'мовчать'}")
    v.why.append(f"модель: {mdl} ({conf:.2f})" if mdl else "модель: не відповідає, бо відомі не всі ознаки")
    if v.cause != REFUSE:
        ok, text = check(v.cause, symptoms(c))
        v.why.append("онтологія: " + text)
        if not ok:
            v.cause, v.who = REFUSE, "відмова (онтологія)"
    if v.cause == REFUSE and need:
        v.why.append("бракує заміру: " + ", ".join(need))
    if len(found) > 1:
        v.why.append("правила бачать ще: " + ", ".join(f[0] for f in found[1:]))
    if v.cause == "Норма":
        v.why.append("«Норма» означає лише, що в описі немає ознак несправності; це не дозвіл їхати")
    if v.cause not in (REFUSE, "Норма"):
        v.actions = [r[0] for r in map(str.split, sparql(
            closure(), f"SELECT ?d WHERE {{ :{v.cause} :усувається ?d }} ORDER BY ?d"))]
        if explain:
            v.why.append(chain(v.cause, c) if "правила" in v.who else shap_text(c, v.cause))
    return v


def show(v):
    print(f"ВИСНОВОК: {v.cause}   [{v.who}]")
    if v.actions:
        print("ДІЯ:", ", ".join(v.actions))
    for w in v.why:
        print("  " + w if not w.startswith("  ") else w)


# ---------- вимірювання ----------
def threshold():
    """Поріг вибирається лише на навчальній частині."""
    tr, _ = split(ШУМ)
    y = tr["причина"].values
    p = cross_val_predict(forest(), tr[FEAT], y, cv=5, method="predict_proba")
    names = np.array(sorted(set(y)))
    pred, conf = names[p.argmax(1)], p.max(1)
    print(f"{'поріг':>6s}{'відповідає':>12s}{'хибних від усіх':>17s}{'хибна «Норма»':>15s}")
    for t in (0, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.9):
        a, bad = conf >= t, pred != y
        print(f"{t:6.2f}{a.mean():12.1%}{(a & bad).mean():17.1%}{(a & bad & (pred == 'Норма')).sum():15d}")


def judge(policy, df, clf, onto=None):
    """Висновки політики для всього набору. onto: None / 'стара' / 'нова'."""
    pr = clf.predict_proba(df[FEAT])
    m, conf = clf.classes_[pr.argmax(1)], pr.max(1)
    out, rejected = [], []
    for i, (_, r) in enumerate(df.iterrows()):
        rule = r["правила"] if pd.notna(r["правила"]) else None
        if policy == "лише правила":
            ans = rule or REFUSE
        elif policy == "лише модель":
            ans = m[i]
        else:
            ans, _ = combine(policy, rule, m[i], conf[i])
        if onto and ans != REFUSE and not check(ans, symptoms(r), onto == "нова")[0]:
            rejected.append(ans == r["причина"])
            ans = REFUSE
        out.append(ans)
    return np.array(out), rejected


def score(y, ans):
    said = ans != REFUSE
    bad = said & (ans != y)
    return said.mean(), (ans[said] == y[said]).mean() if said.any() else float("nan"), bad.mean(), \
        (bad & (ans == "Норма")).sum()


def unseen(hold, n=60):
    tr, _ = split(ШУМ)
    tr = tr[tr["причина"] != hold]
    new = tidy(emit(hold, n, np.random.default_rng(99)))
    new["правила"] = [rules(r) for _, r in new.iterrows()]
    return new, forest().fit(tr[FEAT], tr["причина"])


def policies():
    _, te = split(ШУМ)
    new, clf_hold = unseen(HOLD)
    head = f"   {'':34s}{'покриття':>10s}{'точність':>10s}{'шкода':>8s}{'хибна «Норма»':>15s}"
    for title, df, clf in ((f"A. зашумлені дані (σ={ШУМ}, {len(te)} випадків)", te, model()),
                           (f"B. невідома моделі причина ({HOLD}, {len(new)} випадків)", new, clf_hold)):
        y = df["причина"].values
        print(f"\n=== {title}\n{head}")
        for p in ("лише правила", "лише модель", *ПОЛІТИКИ):
            for onto in ((None,) if p.startswith("лише") else (None, "нова")):
                ans, rej = judge(p, df, clf, onto)
                c, a, h, norm = score(y, ans)
                acc = f"{a:.1%}" if a == a else "--"
                note = f"   відхилено онтологією: {len(rej)}, з них правильних: {sum(rej)}" if onto else ""
                print(f"   {p + (' + онтологія' if onto else ''):34s}{c:10.1%}{acc:>10s}{h:8.1%}{norm:15d}{note}")
    print("\n=== Доповнення онтології: скільки правильних висновків вона відхиляла (набір A, вето-правил)")
    for onto in ("стара", "нова"):
        _, rej = judge(ОБРАНА, te, model(), onto)
        print(f"   {onto}: відхилено {len(rej)}, з них правильних {sum(rej)}")

    print("\n=== Кожна причина по черзі невідома моделі: частка хибних відповідей (з онтологією)")
    print(f"   {'':22s}" + "".join(f"{p:>16s}" for p in ("лише модель", *ПОЛІТИКИ)))
    total = []
    for hold in [c for c in PLAN if c != "Норма"]:
        df, clf = unseen(hold)
        h = [score(df["причина"].values, judge(p, df, clf, None if p == "лише модель" else "нова")[0])[2]
             for p in ("лише модель", *ПОЛІТИКИ)]
        total.append(h)
        print(f"   {hold:22s}" + "".join(f"{x:16.1%}" for x in h))
    print(f"   {'середнє':22s}" + "".join(f"{x:16.1%}" for x in np.mean(total, axis=0)))


def breakeven():
    """У скільки разів хибна відповідь має бути дорожча за відмову, щоб вето окупилося."""
    _, te = split(ШУМ)
    y = te["причина"].values
    s = {p: score(y, judge(p, te, model(), "нова")[0]) for p in ПОЛІТИКИ}
    v = s["вето-правил"]
    print("\n=== Ціна помилки (набір A)")
    for p in ПОЛІТИКИ[:2]:
        extra, saved = s[p][0] - v[0], s[p][2] - v[2]
        print(f"   вето проти «{p}»: відмов більше на {extra:.1%}, хибних менше на {saved:.1%};"
              f" вигідне, якщо хибна відповідь дорожча за відмову у {extra / saved:.1f} раза")


HEALTHY = {"видовження": 0.2, "товщина_колодки": 2.4, "ресурс": 40, "швидкостей": 11,
           "новий_ланцюг": 0, "проскакування": 0, "повільне": 0, "писк": 0, "наліт": 0, "зусилля": 0}


def questions():
    def ask(n, q, fn, status):
        print(f"\n{n}. {q}\n   {fn()}\n   закрито: {status}")

    def by(**kw):
        v = decide(HEALTHY | kw, explain=False)
        tail = f" -> {', '.join(v.actions)}" if v.actions else ""
        return f"[{v.who}] {v.cause}{tail}" + (f" ({'; '.join(v.why[:2])})" if v.cause == REFUSE else "")

    def first():
        numbers = {"швидкостей": 11, "видовження": 0.2, "товщина-колодки": 2.4,
                   "номінал-ротора": 1.8, "товщина-ротора": 1.7}
        bc = BackwardChainer(lambda p, _: numbers.get(p, False))
        bc.diagnose()
        return f"[зворотний ланцюг] спершу {', '.join(bc.asked[:3])}; останнім {bc.asked[-1]}"

    def query(q, empty):
        r = sparql(closure(), q)
        return "[онтологія] " + (", ".join(r) if r else empty)

    ask(1, "Чому ланцюг проскакує на всіх передачах?",
        lambda: by(проскакування=2), "так")
    ask(2, "Чи час міняти ланцюг: 11 швидкостей, видовження 0,6 %?",
        lambda: by(видовження=0.6, ресурс=95), "так")
    ask(3, "Чи треба разом із ланцюгом міняти касету: видовження 0,9 %?",
        lambda: by(видовження=0.9, ресурс=125, проскакування=1), "частково")
    ask(4, "Гальма пищать, на роторі темний наліт: що робити?",
        lambda: by(писк=1, наліт=1), "так")
    ask(5, "Що перевірити першим?", first, "так")
    ask(6, "Які несправності можна помітити без інструментів?",
        lambda: query("SELECT ?p WHERE { ?p a :Несправність ; :вартість_перевірки ?c ."
                      " FILTER(?c <= 1) } ORDER BY ?p", "--"), "так")
    ask(7, "Чи можна безпечно їхати далі?",
        lambda: by() + "; оцінки безпеки немає", "частково")
    ask(8, "Що скрипить, коли кручу педалі?",
        lambda: query("SELECT ?p WHERE { :Скрип_при_педалюванні :є_наслідком ?p }",
                      "причини не записано"), "ні")
    ask(9, "Через скільки кілометрів доведеться міняти ланцюг?", lambda: "немає механізму", "ні")
    ask(10, "Скільки коштуватиме ремонт?", lambda: "немає механізму", "ні")


def example():
    print("Випадок 1. Гальма пищать, на роторі темний наліт, колодка 2 мм\n")
    show(decide(HEALTHY | {"товщина_колодки": 2.0, "писк": 1, "наліт": 1}))
    _, te = split(ШУМ)
    pr = model().predict_proba(te[FEAT])
    pick = te[te["правила"].isna().values & (pr.max(1) >= ПОРІГ)
              & (model().classes_[pr.argmax(1)] == te["причина"].values)].iloc[0]
    print("\n\nВипадок 2. З перевірочного набору: правила мовчать, відповідає модель\n")
    print("  ознаки:", ", ".join(f"{f}={pick[f]:g}" for f in FEAT), "\n")
    show(decide({f: float(pick[f]) for f in FEAT}))
    print("\n\nВипадок 3. Неповний опис: 11 швидкостей, проскакує на всіх передачах\n")
    show(decide({"швидкостей": 11, "проскакування": 2}))


def limits_report():
    _, te = split(ШУМ)
    ans, _ = judge(ОБРАНА, te, model(), "нова")
    conf = model().predict_proba(te[FEAT]).max(1)
    bad = te.assign(відповідь=ans, модель=conf)[(ans != REFUSE) & (ans != te["причина"].values)]
    print(f"Хибних відповідей обраної системи на наборі A: {len(bad)} із {len(te)}")
    print(bad.groupby(["причина", "відповідь"]).size().sort_values(ascending=False).to_string())
    worst = bad.sort_values("модель", ascending=False).iloc[0]
    print(f"\nНайупевненіша помилка (модель {worst['модель']:.2f}):"
          f" насправді {worst['причина']}, відповідь {worst['відповідь']}")
    print("  ", ", ".join(f"{f}={worst[f]:g}" for f in FEAT))

    print("\nДві несправності одразу: зношений ланцюг і колодка 0,5 мм, 60 випадків")
    two = tidy(emit("Зношений_ланцюг", 60, np.random.default_rng(3)))
    two["товщина_колодки"] = 0.5
    out = [decide(dict(r[FEAT]), explain=False) for _, r in two.iterrows()]
    said = [v for v in out if v.cause != REFUSE]
    both = [v for v in out if "Зношений_ланцюг" in " ".join(v.why) and "Зношені_колодки" in " ".join(v.why)]
    print(f"   назвала головну причину: {len(said)}, відмовилась: {len(out) - len(said)};"
          f" обидві несправності згадано в поясненні: {len(both)}")


if __name__ == "__main__":
    if "--поріг" in sys.argv:
        threshold()
    elif "--політики" in sys.argv:
        policies()
        breakeven()
    elif "--межі" in sys.argv:
        limits_report()
    elif "--питання" in sys.argv:
        questions()
    else:
        example()
