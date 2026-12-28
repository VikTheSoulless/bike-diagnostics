"""ЛР 4. Запуск бази правил CLIPS і п'ять тестових випадків.

    python src/run_rules.py            # тести
    python src/run_rules.py --факти    # ще й повний вміст робочої пам'яті
"""
import sys
from pathlib import Path

import clips

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")      # щоб кирилиця виводилась і у Windows

ROOT = Path(__file__).resolve().parent.parent
RULES = ROOT / "knowledge" / "rules.clp"
S = clips.Symbol

# Опис випадку: ключ -> значення. True/False -- є симптом чи немає, число -- замір.
# Чого в описі немає, того система не знає.
СИМПТОМИ = ("проскакує-на-всіх", "проскакує-на-окремих", "помічено-жорстку-ланку",
            "повільне-в-обидва-боки", "повільне-в-один-бік", "погано-на-одному-краю",
            "було-падіння", "писк-гальм", "наліт-на-роторі", "зусилля-зросло",
            "стук-при-гальмуванні", "рух-при-розгойдуванні", "цокання-педалі")
ЗАМІРИ = ("видовження", "товщина-колодки", "товщина-ротора", "номінал-ротора")

ТЕСТИ = [
    ("T1", "10 швидкостей, видовження ланцюга 0,8 %",
     {"швидкостей": 10, "видовження": 0.8}, {"зношений-ланцюг"}),
    ("T2", "ланцюг новий, але проскакує під навантаженням (виняток V2)",
     {"швидкостей": 11, "видовження": 0.1, "новий-ланцюг": True, "проскакує-на-всіх": True},
     {"зношена-касета"}),
    ("T3", "усі показники в нормі",
     {"швидкостей": 11, "видовження": 0.2, "товщина-колодки": 2.4,
      "номінал-ротора": 1.8, "товщина-ротора": 1.7}, set()),
    ("T4", "колодки товсті, але гальма пищать і на роторі наліт (виняток V5)",
     {"швидкостей": 11, "видовження": 0.2, "товщина-колодки": 2.0,
      "писк-гальм": True, "наліт-на-роторі": True}, {"забруднені-колодки"}),
    ("T5", "ланцюг проскакує, але його не виміряно",
     {"швидкостей": 11, "проскакує-на-всіх": True}, set()),
]


def assert_case(env, c, bike="вело"):
    """Перекласти опис випадку у факти CLIPS."""
    kw = {"id": S(bike), "швидкостей": int(c.get("швидкостей", 0))}
    if c.get("електронне-перемикання"):
        kw["перемикання"] = S("електронне")
    if c.get("амортизаційна-вилка"):
        kw["вилка"] = S("амортизаційна")
    if c.get("новий-ланцюг"):
        kw["новий_ланцюг"] = S("так")
    env.find_template("велосипед").assert_fact(**kw)
    for p in ЗАМІРИ:
        if c.get(p) is not None:
            env.find_template("замір").assert_fact(
                велосипед=S(bike), параметр=S(p), значення=float(c[p]))
    for s in СИМПТОМИ:
        if c.get(s) is not None:
            env.find_template("симптом").assert_fact(
                велосипед=S(bike), назва=S(s), наявність=S("так" if c[s] else "ні"))
    if "пробіг-ланцюга" in c:
        env.find_template("деталь").assert_fact(
            велосипед=S(bike), тип=S("ланцюг"),
            пробіг=float(c["пробіг-ланцюга"]), ресурс=float(c["ресурс-ланцюга"]))


def facts(env, template):
    """Факти шаблону у вигляді словників Python."""
    return [{str(s.name): f[s.name] for s in f.template.slots}
            for f in env.facts() if f.template.name == template]


def run_case(c, rules=RULES, trace=None):
    env = clips.Environment()
    env.load(str(rules))
    env.reset()
    assert_case(env, c)
    while True:
        acts = list(env.activations())
        if not acts:
            break
        if trace is not None:
            trace.append(acts[0].name)
        env.run(1)
    return env


def main():
    ok = 0
    for n, title, case, expected in ТЕСТИ:
        trace = []
        env = run_case(case, trace=trace)
        got = {str(d["причина"]) for d in facts(env, "діагноз")}
        need = [str(m["параметр"]) for m in facts(env, "потрібен_замір")]
        res = [str(p["результат"]) for p in facts(env, "підсумок")]
        good = got == expected and (n != "T5" or need == ["видовження"])
        ok += good
        print(f"{n}. {title}\n    висновок: {', '.join(sorted(got)) or 'немає'}"
              f"   [{', '.join(res)}]")
        for d in facts(env, "діагноз"):
            print(f"    впевненість {float(d['впевненість']):.1f}: {d['причина']}")
        for r in facts(env, "рекомендація"):
            print(f"    рекомендовано: {r['дія']}")
        if need:
            print(f"    бракує заміру: {', '.join(need)}")
        print(f"    спрацювали: {' -> '.join(trace)}")
        print(f"    збіг з очікуваним: {'так' if good else 'НІ'}\n")
        if "--факти" in sys.argv:
            for f in env.facts():
                print("     ", f)
    print(f"Пройдено тестів: {ok} із {len(ТЕСТИ)}")
    return ok == len(ТЕСТИ)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
