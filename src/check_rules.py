"""ЛР 4, крок 5. Пошук дефектів бази правил.

    python src/check_rules.py knowledge/rules_v1.clp   # перша версія
    python src/check_rules.py                          # робоча версія

Перебирає випадки по сітці значень, запускає базу на кожному й шукає:
надлишковість, суперечливість, неповноту, недосяжні правила.
Циклічність перевіряється на графі залежностей між фактами.
"""
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx

from run_rules import RULES, facts, run_case


def cases():
    """Сітка випадків: (група, опис, випадок)."""
    for sp in (1, 8, 10, 11, 12):
        for w in (0.1, 0.3, 0.5, 0.6, 0.75, 0.9, 1.0, 1.2):
            yield "видовження", f"{sp} шв., {w} %", {"швидкостей": sp, "видовження": w}
            for s in ("проскакує-на-всіх", "проскакує-на-окремих"):
                for new in (False, True):
                    for link in (False, True):
                        yield "проскакування", f"{sp} шв., {w} %, {s}, новий={new}, ланка={link}", {
                            "швидкостей": sp, "видовження": w, s: True,
                            "новий-ланцюг": new, "помічено-жорстку-ланку": link}
            yield "пробіг", f"{sp} шв., {w} %, ресурс вичерпано", {
                "швидкостей": sp, "видовження": w, "пробіг-ланцюга": 120, "ресурс-ланцюга": 100}
    for s in ("проскакує-на-всіх", "проскакує-на-окремих"):
        yield "без заміру", s, {"швидкостей": 11, s: True}
    for share in (50, 85, 120):
        yield "пробіг без заміру", f"{share} % ресурсу", {
            "швидкостей": 11, "пробіг-ланцюга": share, "ресурс-ланцюга": 100}
    for t in (0.3, 0.8, 1.0, 1.5, 3.0):
        yield "колодки", f"{t} мм", {"товщина-колодки": t}
    for nom in (1.8, 2.0, 2.3):
        for t in (1.3, 1.5, 1.6, 1.8, 2.0):
            if t <= nom:
                yield "ротор", f"номінал {nom}, товщина {t} мм", {
                    "номінал-ротора": nom, "товщина-ротора": t}
    for el in (False, True):
        for s in ("повільне-в-обидва-боки", "повільне-в-один-бік", "погано-на-одному-краю"):
            for fall in (False, True):
                yield "перемикання", f"{s}, електронне={el}, падіння={fall}", {
                    "електронне-перемикання": el, s: True, "було-падіння": fall}
    for a in (False, True):
        for b in (False, True):
            yield "гальма", f"писк, наліт={a}, зусилля={b}", {
                "писк-гальм": True, "наліт-на-роторі": a, "зусилля-зросло": b}
    for f in (False, True):
        for m in (False, True):
            yield "рульова", f"стук, рух={m}, амортизаційна={f}", {
                "стук-при-гальмуванні": True, "рух-при-розгойдуванні": m,
                "амортизаційна-вилка": f}
    yield "педаль", "цокання", {"цокання-педалі": True}
    yield "без даних", "порожній опис", {}


def dependency_graph(path):
    """Дуга A -> B: якесь правило з факту A породжує факт B."""
    text = re.sub(r";.*", "", Path(path).read_text(encoding="utf-8"))
    G = nx.DiGraph()
    for body in re.split(r"\(defrule ", text)[1:]:
        name = body.split()[0]
        lhs, rhs = body.split("=>", 1)
        lhs = re.sub(r"\(not \([^()]*(\([^()]*\)[^()]*)*\)\)", "", lhs)

        def nodes(part):
            out = set()
            for t in ("симптом", "діагноз", "замір", "деталь", "велосипед",
                      "потрібен_замір", "рекомендація", "підсумок"):
                for m in re.finditer(r"\(%s((?:\s*\([^()]*(?:\([^()]*(?:\([^()]*\)[^()]*)*\)[^()]*)*\))+)\s*\)" % t, part):
                    v = re.search(r"\((?:назва|причина) ([^()?]+)\)", m.group(1))
                    for x in (v.group(1).split("|") if v else [None]):
                        out.add(f"{t}:{x.strip()}" if x else t)
            return out
        for a in nodes(lhs):
            for b in nodes(rhs):
                G.add_edge(a, b, rule=name)
    return G


def check(path):
    unknown = 0
    names = re.findall(r"\(defrule (\S+)", Path(path).read_text(encoding="utf-8"))
    fired, found, total = Counter(), defaultdict(list), 0
    for group, desc, c in cases():
        total += 1
        trace = []
        env = run_case(c, path, trace)
        fired.update(trace)
        diag = facts(env, "діагноз")
        causes = Counter(str(d["причина"]) for d in diag)
        need = facts(env, "потрібен_замір")
        done = facts(env, "підсумок")

        for cause, n in causes.items():
            if n > 1:
                found["надлишковість"].append((group, f"{desc}: «{cause}» виведено {n} рази"))

        w, sp = c.get("видовження"), c.get("швидкостей", 0)
        limit = 1.0 if sp == 1 else 0.75 if sp <= 10 else 0.5
        if "проскакує-на-всіх" in c and "збита-індексація" in causes:
            if w is None:
                found["суперечливість"].append((group, f"{desc}: індексація без заміру ланцюга (проти M1)"))
            elif w >= limit:
                found["суперечливість"].append((group, f"{desc}: індексація при зношеному ланцюзі (проти M1)"))
        if "зношений-ланцюг" in causes and w is not None and w < limit:
            found["суперечливість"].append((group, f"{desc}: ланцюг «зношений», хоча замір у нормі (проти M4)"))
        if c.get("електронне-перемикання") and "тертя-в-тросі" in causes:
            found["суперечливість"].append((group, f"{desc}: тертя в тросі, якого немає (проти V4)"))

        unknown += any(str(p["результат"]) == "причину-не-встановлено" for p in done)
        if not (diag or need or done):
            found["неповнота"].append((group, f"{desc}: жодної відповіді"))

    cyc = [c for c in nx.simple_cycles(dependency_graph(path))]
    for c in cyc:
        found["циклічність"].append(("граф", " -> ".join(c)))
    for r in names:
        if not fired[r]:
            found["недосяжні правила"].append(("сітка", r))

    print(f"База: {Path(path).name}, правил: {len(names)}, перевірено випадків: {total}")
    for kind in ("надлишковість", "суперечливість", "циклічність", "неповнота", "недосяжні правила"):
        items = found[kind]
        print(f"\n{kind}: {len(items)}")
        for g, n in Counter(g for g, _ in items).items():
            ex = next(t for gg, t in items if gg == g)
            print(f"   {g} ({n}), напр. {ex}")
    print(f"\nЧесна відповідь «причину не встановлено»: {unknown}")
    return sum(map(len, found.values()))


if __name__ == "__main__":
    sys.exit(1 if check(sys.argv[1] if len(sys.argv) > 1 else RULES) else 0)
