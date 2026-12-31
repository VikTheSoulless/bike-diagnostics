"""ЛР 6. Виведення OWL 2 RL над онтологією.

    python src/reason.py                  # виведення і перевірка несуперечливості
    python src/reason.py --суперечності   # два навмисні експерименти (файл не змінюється)
"""
import re
import sys
from pathlib import Path

from owlrl import DeductiveClosure, OWLRL_Semantics
from rdflib import OWL, RDF, Graph, Namespace

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

TTL = Path(__file__).resolve().parent.parent / "knowledge" / "ontology.ttl"
D = Namespace("http://uzhnu.edu.ua/iis/bike#")
ERR = Namespace("http://www.daml.org/2002/03/agents/agent-ont#")     # історична назва в owlrl

EXPERIMENTS = [
    ("звузити домен: «заміною усувають лише знос»",
     ":усувається_заміною rdfs:domain :Знос ."),
    ("оголосити властивість функціональною: «у несправності одна заміна»",
     ":усувається_заміною a owl:FunctionalProperty ."),
]


def short(u):
    return str(u).split("#")[-1]


def load(extra=""):
    g = Graph()
    g.parse(data=TTL.read_text(encoding="utf-8") + "\n" + extra, format="turtle")
    return g


def expand(g):
    DeductiveClosure(OWLRL_Semantics).expand(g)
    return g


def errors(g):
    text = sorted({str(o) for o in g.objects(None, ERR.error)})
    return [re.sub(r"http://\S*?#", "", t) for t in text]


def classes(g, ind):
    return sorted(short(c) for c in g.objects(D[ind], RDF.type) if str(c).startswith(str(D)))


def show_errors(g):
    errs = errors(g)
    print("суперечностей:", len(errs))
    for e in errs:
        print("  !", e)
    return errs


def main():
    raw = load()
    faults = sorted(short(s) for s in raw.subjects(D.вартість_перевірки, None))
    before = len(raw)
    g = expand(load())
    print(f"трійок: {before} -> {len(g)}  (виведено {len(g) - before})")
    errs = show_errors(g)

    print("\nкласи кожної несправності після виведення:")
    for f in faults:
        print(f"   {f:22s} {', '.join(classes(g, f))}")

    print("\nтранзитивність має_компонент (записано -> після виведення):")
    a = {short(o) for o in raw.objects(D["Велосипед-А"], D.має_компонент)}
    b = {short(o) for o in g.objects(D["Велосипед-А"], D.має_компонент)}
    print("   записано:", ", ".join(sorted(a)))
    print("   виведено:", ", ".join(sorted(b - a)))

    print("\nобернена властивість, причини проскакування:")
    print("  ", ", ".join(sorted(short(o) for o in g.objects(D.Проскакування, D.є_наслідком))))
    return 1 if errs else 0


def experiments():
    for n, (title, line) in enumerate(EXPERIMENTS, 1):
        print(f"\nЕксперимент {n}: {title}\n   + {line}")
        g = expand(load(line))
        show_errors(g)
        same = sorted({tuple(sorted((short(s), short(o)))) for s, o in g.subject_objects(OWL.sameAs)
                       if s != o and str(s).startswith(str(D))})
        if same:
            print("   виведено sameAs:", "; ".join(" = ".join(p) for p in same))
    print("\nБез доданих рядків:", end=" ")
    show_errors(expand(load()))


if __name__ == "__main__":
    if "--суперечності" in sys.argv:
        experiments()
    else:
        sys.exit(main())
