"""ЛР 6. Шість запитів SPARQL і порівняння відкритого світу із замкненим.

    python src/query.py            # запити: з виведенням і без нього
    python src/query.py --світи    # те саме питання до онтології та до CLIPS
"""
import sys

import clips
from rdflib import RDF

from reason import D, expand, load, short

PX = "PREFIX : <http://uzhnu.edu.ua/iis/bike#>\n"
QUERIES = [
    ("Q1. Чому ланцюг може проскакувати (означений клас)",
     "SELECT ?p WHERE { ?p a :Причина_проскакування } ORDER BY ?p"),
    ("Q2. Що може означати писк гальм (обернена властивість)",
     "SELECT ?p WHERE { :Писк_гальм :є_наслідком ?p } ORDER BY ?p"),
    ("Q3. Які несправності видно без вимірювань (вартість 1)",
     "SELECT ?p WHERE { ?p a :Несправність ; :вартість_перевірки ?c . FILTER(?c <= 1) } ORDER BY ?p"),
    ("Q4. Скільки причин має кожен симптом",
     "SELECT ?s (COUNT(?p) AS ?n) WHERE { ?p :спричиняє ?s } GROUP BY ?s ORDER BY DESC(?n) ?s"),
    ("Q5. Знос, для якого невідомо, як його усунути",
     "SELECT ?p WHERE { ?p a :Знос . FILTER NOT EXISTS { ?p :усувається ?d } } ORDER BY ?p"),
    ("Q6. Чи є на Велосипеді-А деталь, яку треба замінити",
     "ASK { :Велосипед-А :має_компонент ?d . ?d :має_несправність ?f . ?f a :Несправність_під_заміну }"),
]
NO_CAUSE = "SELECT ?s WHERE { ?s a :Симптом . FILTER NOT EXISTS { ?s :є_наслідком ?p } } ORDER BY ?s"


def answer(g, q):
    res = g.query(PX + q)
    if res.type == "ASK":
        return ["так" if res.askAnswer else "ні"]
    return ["  ".join(short(v) for v in row) for row in res]


def queries():
    raw, full = load(), expand(load())
    for title, q in QUERIES:
        a, b = answer(full, q), answer(raw, q)
        print(f"\n-- {title}")
        for row in a or ["(порожньо)"]:
            print("    ", row)
        print("     [без виведення:", b[0] if q.startswith("ASK") else f"рядків {len(b)}", "]")


RULE = """
(defrule невідомий-симптом
   (симптом (назва ?н))
   (not (причина (симптом ?н)))
   => (assert (потрібна-діагностика (симптом ?н))))"""


def closed_world(g):
    """Ті самі дані у CLIPS: відсутність факту там означає «немає»."""
    env = clips.Environment()
    for t in ("(deftemplate симптом (slot назва))", "(deftemplate причина (slot назва) (slot симптом))",
              "(deftemplate потрібна-діагностика (slot симптом))", RULE):
        env.build(t)
    env.reset()
    for s in g.subjects(RDF.type, D.Симптом):
        env.assert_string(f"(симптом (назва {short(s)}))")
    for p, s in g.subject_objects(D.спричиняє):
        env.assert_string(f"(причина (назва {short(p)}) (симптом {short(s)}))")
    env.run()
    return sorted(str(f["симптом"]) for f in env.facts() if f.template.name == "потрібна-діагностика")


def worlds():
    full = load()
    cut = load()
    cut.remove((D.Ослаблена_педаль, D.спричиняє, D.Цокання_педалі))
    for title, g in (("повна база", full), ("із бази вилучено «Ослаблена_педаль спричиняє Цокання_педалі»", cut)):
        print(f"\n== {title}")
        print("   CLIPS,  замкнений світ, «причини немає»:       ", ", ".join(closed_world(g)))
        print("   SPARQL, відкритий світ, «причини не записано»: ", ", ".join(answer(expand(g), NO_CAUSE)))


if __name__ == "__main__":
    worlds() if "--світи" in sys.argv else queries()
