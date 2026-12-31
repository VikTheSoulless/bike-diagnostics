"""ЛР 8, крок 2. Онтологія як контролер: чи може названа причина бути правдою.

Онтологію питають, а не доповнюють твердженням, яке перевіряють.
"""
from functools import lru_cache

from rdflib import RDF

from reason import TTL, D, expand, load, short

ДОПОВНЕННЯ = TTL.with_name("ontology_lab8.ttl")


@lru_cache(maxsize=2)
def closure(extended=True):
    """Замикання онтології рахується один раз."""
    return expand(load(ДОПОВНЕННЯ.read_text(encoding="utf-8") if extended else ""))


@lru_cache(maxsize=None)
def known_symptoms(cause, extended=True):
    """Симптоми причини або None, якщо в онтології це не несправність."""
    g = closure(extended)
    if (D[cause], RDF.type, D.Несправність) not in g:
        return None
    return frozenset(short(s) for s in g.objects(D[cause], D.спричиняє))


def check(cause, symptoms, extended=True):
    """(чи прийнято, пояснення) для висновку і спостережених симптомів."""
    if cause == "Норма":
        if symptoms:
            return False, f"«Норма», але є симптоми: {', '.join(sorted(symptoms))}"
        return True, "симптомів немає"
    known = known_symptoms(cause, extended)
    if known is None:
        return False, f"«{cause}» не є несправністю в онтології"
    extra = sorted(set(symptoms) - known)
    if extra:
        return False, (f"«{cause}» не пояснює: {', '.join(extra)}; можлива друга несправність")
    return True, f"«{cause}» пояснює всі симптоми" if symptoms else "симптомів немає, висновок за заміром"


if __name__ == "__main__":
    for cause, symptoms in (("Забруднені_колодки", ["Писк_гальм", "Наліт_на_роторі"]),
                            ("Зношена_касета", ["Проскакування"]),
                            ("Зношений_ланцюг", ["Проскакування", "Писк_гальм"]),
                            ("Норма", ["Проскакування"]),
                            ("Заміна_колодок", ["Писк_гальм"])):
        ok, text = check(cause, symptoms)
        print(f"{'ПРИЙНЯТО ' if ok else 'ВІДХИЛЕНО'}  {cause:20s} {symptoms}\n           {text}")
    print("\nТой самий висновок до і після доповнення онтології:")
    for ext in (False, True):
        print("  ", check("Зношені_колодки", ["Зростання_зусилля"], ext))
