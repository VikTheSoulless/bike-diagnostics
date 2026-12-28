"""ЛР 3, крок 6. Граф концептуальної моделі та його аналіз.

    python src/concept_graph.py     # малює docs/lab03_*.png і друкує аналіз
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx

DOCS = Path(__file__).resolve().parent.parent / "docs"

IS_A = {
    "Об'єкт_діагностики": ["Велосипед", "Комплектуюча"],
    "Комплектуюча": ["Деталь_приводу", "Деталь_перемикання", "Гальмівна_деталь", "Деталь_керування"],
    "Деталь_приводу": ["Ланцюг", "Касета", "Педаль"],
    "Деталь_перемикання": ["Перемикач", "Півень", "Трос"],
    "Гальмівна_деталь": ["Колодка", "Ротор"],
    "Деталь_керування": ["Рульова_колонка", "Вилка"],
    "Вилка": ["Жорстка_вилка", "Амортизаційна_вилка"],
    "Несправність": ["Знос", "Порушення_налаштування", "Пошкодження", "Забруднення"],
}
PART_OF = {
    "Велосипед": ["Привід", "Система_перемикання", "Гальмо", "Кермовий_вузол"],
    "Привід": ["Ланцюг", "Касета", "Педаль"],
    "Ланцюг": ["Ланка"],
    "Система_перемикання": ["Перемикач", "Півень", "Трос"],
    "Гальмо": ["Колодка", "Ротор"],
    "Кермовий_вузол": ["Рульова_колонка", "Вилка"],
    "Вилка": ["Втулки_вилки"],
}
# причина: (клас, якої деталі стосується, симптоми, дія)
CAUSES = {
    "Зношений_ланцюг": ("Знос", "Ланцюг", ["Проскакування"], "Заміна_ланцюга"),
    "Зношена_касета": ("Знос", "Касета", ["Проскакування"], "Заміна_касети_і_ланцюга"),
    "Жорстка_ланка": ("Пошкодження", "Ланка", ["Проскакування"], "Заміна_ланки"),
    "Збита_індексація": ("Порушення_налаштування", "Перемикач",
                         ["Проскакування", "Повільне_перемикання"], "Налаштування_індексації"),
    "Тертя_в_тросі": ("Забруднення", "Трос", ["Повільне_перемикання"], "Змащення_або_заміна_троса"),
    "Погнутий_півень": ("Пошкодження", "Півень", ["Погане_перемикання_на_краю"], "Вирівнювання_півня"),
    "Зношені_колодки": ("Знос", "Колодка", ["Писк_гальм"], "Заміна_колодок"),
    "Забруднені_колодки": ("Забруднення", "Колодка",
                           ["Писк_гальм", "Наліт_на_роторі", "Зростання_зусилля"], "Заміна_колодок"),
    "Зношений_ротор": ("Знос", "Ротор", [], "Заміна_ротора_з_колодками"),
    "Люфт_рульової": ("Порушення_налаштування", "Рульова_колонка",
                      ["Стук_при_гальмуванні", "Рух_при_розгойдуванні"], "Регулювання_рульової"),
    "Зношені_втулки_вилки": ("Знос", "Втулки_вилки", ["Стук_при_гальмуванні"], "Діагностика_в_майстерні"),
    "Ослаблена_педаль": ("Порушення_налаштування", "Педаль", ["Цокання_педалі"], "Затягування_педалі"),
}
PARAMS = {"Видовження": "Ланцюг", "Товщина_колодки": "Колодка", "Товщина_ротора": "Ротор",
          "Номінал_ротора": "Ротор", "Кількість_швидкостей": "Касета", "Використання_ресурсу": "Комплектуюча"}


def build():
    G = nx.DiGraph()
    for up, subs in IS_A.items():
        for s in subs:
            G.add_edge(s, up, label="is-a")
    for whole, parts in PART_OF.items():
        for p in parts:
            G.add_edge(p, whole, label="part-of")
    for c, (cls, part, symptoms, action) in CAUSES.items():
        G.add_edge(c, cls, label="instance-of")
        G.add_edge(c, part, label="стосується")
        for s in symptoms:
            G.add_edge(c, s, label="спричиняє")
        G.add_edge(c, action, label="усувається")
    for p, part in PARAMS.items():
        G.add_edge(part, p, label="має_параметр")
    return G


COLORS = {"структура": "#E3F2FD", "причина": "#FFE0B2", "симптом": "#F8D7DA",
          "дія": "#D7EFD9", "параметр": "#ECE6F5"}
LINES = {"is-a": ("#1F5F99", "-"), "part-of": ("#777777", "--"), "стосується": ("#777777", ":"),
         "спричиняє": ("#B3261E", "-"), "усувається": ("#2E7D32", "-"), "має_параметр": ("#6A4C93", ":")}


def draw(edges, pos, kinds, size, path, legend, width):
    fig, ax = plt.subplots(figsize=size)
    for a, b, lab in edges:
        color, style = LINES[lab]
        (x1, y1), (x2, y2) = pos[a], pos[b]
        w = width / 2
        sx, ex = (x1 + w, x2 - w) if x2 > x1 else (x1 - w, x2 + w)
        ax.annotate("", xy=(ex, y2), xytext=(sx, y1),
                    arrowprops=dict(arrowstyle="-|>", color=color, linestyle=style, lw=1.3,
                                    shrinkA=0, shrinkB=0))
    for n, (x, y) in pos.items():
        ax.text(x, y, n.replace("_", " "), ha="center", va="center", fontsize=10.5, zorder=3)
        ax.add_patch(plt.Rectangle((x - width / 2, y - 0.33), width, 0.66, zorder=2,
                                   facecolor=COLORS[kinds[n]], edgecolor="#555555", lw=0.8))
    handles = [plt.Line2D([], [], color=LINES[k][0], linestyle=LINES[k][1], label=k) for k in legend]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=len(legend),
              frameon=False, fontsize=11)
    xs, ys = zip(*pos.values())
    ax.set_xlim(min(xs) - width / 2 - 0.05, max(xs) + width / 2 + 0.05)
    ax.set_ylim(min(ys) - 0.6, max(ys) + 0.6)
    ax.axis("off")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def column(names, x, top, bottom):
    step = (top - bottom) / max(len(names) - 1, 1)
    return {n: (x, top - i * step) for i, n in enumerate(names)}


def draw_all(G):
    DOCS.mkdir(exist_ok=True)
    # 1. причини, симптоми, дії
    causes = list(CAUSES)
    symptoms = list(dict.fromkeys(s for c in CAUSES.values() for s in c[2]))
    actions = list(dict.fromkeys(c[3] for c in CAUSES.values()))
    pos = column(actions, 0, 11, 0) | column(causes, 3.3, 11, 0) | column(symptoms, 6.6, 10.5, 0)
    kinds = {n: "дія" for n in actions} | {n: "причина" for n in causes} | {n: "симптом" for n in symptoms}
    E = [(a, b, d["label"]) for a, b, d in G.edges(data=True) if d["label"] in ("спричиняє", "усувається")]
    draw(E, pos, kinds, (11, 8.6), DOCS / "lab03_concept_graph.png", ["усувається", "спричиняє"], 2.3)

    # 2. будова велосипеда: part-of, параметри, до чого належать причини
    nodes = ["Привід", "Система_перемикання", "Гальмо", "Кермовий_вузол"]
    parts = ["Ланцюг", "Касета", "Педаль", "Перемикач", "Півень", "Трос", "Колодка", "Ротор",
             "Рульова_колонка", "Вилка"]
    third = ["Ланка", "Видовження", "Кількість_швидкостей", "Товщина_колодки",
             "Товщина_ротора", "Номінал_ротора", "Втулки_вилки"]
    pos = {"Велосипед": (0, 4.5)} | column(nodes, 2.7, 8.2, 0.6) | column(parts, 5.4, 9, 0) | column(third, 8.1, 9, 0)
    kinds = {n: "параметр" if n in PARAMS else "структура" for n in pos}
    E = [(a, b, d["label"]) for a, b, d in G.edges(data=True)
         if d["label"] in ("part-of", "має_параметр") and a in pos and b in pos]
    draw(E, pos, kinds, (11, 7), DOCS / "lab03_structure.png", ["part-of", "має_параметр"], 2.1)


def analyse(G):
    print(f"Вершин: {G.number_of_nodes()}, дуг: {G.number_of_edges()}")
    print("Ізольовані вершини:", list(nx.isolates(G)) or "немає")
    comps = list(nx.weakly_connected_components(G))
    print("Незв'язаних частин:", len(comps))
    print("Найщільніші вузли:", ", ".join(f"{n} ({d})" for n, d in
                                          sorted(G.degree, key=lambda x: -x[1])[:6]))
    print("Причини без симптомів:", [c for c, v in CAUSES.items() if not v[2]])
    shared = {s: [c for c, v in CAUSES.items() if s in v[2]] for v in CAUSES.values() for s in v[2]}
    print("Симптоми кількох причин:", {s: len(c) for s, c in shared.items() if len(c) > 1})


if __name__ == "__main__":
    G = build()
    draw_all(G)
    analyse(G)
