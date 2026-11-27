"""Revision del dataset antes de entrenar: conteos y problemas que deben dar 0.

Lee dataset_alpaca.json, train.json, val.json y test.json. No cambia nada.

Uso:
    python scripts/revisar_dataset.py
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from src.dataset.qa_builder import enmascarar, tiene_basura_ocr

CARPETA = RAIZ / "data/dataset"

# El tipo de negativo se reconoce por su respuesta (ver generate_negatives y
# generate_generales en qa_builder.py).
TIPOS_NEGATIVO = [
    ("articulo que no existe", "ese artículo no exista"),
    ("otra universidad", "Solo conozco la normativa de la Universidad de los Llanos."),
    ("dato fuera de la normativa", "consultar directamente con la dependencia"),
    ("datos privados", "datos privados o de seguridad"),
    ("cultura general", "solo respondo sobre la normativa"),
]

# "No tengo informacion sobre la X No. 5 de 2018; ... Sí conozco la X No. 5 de 2016, por si..."
SUGERENCIA_RE = re.compile(r"sobre (?:el|la) (.+?) No\. \S+ de (\d{4});.* conozco (?:el|la) (.+?) No\. \S+ de (\d{4})")
A1_RE = re.compile(r"^¿Qué establece el artículo (\d+) (?:del|de la) (.+?)(?: de Unillanos)?(?: \(parte \d+ de \d+\))?\?$")


def cargar(nombre):
    with open(CARPETA / nombre, encoding="utf-8") as f:
        return json.load(f)


def tipo_negativo(par):
    for nombre, frase in TIPOS_NEGATIVO:
        if frase in par["output"]:
            return nombre
    m = SUGERENCIA_RE.search(par["output"])
    if m:
        return "año equivocado" if m.group(2) != m.group(4) else "tipo equivocado"
    if par["instruction"].startswith("¿Qué dispone"):
        return "documento imposible"
    return "numero equivocado"


def main():
    todo = cargar("dataset_alpaca.json")
    train = cargar("train.json")
    val = cargar("val.json")
    test = cargar("test.json")

    print("1. Pares por familia")
    print(f"   {'familia':<10}{'total':>8}{'train':>8}{'val':>8}{'test':>8}")
    familias = [Counter(p["familia"] for p in d) for d in (todo, train, val, test)]
    for fam in ["A", "B", "E", "P", "amable", "negativo"]:
        print(f"   {fam:<10}" + "".join(f"{c[fam]:>8}" for c in familias))
    print(f"   {'total':<10}{len(todo):>8}{len(train):>8}{len(val):>8}{len(test):>8}")
    positivos = sum(1 for p in todo if p["familia"] != "negativo")
    print(f"   negativos por cada positivo: {familias[0]['negativo'] / positivos:.2f}")
    print(f"   validacion: {len(val) / len(todo):.1%} del total, prueba: {len(test) / len(todo):.1%}")

    print("\n2. Negativos por tipo")
    tipos = Counter(tipo_negativo(p) for p in todo if p["familia"] == "negativo")
    for nombre, n in tipos.most_common():
        print(f"   {nombre:<28}{n:>7}")

    print("\n3. Largo de las respuestas (caracteres)")
    for fam in ["A", "B", "E", "P", "amable", "negativo"]:
        largos = [len(p["output"]) for p in todo if p["familia"] == fam]
        print(f"   {fam:<10} min {min(largos):>5}  promedio {sum(largos) / len(largos):>6.0f}  max {max(largos):>5}")
    partes = sum(1 for p in todo if "(parte " in p["instruction"])
    tablas = sum(1 for p in todo if "incluye una tabla" in p["output"])
    reservados = sum(1 for p in todo if "(dato reservado)" in p["output"])
    print(f"   preguntas de un articulo partido '(parte i de n)': {partes}")
    print(f"   respuestas con aviso de tabla quitada: {tablas}")
    print(f"   respuestas con '(dato reservado)': {reservados}")

    print("\n4. Problemas (todos deben dar 0)")
    preguntas = Counter(p["instruction"] for p in todo)
    respuestas = defaultdict(set)
    for p in todo:
        respuestas[p["instruction"]].add(p["output"])
    en_train = {p["instruction"] for p in train}
    en_train_o_val = en_train | {p["instruction"] for p in val}
    print(f"   preguntas repetidas: {sum(1 for n in preguntas.values() if n > 1)}")
    print(f"   misma pregunta con dos respuestas: {sum(1 for r in respuestas.values() if len(r) > 1)}")
    print(f"   preguntas de validacion que estan en train: {sum(1 for p in val if p['instruction'] in en_train)}")
    print(f"   preguntas de prueba que estan en train o en validacion: "
          f"{sum(1 for p in test if p['instruction'] in en_train_o_val)}")
    print(f"   respuestas vacias: {sum(1 for p in todo if not p['output'].strip())}")
    print(f"   cedulas/pasaportes/codigos sin tapar: {sum(1 for p in todo if enmascarar(p['output']) != p['output'])}")
    print(f"   respuestas con basura del OCR: {sum(1 for p in todo if tiene_basura_ocr(p['output']))}")

    print("\n5. Sospechas (para revisar a mano, no son errores seguros)")
    # Articulos citados de otra norma tomados como propios: el numero salta (1, 2, 30)
    # en un documento que modifica otro.
    articulos = defaultdict(set)
    modifica = set()
    for p in todo:
        m = A1_RE.match(p["instruction"])
        if p["familia"] == "A" and m:
            articulos[m.group(2)].add(int(m.group(1)))
            if re.search(r"modif[ií]c", p["output"], re.IGNORECASE):
                modifica.add(m.group(2))
    saltos = []
    for cita in modifica:
        nums = sorted(articulos[cita])
        for anterior, n in zip(nums, nums[1:]):
            if n - anterior > 5:
                saltos.append((cita, anterior, n))
    print(f"   documentos que modifican otro con un salto grande en los articulos: "
          f"{len({s[0] for s in saltos})} ({len(saltos)} saltos)")
    for cita, anterior, n in sorted(saltos)[:5]:
        print(f"      {cita}: articulo {anterior} -> {n}")


if __name__ == "__main__":
    main()
