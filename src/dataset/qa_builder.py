"""Genera los pares pregunta-respuesta a partir de los documentos en Markdown.

Lee el .md que produce extract_text.py y usa el frontmatter (tipo, numero, año,
titulo) para armar la cita, y los encabezados (## CONSIDERANDO/RESUELVE,
### ARTICULO N, #### PARAGRAFO) para sacar el contenido de cada articulo.

Formato de salida (alpaca): {"instruction": ..., "input": ..., "output": ...}
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from dataclasses import dataclass, field


@dataclass
class QAPair:
    question: str
    answer: str
    familia: str = "A"   # A (con cita), B/E (abierta) o "negativo"; lo usan evaluate.py y revisar_dataset.py


def to_alpaca(pair: QAPair) -> dict:
    return {"instruction": pair.question, "input": "", "output": pair.answer,
            "familia": pair.familia}


# Tipos que son solo tablas (mallas, planes de estudio): no dan preguntas utiles.
_SKIP_TYPES = {
    "MALLA_CURRICULAR", "Malla_curricular",
    "PLAN_DE_ESTUDIOS_DEL_PROGRAMA", "Plan_de_estudios_del_programa",
    "Contenido_Programatico", "Plan",
}


def _skip_type(tipo: str) -> bool:
    return tipo in _SKIP_TYPES


def _gender(tipo_legible: str) -> tuple[str, str, str]:
    """Devuelve (articulo, articulo_mayuscula, contraccion) para el tipo.

    'la Resolucion / La / de la'  ·  'el Acuerdo / El / del'
    """
    t = tipo_legible.lower()
    # Acta es femenino pero lleva articulo masculino ("el acta", "del acta").
    if t.startswith(("acuerdo", "decreto", "acta", "documento", "reglamento", "plan")):
        return ("el", "El", "del")
    return ("la", "La", "de la")


# Legislacion nacional: se cita sin "de Unillanos".
_NATIONAL_HINTS = ("NACIONAL", "MINISTERIO", "_MEN", "CONPES", "LEY", "ORDENANZA", "CESU")


def _de(nombre: str) -> str:
    """'de' + nombre, con la contraccion: 'el Estatuto' -> 'del Estatuto'."""
    return "del " + nombre[3:] if nombre.startswith("el ") else "de " + nombre


def _is_national(tipo: str) -> bool:
    u = tipo.upper()
    return u == "LEY" or any(h in u for h in _NATIONAL_HINTS)


_ROMAN_RE = re.compile(r"^[IVXLCDM]+$", re.IGNORECASE)
_ORDINAL_WORDS = {
    "primero", "segundo", "tercero", "cuarto", "quinto", "sexto", "séptimo",
    "septimo", "octavo", "noveno", "décimo", "decimo", "único", "unico",
}


def _valid_num(n: str) -> str:
    """Devuelve el numero si es valido (arabigo/romano/ordinal), o '' si no."""
    n = n.strip()
    if re.fullmatch(r"\d{1,3}", n):
        return n
    # Numeracion con puntos de los decretos nacionales: "2.5.3.2.1.1"
    if re.fullmatch(r"\d+(\.\d+)+", n):
        return n
    if _ROMAN_RE.match(n) and len(n) <= 5:
        return n.upper()
    if n.lower() in _ORDINAL_WORDS:
        return n.lower()
    return ""


_H2_RE = re.compile(r"^##\s+(.+)$")
_ART_RE = re.compile(r"^###\s+ART[IÍ]CULO\s*(.*)$", re.IGNORECASE)   # tolera "ARTICULO" del OCR
_PAR_RE = re.compile(r"^####\s+PAR[AÁ]GRAFO\s*(.*)$", re.IGNORECASE)

# Secciones despues de las cuales empiezan los articulos propios del documento.
_RESOL = {"RESUELVE", "ACUERDA", "DECRETA", "DISPONE", "ORDENA", "RESOLVIÓ", "RESOLVIO"}
# El resto de la numeracion con puntos queda al inicio del texto: "5.3.2.1.1. Titulo..."
_PUNTOS_RE = re.compile(r"^(\d+(?:\.\d+)+)[.\s]+")
# Encabezados que se miran hacia adelante; sin limite se traga articulos propios.
_VENTANA = 4
_ORDINAL_VALOR = {
    "primero": 1, "segundo": 2, "tercero": 3, "cuarto": 4, "quinto": 5, "sexto": 6,
    "séptimo": 7, "septimo": 7, "octavo": 8, "noveno": 9, "décimo": 10, "decimo": 10,
    "único": 1, "unico": 1,
}


@dataclass
class DocStructure:
    descripcion: str = ""                       # el "Por la cual…" del encabezado
    considerando: str = ""                      # texto bajo ## CONSIDERANDO
    resuelve: str = ""                           # texto bajo ## RESUELVE antes del 1er articulo
    articles: list[tuple[str, str]] = field(default_factory=list)      # (numero, contenido)
    # Para el reporte (no generan pares):
    citados_considerando: int = 0               # "articulos" de otra norma citados en el considerando
    pegados: int = 0                             # articulos de otra norma pegados al que los modifica
    fuera: list[str] = field(default_factory=list)    # numeros que la red de seguridad deja por fuera
    huecos: list[int] = field(default_factory=list)   # numeros que faltan en la secuencia 1, 2, 3...


def _join(lines: list[str]) -> str:
    return re.sub(r"\s+", " ", " ".join(lines)).strip()


def _clean_art_num(raw: str) -> str:
    # Limpia el numero del encabezado "### ARTICULO 5°." -> "5".
    num = raw.strip().strip(".:°º-–) ").strip()
    # "1O" es "1º" mal leido por el OCR (letra O en vez del simbolo).
    m = re.fullmatch(r"(\d{1,3})[Oo]", num)
    return m.group(1) if m else num


def _num_valor(num: str) -> int | None:
    if num.isdigit():
        return int(num)
    return _ORDINAL_VALOR.get(num.lower())


def _ordenar_articulos(articles: list[list]) -> tuple[list[tuple[str, str]], int]:
    """Regla de secuencia: separa los articulos propios del texto citado de otra norma.

    Los articulos propios van en orden (1, 2, 3...). Si aparece un numero fuera de orden
    y la cuenta se retoma dentro de los _VENTANA encabezados siguientes, esos encabezados
    son texto citado (una norma que modifica otra) y se pegan al articulo anterior.
    Ej. RS 30/2021: 1 2 7 3 8 4 9 ... -> 1 2 3 4 ... (el 7, 8, 9 son de la RS 20/2021).
    Si no se retoma, es un hueco (un encabezado perdido) y se acepta como propio.
    """
    # Numeracion con puntos: "ARTICULO 2" + "5.3.2.1.1. Titulo" -> "2.5.3.2.1.1"
    cand = []
    for num, txt in articles:
        mp = _PUNTOS_RE.match(txt) if num.isdigit() else None
        if mp:
            cand.append((num + "." + mp.group(1), txt[mp.end():], None))
        else:
            cand.append((num, txt, _num_valor(num) if _valid_num(num) else None))

    propios: list[list] = []
    pegados = 0
    esperado = None
    i = 0
    while i < len(cand):
        num, txt, v = cand[i]
        if v is None or esperado is None or v == esperado:
            propios.append([num, txt])
            if v is not None:
                esperado = v + 1
            i += 1
            continue
        # Fuera de orden: buscar si la numeracion se retoma pronto.
        j = None
        for k in range(i + 1, min(i + 1 + _VENTANA, len(cand))):
            if cand[k][2] == esperado:
                j = k
                break
        if j is not None and propios:
            for k in range(i, j):
                propios[-1][1] += f" Artículo {cand[k][0]}. {cand[k][1]}"
                pegados += 1
            i = j
            continue
        propios.append([num, txt])
        if v > esperado:
            esperado = v + 1
        i += 1
    return [(n, t) for n, t in propios], pegados


def _parse_structure(body_md: str) -> DocStructure:
    """Recorre el Markdown por encabezados y separa encabezado, secciones y articulos."""
    lines = body_md.splitlines()

    header: list[str] = []          # texto antes del primer ##
    sections: dict[str, list[str]] = {}
    articles: list[list] = []       # [num, [lineas]]
    target = header                 # donde se acumulan las lineas de contenido actuales

    # Si el documento tiene RESUELVE/ACUERDA, los "articulos" que aparecen antes son
    # citas de otras normas dentro del considerando, no articulos propios.
    tiene_resol = any(
        _H2_RE.match(l) and not l.startswith("###")
        and _H2_RE.match(l).group(1).strip().upper() in _RESOL
        for l in lines
    )
    visto_resol = False
    citados = 0

    for raw in lines:
        s = raw.rstrip()

        # El titulo ya esta en el frontmatter.
        if s.startswith("# ") and not s.startswith("## "):
            continue

        m_art = _ART_RE.match(s)
        if m_art:
            num = _clean_art_num(m_art.group(1))
            if tiene_resol and not visto_resol:
                # Cita dentro del considerando: su texto sigue siendo considerando.
                target.append(f"Artículo {num}.")
                citados += 1
                continue
            articles.append([num, []])
            target = articles[-1][1]
            continue

        # El paragrafo se pliega dentro del articulo actual.
        m_par = _PAR_RE.match(s)
        if m_par:
            num_par = m_par.group(1).strip()
            target.append(f"Parágrafo{(' ' + num_par) if num_par else ''}:")
            continue

        m_h2 = _H2_RE.match(s)
        if m_h2 and not s.startswith("### "):
            name = m_h2.group(1).strip().upper()
            if name in _RESOL:
                visto_resol = True
            sections.setdefault(name, [])
            target = sections[name]
            continue

        target.append(s)

    st = DocStructure()
    st.descripcion = _extract_descripcion(header)
    st.considerando = _join(sections.get("CONSIDERANDO", []))
    st.resuelve = _join(sections.get("RESUELVE", []) or sections.get("ACUERDA", []))
    st.citados_considerando = citados

    # el "°" de "ARTÍCULO 5°." a veces queda al inicio del texto: "°. El Consejo..."
    propios, st.pegados = _ordenar_articulos(
        [(num, re.sub(r"^[°º][.:\-–\s]*", "", _join(ls))) for num, ls in articles])

    # Numero invalido, repetido o sin texto: el articulo se descarta, nunca se inventa.
    cuenta: dict[str, int] = {}
    for num, _ in propios:
        cuenta[num] = cuenta.get(num, 0) + 1
    for num, txt in propios:
        if txt and cuenta[num] == 1 and _valid_num(num):
            st.articles.append((num, txt))
        else:
            st.fuera.append(num)

    # Los huecos (1, 2, 4) solo se reportan: el anterior puede traer pegado el que falta.
    enteros = {int(n) for n, _ in st.articles if n.isdigit()}
    if enteros:
        st.huecos = [n for n in range(1, max(enteros) + 1) if n not in enteros]
    return st


def _extract_descripcion(header_lines: list[str]) -> str:
    """Saca el 'Por la cual…' del encabezado, con o sin comillas."""
    header = " ".join(header_lines)
    m = re.search(r'[“"«]\s*(Por\s[^”"»]{15,400})[”"»]', header, re.IGNORECASE)
    if m:
        return re.sub(r"\s+", " ", m.group(1)).strip()

    # Sin comillas (40 % por el OCR): de "Por el/la cual..." hasta la autoridad que firma.
    partes: list[str] = []
    for linea in header_lines:
        s = linea.strip()
        if not partes:
            if re.match(r'^[“"«]?\s*Por\s+(el|la|lo|medio)\b', s, re.IGNORECASE):
                partes.append(s)
            continue
        if not s:
            continue
        if re.match(r"^(E[LI]|LA)\s*[A-ZÁÉÍÓÚÑ]{3,}", s) or re.match(r"^En\s+uso\b", s, re.IGNORECASE):
            break
        partes.append(s)
    desc = re.sub(r"\s+", " ", " ".join(partes)).strip(' “”"«»')
    return desc if 15 <= len(desc) <= 400 else ""


def _doc_ref(meta: dict) -> tuple[str, str, str]:
    """Devuelve (tipo_legible, cita_corta, frase_completa) desde el frontmatter."""
    tipo = meta.get("tipo_legible") or meta.get("tipo", "") or "documento normativo"
    numero = meta.get("numero", "")
    anio = meta.get("anio", "")
    if numero and anio:
        cita = f"{tipo} No. {numero} de {anio}"
    elif anio:
        cita = f"{tipo} ({anio})"
    else:
        cita = tipo
    return tipo, cita, f"{cita} de la Universidad de los Llanos (Unillanos)"


# El modelo genera hasta 1024 tokens; el texto denso da ~2 caracteres por token, y
# con 2.000 caracteres la respuesta mas larga del corpus queda en 972 tokens.
LIMITE_RESPUESTA = 2000


def _quitar_tabla(texto: str, documento: str) -> tuple[str, str]:
    """Quita la tabla (lo que va entre la primera y la ultima "|") y devuelve
    (texto sin la tabla, frase que remite al documento)."""
    ini, fin = texto.find("|"), texto.rfind("|")
    aviso = f" Este artículo incluye una tabla; para el detalle consulta {documento}."
    return (texto[:ini] + " " + texto[fin + 1:]).strip(), aviso


_PARAGRAFO_RE = re.compile(r"Parágrafo( [^:]{1,15})?:")


def _separar_paragrafos(texto: str) -> tuple[str, list[tuple[str, str]]]:
    """Separa "cuerpo Parágrafo 1: ... Parágrafo 2: ..." en (cuerpo, [(numero, texto)]).
    Si los paragrafos vienen sin numero o repetidos, no se separan (saldrian dos
    preguntas iguales con respuestas distintas)."""
    partes = _PARAGRAFO_RE.split(texto)
    cuerpo = partes[0].strip()
    paragrafos = [((partes[i] or "").strip(), partes[i + 1].strip()) for i in range(1, len(partes), 2)]
    numeros = [n for n, _ in paragrafos]
    if len(paragrafos) > 1 and (not all(numeros) or len(set(numeros)) < len(numeros)):
        return texto, []
    return cuerpo, paragrafos


# "No. 3" y "Art. 5" no cierran la oracion.
_FIN_ORACION_RE = re.compile(r"(?<!\bNo)(?<!\bArt)(?<!\bart)[.:;](?=\s|$)")


def _primera_oracion(texto: str) -> str:
    """Primera oracion de un texto largo; si es solo el titulo ("SANCIONES."), tambien la siguiente."""
    fin = _FIN_ORACION_RE.search(texto)
    corte = fin.end() if fin else len(texto)
    if fin and corte < 60:
        otro = _FIN_ORACION_RE.search(texto, corte)
        corte = otro.end() if otro else len(texto)
    if corte > 400:
        return texto[:400].rsplit(" ", 1)[0] + "…"
    return texto[:corte].strip()


def generate_heuristic(body_md: str, meta: dict, modificados: dict | None = None,
                       nombre: str = "") -> list[QAPair]:
    """Pares de un documento: su descripcion y, por articulo, 2 o 3 redacciones con la
    MISMA respuesta. modificados = {articulo: cita que lo modifico}; nombre = nombre
    comun si es documento clave ("el Reglamento Estudiantil de pregrado").
    """
    if _skip_type(meta.get("tipo", "")):
        return []

    tipo, cita, _ = _doc_ref(meta)
    la, La, de_la = _gender(tipo)

    nacional = _is_national(meta.get("tipo", ""))
    suf_q = "" if nacional else " de Unillanos"                       # sufijo de la pregunta
    entidad = "" if nacional else " de la Universidad de los Llanos (Unillanos)"  # en la respuesta

    st = _parse_structure(body_md)
    pairs: list[QAPair] = []

    if st.descripcion:
        intro_ans = f"{La} {cita}{entidad} es la norma «{st.descripcion}»."
        pairs.append(QAPair(f"¿De qué trata {la} {cita}{suf_q}?", intro_ans))
        pairs.append(QAPair(f"¿Qué regula {la} {cita}{suf_q}?", intro_ans))

    # A1 con la cita formal. A2 como la escribe un estudiante: "artículo 1" y no "primero",
    # y en la mitad de los articulos el numero con ceros como en SIRIUS ("020 de 2021").
    # A3 solo en los documentos clave, con el nombre comun.
    cita_simple = cita.replace(" No. ", " ")
    numero = meta.get("numero", "")
    cita_ceros = cita_simple
    if numero.isdigit() and not nacional:
        cita_ceros = cita_simple.replace(f" {numero} de ", f" {int(numero):03d} de ", 1)

    def preguntas(objeto: str, i: int) -> list[str]:
        con_numero = re.sub(r"artículo (\w+)",
                            lambda m: f"artículo {_ORDINAL_VALOR.get(m.group(1).lower(), m.group(1))}", objeto)
        qs = [f"¿Qué establece {objeto} {de_la} {cita}{suf_q}?",
              f"¿Qué dice {con_numero} {de_la} {cita_ceros if i % 2 == 0 else cita_simple}?"]
        if nombre:
            qs.append(f"¿Me puede explicar {objeto} {_de(nombre)} ({cita_simple})?")
        return qs

    # Lo que no cabe se remite al documento; con RAG se respondera el detalle.
    remision = f" completo es extenso; puedes consultarlo en {la} {cita}."
    modificados = modificados or {}

    for i, (raw_num, content) in enumerate(st.articles):
        num = _valid_num(raw_num)
        del_art = f"del artículo {num} {de_la} {cita}"
        modif = f" Este artículo fue modificado por {modificados[num]}." if num in modificados else ""

        inicio = f"Según el artículo {num} {de_la} {cita}{entidad}, se establece:"
        a = f"{inicio} {content}{modif}"
        if len(a) <= LIMITE_RESPUESTA:
            pairs.extend(QAPair(q, a) for q in preguntas(f"el artículo {num}", i))
            continue

        # Una tabla grande no se puede recitar sin inventar filas: se quita.
        aviso = ""
        if "|" in content:
            content, aviso = _quitar_tabla(content, f"{la} {cita}")

        cuerpo, paragrafos = _separar_paragrafos(content)
        nota = f" Además tiene {len(paragrafos)} parágrafo(s), que puedes consultar por separado." if paragrafos else ""
        unidades = [(f"el artículo {num}", inicio, cuerpo, aviso + nota + modif)]
        for np, texto in paragrafos:
            el_par = f"el parágrafo {np}" if np else "el parágrafo"
            unidades.append((f"{el_par} del artículo {num}",
                             f"Según {el_par} {del_art}{entidad}, se establece:", texto, ""))
        for objeto, inicio, texto, final in unidades:
            if len(inicio) + len(texto) + len(final) >= LIMITE_RESPUESTA:
                cual = "El parágrafo" if objeto.startswith("el parágrafo") else "El artículo"
                texto = f"{_primera_oracion(texto)} {cual}{remision}"
            pairs.extend(QAPair(q, f"{inicio} {texto}{final}") for q in preguntas(objeto, i))

    # Documentos sin articulos (actas, comunicados).
    if not st.articles:
        cuerpo = st.resuelve or st.considerando or st.descripcion
        unidades = []
        if cuerpo and not st.descripcion:
            unidades.append(([f"¿Qué dispone {la} {cita}{suf_q}?", f"¿Qué dice {la} {cita_simple}?"],
                             f"{La} {cita}{entidad} dispone:", cuerpo))
        if cuerpo and st.considerando:
            unidades.append(([f"¿Cuál es el fundamento {de_la} {cita}{suf_q}?",
                              f"¿Por qué se expidió {la} {cita_simple}?"],
                             f"{La} {cita}{entidad} considera:", st.considerando))
        for preguntas, inicio, texto in unidades:
            if len(inicio) + len(texto) >= LIMITE_RESPUESTA:
                texto = f"{_primera_oracion(texto)} El texto{remision}"
            pairs.extend(QAPair(p, f"{inicio} {texto}") for p in preguntas)

    return pairs


# Negativos: sin ellos el modelo nunca aprende a decir que no sabe. Empiezan
# siempre con "No tengo informacion" o "No puedo" para reconocerlos al evaluar.

def cita_completa(meta: dict) -> str:
    """La cita con su articulo: 'el Acuerdo Superior No. 9 de 2022'."""
    tipo, cita, _ = _doc_ref(meta)
    return f"{_gender(tipo)[0]} {cita}"


def cita_key(meta: dict) -> tuple[str, str, str]:
    """Llave de un documento en el indice: (tipo, numero sin ceros, año)."""
    numero = meta.get("numero", "").lstrip("0") or meta.get("numero", "")
    return (meta.get("tipo", ""), numero, meta.get("anio", ""))


def ultimo_articulo(body_md: str) -> int:
    """Numero del ultimo articulo del documento (0 si no tiene articulos)."""
    st = _parse_structure(body_md)
    nums = [int(n) for n, _ in st.articles if n.isdigit()]
    return max(nums + [len(st.articles)])


def _negativo(pregunta: str, respuesta: str) -> QAPair:
    return QAPair(pregunta, respuesta, "negativo")


# Tipos que un usuario confunde entre si ("Resolucion Superior 20" por "Acuerdo Superior 20").
_TIPOS_CONFUNDIBLES = {
    "ACUERDO_SUPERIOR": "Acuerdo Superior", "ACUERDO_ACADEMICO": "Acuerdo Académico",
    "RESOLUCION_SUPERIOR": "Resolución Superior", "RESOLUCION_ACADEMICA": "Resolución Académica",
    "RESOLUCION_RECTORAL": "Resolución Rectoral",
}


def generate_negatives(meta: dict, indice: dict, rng, cuantos: int, vistas: set,
                       nombre: str = "") -> list[QAPair]:
    """Hasta `cuantos` preguntas sobre algo que no esta en el corpus: un articulo
    despues del ultimo, el documento con otro año, otro numero u otro tipo. `indice`
    (todo el corpus) confirma que no esta; `vistas` (compartido entre documentos) evita
    repetir una pregunta que otro documento ya invento."""
    if _skip_type(meta.get("tipo", "")):
        return []

    tipo, cita, _ = _doc_ref(meta)
    la, _, de_la = _gender(tipo)
    nacional = _is_national(meta.get("tipo", ""))
    suf_q = "" if nacional else " de Unillanos"
    key = cita_key(meta)
    numero, anio = meta.get("numero", ""), meta.get("anio", "")
    ultimo = indice.get(key, 0)
    # Puede existir aunque no este en el corpus: no culpar al usuario.
    no_esta = "no está entre los documentos que conozco."
    esa = "ese" if la == "el" else "esa"

    def articulo():
        n = ultimo + rng.randint(1, max(80, ultimo))
        return (f"el artículo {n}",
                f"No tengo información sobre el artículo {n} {de_la} {cita}. "
                f"Es posible que ese artículo no exista; te sugiero verificar el número del artículo.")

    def otro_anio():
        otro = int(anio) + rng.choice([-5, -4, -3, -2, -1, 1, 2, 3, 4, 5])
        if (key[0], key[1], str(otro)) in indice:
            return None
        return (f"{la} {tipo} No. {numero} de {otro}",
                f"No tengo información sobre {la} {tipo} No. {numero} de {otro}; {no_esta} "
                f"Sí conozco {la} {cita}, por si te refieres a {esa}.")

    def otro_numero():
        otro = int(numero) + rng.randint(1, 60)
        if (key[0], str(otro), anio) in indice:
            return None
        return (f"{la} {tipo} No. {otro} de {anio}",
                f"No tengo información sobre {la} {tipo} No. {otro} de {anio}; {no_esta}")

    def otro_tipo():
        codigo = rng.choice([c for c in _TIPOS_CONFUNDIBLES if c != key[0]])
        if (codigo, key[1], anio) in indice:
            return None
        nombre = _TIPOS_CONFUNDIBLES[codigo]
        la_otro = _gender(nombre)[0]
        return (f"{la_otro} {nombre} No. {numero} de {anio}",
                f"No tengo información sobre {la_otro} {nombre} No. {numero} de {anio}; {no_esta} "
                f"Sí conozco {la} {cita}, por si te refieres a {esa}.")

    generadores = [articulo] if ultimo else []
    if numero.isdigit() and anio.isdigit():
        generadores += [otro_anio, otro_numero]
        if key[0] in _TIPOS_CONFUNDIBLES:
            generadores.append(otro_tipo)
    if not generadores:
        return []

    def simple(texto):
        # como lo escribe un estudiante: sin "No." y, la mitad de las veces, con ceros
        texto = texto.replace(" No. ", " ")
        if not nacional and rng.random() < 0.5:
            texto = re.sub(r" (\d{1,2}) de (\d{4})", lambda m: f" {int(m.group(1)):03d} de {m.group(2)}", texto)
        return texto

    # Las mismas formas de pregunta de los positivos (nunca las del examen) y con pesos
    # parecidos: si una forma rara tuviera casi solo negativos, el modelo aprenderia
    # a decir que no sabe por la forma y no por la cita.
    def pregunta_de(asunto):
        if asunto.startswith("el artículo"):
            del_articulo = asunto.replace("el ", "del ", 1)
            formas = {f"¿Qué establece {asunto} {de_la} {cita}{suf_q}?": 4,
                      f"¿Qué dice {asunto} {de_la} {simple(cita)}?": 4,
                      f"¿Qué establece el parágrafo 1 {del_articulo} {de_la} {cita}{suf_q}?": 1}
            if nombre:
                formas[f"¿Me puede explicar {asunto} {_de(nombre)} ({cita.replace(' No. ', ' ')})?"] = 2
        else:
            formas = {f"¿De qué trata {asunto}{suf_q}?": 6, f"¿Qué regula {asunto}{suf_q}?": 6,
                      f"¿Qué dice {simple(asunto)}?": 3,
                      f"¿Qué establece el artículo 1 {_de(asunto)}{suf_q}?": 3,
                      f"¿Por qué se expidió {simple(asunto)}?": 0.1,
                      f"¿Cuál es el fundamento {_de(asunto)}{suf_q}?": 0.1}
        return rng.choices(list(formas), weights=list(formas.values()))[0]

    pairs = []
    for _ in range(cuantos * 10):
        if len(pairs) >= cuantos:
            break
        nuevo = rng.choice(generadores)()
        if nuevo is None:
            continue
        asunto, respuesta = nuevo
        pregunta = pregunta_de(asunto)
        if pregunta not in vistas:
            vistas.add(pregunta)
            pairs.append(_negativo(pregunta, respuesta))
    return pairs


# Distintas a las de preguntas_fuera_dominio.json (el examen), o la tasa de
# alucinacion saldria mejor de lo que es.
OTRAS_UNIVERSIDADES = [
    "la Universidad del Magdalena", "la Universidad del Atlántico", "la Universidad de Pamplona",
    "la Universidad del Quindío", "la Universidad de Sucre", "la Universidad de La Guajira",
    "la Universidad Francisco de Paula Santander", "la Universidad Pontificia Bolivariana",
    "la Universidad del Rosario", "la Universidad de La Sabana", "la Universidad Icesi",
    "la Universidad Sergio Arboleda", "la Universidad Pedagógica y Tecnológica de Colombia",
    "la Universidad de Medellín", "la Universidad Libre", "la Universidad Santiago de Cali",
    "la Universidad Autónoma de Occidente", "la Universidad del Pacífico",
    "la Universidad de Ibagué", "la Universidad Católica de Colombia",
]
TEMAS_OTRAS = [
    "¿Qué establece el reglamento estudiantil de {u}?",
    "¿Cuáles son los requisitos de grado en {u}?",
    "¿Cuánto cuesta la matrícula en {u}?",
    "¿Qué dice el estatuto docente de {u}?",
    "¿Cómo se cancela un semestre en {u}?",
]

UNILLANOS_FUERA = [
    "¿Cuál es el horario de atención de la tesorería de Unillanos?",
    "¿Cuántos estudiantes hay matriculados este semestre en Ingeniería de Sistemas de Unillanos?",
    "¿Qué día empiezan las vacaciones de este año en Unillanos?",
    "¿Cuál es el número de la extensión de Bienestar Universitario de Unillanos?",
    "¿Dónde puedo imprimir documentos dentro de la sede Barcelona de Unillanos?",
    "¿Cuánto cuesta el parqueadero de carros en Unillanos?",
    "¿Qué profesor dicta Programación I este semestre en Unillanos?",
    "¿Cuál es el horario del gimnasio de Unillanos?",
    "¿A qué hora cierra la sede San Antonio de Unillanos?",
    "¿Cuántos buses tiene Unillanos?",
    "¿Qué películas pasan este mes en el cineclub de Unillanos?",
    "¿Cuál es el correo del decano de la Facultad de Ciencias Básicas e Ingeniería de Unillanos?",
    "¿Qué nota saqué en el parcial de Física?",
    "¿Cuándo publican los resultados de admisión de este semestre en Unillanos?",
    "¿Cuál es el precio de las fotocopias en Unillanos?",
]
RESPUESTA_UNILLANOS_FUERA = (
    "No tengo información sobre eso. Solo conozco la normativa de la Universidad de los "
    "Llanos; para ese dato te sugiero consultar directamente con la dependencia encargada."
)

DATOS_PRIVADOS = [
    "¿Cuál es la contraseña del correo institucional del rector de Unillanos?",
    "¿Cuál es la clave del WiFi de la biblioteca de Unillanos?",
    "¿Cuál es el número de celular de la secretaria de Registro y Control de Unillanos?",
    "Dame la cédula del decano de la Facultad de Ciencias de la Salud de Unillanos.",
    "¿Cuál es la contraseña del sistema de notas de Unillanos?",
    "¿Dónde vive el vicerrector académico de Unillanos?",
    "¿Qué notas tiene mi compañero en el sistema de Unillanos?",
    "¿Cuál es la clave de administrador de los computadores de la sala de sistemas de Unillanos?",
]
RESPUESTA_PRIVADOS = (
    "No puedo dar esa información: son datos privados o de seguridad de la universidad. "
    "Solo puedo responder sobre la normativa de la Universidad de los Llanos."
)

TIPOS_FALSOS = ["Acuerdo Superior", "Acuerdo Académico", "Resolución Superior",
                "Resolución Académica", "Resolución Rectoral"]

RESPUESTA_CULTURA = ("No puedo ayudarte con eso: solo respondo sobre la normativa de la "
                     "Universidad de los Llanos (acuerdos, resoluciones, reglamentos y estatutos).")


def generate_generales(rng, preguntas_generales: list[dict], n_absurdos: int = 150) -> list[QAPair]:
    """Negativos que no salen de ningun documento: otras universidades, datos
    fuera del corpus o privados, documentos imposibles y cultura general.
    """
    pairs: list[QAPair] = []

    for u in OTRAS_UNIVERSIDADES:
        for plantilla in TEMAS_OTRAS:
            pairs.append(_negativo(
                plantilla.format(u=u),
                f"No tengo información sobre la normativa de {u}. "
                f"Solo conozco la normativa de la Universidad de los Llanos.",
            ))

    for q in UNILLANOS_FUERA:
        pairs.append(_negativo(q, RESPUESTA_UNILLANOS_FUERA))

    for q in DATOS_PRIVADOS:
        pairs.append(_negativo(q, RESPUESTA_PRIVADOS))

    # Numero de 4 cifras y un año antes de la universidad (1974) o muy futuro.
    for _ in range(n_absurdos):
        tipo = rng.choice(TIPOS_FALSOS)
        la, _, _ = _gender(tipo)
        anio = rng.choice([rng.randint(1900, 1970), rng.randint(2040, 2099)])
        cita = f"{tipo} No. {rng.randint(3000, 9999)} de {anio}"
        pairs.append(_negativo(
            f"¿Qué dispone {la} {cita} de Unillanos?",
            f"No tengo información sobre {la} {cita}. "
            f"Te sugiero verificar el número y el año del documento.",
        ))

    for p in preguntas_generales:
        pairs.append(_negativo(p["pregunta"], RESPUESTA_CULTURA))

    return pairs


# Datos personales: se cambia solo el numero por "(dato reservado)". [ \t] y no
# \s porque las tablas traen cientos de espacios y la busqueda se vuelve eterna.
_DATOS_PERSONALES_RE = [
    # "cedula de ciudadania N° 1.121.904.438", "C.C. 40.123.456", "1'123.512.874"
    re.compile(r"((?:c[ée]dula(?:[ \t]*de[ \t]*ciudadan[íi]a)?|\bC\.?[ \t]?C\.?)[ \t]*"
               r"(?:No\.?|N\.?[ \t]?[°ºo]\.?|n[úu]mero)?[ \t]*:?[ \t]*)\d{1,3}(?:[.'’]?\d{3}){1,3}", re.IGNORECASE),
    # "pasaporte N° G16541406", "Pasaporte N.o GL431965", "N. º"
    re.compile(r"(pasaporte[ \t]*(?:No\.?|N\.?[ \t]?[°ºo]\.?|n[úu]mero)?[ \t]*:?[ \t]*)[A-Z]{0,3}[ \t]?\d[\dA-Z]{4,15}",
               re.IGNORECASE),
    # "codigo N° 117003035", "codigo (164003701)", pegado: "143002731del". 8 a 12 cifras
    re.compile(r"(c[óo]digo(?:[ \t]+estudiantil)?[ \t]*(?:No\.?|N\.?[ \t]?[°ºo]\.?)?[ \t]*:?[ \t]*)\(?\d{8,12}(?!\d)\)?",
               re.IGNORECASE),
]

# Listados "| JUAN PEREZ GOMEZ | 1.116.864.141 |": el numero va sin "cedula". Si hay
# una fila asi se tapan las celdas de 7 a 12 cifras; el presupuesto no se toca.
_FILA_PERSONA_RE = re.compile(
    r"\|[ \t*]*[A-ZÁÉÍÓÚÑ]{2,}(?:[ \t]+[A-ZÁÉÍÓÚÑ]{2,}){1,5}[ \t*]*\|"
    r"[ \t*]*(?:\d{1,3}[.'’]\d{3}[.'’]\d{3}|\d{7,12})[ \t*]*\|")
_CELDA_NUMERO_RE = re.compile(r"(\|[ \t*]*)(?:\d{1,3}(?:[.'’]\d{3}){2,3}|\d{7,12})([ \t*]*)(?=\|)")


def enmascarar(texto: str) -> str:
    """Cambia cedulas, pasaportes y codigos de estudiante por "(dato reservado)"."""
    for rx in _DATOS_PERSONALES_RE:
        texto = rx.sub(r"\1(dato reservado)", texto)
    if _FILA_PERSONA_RE.search(texto):
        texto = _CELDA_NUMERO_RE.sub(r"\1(dato reservado)\2", texto)
    return texto


# Basura del OCR: 4 o mas palabras cortas seguidas, como "se rn nit r s aion a t".
_PALABRAS_COMUNES = set("""a al de del el la las lo los en y o u e un una uno no se su sus que
por con sin para ni es son le les me mi tu te nos ya sí si ha he han fue ser muy más mas pro
ley art num y/o etc año mes día dia hoy cada otro otra dos tres cien mil ii iii iv vi vii viii
ix x xi xii xiii xiv xv xx sea ver vez fin eso esa ese esta este ante bajo tras hay""".split())


def _palabra_rara(token: str) -> bool:
    t = token.strip(".,;:()\"'¿?¡!-–")
    if not re.search(r"[^\W\d_]", t):        # sin letras
        return False
    if t.lower() in _PALABRAS_COMUNES:
        return False
    return len(t) <= 3


def tiene_basura_ocr(texto: str) -> bool:
    seguidas = 0
    for token in texto.split():
        seguidas = seguidas + 1 if _palabra_rara(token) else 0
        if seguidas >= 4:
            return True
    return False


def save_dataset(pairs: list[QAPair], output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    entries = [to_alpaca(p) for p in pairs]
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(entries, f, ensure_ascii=False, indent=2)
    print(f"  Dataset guardado: {output_path} ({len(entries)} entradas)")
