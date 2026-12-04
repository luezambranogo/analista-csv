"""
Reglas fijas del Analista de datos CSV: no usan IA, no gastan cuota y siempre dan el mismo resultado.

- leer_csv: lee un CSV propio (detecta separador y codificación) con límites de tamaño.
- detectar_tipos, columnas_personales: tipo de cada columna y posibles datos personales.
- revisar_calidad, perfil: las 6 revisiones de calidad y la tabla de perfil.
- resumen_para_gemini: lo único que se envía a Gemini (estadísticas, nunca filas de datos).
- validar_plan, plan_automatico: comprueban o reemplazan el plan de gráficos de Gemini.
- frecuencia: si una serie de tiempo se promedia por hora o por día.
- resumen_numerico, numeros_del_perfil, verificar_cifras: calculan las cifras y revisan las que escribe Gemini.
"""
import csv
import io
import os
import re
import unicodedata

import pandas as pd

from datos_ejemplo import NOMBRES_GRAFICO, TIPOS_GRAFICO

MAX_MB = 10                 # tamaño máximo del archivo
MAX_FILAS = 100_000         # filas que se analizan como máximo
MAX_GRAFICOS = 5
FACTOR_EXTREMO = 8         # rangos intercuartílicos para llamar «extremo» a un valor

# ---------- Utilidades ----------

_PATRONES_PRIVADOS = [
    re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),                                    # correos electrónicos
    re.compile(r"\b(?:AIza[\w-]{20,}|hf_\w{20,}|ghp_\w{20,}|sk-[\w-]{20,})"),   # claves conocidas
    re.compile(r"\b\d[\d .-]{6,}\d\b"),                                          # cédulas, teléfonos y cuentas
]


def ocultar_datos(texto, numeros_largos=True):
    """
    Reemplaza datos personales y claves por *** y dice cuántos encontró.
    Con numeros_largos=False no tapa cifras (sirve para el perfil, que tiene estadísticas como 19097.33).
    """
    total = 0
    patrones = _PATRONES_PRIVADOS if numeros_largos else _PATRONES_PRIVADOS[:2]     # sin el de números largos
    for patron in patrones:
        texto, n = patron.subn("***", texto)
        total += n
    return texto, total


def _normalizar(texto):
    sin_tildes = unicodedata.normalize("NFKD", str(texto)).encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", sin_tildes.lower()).strip()


def a_markdown(tabla):
    """Convierte la tabla en texto Markdown, que Gradio muestra con columnas ajustadas a la página."""
    filas = ["| " + " | ".join(str(c) for c in tabla.columns) + " |", "|" + "---|" * len(tabla.columns)]
    filas += ["| " + " | ".join(str(v).replace("|", "/") for v in fila) + " |"
              for fila in tabla.itertuples(index=False)]
    return "\n".join(filas)


def numero(x, decimales=2):
    """Redondea para mostrar: enteros sin decimales y el resto con 2 decimales."""
    if pd.isna(x):
        return "sin dato"
    x = float(x)
    return f"{x:,.0f}" if abs(x) >= 1000 or x.is_integer() else f"{x:,.{decimales}f}"


# ---------- Leer el archivo ----------

def leer_csv(ruta):
    """Lee un CSV con separador y codificación detectados. Devuelve (tabla, avisos, separador, codificación)."""
    megas = os.path.getsize(ruta) / 1_000_000
    if megas > MAX_MB:
        raise ValueError(f"El archivo pesa {megas:.1f} MB; el máximo es {MAX_MB} MB.")
    crudo = open(ruta, "rb").read()
    for codificacion in ("utf-8-sig", "latin-1"):
        try:
            texto = crudo.decode(codificacion)
            break
        except UnicodeDecodeError:
            continue
    try:
        separador = csv.Sniffer().sniff(texto[:5000], delimiters=",;\t|").delimiter
    except csv.Error:
        separador = ","
    # Excel en español guarda los CSV con «;» entre columnas y coma decimal (12,5)
    tabla = pd.read_csv(io.StringIO(texto), sep=separador, decimal="," if separador == ";" else ".")
    if tabla.shape[1] < 2:
        raise ValueError("El archivo tiene una sola columna: revisar que sea un CSV con separadores.")
    tabla.columns = [str(c).strip() for c in tabla.columns]
    avisos = []
    if len(tabla) > MAX_FILAS:
        avisos.append(f"El archivo tiene {len(tabla):,} filas; se analizan las primeras {MAX_FILAS:,}.")
        tabla = tabla.head(MAX_FILAS)
    return tabla, avisos, separador, codificacion


# ---------- Tipos y datos personales ----------

def _parece_numero(serie):
    """Proporción de valores de texto que son números (acepta coma decimal)."""
    muestra = serie.dropna().astype(str).head(500).str.replace(",", ".", regex=False).str.strip()
    return pd.to_numeric(muestra, errors="coerce").notna().mean() if len(muestra) else 0


def _parece_fecha(serie):
    muestra = serie.dropna().astype(str).head(300)
    if len(muestra) == 0 or muestra.str.len().median() < 6:
        return 0
    return pd.to_datetime(muestra, errors="coerce", format="mixed", dayfirst=False).notna().mean()


def detectar_tipos(tabla):
    """Clasifica cada columna: numérica, fecha, categórica, texto, identificador o número como texto."""
    tipos = {}
    for c in tabla.columns:
        serie = tabla[c]
        distintos = serie.nunique(dropna=True)
        if pd.api.types.is_bool_dtype(serie):
            tipos[c] = "categórica"
        elif pd.api.types.is_numeric_dtype(serie):
            es_id = distintos == len(serie) and pd.api.types.is_integer_dtype(serie) and "id" in _normalizar(c)
            tipos[c] = "identificador" if es_id else "numérica"
        elif _parece_fecha(serie) >= 0.9:
            tipos[c] = "fecha"
        elif _parece_numero(serie) >= 0.95:
            tipos[c] = "número como texto"
        elif distintos <= max(20, 0.05 * len(serie)):
            tipos[c] = "categórica"
        else:
            tipos[c] = "identificador" if distintos == len(serie) else "texto"
    return tipos


_NOMBRES_PERSONALES = ["correo", "email", "mail", "cedula", "documento", "identificacion", "telefono",
                       "celular", "movil", "nombre", "apellido", "direccion", "nit", "pasaporte"]


def columnas_personales(tabla):
    """Columnas que parecen tener datos personales, por su nombre o por su contenido."""
    encontradas = []
    for c in tabla.columns:
        palabras = re.split(r"[^a-z]+", _normalizar(c))        # «precio_unitario» → precio, unitario
        por_nombre = any(w == p or (len(p) > 3 and w.startswith(p)) for w in palabras for p in _NOMBRES_PERSONALES)
        por_contenido = False
        if not pd.api.types.is_numeric_dtype(tabla[c]):        # los números (precios, totales) no se revisan
            muestra = tabla[c].dropna().astype(str).head(200)
            por_contenido = len(muestra) > 0 and muestra.str.contains(r"@[\w-]+\.|\d{7,}", regex=True).mean() > 0.5
        if por_nombre or por_contenido:
            encontradas.append(c)
    return encontradas


# ---------- Calidad y perfil ----------

def _atipicos(serie):
    """
    Cuenta valores muy alejados del centro: a más de FACTOR_EXTREMO rangos intercuartílicos de los cuartiles.
    La regla usual (1,5 rangos) marca cientos de valores normales en datos de dinero, que son asimétricos;
    con 8 rangos quedan casi solo los errores de digitación (por ejemplo, 250 km en un taxi urbano).
    """
    s = serie.dropna()
    if len(s) < 10:
        return 0
    q1, q3 = s.quantile([0.25, 0.75])
    rango = q3 - q1
    limite = FACTOR_EXTREMO * rango
    return int(((s < q1 - limite) | (s > q3 + limite)).sum()) if rango > 0 else 0


def revisar_calidad(tabla, tipos, personales):
    """Las 6 revisiones de calidad. Cada una dice si se cumple y el detalle si no."""
    n = len(tabla)
    repetidas = int(tabla.duplicated().sum())
    faltantes = {c: tabla[c].isna().mean() for c in tabla.columns if tabla[c].isna().mean() > 0.05}
    constantes = [c for c in tabla.columns if tabla[c].nunique(dropna=True) <= 1]
    atipicos = {c: _atipicos(tabla[c]) for c, t in tipos.items() if t == "numérica"}
    atipicos = {c: k for c, k in atipicos.items() if k > 0}
    como_texto = [c for c, t in tipos.items() if t == "número como texto"]
    revision = [
        ("Sin filas repetidas", repetidas == 0, f"{repetidas} filas repetidas de {n}."),
        ("Pocos valores faltantes (máximo 5 % por columna)", not faltantes,
         "; ".join(f"{c}: {p:.1%}" for c, p in faltantes.items())),
        ("Sin columnas constantes", not constantes, "Columnas con un solo valor: " + ", ".join(constantes)),
        ("Sin valores extremos sospechosos", not atipicos,
         "; ".join(f"{c}: {k} valores" for c, k in atipicos.items()) + " (revisar si son errores)"),
        ("Los números están guardados como números", not como_texto,
         "Columnas numéricas guardadas como texto: " + ", ".join(como_texto)),
        ("Sin datos personales", not personales,
         "Posibles datos personales: " + ", ".join(personales) + ". No se envían a Gemini."),
    ]
    return [{"revision": r, "cumple": ok, "detalle": "" if ok else d} for r, ok, d in revision]


def puntaje(revision):
    return f"{sum(r['cumple'] for r in revision)} de {len(revision)}"


def tabla_calidad(revision):
    filas = [["✅" if r["cumple"] else "❌", r["revision"], r["detalle"]] for r in revision]
    return a_markdown(pd.DataFrame(filas, columns=["", "Revisión", "Qué se encontró"]))


def perfil(tabla, tipos):
    """Una fila por columna: tipo, faltantes, valores distintos y un resumen corto."""
    filas = []
    for c in tabla.columns:
        s = tabla[c]
        if tipos[c] == "numérica":
            resumen = f"mín {numero(s.min())} · mediana {numero(s.median())} · máx {numero(s.max())}"
        elif tipos[c] == "fecha":
            f = pd.to_datetime(s, errors="coerce", format="mixed")
            resumen = f"del {f.min():%Y-%m-%d} al {f.max():%Y-%m-%d}"
        else:
            top = s.astype(str).value_counts().head(3)
            resumen = ", ".join(f"{k} ({v})" for k, v in top.items())
        filas.append([c, tipos[c], f"{s.isna().mean():.1%}", s.nunique(dropna=True), resumen])
    return pd.DataFrame(filas, columns=["Columna", "Tipo", "Faltantes", "Distintos", "Resumen"])


def resumen_para_gemini(tabla, tipos, personales):
    """Lo único que viaja a Gemini: estadísticas por columna. Nunca filas ni columnas personales."""
    columnas = []
    for c in tabla.columns:
        if c in personales:
            continue
        s, info = tabla[c], {"nombre": c, "tipo": tipos[c], "faltantes_pct": round(tabla[c].isna().mean() * 100, 1),
                             "distintos": int(tabla[c].nunique(dropna=True))}
        if tipos[c] == "numérica":
            info.update({k: round(float(v), 2) for k, v in
                         {"min": s.min(), "mediana": s.median(), "media": s.mean(), "max": s.max()}.items()})
        elif tipos[c] == "categórica":
            info["mas_frecuentes"] = {str(k): int(v) for k, v in s.value_counts().head(5).items()}
        columnas.append(info)
    return {"filas": len(tabla), "columnas": columnas}


def numeros_del_perfil(resumen):
    """Todas las cifras del perfil (filas, faltantes, mínimos, medianas, conteos…) para verificar a Gemini."""
    if isinstance(resumen, dict):
        return [v for x in resumen.values() for v in numeros_del_perfil(x)]
    if isinstance(resumen, list):
        return [v for x in resumen for v in numeros_del_perfil(x)]
    return [float(resumen)] if isinstance(resumen, (int, float)) and not isinstance(resumen, bool) else []


# ---------- Plan de gráficos ----------

def _columna(nombre, tabla):
    """Encuentra la columna aunque cambien mayúsculas, tildes o espacios."""
    if not nombre:
        return None
    buscado = _normalizar(nombre)
    return next((c for c in tabla.columns if _normalizar(c) == buscado), None)


def validar_grafico(g, tabla, tipos, personales):
    """Revisa un gráfico propuesto. Devuelve (gráfico corregido o None, nota)."""
    tipo = _normalizar(g.get("tipo", "")).replace("dispersión", "dispersion")
    if tipo not in TIPOS_GRAFICO:
        return None, f"«{g.get('tipo')}» no es un tipo de gráfico de la app."
    x, y, grupo = (_columna(g.get(k), tabla) for k in ("x", "y", "grupo"))
    numericas = [c for c, t in tipos.items() if t == "numérica" and c not in personales]
    for nombre, col in (("x", x), ("y", y), ("grupo", grupo)):
        if g.get(nombre) and col is None:
            return None, f"La columna «{g.get(nombre)}» no existe en los datos."
        if col in personales:
            return None, f"La columna «{col}» tiene posibles datos personales y no se grafica."
    es = lambda col, *t: col is not None and tipos[col] in t
    reglas = {
        "histograma": es(x, "numérica"),
        "caja": es(x, "numérica") and (grupo is None or es(grupo, "categórica")),
        "barras": es(x, "categórica") and (y is None or es(y, "numérica")),
        "dispersion": es(x, "numérica") and es(y, "numérica") and (grupo is None or es(grupo, "categórica")),
        "linea": es(x, "fecha") and es(y, "numérica") and (grupo is None or es(grupo, "categórica")),
        "correlacion": len(numericas) >= 2,
    }
    if not reglas[tipo]:
        return None, f"El gráfico «{NOMBRES_GRAFICO[tipo]}» no sirve con esas columnas ({TIPOS_GRAFICO[tipo][1]})."
    if tipo == "histograma":
        y = grupo = None
    if tipo == "correlacion":
        x = y = grupo = None
    return {"tipo": tipo, "x": x, "y": y, "grupo": grupo, "por_que": (g.get("por_que") or "").strip()}, ""


def validar_plan(graficos, tabla, tipos, personales):
    """Deja solo los gráficos válidos y sin repetir (máximo 5). Devuelve (gráficos, notas)."""
    validos, notas, vistos = [], [], set()
    for g in graficos:
        limpio, nota = validar_grafico(g, tabla, tipos, personales)
        if limpio is None:
            notas.append(nota)
            continue
        clave = (limpio["tipo"], limpio["x"], limpio["y"], limpio["grupo"])
        if clave not in vistos:
            vistos.add(clave)
            validos.append(limpio)
    return validos[:MAX_GRAFICOS], notas


def plan_automatico(tabla, tipos, personales):
    """Plan de respaldo sin IA: un gráfico por tipo de columna disponible."""
    num = [c for c, t in tipos.items() if t == "numérica" and c not in personales]
    # La columna principal es la última numérica completa y sin extremos (suele ser el valor o el total)
    limpias = [c for c in num if tabla[c].notna().all() and _atipicos(tabla[c]) == 0]
    if limpias:
        num = [c for c in num if c != limpias[-1]] + [limpias[-1]]
    cat = [c for c, t in tipos.items() if t == "categórica" and c not in personales]
    fec = [c for c, t in tipos.items() if t == "fecha"]
    plan = []
    if num:
        plan.append({"tipo": "histograma", "x": num[-1], "y": None, "grupo": None, "por_que": "Distribución de la última columna numérica."})
    if cat and num:
        plan.append({"tipo": "barras", "x": cat[0], "y": num[-1], "grupo": None, "por_que": "Promedio por categoría."})
    if len(num) >= 2:
        plan.append({"tipo": "correlacion", "x": None, "y": None, "grupo": None, "por_que": "Relaciones entre columnas numéricas."})
    if fec and num:
        plan.append({"tipo": "linea", "x": fec[0], "y": num[-1], "grupo": None, "por_que": "Cambio en el tiempo."})
    return plan


# ---------- Cifras ----------

def _fechas(serie):
    return pd.to_datetime(serie, errors="coerce", format="mixed")


def frecuencia(serie):
    """Promedio por hora si los datos cubren una semana o menos; por día si cubren más."""
    f = _fechas(serie)
    return ("h", "hora") if (f.max() - f.min()) <= pd.Timedelta(days=7) else ("D", "día")


def resumen_numerico(tabla, g, numericas=None):
    """Cifras que calcula la app para un gráfico. Devuelve (texto, lista de números)."""
    t, x, y, grupo = g["tipo"], g["x"], g["y"], g["grupo"]
    if t == "histograma" or (t == "caja" and not grupo):
        s = tabla[x].dropna()
        datos = {"n": len(s), "media": s.mean(), "mediana": s.median(), "desviación estándar": s.std(),
                 "mínimo": s.min(), "máximo": s.max()}
    elif t == "caja":
        datos = {f"mediana de {x} en {k}": v for k, v in tabla.groupby(grupo)[x].median().sort_values(ascending=False).head(8).items()}
    elif t == "barras" and y:
        datos = {f"promedio de {y} en {k}": v for k, v in tabla.groupby(x)[y].mean().sort_values(ascending=False).head(8).items()}
    elif t == "barras":
        conteo = tabla[x].value_counts().head(8)
        datos = {f"filas con {k}": v for k, v in conteo.items()}
        datos.update({f"porcentaje de {k}": v / len(tabla) * 100 for k, v in conteo.items()})
    elif t == "dispersion":
        par = tabla[[x, y]].dropna()
        datos = {"n": len(par), f"correlación entre {x} y {y}": par[x].corr(par[y])}
    elif t == "linea":
        regla, unidad = frecuencia(tabla[x])
        serie = tabla.assign(_f=_fechas(tabla[x]).dt.floor(regla)).groupby("_f")[y].mean().dropna()
        primero, ultimo = ("la primera hora", "la última hora") if unidad == "hora" else ("el primer día", "el último día")
        datos = {f"promedio de {y} en {primero}": serie.iloc[0], f"promedio de {y} en {ultimo}": serie.iloc[-1],
                 f"promedio más alto por {unidad}": serie.max(), f"promedio más bajo por {unidad}": serie.min()}
        if grupo:
            datos.update({f"promedio de {y} en {k}": v for k, v in tabla.groupby(grupo)[y].mean().items()})
    else:                                   # correlación
        matriz = tabla[numericas or list(tabla.select_dtypes("number").columns)].corr()
        pares = [(a, b, matriz.loc[a, b]) for i, a in enumerate(matriz.columns) for b in matriz.columns[i + 1:]]
        pares.sort(key=lambda p: -abs(p[2]) if pd.notna(p[2]) else 0)
        datos = {f"correlación entre {a} y {b}": r for a, b, r in pares[:4]}
    texto = "; ".join(f"{k}: {numero(v)}" for k, v in datos.items())
    return texto, [float(v) for v in datos.values() if pd.notna(v)]


def _candidatos(token):
    """Lecturas posibles de un número escrito en español o en inglés (12.500 · 12,5 · 12.5)."""
    t = token.strip(".,")
    salida = set()
    for convertir in (lambda s: s.replace(",", ""), lambda s: s.replace(".", "").replace(",", "."),
                      lambda s: s.replace(",", ".")):
        try:
            salida.add(float(convertir(t)))
        except ValueError:
            pass
    return salida


def verificar_cifras(texto, numeros):
    """
    Busca cada número del texto de Gemini entre las cifras que calculó la app (con 2 % de tolerancia,
    también como porcentaje). Los enteros pequeños (hasta 12) no se revisan: suelen ser conteos de categorías.
    Devuelve (verificadas, no encontradas).
    """
    referencia = [abs(v) for v in numeros] + [abs(v) * 100 for v in numeros] + [abs(v) / 100 for v in numeros]
    verificadas, dudosas = [], []
    for token in re.findall(r"\d[\d.,]*", texto):
        valores = _candidatos(token)
        if not valores or all(v.is_integer() and v <= 12 for v in valores):
            continue
        ok = any(abs(v - r) <= max(0.02 * abs(r), 0.01) for v in valores for r in referencia)
        (verificadas if ok else dudosas).append(token.strip(".,"))
    return verificadas, dudosas
