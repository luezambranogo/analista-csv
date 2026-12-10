"""
Servicios del Analista de datos CSV y sus pestañas.

- Cargar:    lee un CSV propio o un ejemplo y muestra su perfil y su calidad (sin IA).
- Analizar:  Gemini propone los gráficos; la app los revisa, los hace y calcula las cifras;
             después Gemini interpreta esas cifras y la app verifica los números que escribe.
- Explorar:  gráficos a mano, con su código de Python (sin IA).
- Preguntar: chat sobre los datos cargados, con un máximo de preguntas por archivo.

Gemini nunca recibe filas de datos: solo el perfil (nombres, tipos, estadísticas) y las cifras calculadas.
"""
import json
import os
import tempfile

import gradio as gr
import pandas as pd
from google.genai import types

import dibujo
import gemini_cliente as gc
import reglas
from datos_ejemplo import EJEMPLOS, NOMBRES_GRAFICO, PREGUNTAS_EJEMPLO, TIPOS_GRAFICO
from esquemas import Hallazgos, PlanAnalisis

LIMITE_CHAT = 10            # preguntas por archivo en el chat
ESPACIOS = reglas.MAX_GRAFICOS

REGLAS_COMUNES = (
    "Escribe en español, con frases cortas y en un tono respetuoso que trate al estudiante de usted. "
    "El público son estudiantes de pregrado con bases de programación y de estadística. "
    "Nunca inventes cifras: usa solo los números que se entregan. Recuerda que correlación no es causalidad "
    "y que los datos pueden tener errores."
)

INSTRUCCIONES_PLAN = (
    "Eres un analista de datos que enseña en un curso universitario. Con el perfil de un archivo CSV, propón "
    "de 3 a 5 gráficos que respondan la pregunta del estudiante, o la pregunta más útil si no hay una. "
    "Tipos permitidos y columnas que necesitan: "
    + "; ".join(f"{k} ({v[1]})" for k, v in TIPOS_GRAFICO.items())
    + ". Usa los nombres exactos de las columnas del perfil y deja vacíos los campos que el tipo no usa. "
    + REGLAS_COMUNES
)

INSTRUCCIONES_HALLAZGOS = (
    "Eres un analista de datos que enseña en un curso universitario. Interpreta las cifras que calculó la app "
    "para responder la pregunta. En cada evidencia escribe los números tal como aparecen en las cifras "
    "(puedes redondearlos), para que la app los pueda verificar. " + REGLAS_COMUNES
)

INSTRUCCIONES_CHAT = (
    "Eres el analista de datos del curso Computación en la Nube. Responde en máximo 150 palabras sobre el "
    "archivo cuyo perfil y cifras se entregan como contexto. Si se pide un cálculo que no está en el contexto, "
    "explica cómo hacerlo con pandas en lugar de inventar el resultado. Si la pregunta no tiene que ver con "
    "los datos, dilo con amabilidad y vuelve al tema. " + REGLAS_COMUNES
)

PREGUNTAS_CHAT = {
    "¿Qué limpieza hace falta?": "¿Qué limpieza le hace falta a este archivo antes de analizarlo y cómo se hace con pandas?",
    "¿Qué modelo se podría entrenar?": "¿Qué modelo de aprendizaje automático se podría entrenar con estos datos y qué columna se predeciría?",
    "¿Cómo llevarlo a la nube?": "Si este archivo creciera a millones de filas, ¿qué servicios de Google Cloud, AWS y Azure usaría para analizarlo?",
}


def _plural(n, singular, plural):
    return f"{n:,} {singular if n == 1 else plural}"


def _aviso_ocultos(n):
    """Frase que avisa cuántos datos personales se taparon antes de enviar el texto a Gemini."""
    if not n:
        return ""
    return "🔒 Se ocultó 1 dato personal." if n == 1 else f"🔒 Se ocultaron {n} datos personales."


def _perfil_para_gemini(datos):
    """Perfil en JSON, con correos y claves tapados por si alguno quedó en el nombre de una categoría."""
    texto = json.dumps(reglas.resumen_para_gemini(datos["tabla"], datos["tipos"], datos["personales"]),
                       ensure_ascii=False)
    return reglas.ocultar_datos(texto, numeros_largos=False)[0]


def _datos_cargados(nombre, tabla, avisos, separador, codificacion):
    """Memoria de la sesión: la tabla, su perfil, el último análisis y el chat (vacío)."""
    tipos = reglas.detectar_tipos(tabla)
    personales = reglas.columnas_personales(tabla)
    numericas = [c for c, t in tipos.items() if t == "numérica" and c not in personales]
    return {"nombre": nombre, "tabla": tabla, "tipos": tipos, "personales": personales, "numericas": numericas,
            "avisos": avisos, "separador": separador, "codificacion": codificacion,
            "pregunta": "", "graficos": [], "cifras": [], "numeros": [], "historial": []}


# ---------- Cargar y perfilar ----------

def _vista_previa(datos):
    """Primeras 8 filas, con las columnas personales tapadas."""
    vista = datos["tabla"].head(8).copy()
    for c in vista.select_dtypes("float").columns:          # 121200.0 → 121200 · 0.05 se deja igual
        vista[c] = [v if pd.isna(v) else str(int(v)) if float(v).is_integer() else str(round(v, 4)) for v in vista[c]]
    for c in datos["personales"]:
        vista[c] = "***"
    return reglas.a_markdown(vista.fillna("(vacío)"))


def _salidas_carga(datos):
    tabla = datos["tabla"]
    revision = reglas.revisar_calidad(tabla, datos["tipos"], datos["personales"])
    separadores = {",": "coma", ";": "punto y coma", "\t": "tabulador", "|": "barra"}
    partes = [f"### {datos['nombre']}",
              f"{_plural(len(tabla), 'fila', 'filas')} y {_plural(tabla.shape[1], 'columna', 'columnas')} · "
              f"separador: {separadores.get(datos['separador'], datos['separador'])} · "
              f"codificación: {datos['codificacion']}"]
    partes += [f"⚠️ {a}" for a in datos["avisos"]]
    if datos["personales"]:
        partes.append("🔒 **Columnas con posibles datos personales:** " + ", ".join(datos["personales"])
                      + ". Se tapan en la vista previa y **nunca se envían a Gemini**.")
    resumen = "\n\n".join(partes)
    calidad = f"### Calidad: {reglas.puntaje(revision)}\nRevisión con reglas fijas, sin IA.\n\n" + reglas.tabla_calidad(revision)
    perfil = reglas.a_markdown(reglas.perfil(tabla, datos["tipos"]))
    return resumen, calidad, perfil, _vista_previa(datos)


def _al_cargar(datos):
    """Todo lo que cambia cuando se carga un archivo: Cargar, Analizar, Explorar y Preguntar."""
    columnas = list(datos["tabla"].columns)
    reinicio_analisis = [contexto_actual(datos), "", ""] + [gr.Column(visible=False)] * ESPACIOS + [None]
    explorar = [gr.Dropdown(choices=columnas, value=None), gr.Dropdown(choices=[""] + columnas, value=""),
                gr.Dropdown(choices=[""] + columnas, value="")]
    chat = [contexto_actual(datos), [], f"Preguntas usadas: 0 de {LIMITE_CHAT}."]
    return [*_salidas_carga(datos), datos, *reinicio_analisis, *explorar, *chat]


def _fallo_carga(mensaje):
    return [f"❌ {mensaje}"] + [gr.skip()] * len(SALIDAS_CARGA)          # todas las salidas y la descarga


def cargar_archivo(archivo):
    """Lee el CSV que subió la persona."""
    if archivo is None:
        return [gr.skip()] * (len(SALIDAS_CARGA) + 1)
    ruta = archivo if isinstance(archivo, str) else archivo.name
    try:
        tabla, avisos, separador, codificacion = reglas.leer_csv(ruta)
    except Exception as error:
        return _fallo_carga(f"No fue posible leer el archivo: {error}")
    return _al_cargar(_datos_cargados(os.path.basename(ruta), tabla, avisos, separador, codificacion)) + [None]


def cargar_ejemplo(nombre):
    """Genera un conjunto de ejemplo y lo deja también como CSV para descargarlo."""
    funcion, _descripcion = EJEMPLOS[nombre]
    tabla = funcion()
    archivo = os.path.join(tempfile.mkdtemp(), funcion.__name__ + ".csv")
    tabla.to_csv(archivo, index=False)
    return _al_cargar(_datos_cargados(nombre, tabla, [], ",", "utf-8")) + [archivo]


# ---------- Analizar ----------

def contexto_actual(datos):
    if not datos:
        return "Todavía no hay datos. Cargue un archivo o un ejemplo en la pestaña 📁 **Cargar**."
    return (f"Datos cargados: **{datos['nombre']}** ({_plural(len(datos['tabla']), 'fila', 'filas')}). "
            f"Gemini recibe solo el perfil y las cifras, nunca las filas.")


def _espacios(datos, graficos):
    """Hace cada gráfico del plan y llena los 5 espacios de la pestaña (los sobrantes se ocultan)."""
    salidas, cifras_texto, numeros = [], [], []
    for i in range(ESPACIOS):
        if i < len(graficos):
            g = graficos[i]
            imagen, codigo = dibujo.graficar(datos["tabla"], g, datos["numericas"])
            texto, cifras = reglas.resumen_numerico(datos["tabla"], g, datos["numericas"])
            cifras_texto.append(f"Gráfico {i + 1} ({NOMBRES_GRAFICO[g['tipo']]}): {texto}")
            numeros += cifras
            columnas = ", ".join(c for c in (g["x"], g["y"], g["grupo"]) if c) or "todas las numéricas"
            titulo = (f"#### {i + 1}. {NOMBRES_GRAFICO[g['tipo']]} · {columnas}\n"
                      + (f"_{g['por_que']}_\n\n" if g["por_que"] else "") + f"**Cifras calculadas por la app:** {texto}")
            salidas += [gr.Column(visible=True), titulo, imagen, codigo]
        else:
            salidas += [gr.Column(visible=False), "", None, ""]
    return salidas, cifras_texto, numeros


def proponer(pregunta, datos):
    """Gemini propone el plan; las reglas lo revisan; la app hace los gráficos y calcula las cifras."""
    if not datos:
        return ["✍️ Primero cargue un archivo o un ejemplo en la pestaña 📁 Cargar.", gr.skip()] + \
               [gr.skip()] * (4 * ESPACIOS) + [gr.skip(), gr.skip()]
    pregunta, ocultos = reglas.ocultar_datos((pregunta or "").strip())
    aviso = _aviso_ocultos(ocultos) + ("\n\n" if ocultos else "")
    try:
        r = gc.preguntar(f"Pregunta del estudiante: {pregunta or '(sin pregunta: propón la más útil)'}\n"
                         f"Perfil del archivo: {_perfil_para_gemini(datos)}",
                         esquema=PlanAnalisis, instrucciones=INSTRUCCIONES_PLAN)
        plan = r.parsed.model_dump() if r.parsed else json.loads(r.text)
        graficos, notas = reglas.validar_plan(plan.get("graficos", []), datos["tabla"], datos["tipos"],
                                              datos["personales"])
        encabezado = f"### {plan.get('pregunta_principal') or pregunta or 'Análisis propuesto'}"
        adicionales = plan.get("preguntas_adicionales", [])
    except Exception as error:
        graficos, notas, adicionales = [], [], []
        encabezado = f"⚠️ No fue posible consultar a Gemini: {error}"
    if len(graficos) < 2:                     # plan vacío o casi vacío: se completa sin IA
        automatico, _ = reglas.validar_plan(graficos + reglas.plan_automatico(
            datos["tabla"], datos["tipos"], datos["personales"]), datos["tabla"], datos["tipos"], datos["personales"])
        notas.append("Se completó el plan con gráficos automáticos de la app (sin IA): uno por tipo de columna.")
        graficos = automatico

    espacios, cifras_texto, numeros = _espacios(datos, graficos)
    revisado = ("**Lo que la app corrigió en el plan:**\n" + "\n".join(f"- {n}" for n in notas)
                if notas else "_La app revisó el plan y no tuvo que corregir nada._")
    otras = ("\n\n**Otras preguntas para después:**\n" + "\n".join(f"- {p}" for p in adicionales)) if adicionales else ""
    texto = (f"{aviso}{encabezado}\n\n{_plural(len(graficos), 'gráfico', 'gráficos')}. {revisado}{otras}\n\n"
             "Revisar los gráficos y después pulsar **Interpretar resultados con Gemini**.")
    # Cifras de referencia para verificar a Gemini: las de cada gráfico y las del perfil
    numeros += reglas.numeros_del_perfil(reglas.resumen_para_gemini(datos["tabla"], datos["tipos"], datos["personales"]))
    datos = {**datos, "pregunta": pregunta, "graficos": graficos, "cifras": cifras_texto, "numeros": numeros}
    return [texto, ""] + espacios + [datos, None]


def _verificacion(texto, numeros):
    verificadas, dudosas = reglas.verificar_cifras(texto, numeros)
    if dudosas:
        verbo = "no coincide" if len(dudosas) == 1 else "no coinciden"
        return "⚠️ Revisar: " + ", ".join(dudosas) + f" {verbo} con las cifras calculadas por la app."
    if verificadas:
        return "✅ Cifras verificadas: " + ", ".join(verificadas) + "."
    return "ℹ️ Sin cifras para verificar."


def interpretar(datos):
    """Gemini interpreta las cifras calculadas; la app verifica cada número que escribe."""
    if not datos or not datos.get("graficos"):
        return "✍️ Primero pulse **Proponer análisis con Gemini**.", None
    cifras = "\n".join(datos["cifras"])
    try:
        r = gc.preguntar(f"Pregunta: {datos['pregunta'] or 'la más útil para estos datos'}\n"
                         f"Perfil del archivo: {_perfil_para_gemini(datos)}\nCifras calculadas por la app:\n{cifras}",
                         esquema=Hallazgos, instrucciones=INSTRUCCIONES_HALLAZGOS)
        h = r.parsed.model_dump() if r.parsed else json.loads(r.text)
    except Exception as error:
        return (f"⚠️ No fue posible consultar a Gemini: {error}\n\nLas cifras calculadas por la app siguen "
                f"disponibles para interpretarlas a mano:\n\n" + "\n".join(f"- {c}" for c in datos["cifras"])), None
    bloques = []
    for i, x in enumerate(h.get("hallazgos", []), start=1):
        bloques.append(f"**{i}. {x.get('titulo', '')}**\n\n- Evidencia: {x.get('evidencia', '')}\n"
                       f"- Cautela: {x.get('cautela', '')}\n- "
                       + _verificacion(x.get("titulo", "") + " " + x.get("evidencia", ""), datos.get("numeros", [])))
    texto = ("### Hallazgos\nLa app comparó cada número de Gemini con las cifras que calculó pandas "
             "(✅ coincide · ⚠️ revisar).\n\n" + "\n\n".join(bloques)
             + "\n\n**Limitaciones**\n" + "\n".join(f"- {x}" for x in h.get("limitaciones", []))
             + "\n\n**Siguientes pasos**\n" + "\n".join(f"- {x}" for x in h.get("siguientes_pasos", [])))
    return texto, _informe(datos, texto)


def _informe(datos, hallazgos):
    """Informe en Markdown con la pregunta, el código de cada gráfico, las cifras y los hallazgos."""
    partes = [f"# Informe de análisis: {datos['nombre']}", f"**Pregunta:** {datos['pregunta'] or '(propuesta por Gemini)'}"]
    for i, (g, c) in enumerate(zip(datos["graficos"], datos["cifras"]), start=1):
        _imagen, codigo = dibujo.graficar(datos["tabla"], g, datos["numericas"])
        partes += [f"## Gráfico {i}: {NOMBRES_GRAFICO[g['tipo']]}", c, "```python\n" + codigo + "\n```"]
    partes.append(hallazgos.replace("### Hallazgos", "## Hallazgos"))
    partes.append("_Generado con el Analista de datos CSV (Computación en la Nube, USTA). "
                  "Los hallazgos los redactó Gemini y la app verificó sus cifras; revisarlos antes de usarlos._")
    archivo = os.path.join(tempfile.mkdtemp(), "informe_analisis.md")
    with open(archivo, "w", encoding="utf-8") as f:
        f.write("\n\n".join(partes))
    return archivo


# ---------- Explorar ----------

def explicar_tipo(tipo):
    para_que, requisitos = TIPOS_GRAFICO[tipo]
    return f"**{NOMBRES_GRAFICO[tipo]}:** {para_que}. Columnas: {requisitos}."


def explorar(datos, tipo, x, y, grupo):
    """Gráfico a mano con las reglas de la app (no usa IA)."""
    if not datos:
        return "✍️ Primero cargue un archivo o un ejemplo en la pestaña 📁 Cargar.", None, ""
    g, nota = reglas.validar_grafico({"tipo": tipo, "x": x, "y": y, "grupo": grupo}, datos["tabla"],
                                     datos["tipos"], datos["personales"])
    if g is None:
        return f"❌ {nota}", None, ""
    imagen, codigo = dibujo.graficar(datos["tabla"], g, datos["numericas"])
    texto, _numeros = reglas.resumen_numerico(datos["tabla"], g, datos["numericas"])
    return f"**Cifras calculadas por la app:** {texto}", imagen, codigo


# ---------- Preguntar ----------

def conversar(mensaje, datos):
    """Responde una pregunta sobre los datos cargados, con la conversación anterior como contexto."""
    if not datos:
        return [], mensaje, datos, "✍️ Primero cargue un archivo o un ejemplo en la pestaña 📁 Cargar."
    historial = datos["historial"]
    usadas = sum(1 for m in historial if m["role"] == "user")
    if not mensaje or not mensaje.strip():
        return historial, "", datos, f"Preguntas usadas: {usadas} de {LIMITE_CHAT}."
    if usadas >= LIMITE_CHAT:
        return (historial, mensaje, datos,
                f"⛔ Se usaron las {LIMITE_CHAT} preguntas de este archivo. Cargue otro archivo para seguir.")

    mensaje, ocultos = reglas.ocultar_datos(mensaje)
    contexto = (f"Perfil del archivo: {_perfil_para_gemini(datos)}\n"
                + ("Cifras del último análisis:\n" + "\n".join(datos["cifras"]) if datos["cifras"] else ""))
    # La conversación se envía completa: Gemini no recuerda nada entre una consulta y otra
    conversacion = [types.Content(role="model" if m["role"] == "assistant" else "user",
                                  parts=[types.Part(text=m["content"])]) for m in historial]
    conversacion.append(types.Content(role="user", parts=[types.Part(text=mensaje)]))
    aviso = (" " + _aviso_ocultos(ocultos)) if ocultos else ""
    try:
        r = gc.preguntar(conversacion, instrucciones=INSTRUCCIONES_CHAT + "\n" + contexto)
        respuesta = r.text or "No obtuve respuesta. Intente reformular la pregunta."
    except Exception as e:
        vista = historial + [{"role": "user", "content": mensaje},
                             {"role": "assistant", "content": f"❌ No fue posible responder: {e}"}]
        return vista, mensaje, datos, f"Preguntas usadas: {usadas} de {LIMITE_CHAT}.{aviso}"

    historial = historial + [{"role": "user", "content": mensaje}, {"role": "assistant", "content": respuesta}]
    return historial, "", {**datos, "historial": historial}, f"Preguntas usadas: {usadas + 1} de {LIMITE_CHAT}.{aviso}"


# ---------- Pestañas ----------

def botones_ejemplo(titulo, ejemplos, caja):
    """Un botón por ejemplo; al hacer clic, el navegador llena la caja sin pasar por el servidor."""
    gr.Markdown(f"**{titulo}** (clic para llenar la caja)")
    for etiqueta, texto in ejemplos.items():
        gr.Button(etiqueta, size="sm").click(None, None, caja, js=f"() => {json.dumps(texto)}")


SALIDAS_CARGA = []          # se llena en pestanas(): componentes que cambian al cargar datos

def correr_modelado(datos, objetivo, predictores, col_diag):
    """Entrena Regresión Lineal y Random Forest sobre el CSV activo y genera métricas + gráfico diagnóstico."""
    if not datos:
        return "Suba un archivo o use un ejemplo en **Cargar** primero.", None, None
    if not objetivo or not predictores:
        return "Seleccione una **variable objetivo** y al menos una **variable predictora**.", None, None

    res, error = reglas.entrenar_modelos_regresion(
        datos["tabla"], datos["tipos"], objetivo, predictores, col_diag
    )
    if error:
        return f"⚠️ {error}", None, None

    filas_metricas = [[m["Modelo"], m["RMSE"], m["MAE"], m["R²"]] for m in res["metricas"]]
    mejor = min(res["metricas"], key=lambda m: m["RMSE"])["Modelo"]
    resumen = (
        f"### ✅ Resultados de validación (80% entrenamiento: {res['n_train']:,} filas · "
        f"20% prueba: {res['n_test']:,} filas)\n"
        f"- **Mejor modelo (menor RMSE):** {mejor}\n"
        f"- **Variables evaluadas:** {', '.join(res['importancias'].keys())}"
    )
    ruta_img = dibujo.grafico_modelado(res, objetivo)
    return resumen, filas_metricas, ruta_img

def actualizar_opciones_modelado(datos):
    """Llena los selectores de la pestaña Modelado cada vez que cambian los datos cargados."""
    if not datos:
        vacio = gr.update(choices=[], value=None)
        return contexto_actual(None), vacio, gr.update(choices=[], value=[]), vacio
    cols = list(datos["tabla"].columns)
    nums = [c for c, t in datos["tipos"].items() if t == "numérica"]
    cats = [c for c, t in datos["tipos"].items() if t != "numérica"]
    obj_def = nums[0] if nums else (cols[0] if cols else None)
    pred_def = [c for c in cols if c != obj_def][:6]
    diag_def = cats[0] if cats else (nums[1] if len(nums) > 1 else "(ninguna)")
    return (
        contexto_actual(datos),
        gr.update(choices=nums, value=obj_def),
        gr.update(choices=cols, value=pred_def),
        gr.update(choices=["(ninguna)"] + cols, value=diag_def),
    )

def pestanas(datos):
    """Crea las cuatro pestañas y las conecta con la memoria de la sesión (datos)."""
    # 📁 Cargar
    with gr.Tab("📁 Cargar"):
        gr.Markdown("Suba un archivo CSV (máximo 10 MB) o use un ejemplo. La app detecta el separador, "
                    "los tipos de columna y los problemas de calidad. **No usa IA ni gasta cuota.**")
        with gr.Row():
            with gr.Column(scale=1):
                archivo = gr.File(label="Archivo CSV propio", file_types=[".csv"])
                ejemplo = gr.Dropdown(list(EJEMPLOS), value=list(EJEMPLOS)[0], label="O un conjunto de ejemplo")
                descripcion = gr.Markdown(EJEMPLOS[list(EJEMPLOS)[0]][1])
                usar = gr.Button("Usar este ejemplo", variant="primary")
                descarga = gr.File(label="Ejemplo en CSV (para abrirlo en Colab o en Excel)", interactive=False)
            with gr.Column(scale=2):
                resumen = gr.Markdown()
                with gr.Tabs():
                    with gr.Tab("Calidad"):
                        calidad = gr.Markdown()
                    with gr.Tab("Perfil de columnas"):
                        perfil = gr.Markdown()
                    with gr.Tab("Primeras filas"):
                        vista = gr.Markdown()

    # 📊 Analizar
    with gr.Tab("📊 Analizar"):
        contexto_analisis = gr.Markdown(contexto_actual(None))
        with gr.Row():
            with gr.Column(scale=1):
                pregunta = gr.Textbox(label="Pregunta de análisis (opcional)", lines=3,
                                      placeholder="Qué se quiere saber de estos datos")
                proponer_btn = gr.Button("Proponer análisis con Gemini", variant="primary")
                botones_ejemplo("Preguntas de ejemplo", PREGUNTAS_EJEMPLO, pregunta)
            with gr.Column(scale=2):
                plan = gr.Markdown()
        espacios = []
        for i in range(ESPACIOS):
            with gr.Column(visible=False) as columna:
                titulo = gr.Markdown()
                imagen = gr.Image(show_label=False, height=440)   # sin etiqueta encima del título del gráfico
                with gr.Accordion("Código de Python de este gráfico", open=False):
                    codigo = gr.Code(language="python")
            espacios += [columna, titulo, imagen, codigo]
        interpretar_btn = gr.Button("Interpretar resultados con Gemini", variant="primary")
        hallazgos = gr.Markdown()
        informe = gr.File(label="Informe del análisis (Markdown, con el código de cada gráfico)", interactive=False)

    # 📈 Explorar
    with gr.Tab("📈 Explorar"):
        gr.Markdown("Gráficos a mano con las mismas reglas de la app. **No usa IA ni gasta cuota.**")
        with gr.Row():
            with gr.Column(scale=1):
                tipo = gr.Dropdown([(NOMBRES_GRAFICO[k], k) for k in TIPOS_GRAFICO], value="histograma",
                                   label="Tipo de gráfico")
                ayuda = gr.Markdown(explicar_tipo("histograma"))
                x = gr.Dropdown([], label="Columna x")
                y = gr.Dropdown([], label="Columna y (si el tipo la usa)")
                grupo = gr.Dropdown([], label="Grupo (opcional)")
                graficar_btn = gr.Button("Hacer gráfico", variant="primary")
            with gr.Column(scale=2):
                cifras_exp = gr.Markdown()
                imagen_exp = gr.Image(show_label=False, height=440)
                with gr.Accordion("Código de Python de este gráfico", open=True):
                    codigo_exp = gr.Code(language="python")
    # 🤖 Modelado
    with gr.Tab("🤖 Modelado"):
        contexto_modelado = gr.Markdown(contexto_actual(None))
        gr.Markdown("Entrene y compare **Regresión Lineal** frente a **Random Forest** (80% entrenamiento / 20% prueba) "
                    "y diagnostique en qué segmento falla más el modelo. **No usa IA ni gasta cuota.**")
        with gr.Row():
            mod_objetivo = gr.Dropdown(label="Variable objetivo (numérica a predecir)", choices=[])
            mod_diag = gr.Dropdown(label="Analizar error (MAE) por columna", choices=[])
        mod_predictores = gr.CheckboxGroup(label="Variables predictoras (features)", choices=[])
        mod_btn = gr.Button("Entrenar y comparar modelos", variant="primary")
        mod_resumen = gr.Markdown()
        mod_tabla = gr.Dataframe(
            label="Comparación de métricas en prueba (RMSE, MAE, R²)",
            headers=["Modelo", "RMSE", "MAE", "R²"],
            interactive=False,
        )
        mod_grafico = gr.Image(label="Importancia de variables y diagnóstico de errores", type="filepath", height=420)


    # 💬 Preguntar
    with gr.Tab("💬 Preguntar"):
        contexto_chat = gr.Markdown(contexto_actual(None))
        chat = gr.Chatbot(label="Conversación con el analista", height=420)
        with gr.Row():
            mensaje = gr.Textbox(show_label=False, scale=4, placeholder="Escriba su pregunta y presione Enter")
            enviar = gr.Button("Enviar", scale=1)
        contador = gr.Markdown()
        botones_ejemplo("Preguntas de ejemplo", PREGUNTAS_CHAT, mensaje)

    # Conexiones. Cargar datos nuevos reinicia el análisis, el explorador y el chat.
    SALIDAS_CARGA[:] = [resumen, calidad, perfil, vista, datos, contexto_analisis, plan, hallazgos,
                        *espacios[0::4], informe, x, y, grupo, contexto_chat, chat, contador]
    archivo.upload(cargar_archivo, inputs=[archivo], outputs=SALIDAS_CARGA + [descarga])
    usar.click(cargar_ejemplo, inputs=[ejemplo], outputs=SALIDAS_CARGA + [descarga])
    ejemplo.change(lambda n: EJEMPLOS[n][1], inputs=[ejemplo], outputs=[descripcion])

    proponer_btn.click(proponer, inputs=[pregunta, datos], outputs=[plan, hallazgos, *espacios, datos, informe])
    interpretar_btn.click(interpretar, inputs=[datos], outputs=[hallazgos, informe])

    tipo.change(explicar_tipo, inputs=[tipo], outputs=[ayuda])
    graficar_btn.click(explorar, inputs=[datos, tipo, x, y, grupo], outputs=[cifras_exp, imagen_exp, codigo_exp])

    enviar.click(conversar, inputs=[mensaje, datos], outputs=[chat, mensaje, datos, contador])
    mensaje.submit(conversar, inputs=[mensaje, datos], outputs=[chat, mensaje, datos, contador])

    datos.change(
        actualizar_opciones_modelado,
        inputs=[datos],
        outputs=[contexto_modelado, mod_objetivo, mod_predictores, mod_diag],
    )

    mod_btn.click(
        correr_modelado,
        inputs=[datos, mod_objetivo, mod_predictores, mod_diag],
        outputs=[mod_resumen, mod_tabla, mod_grafico],
    )

    return ejemplo
