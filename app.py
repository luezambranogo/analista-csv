"""
Analista de datos CSV: app web para perfilar, graficar e interpretar un archivo CSV,
con Gemini como asistente y pandas como fuente de las cifras.

Pestañas: Inicio, Cargar, Analizar, Explorar y Preguntar.
Los servicios están en analista.py; las reglas fijas, en reglas.py; los gráficos, en dibujo.py;
los datos de ejemplo, en datos_ejemplo.py.
"""
import os
import gradio as gr

import analista
import gemini_cliente as gc

INICIO = """## ¿Qué hace esta app?
| Pestaña | Para qué sirve | ¿Usa Gemini? |
|---|---|---|
| 📁 **Cargar** | Se sube un CSV (o se usa un ejemplo) y la app muestra su perfil, las primeras filas y 6 revisiones de calidad. | No |
| 📊 **Analizar** | Gemini propone de 3 a 5 gráficos para una pregunta; la app los hace, calcula las cifras y entrega el código. Después Gemini interpreta las cifras y la app verifica sus números. | Sí, 2 consultas por análisis |
| 📈 **Explorar** | Gráficos a mano, con su código de Python para repetirlos en Colab. | No |
| 🤖 **Modelado** | Entrena Regresión Lineal y Random Forest, compara RMSE, MAE y R², y diagnostica errores por categoría. | No |
| 💬 **Preguntar** | Conversa con el analista sobre los datos: hasta 10 preguntas por archivo. | Sí |

**Regla de la app:** Gemini propone e interpreta; pandas calcula y las reglas fijas comprueban.
**Gemini nunca recibe las filas del archivo**, solo el perfil de las columnas y las cifras calculadas."""


def estado_cuota():
    return f"**Cuota de hoy:** quedan {gc.consultas_restantes()} de {gc.LIMITE_DIARIO} consultas."


def probar_conexion():
    """Hace una consulta corta a Gemini para verificar la clave y el modelo."""
    try:
        r = gc.preguntar("Responde en una sola frase: ¿qué hace un analista de datos?")
        return "✅ Conexión correcta. Gemini respondió:\n" + r.text, estado_cuota()
    except Exception as e:
        return f"❌ No fue posible conectar con Gemini: {e}", estado_cuota()


with gr.Blocks(title="Analista de datos CSV") as demo:
    gr.Markdown("# 📊 Analista de datos CSV\n"
                "Computación en la Nube · Facultad de Estadística, Universidad Santo Tomás")
    datos = gr.State(None)       # archivo cargado por esta persona, su análisis y su chat

    with gr.Tabs():
        with gr.Tab("Inicio"):
            gr.Markdown(INICIO)
            cuota = gr.Markdown(estado_cuota())
            boton_prueba = gr.Button("Probar conexión con Gemini", variant="primary")
            salida_prueba = gr.Textbox(label="Resultado de la prueba", lines=3)
            boton_prueba.click(probar_conexion, outputs=[salida_prueba, cuota])
        analista.pestanas(datos)

    gr.Markdown("⚠️ No suba archivos con datos personales o confidenciales: aunque la app solo envía el perfil, "
                "en la capa gratuita de Gemini Google puede usar las consultas para mejorar sus productos.")
    demo.load(estado_cuota, outputs=cuota)      # actualiza la cuota al abrir la página


if __name__ == "__main__":
    # Render asigna el puerto en la variable PORT; en el computador se usa 7860.
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", "7860")))
