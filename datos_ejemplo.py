"""
Datos de ejemplo y catálogo de gráficos del Analista de datos CSV (todo fijo, no gasta cuota).

- EJEMPLOS: tres conjuntos de datos simulados que se generan con una semilla fija, así cada
  estudiante obtiene exactamente los mismos números. Traen errores a propósito para practicar
  la revisión de calidad (nulos, duplicados, valores imposibles y una columna con correos).
- TIPOS_GRAFICO: los gráficos que sabe hacer la app y qué columnas necesita cada uno.
- PREGUNTAS_EJEMPLO: preguntas de análisis para probar la pestaña Analizar.
"""
import numpy as np
import pandas as pd

SEMILLA = 2026


def viajes_taxi(n=2000):
    """Viajes en taxi simulados: la tarifa depende de la distancia y la duración."""
    azar = np.random.default_rng(SEMILLA)
    inicio = pd.Timestamp("2026-09-01")
    fecha = inicio + pd.to_timedelta(azar.integers(0, 30 * 24 * 60, n), unit="min")
    distancia = np.round(azar.gamma(2.2, 2.4, n), 2)
    duracion = np.round(distancia * 3.1 + azar.normal(6, 3, n).clip(1), 1)
    pago = azar.choice(["Efectivo", "Tarjeta", "App"], n, p=[0.45, 0.35, 0.20])
    zona = azar.choice(["Chapinero", "Usaquén", "Suba", "Kennedy", "Teusaquillo"], n)
    tarifa = np.round(4200 + 1650 * distancia + 280 * duracion + azar.normal(0, 900, n), -1)
    propina = np.where(pago == "Efectivo", 0, np.round(tarifa * azar.uniform(0, 0.12, n), -1))
    df = pd.DataFrame({"fecha_hora": fecha.strftime("%Y-%m-%d %H:%M"), "zona_origen": zona,
                       "distancia_km": distancia, "duracion_min": duracion,
                       "pasajeros": azar.integers(1, 5, n), "forma_pago": pago,
                       "tarifa": tarifa, "propina": propina})
    df.loc[azar.choice(n, 60, replace=False), "propina"] = np.nan        # propinas sin registrar
    df.loc[azar.choice(n, 4, replace=False), "distancia_km"] = 250.0     # errores de digitación
    return df.sort_values("fecha_hora").reset_index(drop=True)


def ventas_tienda(n=1200):
    """Ventas simuladas de una tienda: trae duplicados, una columna constante y correos."""
    azar = np.random.default_rng(SEMILLA + 1)
    fecha = pd.Timestamp("2026-01-01") + pd.to_timedelta(azar.integers(0, 300, n), unit="D")
    categoria = azar.choice(["Hogar", "Tecnología", "Ropa", "Alimentos"], n, p=[0.25, 0.2, 0.3, 0.25])
    base = {"Hogar": 85000, "Tecnología": 420000, "Ropa": 95000, "Alimentos": 28000}
    precio = np.round([base[c] * azar.uniform(0.6, 1.4) for c in categoria], -2)
    unidades = azar.integers(1, 6, n)
    descuento = azar.choice([0, 0.05, 0.10, 0.20], n, p=[0.55, 0.2, 0.15, 0.1])
    df = pd.DataFrame({"fecha": fecha.strftime("%Y-%m-%d"),
                       "ciudad": azar.choice(["Bogotá", "Medellín", "Cali", "Barranquilla"], n),
                       "canal": azar.choice(["Tienda física", "Sitio web"], n, p=[0.6, 0.4]),
                       "categoria": categoria, "unidades": unidades, "precio_unitario": precio,
                       "descuento": descuento,
                       "total": np.round(unidades * precio * (1 - descuento), -2),
                       "pais": "Colombia",
                       "correo_cliente": [f"cliente{k}@ejemplo.com" for k in azar.integers(100, 999, n)]})
    df = pd.concat([df, df.iloc[:8]], ignore_index=True)                  # 8 filas repetidas
    return df


def sensores_cultivo(n=1440):
    """Lecturas cada 10 minutos de tres cultivos: con huecos y lecturas imposibles (999)."""
    azar = np.random.default_rng(SEMILLA + 2)
    momento = pd.date_range("2026-10-01", periods=n // 3, freq="10min")
    filas = []
    for cultivo, base in [("Papa", 62), ("Fresa", 55), ("Café", 70)]:
        hora = momento.hour + momento.minute / 60
        temperatura = 14 + 7 * np.sin((hora - 9) / 24 * 2 * np.pi) + azar.normal(0, 0.8, len(momento))
        humedad = base - 0.9 * (temperatura - 14) - np.linspace(0, 12, len(momento)) + azar.normal(0, 2, len(momento))
        filas.append(pd.DataFrame({"momento": momento.strftime("%Y-%m-%d %H:%M"), "cultivo": cultivo,
                                   "temperatura_c": np.round(temperatura, 1), "humedad_pct": np.round(humedad, 1)}))
    df = pd.concat(filas, ignore_index=True)
    df.loc[azar.choice(len(df), 40, replace=False), "humedad_pct"] = np.nan   # el sensor no envió dato
    df.loc[azar.choice(len(df), 5, replace=False), "temperatura_c"] = 999.0   # lectura imposible
    return df


EJEMPLOS = {
    "Viajes en taxi (simulados)": (viajes_taxi, "2.000 viajes de un mes en Bogotá: distancia, duración, tarifa y propina."),
    "Ventas de una tienda (simuladas)": (ventas_tienda, "1.208 ventas con ciudad, canal, categoría y total. Trae errores para revisar."),
    "Sensores de cultivos (simulados)": (sensores_cultivo, "1.440 lecturas de humedad y temperatura de tres cultivos."),
}

# Tipo de gráfico: (para qué sirve, qué columnas necesita)
TIPOS_GRAFICO = {
    "histograma": ("Ver cómo se reparten los valores de una columna numérica", "x numérica"),
    "caja": ("Comparar la distribución de una columna numérica, sola o por grupos", "x numérica; grupo categórica opcional"),
    "barras": ("Contar categorías o promediar un número por categoría", "x categórica; y numérica opcional"),
    "dispersion": ("Ver la relación entre dos columnas numéricas", "x numérica; y numérica; grupo categórica opcional"),
    "linea": ("Ver cómo cambia un número en el tiempo (promedio por hora o por día)", "x fecha; y numérica; grupo categórica opcional"),
    "correlacion": ("Ver qué columnas numéricas se mueven juntas", "sin columnas: usa todas las numéricas"),
}

NOMBRES_GRAFICO = {"histograma": "Histograma", "caja": "Diagrama de caja", "barras": "Barras",
                   "dispersion": "Dispersión", "linea": "Línea en el tiempo", "correlacion": "Correlación"}

PREGUNTAS_EJEMPLO = {
    "Taxi: ¿qué explica la tarifa?": "¿Qué variables explican mejor la tarifa de un viaje y cómo cambia la propina según la forma de pago?",
    "Ventas: ¿dónde se vende más?": "¿Qué ciudades, canales y categorías generan más ventas totales, y cómo afectan los descuentos?",
    "Sensores: ¿se secan los cultivos?": "¿Cómo cambian la humedad y la temperatura durante el día y cuál cultivo pierde más humedad?",
}
