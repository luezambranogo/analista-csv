"""
Gráficos del Analista de datos CSV: la app los hace con pandas y Matplotlib, no Gemini.

Cada función devuelve dos cosas:
- la ruta de un PNG con el gráfico;
- el código de Python que hace el mismo gráfico, para copiarlo en Colab con
  df = pd.read_csv("archivo.csv") y repetir el análisis sin la app.
"""
import os
import tempfile

import matplotlib
matplotlib.use("Agg")                 # dibuja sin pantalla (servidor)
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from reglas import frecuencia, numero

# Paleta categórica validada para daltonismo, siempre en este orden (el color sigue al grupo, no al puesto)
COLORES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
PRINCIPAL = COLORES[0]
TEXTO, TEXTO_SUAVE, REJILLA = "#191919", "#666666", "#e5e5e5"
DIVERGENTE = LinearSegmentedColormap.from_list("div", ["#f47230", "#efefef", "#257de0"])   # −1 · 0 · +1
MAX_CATEGORIAS = 12
MAX_PUNTOS = 3000

INICIO_CODIGO = ('import pandas as pd\nimport matplotlib.pyplot as plt\n\n'
                 'df = pd.read_csv("mis_datos.csv")   # cambiar por el nombre del archivo\n')


def _lienzo(titulo, ancho=7.5, alto=4.2):
    """Figura con estilo sobrio: rejilla suave, sin bordes arriba ni a la derecha."""
    fig, ax = plt.subplots(figsize=(ancho, alto))
    ax.set_title(titulo, loc="left", fontsize=12, color=TEXTO, pad=10)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_color("#bbbbbb")
    ax.tick_params(colors=TEXTO_SUAVE, labelsize=9)
    ax.grid(color=REJILLA, linewidth=0.8)
    ax.set_axisbelow(True)
    return fig, ax


def _guardar(fig):
    archivo = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    fig.savefig(archivo.name, dpi=150, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    return archivo.name


def _fechas(serie):
    return pd.to_datetime(serie, errors="coerce", format="mixed")


def _principales(serie, n=MAX_CATEGORIAS):
    """Las n categorías más frecuentes (para no dibujar cientos de barras)."""
    return list(serie.value_counts().head(n).index)


# ---------- Un gráfico por tipo ----------

def histograma(tabla, x):
    s = tabla[x].dropna()
    fig, ax = _lienzo(f"Distribución de {x}")
    ax.hist(s, bins=30, color=PRINCIPAL, edgecolor="white", linewidth=1)
    ax.axvline(s.median(), color=TEXTO, linestyle="--", linewidth=1.5)
    ax.annotate(f"mediana {numero(s.median())}", (s.median(), ax.get_ylim()[1] * 0.95), xytext=(6, 0),
                textcoords="offset points", color=TEXTO, fontsize=9, va="top")
    ax.set_xlabel(x, color=TEXTO_SUAVE)
    ax.set_ylabel("Número de filas", color=TEXTO_SUAVE)
    codigo = (f'df["{x}"].plot.hist(bins=30, edgecolor="white")\n'
              f'plt.axvline(df["{x}"].median(), color="black", linestyle="--")   # mediana\n'
              f'plt.title("Distribución de {x}")\nplt.xlabel("{x}")\nplt.show()')
    return _guardar(fig), codigo


def caja(tabla, x, grupo=None):
    if grupo:
        nombres = _principales(tabla[grupo])
        datos = [tabla.loc[tabla[grupo] == k, x].dropna() for k in nombres]
        titulo = f"{x} por {grupo}"
    else:
        nombres, datos, titulo = [x], [tabla[x].dropna()], f"Distribución de {x}"
    fig, ax = _lienzo(titulo)
    ax.boxplot(datos, tick_labels=[str(k) for k in nombres], patch_artist=True, widths=0.5,
               boxprops={"facecolor": "#cce3fd", "edgecolor": PRINCIPAL},
               medianprops={"color": TEXTO, "linewidth": 2}, whiskerprops={"color": PRINCIPAL},
               capprops={"color": PRINCIPAL}, flierprops={"marker": "o", "markersize": 3, "alpha": 0.4})
    ax.set_ylabel(x, color=TEXTO_SUAVE)
    ax.tick_params(axis="x", rotation=20 if len(nombres) > 4 else 0)
    if grupo:
        codigo = (f'df.boxplot(column="{x}", by="{grupo}", grid=False)\n'
                  f'plt.suptitle("")\nplt.title("{x} por {grupo}")\nplt.show()')
    else:
        codigo = f'df.boxplot(column="{x}", grid=False)\nplt.title("Distribución de {x}")\nplt.show()'
    return _guardar(fig), codigo


def barras(tabla, x, y=None):
    if y:
        valores = tabla.groupby(x)[y].mean().sort_values().tail(MAX_CATEGORIAS)
        titulo, eje = f"Promedio de {y} por {x}", f"Promedio de {y}"
        codigo = (f'df.groupby("{x}")["{y}"].mean().sort_values().plot.barh()\n'
                  f'plt.title("Promedio de {y} por {x}")\nplt.show()')
    else:
        valores = tabla[x].value_counts().head(MAX_CATEGORIAS).sort_values()
        titulo, eje = f"Filas por {x}", "Número de filas"
        codigo = f'df["{x}"].value_counts().sort_values().plot.barh()\nplt.title("Filas por {x}")\nplt.show()'
    fig, ax = _lienzo(titulo, alto=max(2.6, 0.45 * len(valores) + 1.2))
    barras_ = ax.barh([str(k) for k in valores.index], valores.values, color=PRINCIPAL, height=0.6)
    ax.bar_label(barras_, labels=[numero(v) for v in valores.values],
                 padding=4, fontsize=9, color=TEXTO)
    ax.set_xlabel(eje, color=TEXTO_SUAVE)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(right=ax.get_xlim()[1] * 1.12)          # espacio para las cifras
    return _guardar(fig), codigo


def dispersion(tabla, x, y, grupo=None):
    datos = tabla[[c for c in (x, y, grupo) if c]].dropna()
    if len(datos) > MAX_PUNTOS:
        datos = datos.sample(MAX_PUNTOS, random_state=0)
    fig, ax = _lienzo(f"{y} según {x}")
    if grupo:
        for color, k in zip(COLORES, _principales(datos[grupo], len(COLORES))):
            parte = datos[datos[grupo] == k]
            ax.scatter(parte[x], parte[y], s=14, alpha=0.6, color=color, label=str(k), edgecolors="none")
        ax.legend(title=grupo, fontsize=8, title_fontsize=9, frameon=False, loc="best")
        codigo = (f'for nombre, parte in df.groupby("{grupo}"):\n'
                  f'    plt.scatter(parte["{x}"], parte["{y}"], s=10, alpha=0.6, label=nombre)\n'
                  f'plt.legend(title="{grupo}")\n')
    else:
        ax.scatter(datos[x], datos[y], s=14, alpha=0.5, color=PRINCIPAL, edgecolors="none")
        codigo = f'plt.scatter(df["{x}"], df["{y}"], s=10, alpha=0.5)\n'
    ax.set_xlabel(x, color=TEXTO_SUAVE)
    ax.set_ylabel(y, color=TEXTO_SUAVE)
    codigo += f'plt.xlabel("{x}")\nplt.ylabel("{y}")\nplt.title("{y} según {x}")\nplt.show()'
    return _guardar(fig), codigo

def grafico_modelado(resultado, objetivo):
    """Genera un panel doble: importancia de variables y diagnóstico de error (real vs predicho o error por franja)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=130)

    # Panel 1: Importancia de variables (Random Forest)
    imp = resultado["importancias"]
    nombres = list(imp.keys())[::-1]
    valores = [imp[k] for k in nombres]
    ax1.barh(nombres, valores, color=COLORES[0])
    ax1.set_title("Importancia de variables (Random Forest)", fontsize=10, fontweight="bold")
    ax1.set_xlabel("Importancia relativa")
    ax1.grid(axis="x", alpha=0.25)

    # Panel 2: Error promedio por franja/categoría o Real vs. Predicho
    err_grp = resultado["error_grupo"]
    if err_grp is not None and not err_grp.empty:
        etiquetas = [str(x)[:18] for x in err_grp.index][::-1]
        vals_err = list(err_grp.values)[::-1]
        ax2.barh(etiquetas, vals_err, color=COLORES[1])
        ax2.set_title(f"Error absoluto promedio (MAE) por {resultado['col_diagnostico']}", fontsize=10, fontweight="bold")
        ax2.set_xlabel(f"MAE ({objetivo})")
        ax2.grid(axis="x", alpha=0.25)
    else:
        y_real = resultado["y_real"]
        y_pred = resultado["y_pred_rf"]
        ax2.scatter(y_real, y_pred, alpha=0.35, s=14, color=COLORES[1])
        lim_min = min(y_real.min(), y_pred.min())
        lim_max = max(y_real.max(), y_pred.max())
        ax2.plot([lim_min, lim_max], [lim_min, lim_max], "--", color="#444444", linewidth=1.2)
        ax2.set_title(f"Real vs. Predicho — Random Forest ({objetivo})", fontsize=10, fontweight="bold")
        ax2.set_xlabel("Valor real")
        ax2.set_ylabel("Predicción RF")
        ax2.grid(alpha=0.25)

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    ruta = os.path.join(tempfile.mkdtemp(), "diagnostico_modelo.png")
    fig.savefig(ruta, bbox_inches="tight")
    plt.close(fig)
    return ruta

def linea(tabla, x, y, grupo=None):
    regla, unidad = frecuencia(tabla[x])
    datos = tabla.assign(_periodo=_fechas(tabla[x]).dt.floor(regla))
    fig, ax = _lienzo(f"Promedio de {y} por {unidad}")
    if grupo:
        for color, k in zip(COLORES, _principales(datos[grupo], len(COLORES))):
            serie = datos[datos[grupo] == k].groupby("_periodo")[y].mean()
            ax.plot(serie.index, serie.values, color=color, linewidth=2, label=str(k))
        ax.legend(title=grupo, fontsize=8, title_fontsize=9, frameon=False)
        agrupar = f'["_periodo", "{grupo}"])["{y}"].mean().unstack()'
    else:
        serie = datos.groupby("_periodo")[y].mean()
        ax.plot(serie.index, serie.values, color=PRINCIPAL, linewidth=2)
        agrupar = f'"_periodo")["{y}"].mean()'
    ax.set_ylabel(f"Promedio de {y}", color=TEXTO_SUAVE)
    fig.autofmt_xdate()
    codigo = (f'df["_periodo"] = pd.to_datetime(df["{x}"], format="mixed").dt.floor("{regla}")   # {unidad}\n'
              f'df.groupby({agrupar}.plot()\n'
              f'plt.title("Promedio de {y} por {unidad}")\nplt.show()')
    return _guardar(fig), codigo


def correlacion(tabla, numericas):
    matriz = tabla[numericas].corr()
    n = len(numericas)
    fig, ax = _lienzo("Correlación entre columnas numéricas", ancho=max(4.5, 0.9 * n + 2.5), alto=max(3.6, 0.8 * n + 1.6))
    ax.grid(False)
    imagen = ax.imshow(matriz, cmap=DIVERGENTE, vmin=-1, vmax=1)
    ax.set_xticks(range(n), numericas, rotation=35, ha="right")
    ax.set_yticks(range(n), numericas)
    for i in range(n):
        for j in range(n):
            valor = matriz.iloc[i, j]
            if pd.notna(valor):
                ax.text(j, i, f"{valor:.2f}", ha="center", va="center", fontsize=9, color=TEXTO)
    fig.colorbar(imagen, ax=ax, shrink=0.8)
    columnas = ", ".join(f'"{c}"' for c in numericas)
    codigo = (f'matriz = df[[{columnas}]].corr()\nprint(matriz.round(2))\n'
              'plt.imshow(matriz, cmap="RdBu", vmin=-1, vmax=1)\n'
              'plt.xticks(range(len(matriz)), matriz.columns, rotation=35, ha="right")\n'
              'plt.yticks(range(len(matriz)), matriz.columns)\nplt.colorbar()\nplt.show()')
    return _guardar(fig), codigo


def graficar(tabla, g, numericas):
    """Hace el gráfico de un plan ya revisado. Devuelve (ruta del PNG, código de Python)."""
    t = g["tipo"]
    if t == "histograma":
        imagen, codigo = histograma(tabla, g["x"])
    elif t == "caja":
        imagen, codigo = caja(tabla, g["x"], g["grupo"])
    elif t == "barras":
        imagen, codigo = barras(tabla, g["x"], g["y"])
    elif t == "dispersion":
        imagen, codigo = dispersion(tabla, g["x"], g["y"], g["grupo"])
    elif t == "linea":
        imagen, codigo = linea(tabla, g["x"], g["y"], g["grupo"])
    else:
        imagen, codigo = correlacion(tabla, numericas)
    return imagen, INICIO_CODIGO + codigo


def grafico_calidad(revision):
    """Barra de las 6 revisiones de calidad: verde si se cumple, gris si no (con ✓ y ✗, no solo color)."""
    fig, ax = plt.subplots(figsize=(7.5, 0.5 * len(revision) + 0.8))
    for i, r in enumerate(revision):
        ax.barh(i, 1, color="#0aac23" if r["cumple"] else "#dddddd", height=0.7)
        ax.text(0.02, i, ("✓  " if r["cumple"] else "✗  ") + r["revision"], va="center", fontsize=9,
                color="white" if r["cumple"] else TEXTO)
    ax.set_xlim(0, 1)
    ax.set_ylim(len(revision) - 0.5, -0.5)
    ax.axis("off")
    cumplidas = sum(r["cumple"] for r in revision)
    ax.set_title(f"Calidad de los datos: {cumplidas} de {len(revision)} revisiones", loc="left", fontsize=12, color=TEXTO)
    return _guardar(fig)
