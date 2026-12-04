"""
Formularios (esquemas JSON) que Gemini debe llenar en el Analista de datos CSV.

Con un esquema, Gemini no responde texto libre sino un JSON con estos campos exactos.
Así la app puede revisar el plan con reglas fijas, hacer ella misma los gráficos y
comparar las cifras que escribe Gemini con las que calculó pandas.
"""
from pydantic import BaseModel, Field


class Grafico(BaseModel):
    tipo: str = Field(description="Un tipo exacto: histograma, caja, barras, dispersion, linea o correlacion")
    x: str = Field(description="Nombre exacto de una columna, o vacío si el tipo es correlacion")
    y: str = Field(description="Nombre exacto de otra columna, o vacío si el tipo no la necesita")
    grupo: str = Field(description="Columna categórica para separar por colores o grupos, o vacío")
    por_que: str = Field(description="Qué se espera ver en este gráfico, en una frase")


class PlanAnalisis(BaseModel):
    pregunta_principal: str = Field(description="La pregunta que guía el análisis, en una frase")
    graficos: list[Grafico] = Field(description="De 3 a 5 gráficos que respondan la pregunta")
    preguntas_adicionales: list[str] = Field(description="De 2 a 3 preguntas que se podrían estudiar después")


class Hallazgo(BaseModel):
    titulo: str = Field(description="El hallazgo en una frase corta")
    evidencia: str = Field(description="Qué cifra o gráfico lo muestra, con los números del resumen entregado")
    cautela: str = Field(description="Por qué hay que tener cuidado con este hallazgo, en una frase")


class Hallazgos(BaseModel):
    hallazgos: list[Hallazgo] = Field(description="De 3 a 5 hallazgos, del más importante al menos importante")
    limitaciones: list[str] = Field(description="De 2 a 3 limitaciones de los datos o del análisis")
    siguientes_pasos: list[str] = Field(description="De 2 a 3 análisis que convendría hacer después")
