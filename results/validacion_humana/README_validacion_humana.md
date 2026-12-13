# Validación humana de la clasificación emocional

Estudio de anotación humana con el que se contrasta la clasificación de RoBERTuito (`pysentimiento/robertuito-emotion-analysis`) con la emoción que perciben lectores reales. Sus resultados son los de la Tabla 7.29 y las Figuras 7.21 y 7.22 de la tesis (apartado 7.6.2).

## Diseño

- **Muestra.** 150 titulares extraídos con semilla fija (42) de una muestra de 5.000 titulares ya clasificados con RoBERTuito (`balanced_sample_5000_emotions.csv`, no incluida). El script reserva 90 titulares neutrales y reparte los 60 restantes entre las seis emociones según su peso en esa muestra.
- **Anotadores.** Dos anotadores de perfil generacional distinto, que trabajaron a ciegas, sin acceso a las salidas del modelo.
  - A1, mujer de 36 años, generación millennial (`Anotacion_Humana_v2_A1_Millenial.xlsx`).
  - A2, varón de 21 años, generación Z (`Anotacion_Humana_v2_A2_Gen Z.xlsx`).
- **Tarea por titular.** Elegir una emoción dominante entre siete categorías y valorar de 0 a 4 la intensidad de las cuatro emociones principales (ira, miedo, alegría y tristeza). Las instrucciones que recibieron los anotadores están en la hoja "Instrucciones" de cada Excel.
- La columna "Año" de los Excel y la columna `anio` de la clave corresponden al año de la consulta a Google News.

## Archivos

| Archivo | Contenido |
|---|---|
| `Anotacion_Humana_v2_A1_Millenial.xlsx` | Anotaciones de A1 |
| `Anotacion_Humana_v2_A2_Gen Z.xlsx` | Anotaciones de A2 |
| `_answer_key_v2.csv` | Clave oculta a los anotadores: titular, categoría, año, emoción dominante y las siete probabilidades de RoBERTuito |
| `_build_validation_sample_v2.py` | Extrae la muestra, genera la clave y las plantillas de anotación |
| `_score_validation_v2.py` | Calcula las métricas de concordancia |
| `resultados_validacion_v2.json` | Métricas calculadas |

## Reproducción

```bash
cd results/validacion_humana
python _score_validation_v2.py   # regenera resultados_validacion_v2.json
```

Solo requiere `numpy`, `pandas` y `openpyxl`. La κ de Cohen, el AC1 de Gwet, el PABAK y la ρ de Spearman están programados en el propio script. `scripts/analisis/calc.py` repite el cálculo, añade el subconjunto de consenso y guarda el resultado en `results/calc_results_v3.json` (clave `human`).

## Resultados (Tabla 7.29 de la tesis)

| Comparación | n | Exactitud | κ de Cohen | AC1 de Gwet | PABAK | ρ de intensidad |
|---|---:|---:|---:|---:|---:|---:|
| Anotador 1 y modelo | 150 | 0,600 | 0,269 | 0,560 | 0,533 | 0,171 |
| Anotador 2 y modelo | 150 | 0,480 | 0,170 | 0,420 | 0,393 | 0,272 |
| Entre anotadores | 150 | 0,613 | 0,348 | 0,572 | 0,549 | 0,187 |
| Consenso y modelo | 92 | 0,641 | 0,291 | 0,609 | 0,582 | 0,291 |

El consenso reúne los 92 titulares en los que los dos anotadores coinciden en la emoción dominante. Como el corpus está dominado por titulares neutrales, se da el AC1 de Gwet, que es robusto a una prevalencia alta, junto a la κ de Cohen.
