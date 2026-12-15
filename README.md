# Análisis del sentimiento en medios digitales españoles y su influencia en el comportamiento del consumidor (2014-2024)

Tesis doctoral de Jorge José Zamora Cánovas. Universidad Politécnica de Cartagena (UPCT). Directora: Soledad María Martínez María-Dolores.

> **Reproducibilidad.** Todos los resultados que pueden repetirse con los datos publicados se reproducen con dos órdenes: `pip install -r requirements.txt` y `python reproducir.py`. El programa descarga los datos, ejecuta los scripts y compara cada resultado con el publicado. Véase [Reproducir los resultados](#reproducir-los-resultados).

## Descripción

Este repositorio reúne los datos, el código, los resultados, las figuras y las tablas de la tesis. La investigación estudia cómo el tono emocional de los titulares de la prensa digital española se relaciona con la inflación y con otros indicadores del comportamiento del consumidor entre 2014 y 2024. Su contenido se resume en la Tabla B.2 del Anexo B de la tesis.

**Corpus de análisis:** 309.294 titulares de 1.572 medios de comunicación españoles, publicados entre enero de 2014 y diciembre de 2024 (132 meses) y recopilados con el servicio RSS de búsqueda de Google News.

## Reproducir los resultados

Con Python 3.12 o posterior:

```bash
git clone https://github.com/joorjozc/analisis-emociones-economicas.git
cd analisis-emociones-economicas
pip install -r requirements.txt
python reproducir.py
```

`reproducir.py` descarga de la Release «Datos-tesis» los dos archivos que necesita (el corpus y la extracción en bruto, unos 500 MB) y comprueba su huella sha256. Después monta en la carpeta `reproduccion/` la estructura de carpetas del equipo original, ejecuta los scripts y compara cada resultado con el publicado. Tarda unos cinco minutos y deja el resumen en `reproduccion/informe_reproduccion.md`. Los scripts de `scripts/` no se modifican, porque se publican tal como se ejecutaron (Anexo B): `reproducir.py` trabaja con copias en las que solo cambia la ruta de la carpeta. Dos scripts se escribieron después, para que todo pueda repetirse con los datos publicados: `regenerar_intermedios.py`, que genera los archivos intermedios de la construcción del corpus, y `figuras_tesis.py`, que vuelve a dibujar las figuras de los Capítulos 7 y 8 con el diseño de la versión final, porque los scripts de trabajo con los que se dibujaron no se conservaron. `reproducir.py` comprueba que cada figura tiene el mismo contenido y diseño que la publicada.

| Resultado | Scripts |
|---|---|
| Revisión del país de las fuentes (Tabla B.1) | `revision_medios.py` |
| Fechas y consultas de la extracción | `extraccion_check.py`, `extraccion_consultas.py` |
| Cifras de los Capítulos 7 y 8 y su comprobación a mano | `calc.py`, `calc_extra.py`, `verify.py` |
| Estabilidad del ARIMAX del IPI | `estabilidad_ipi.py` |
| Validación con los anotadores humanos (Tabla 8.29) | `_score_validation_v2.py` |
| Figuras 7.1, 7.2 y 8.1 a 8.31 | `figuras_tesis.py` |
| Figuras A.1 a A.21 | `refit.py` y `figuras_anexo_a.py` |

Los resultados coinciden con los publicados salvo en los modelos ARIMAX, cuya estimación depende del optimizador numérico (apartado 8.5.2 de la tesis). Pueden cambiar algunos coeficientes y valores ajustados, pero no los coeficientes que superan la corrección de Benjamini y Hochberg. El informe detalla las diferencias.

Se ejecutan aparte:

- la extracción en R, que consistió en 159.060 consultas a Google News cuyo resultado cambia con el tiempo;
- la clasificación con RoBERTuito, que requiere `pip install -r requirements-clasificacion.txt` y varias horas de cálculo;
- la validación con Gemma 3, que requiere Ollama y el modelo `gemma3:4b`;
- los scripts de la auditoría y la reconstrucción del corpus (`raw_audit.py`, `build_v3.py`, `sensibilidad_corpus.py`, `regimen_google.py`, `clasificar_omitidos.py`, `roberta_check.py` y `trunc_check.py`), que leen los tres archivos intermedios que genera `scripts/corpus/regenerar_intermedios.py` (véase «Archivos intermedios que se generan con los scripts»). Sus resultados están en `results/`.

Los valores de las tablas de la tesis están en `results/`.

## Cómo se construyó el corpus

1. **Extracción** (`scripts/extraccion/cod_tesis.R`; versión comentada del Anexo C en `cod_tesis_anexo.R`). Son 159.060 consultas a Google News, que combinan pares de sujeto y evento de seis categorías temáticas con los 132 meses del periodo. La exportación del 3 de diciembre de 2025 tiene 1.092.072 registros.
2. **Hoja de trabajo.** Los registros se pasaron a una hoja de cálculo, que conserva las primeras 1.048.575 filas (`scripts/corpus/raw_audit.py`).
3. **Revisión del país de las fuentes.** Se revisaron a mano las 1.870 fuentes con 50 titulares o más (`data/corpus/revision_medios.csv`, Tabla B.1 de la tesis). El corpus solo incluye medios de comunicación españoles.
4. **Clasificación emocional** con RoBERTuito (`pysentimiento/robertuito-emotion-analysis`, `scripts/clasificacion/full_emotion_analysis.py`). Cada titular recibe siete probabilidades: ira, miedo, alegría, tristeza, sorpresa, asco y otros. Los titulares de medios españoles incorporados tras la revisión se clasificaron con el mismo procedimiento (`scripts/clasificacion/clasificar_omitidos.py`, Anexo B.2). La reproducibilidad se comprobó con una muestra de 1.000 titulares (`roberta_check.py`, Anexo B.3).
5. **Construcción del corpus y de las series mensuales** (`scripts/corpus/build_v3.py`). Cada titular se data por su fecha de publicación. Las series emocionales se unen con el IPC y sus doce grupos ECOICOP, el ICM, el ICC, el IPI y las variables ficticias de la pandemia (marzo de 2020 a junio de 2021) y de la guerra de Ucrania (desde febrero de 2022).

## Resultados principales

| Hipótesis o pregunta | Resultado |
|---|---|
| H1. Tendencia de las emociones negativas | La ira sube un 76,5 % entre 2014 y 2024. La alegría (−24,7 %) y la tristeza (−22,9 %) bajan. |
| H2. Perfiles emocionales por categoría | Estables. La política concentra la ira, el medioambiente la tristeza y el miedo, el deporte la alegría y la economía es la más neutral. |
| H3. Relación entre las emociones y el IPC | Bidireccional. Las emociones anticipan el IPC (VAR(6), p < 0,001) y el IPC anticipa las emociones, sobre todo la tristeza y el miedo. La dirección de las emociones al IPC requiere seis rezagos y no se mantiene con el panel fijo de medios. |
| H4. Quiebres estructurales | Marzo de 2020 y febrero de 2022. El quiebre endógeno cae en diciembre de 2021. |
| P5. Composición de la colección (pregunta metodológica, sin hipótesis) | La composición no explica la subida de la ira, pero condiciona la relación con los precios. La ira sube con las cuatro definiciones del corpus y con el panel fijo de 236 medios, sobre todo por el cambio de tono dentro de cada medio. La revisión del país de las fuentes reduce su aumento del 105,5 % al 76,5 %. La dirección de las emociones al IPC no se mantiene con el panel fijo con cuatro o seis rezagos (`results/sensibilidad_corpus.json`). |

El cierre de Google News en España (2014-2022) no produce saltos de tono en las fechas de cierre ni de regreso (`results/regimen_google.json`).

## Estructura del repositorio

```
├── data/
│   ├── extraccion/                      # Salida de la extracción en R (apartado 7.2)
│   │   ├── noticias_completas_20251203.zip   # Exportación completa, 1.092.072 registros (CSV comprimido). En la Release «Datos-tesis»
│   │   ├── Dataset.xlsx                 # Hoja de trabajo (1.048.575 filas). En la Release «Datos-tesis»
│   │   ├── rds/                         # Bloques de descarga por categoría y año que se conservan (33)
│   │   └── lexico_afinn.csv             # Léxico AFINN en español que usa el script de R
│   ├── clasificacion/                   # Clasificación con RoBERTuito (apartado 7.4)
│   │   ├── dataset_limpio.parquet       # Entrada de la clasificación: 253.886 titulares asignados a España. En la Release «Datos-tesis»
│   │   ├── omitidos_clasificados.parquet     # Titulares de fuentes españolas incorporados tras la revisión, clasificados
│   │   └── bloques_incorporados/        # Bloques intermedios de esa clasificación
│   ├── corpus/                          # Apartados 7.2.6 y 7.3 y Anexo B.1
│   │   ├── dataset_emociones_v3.parquet # Corpus de análisis: 309.294 titulares con su enlace y sus siete probabilidades. En la Release «Datos-tesis»
│   │   ├── revision_medios.csv          # Revisión del país de las 1.870 fuentes (Tabla B.1)
│   │   └── lista_*.txt                  # Listas de fuentes de la revisión
│   └── series/                          # Apartado 7.5
│       ├── econometric_dataset_global_v3.csv       # 132 meses: emociones e indicadores económicos
│       ├── econometric_dataset_by_category_v3.csv  # 6 categorías × 132 meses
│       ├── econometric_dataset_global.csv          # Series de partida de las que build_v3.py toma los indicadores
│       ├── econometric_dataset_by_category.csv     # Ídem, por categoría
│       └── Modelo_reg.xlsx              # Indicadores mensuales del INE y del CIS y variables ficticias
├── scripts/
│   ├── extraccion/                      # cod_tesis.R y cod_tesis_anexo.R (Anexo C)
│   ├── clasificacion/                   # full_emotion_analysis.py, clasificar_omitidos.py,
│   │                                    #   roberta_check.py, trunc_check.py
│   ├── corpus/                          # raw_audit.py, extraccion_check.py, extraccion_consultas.py,
│   │                                    #   revision_medios.py, build_v3.py, regenerar_intermedios.py
│   ├── analisis/                        # calc.py, calc_extra.py, verify.py, sensibilidad_corpus.py,
│   │                                    #   regimen_google.py, r5_common.py, estabilidad_ipi.py
│   ├── validacion/                      # full_llama3_validation.py (Gemma 3 vía Ollama)
│   └── figuras/                         # figuras_tesis.py (Capítulos 7 y 8) y anexo_a/
│                                        #   (refit.py y figuras_anexo_a.py)
├── results/
│   ├── calc_results_v3.json             # Cifras de los capítulos 7 y 8
│   ├── calc_extra_v3.json, verify_v3.json
│   ├── sensibilidad_corpus.json         # Robustez a la definición del corpus
│   ├── regimen_google.json              # Tono con Google News abierto o cerrado en España
│   ├── estabilidad_ipi.json             # ARIMAX del IPI con cinco métodos de optimización
│   ├── roberta_check.json               # Reproducibilidad de la clasificación
│   ├── raw_audit.json, trunc.json, extraccion*.json
│   ├── logs/
│   ├── validacion_gemma/                # Gemma 3 sobre 2.000 titulares: resultados por titular y resumen
│   └── validacion_humana/               # Anotación a ciegas de 150 titulares por dos anotadores (ver su README)
├── figures/                             # Figuras 7.1-7.2 y 8.1-8.31 y anexo_a/ (Figuras A.1-A.21)
├── tables/                              # Tablas 7.1-7.10 y 8.1-8.30
├── explorar_datos.ipynb                 # Cuaderno para explorar los datos (Google Colab o Jupyter)
├── reproducir.py                        # Repite los resultados y los compara con los publicados
├── requirements.txt                     # Bibliotecas del análisis
└── requirements-clasificacion.txt       # Bibliotecas adicionales para clasificar con RoBERTuito
```

Las figuras y tablas de los Capítulos 7 y 8 son las mismas imágenes que figuran en el documento maquetado; solo se incluyen las que aparecen en la tesis. Los nombres de archivo conservan la numeración de trabajo; en la versión final de la tesis cada capítulo sube un número (p. ej., `figura_6_01_linea_temporal_estudio_2014_2024_periodo.png` = Figura 7.1; `tabla_7_11_diagnostico_arimax_global.png` = Tabla 8.11). Las del Anexo A conservan su numeración (A.1 a A.21).

## Uso de los datos

Los datos pueden usarse sin repetir el procedimiento completo. Desde Python o R se leen con los enlaces directos de abajo. Con un asistente de inteligencia artificial que lea enlaces o repositorios de GitHub, basta con darle la dirección del repositorio o el enlace del archivo y pedirle el análisis. Las series mensuales son el punto de entrada más sencillo.

### Explorar los datos sin instalar nada

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/joorjozc/analisis-emociones-economicas/blob/main/explorar_datos.ipynb)

El cuaderno [`explorar_datos.ipynb`](explorar_datos.ipynb) es un punto de partida para futuras investigaciones con el corpus. Se abre en Google Colab con el botón de arriba (o con Jupyter, desde la carpeta del repositorio), descarga el corpus de la Release y comprueba que coincide con las series publicadas. Ofrece funciones sencillas para:

- ver titulares con su medio, su categoría y su emoción dominante;
- calcular la serie mensual de una emoción, filtrada por categoría, medio, palabra del titular o fechas, con todos los medios o solo con el panel fijo de 236 medios;
- comparar una emoción con el IPC, el ICM, el ICC o el IPI;
- buscar titulares por palabra y seguir su tono año a año.

Es una herramienta de exploración: los contrastes de la tesis se repiten con `reproducir.py`.

| Archivo | Contenido | Formato |
|---|---|---|
| `data/series/econometric_dataset_global_v3.csv` | Una fila por mes (132, de enero de 2014 a diciembre de 2024; `Fecha` es el primer día del mes). Media mensual de las siete probabilidades (`Ira`, `Miedo`, `Alegría`, `Tristeza`, `Sorpresa`, `Asco`, `Otros`), `n_titulares`, `Negatividad`, IPC general y sus doce grupos ECOICOP, `ICM`, `ICC`, `IPI` y las variables ficticias `D_COVID` y `D_UCRANIA`. | CSV, 59 KB |
| `data/series/econometric_dataset_by_category_v3.csv` | Las mismas series por categoría temática (6 × 132 filas, columna `categoria`). | CSV, 235 KB |
| `results/calc_results_v3.json` | Cifras de los Capítulos 7 y 8. | JSON, 69 KB |
| `data/corpus/dataset_emociones_v3.parquet` | Un titular por fila (309.294): `item_title`, `item_link`, `Medio`, `categoria`, `anio`, `mes_pub`, las siete probabilidades (`anger`, `fear`, `joy`, `sadness`, `surprise`, `disgust`, `others`) y `dominant_emotion`. | Parquet, 163 MB (Release «Datos-tesis») |
| `data/extraccion/noticias_completas_20251203.zip` | Exportación completa de la extracción (1.092.072 registros). | CSV comprimido, 359 MB (Release «Datos-tesis») |

En el corpus las emociones llevan su nombre en inglés y en las series, en español (`anger` = `Ira`, `fear` = `Miedo`, `joy` = `Alegría`, `sadness` = `Tristeza`, `surprise` = `Sorpresa`, `disgust` = `Asco`, `others` = `Otros`). El ICC tiene dato en 125 de los 132 meses. Los CSV están en UTF-8 con BOM.

**Enlaces directos.** Los archivos del repositorio se descargan desde `raw.githubusercontent.com`. Los cuatro archivos de más de 100 MB (`dataset_emociones_v3.parquet`, `dataset_limpio.parquet`, `noticias_completas_20251203.zip` y `Dataset.xlsx`) no están en el repositorio, porque GitHub no admite archivos de ese tamaño, y se descargan de la [Release «Datos-tesis»](https://github.com/joorjozc/analisis-emociones-economicas/releases/tag/Datos-tesis).

```
https://raw.githubusercontent.com/joorjozc/analisis-emociones-economicas/main/data/series/econometric_dataset_global_v3.csv
https://raw.githubusercontent.com/joorjozc/analisis-emociones-economicas/main/data/series/econometric_dataset_by_category_v3.csv
https://raw.githubusercontent.com/joorjozc/analisis-emociones-economicas/main/results/calc_results_v3.json
https://github.com/joorjozc/analisis-emociones-economicas/releases/download/Datos-tesis/dataset_emociones_v3.parquet
https://github.com/joorjozc/analisis-emociones-economicas/releases/download/Datos-tesis/noticias_completas_20251203.zip
```

Python (pandas y pyarrow):

```python
import pandas as pd
raw = "https://raw.githubusercontent.com/joorjozc/analisis-emociones-economicas/main/"
release = "https://github.com/joorjozc/analisis-emociones-economicas/releases/download/Datos-tesis/"
series = pd.read_csv(raw + "data/series/econometric_dataset_global_v3.csv", parse_dates=["Fecha"], encoding="utf-8-sig")
corpus = pd.read_parquet(release + "dataset_emociones_v3.parquet")
```

R:

```r
series <- read.csv("https://raw.githubusercontent.com/joorjozc/analisis-emociones-economicas/main/data/series/econometric_dataset_global_v3.csv",
                   fileEncoding = "UTF-8-BOM", check.names = FALSE)
```

Para repetir los cálculos con el repositorio clonado, los cuatro archivos de la Release se descargan y se colocan en la carpeta que indica la estructura de arriba (`data/corpus/`, `data/clasificacion/` y `data/extraccion/`). El `.gitignore` los excluye para que no se suban por error.

## Orden de ejecución

Orden en que se ejecutaron originalmente los scripts. Para repetir los resultados basta con `python reproducir.py`.

```bash
Rscript scripts/extraccion/cod_tesis.R           # Extracción (no conviene relanzarla: son 159.060 consultas)
python scripts/clasificacion/full_emotion_analysis.py # Clasificación con RoBERTuito
python scripts/validacion/full_llama3_validation.py   # Validación con Gemma 3 (requiere Ollama y gemma3:4b)
python scripts/corpus/raw_audit.py               # Hoja de trabajo y asignación original del país
python scripts/corpus/revision_medios.py         # Revisión del país de las fuentes
python scripts/clasificacion/clasificar_omitidos.py   # Clasificación de los titulares incorporados
python scripts/clasificacion/roberta_check.py    # Comprobación de la clasificación
python scripts/corpus/build_v3.py                # Corpus de análisis y series mensuales
python scripts/analisis/calc.py --corpus v3      # Cifras de los capítulos 7 y 8
python scripts/analisis/calc_extra.py --corpus v3
python scripts/analisis/verify.py --corpus v3    # Verificación a mano de los estadísticos
python scripts/analisis/sensibilidad_corpus.py   # Robustez a la definición del corpus
python scripts/analisis/regimen_google.py        # Cierre y regreso de Google News
python scripts/analisis/estabilidad_ipi.py data/series/econometric_dataset_global_v3.csv results/calc_results_v3.json results/estabilidad_ipi.json   # Estabilidad del ARIMAX del IPI
python scripts/figuras/figuras_tesis.py          # Figuras 7.1, 7.2 y 8.1 a 8.31
python scripts/figuras/anexo_a/refit.py <carpeta> modelos.pkl          # Reestimación de los 22 ARIMAX
python scripts/figuras/anexo_a/figuras_anexo_a.py modelos.pkl figures/anexo_a   # Figuras del Anexo A
python results/validacion_humana/_score_validation_v2.py              # Métricas de la validación humana
```

Con los datos publicados, los scripts de la auditoría del corpus necesitan antes los archivos intermedios (`python scripts/corpus/regenerar_intermedios.py`, véase más abajo).

## Rutas

Los scripts se publican tal como se ejecutaron, salvo la ruta de la carpeta de trabajo, que se sustituye por una genérica (`C:\ruta\a\su\carpeta`) y debe ajustarse antes de volver a ejecutarlos (variables `ROOT`, `D`, `HERE` y similares). La correspondencia con las carpetas de este repositorio es la siguiente. `reproducir.py` monta esta estructura automáticamente.

| Ruta original | En el repositorio |
|---|---|
| `3_Datos/dataset_emociones_v3.parquet` | `data/corpus/` |
| `3_Datos/econometric_dataset_*.csv` | `data/series/` |
| `3_Datos/ejercucion-r/noticias_completas_20251203.csv` | `data/extraccion/` (descomprimir el .zip) |
| `3_Datos/original/cod_tesis.R` | `scripts/extraccion/` |
| `revision_medios.csv`, `omitidos_clasificados.parquet` (junto a los scripts) | `data/corpus/` y `data/clasificacion/` |
| `calc_results_v3.json`, `sensibilidad_corpus.json` (junto a los scripts) | `results/` |
| `03_Datos/` y `04_Codigo_y_resultados/` (argumento de `refit.py`) | `data/series/` y `results/` |
| `3_Datos/original/dataset_emociones.parquet`, `3_Datos/dataset_emociones_pub.parquet` y `tratada_cache.parquet` (junto a los scripts) | `data/intermedios/` (los genera `regenerar_intermedios.py`) |

`scripts/analisis/calc.py` ya lee la validación humana de `results/validacion_humana/`.

## Notas sobre los resultados

- **RMSE del IPI (Tabla 8.12).** El IPI se estima en niveles y sin constante, de modo que el filtro arranca en cero y el residuo del primer mes (`first_resid`, unos 95) corresponde a la inicialización. La tesis da el RMSE sin ese mes (8,56). `calc_results_v3.json` guarda el RMSE con todos los meses (11,87) y el primer residuo, de los que se obtiene el 8,56.
- **Estabilidad del ARIMAX del IPI (8.5.2).** `estabilidad_ipi.py` reestima el ARIMAX(1,0,1) del IPI con el orden y la constante de `calc_results_v3.json` y cambia solo el método de optimización (L-BFGS con 50 y 500 iteraciones, BFGS, Nelder-Mead y Powell). El AIC varía entre 943,2 y 1.038,5. La ira es positiva y significativa en las cinco estimaciones, mientras que la tristeza cambia de signo según el método (`results/estabilidad_ipi.json`).
- **Validación con Gemma 3.** El script y sus salidas conservan el prefijo `llama3_` de una versión anterior, pero el modelo empleado es `gemma3:4b` (variable `MODEL_NAME` de `full_llama3_validation.py`). Las cifras de `llama3_full_validation_summary.json` son las de las Tablas 8.27 y 8.28.
- **Figura 8.11 y Anexo A.** Las Figuras A.1 a A.21 reproducen el diagnóstico de los otros 21 modelos ARIMAX de las Tablas 8.12 y 8.13 con el orden y la constante de `calc_results_v3.json`. `figures/anexo_a/figuras_anexo_a.json` recoge el orden, los meses y el pie de cada figura.

## Archivos intermedios que se generan con los scripts

Tres archivos intermedios de la construcción del corpus se generan con los scripts y los datos del repositorio: la hoja de trabajo clasificada (`dataset_emociones.parquet`, 253.886 titulares), su versión filtrada por fecha de publicación (`dataset_emociones_pub.parquet`) y la hoja de trabajo con la asignación original del país (`tratada_cache.parquet`). Los genera `scripts/corpus/regenerar_intermedios.py` en la carpeta `data/intermedios/`, a partir de tres archivos de la Release «Datos-tesis» (`Dataset.xlsx`, `dataset_limpio.parquet` y `dataset_emociones_v3.parquet`):

```bash
pip install -r requirements.txt -r requirements-clasificacion.txt
python scripts/corpus/regenerar_intermedios.py
```

- **Hoja de trabajo con la asignación original del país.** Se lee la hoja «Tratada» de `Dataset.xlsx`, igual que en `raw_audit.py`. El país que asignó la tabla de medios se obtiene de `dataset_limpio.parquet`, que reúne exactamente los titulares de las fuentes asignadas a España.
- **Hoja de trabajo clasificada.** Parte de `dataset_limpio.parquet`. Las probabilidades de los titulares que forman el corpus de análisis se toman de `dataset_emociones_v3.parquet`, y los 52.497 restantes (publicados fuera de 2014-2024 o de las fuentes que retiró la revisión del país) se clasifican con RoBERTuito, con el mismo procedimiento que `full_emotion_analysis.py`. Este paso tarda alrededor de hora y media en un ordenador personal. `full_emotion_analysis.py` también genera el archivo completo a partir de `dataset_limpio.parquet`.
- **Versión filtrada por fecha de publicación.** Conserva los titulares de la hoja clasificada publicados entre 2014 y 2024.

El script comprueba las cifras con `results/raw_audit.json`. Los leen `raw_audit.py`, `trunc_check.py`, `clasificar_omitidos.py`, `build_v3.py`, `sensibilidad_corpus.py`, `regimen_google.py` y `roberta_check.py`, cuyos resultados están en `data/` y `results/`. Con los archivos generados, `raw_audit.py` y `trunc_check.py` dan los mismos resultados que los publicados, `clasificar_omitidos.py` selecciona los mismos 120.198 titulares y `build_v3.py` reconstruye el corpus de análisis (`dataset_emociones_v3.parquet`) y sus series mensuales con los mismos valores.

## Requisitos

Python 3.12 o posterior y las bibliotecas de `requirements.txt`. Para volver a clasificar titulares con RoBERTuito hacen falta, además, las de `requirements-clasificacion.txt`. La extracción requiere R con los paquetes tidyRSS, dplyr, stringr, tidytext, openxlsx y httr. Los cuatro archivos de datos de más de 100 MB se publican en la Release «Datos-tesis».

## Fuentes de datos

- Titulares: Google News RSS (medios españoles, 2014-2024).
- IPC y grupos ECOICOP, índice de comercio minorista (ICM) e índice de producción industrial (IPI): Instituto Nacional de Estadística (INE).
- Índice de confianza del consumidor (ICC): Centro de Investigaciones Sociológicas (CIS).

## Cita

Zamora Cánovas, J. J. (en preparación). *Análisis del sentimiento en medios digitales españoles y su influencia en el comportamiento del consumidor: una aproximación empírica pospandemia (2014-2024)* [Tesis doctoral, Universidad Politécnica de Cartagena].

## Licencia

Código bajo licencia MIT (véase `LICENSE`).
