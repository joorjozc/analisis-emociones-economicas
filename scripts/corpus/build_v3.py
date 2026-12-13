"""Construye el corpus corregido V3 (solo medios de comunicacion españoles) y sus series mensuales.

V3 = corpus publicado (dataset_emociones_pub.parquet)
     - fuentes que la tabla asignaba a 'España' y la revision clasifica como EXTRANJERO o ES_INSTITUCION
     + titulares de medios que la tabla asignaba a 'Otro país' y la revision clasifica como ES_MEDIO
       (publicados en 2014-2024, sin duplicados de titulo, clasificados con RoBERTuito en clasificar_omitidos.py)
Las fuentes no revisadas (cola de pocos titulares) y las ambiguas conservan la asignacion original.
Salidas nuevas en 3_Datos (no se sobrescribe ningun archivo existente):
  dataset_emociones_v3.parquet, econometric_dataset_global_v3.csv, econometric_dataset_by_category_v3.csv"""
import re, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
D = ROOT / '3_Datos'
EMO7 = ['anger', 'fear', 'joy', 'sadness', 'surprise', 'disgust', 'others']
ES = {'anger': 'Ira', 'fear': 'Miedo', 'joy': 'Alegría', 'sadness': 'Tristeza', 'surprise': 'Sorpresa', 'disgust': 'Asco', 'others': 'Otros'}

rev = pd.read_csv(HERE / 'revision_medios.csv', encoding='utf-8-sig')
code = {(r.medio, r.pais_en_la_tabla): r.revision for r in rev.itertuples()}

pub = pd.read_parquet(D / 'dataset_emociones_pub.parquet')
pub['_M'] = pub.Medio.astype(str).str.strip()
pub['pais_revisado'] = pub._M.map(lambda m: code.get((m, 'España'), 'SIN_REVISAR'))
quitar = pub.pais_revisado.isin(['EXTRANJERO', 'ES_INSTITUCION'])
base = pub[~quitar].copy(); base['origen'] = 'corpus_original'
print('Publicado', len(pub), '| se quitan', int(quitar.sum()), {k: int(v) for k, v in pub[quitar].pais_revisado.value_counts().items()})

om = pd.read_parquet(HERE / 'omitidos_clasificados.parquet')
om['pais_revisado'] = om.M.map(lambda m: code.get((m, 'Otro país'), 'SIN_REVISAR'))
om = om[om.pais_revisado == 'ES_MEDIO'].copy()
csv = pd.read_csv(D / 'ejercucion-r' / 'noticias_completas_20251203.csv', usecols=['id', 'item_link', 'tema', 'anio'], dtype={'id': 'int64', 'anio': 'int64'})
om = om.merge(csv.rename(columns={'anio': 'anio_consulta'}), on='id', how='left')
assert om.tema.notna().all(), 'titulares añadidos sin tema'
# Sujeto y Evento a partir del texto de la consulta, con las listas del script de extraccion (como en la Tabla 6.1b)
src = (D / 'original' / 'cod_tesis.R').read_text(encoding='utf-8')
def rlist(name):
    block = src.split(name + ' <- list(')[1].split('\n)')[0]
    return {m.group(1): re.findall(r'"([^"]+)"', m.group(2)) for m in re.finditer(r'(\w+)\s*=\s*c\(([^)]*)\)', block)}
evs = sorted({e for v in rlist('eventos_relacionados').values() for e in v}, key=len, reverse=True)
def split_tema(t):
    core = ' '.join(t.split(' ')[:-2])
    ev = next(e for e in evs if core.endswith(' ' + e))
    return core[:-len(ev) - 1], ev
se = om.tema.map(split_tema)
f = om.item_pub_date
add = pd.DataFrame({'item_title': om.item_title, 'item_link': om.item_link, 'item_pub_date': f, 'tema': om.tema, 'id': om.id,
                    'categoria': om.categoria, 'anio': f.dt.year.astype('int64'), 'anio_pub': f.dt.year.astype(str),
                    'mes_pub': f.dt.month.astype('int64'), 'Sujeto': se.str[0], 'Evento': se.str[1], 'Medio': om.Medio, 'País': 'España',
                    'anio_mes': f.dt.strftime('%Y-%m'), **{e: om[e].astype('float32') for e in EMO7},
                    'dominant_emotion': om.dominant_emotion, 'anio_consulta': om.anio_consulta.astype('int64'),
                    'pais_revisado': 'ES_MEDIO', 'origen': 'añadido_revision_pais'})
cols = [c for c in base.columns if c != '_M']
for c in cols:
    if c not in add.columns: add[c] = pd.NA
v3 = pd.concat([base[cols], add[cols]], ignore_index=True)
assert v3.item_title.is_unique, 'titulos duplicados en V3'
assert v3.anio.between(2014, 2024).all()
v3.to_parquet(D / 'dataset_emociones_v3.parquet', index=False)
print('V3', len(v3), '| añadidos', len(add), '| medios', v3.Medio.astype(str).str.strip().nunique())

# Series mensuales: misma agregacion que 6_Codigo/analisis/build_datasets.py::aggregate
glob0 = pd.read_csv(D / 'econometric_dataset_global.csv', parse_dates=['Fecha'], encoding='utf-8-sig')
econ = list(glob0.columns[list(glob0.columns).index('Negatividad') + 1:])
reg = glob0[['Fecha'] + econ]
v3['Fecha'] = pd.to_datetime(v3.anio.astype(str) + '-' + v3.mes_pub.astype(str).str.zfill(2) + '-01')
for e in EMO7: v3[e] = v3[e].astype('float64')
mean = v3.groupby('Fecha')[EMO7].mean().rename(columns=ES).reset_index()
dom = v3.groupby(['Fecha', 'dominant_emotion']).size().unstack(fill_value=0)
dom = dom.div(dom.sum(axis=1), axis=0).add_prefix('pct_').reset_index()
vol = v3.groupby('Fecha').size().reset_index(name='n_titulares')
g = mean.merge(vol, on='Fecha').merge(dom, on='Fecha', how='left')
g['Negatividad'] = g['Ira'] + g['Miedo'] + g['Tristeza']
g = g.merge(reg, on='Fecha', how='outer').sort_values('Fecha')
assert list(g.columns) == list(glob0.columns), 'columnas distintas del dataset global'
g.to_csv(D / 'econometric_dataset_global_v3.csv', index=False, encoding='utf-8-sig')
cats = []
for cat, dc in v3.groupby('categoria'):
    cm = dc.groupby('Fecha')[EMO7].mean().rename(columns=ES).reset_index(); cm['categoria'] = cat
    cats.append(cm.merge(dc.groupby('Fecha').size().reset_index(name='n_titulares'), on='Fecha'))
c0 = pd.read_csv(D / 'econometric_dataset_by_category.csv', encoding='utf-8-sig', nrows=1)
bc = pd.concat(cats, ignore_index=True).merge(reg, on='Fecha', how='left').sort_values(['categoria', 'Fecha'])
bc = bc[list(c0.columns)]
bc.to_csv(D / 'econometric_dataset_by_category_v3.csv', index=False, encoding='utf-8-sig')
print('Series mensuales V3:', len(g), 'meses global,', len(bc), 'filas por categoria')
