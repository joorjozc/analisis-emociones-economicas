"""Regenera los tres archivos intermedios de la construccion del corpus a partir de los datos publicados.

Los construye con los datos del repositorio, siguiendo los mismos pasos que la tesis (apartados 7.3 y 7.4 y Anexo B),
para que puedan ejecutarse los scripts que los leen
(raw_audit.py, trunc_check.py, clasificar_omitidos.py, build_v3.py, sensibilidad_corpus.py, regimen_google.py,
roberta_check.py y verify.py sin --corpus v3).

1. tratada_cache.parquet: la hoja Tratada de Dataset.xlsx, leida como en el paso 2 de raw_audit.py, con el pais que
   asigno la tabla de medios. Dataset.xlsx guarda el medio pero no la columna del pais (resultado del BUSCARX), que se
   reconstruye asi: 'España' si el medio esta en dataset_limpio.parquet (que reune exactamente los titulares de fuentes
   asignadas a España), '#N/A' si la fila no tiene medio y 'Otro país' en el resto.
2. dataset_emociones.parquet: dataset_limpio.parquet (253.886 titulares) con las siete probabilidades de RoBERTuito y la
   emocion dominante. Para los titulares que estan en el corpus de analisis se copian las probabilidades guardadas en
   dataset_emociones_v3.parquet; el resto (titulares publicados fuera de 2014-2024 y titulares de las fuentes que retiro
   la revision del pais) se clasifican con el mismo procedimiento que full_emotion_analysis.py (pipeline de transformers,
   modelo pysentimiento/robertuito-emotion-analysis, top_k=None, truncation=True, max_length=128). La clasificacion
   requiere requirements-clasificacion.txt, trabaja por bloques de 4.000 y puede reanudarse.
3. dataset_emociones_pub.parquet: los titulares de dataset_emociones.parquet publicados entre 2014 y 2024 (225.608), con
   anio, anio_pub, mes_pub y anio_mes del mes de publicacion y anio_consulta = año de la consulta.

Al terminar compara las cifras con results/raw_audit.json.

Uso: python scripts/corpus/regenerar_intermedios.py [--salida CARPETA]
Lee data/extraccion/Dataset.xlsx, data/clasificacion/dataset_limpio.parquet y data/corpus/dataset_emociones_v3.parquet
(los tres en la Release «Datos-tesis»). Escribe en data/intermedios/ salvo que se indique otra carpeta."""
import argparse, json, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd

sys.stdout.reconfigure(encoding='utf-8'); warnings.filterwarnings('ignore')
REPO = Path(__file__).resolve().parents[2]
EMO = ['others', 'joy', 'sadness', 'anger', 'surprise', 'disgust', 'fear']
ap = argparse.ArgumentParser()
ap.add_argument('--salida', type=Path, default=REPO / 'data' / 'intermedios')
A = ap.parse_args()
OUT = A.salida; OUT.mkdir(parents=True, exist_ok=True)
XLSX = REPO / 'data' / 'extraccion' / 'Dataset.xlsx'
LIMPIO = REPO / 'data' / 'clasificacion' / 'dataset_limpio.parquet'
V3 = REPO / 'data' / 'corpus' / 'dataset_emociones_v3.parquet'
for f in (XLSX, LIMPIO, V3):
    if not f.exists(): sys.exit(f'Falta {f.relative_to(REPO)}. Descárguelo de la Release «Datos-tesis».')
t0 = time.time()
def log(*a): print(f'[{time.time() - t0:5.0f} s]', *a, flush=True)

limpio = pd.read_parquet(LIMPIO)

# ── 1. Hoja de trabajo con el pais asignado por la tabla ──
f1 = OUT / 'tratada_cache.parquet'
if f1.exists():
    tr = pd.read_parquet(f1); log('tratada_cache.parquet ya existe:', len(tr), 'filas')
else:
    import openpyxl
    log('Leyendo la hoja Tratada de Dataset.xlsx (unos minutos)...')
    wb = openpyxl.load_workbook(XLSX, read_only=True, data_only=True)
    ws = wb['Tratada']; ws.reset_dimensions()
    rows = [(r[0], r[2], r[4], r[5], r[6], r[15]) for r in ws.iter_rows(min_row=2, values_only=True) if r[4] is not None]
    tr = pd.DataFrame(rows, columns=['item_title', 'item_pub_date', 'id', 'categoria', 'anio', 'Medio'])
    tr['id'] = tr['id'].astype('int64'); tr['item_title'] = tr['item_title'].astype(str)
    tr['Medio'] = tr['Medio'].fillna('').astype(str)
    espana = set(limpio.Medio.astype(str))
    tr['Pais'] = np.where(tr.Medio.str.strip() == '', '#N/A', np.where(tr.Medio.isin(espana), 'España', 'Otro país'))
    for c in ['Medio', 'Pais', 'categoria']: tr[c] = tr[c].astype(str)
    tr['anio'] = tr['anio'].astype(str); tr['item_pub_date'] = pd.to_datetime(tr['item_pub_date'], errors='coerce')
    tr = tr[['item_title', 'item_pub_date', 'id', 'categoria', 'anio', 'Medio', 'Pais']]
    tr.to_parquet(f1, index=False); log('tratada_cache.parquet:', len(tr), 'filas')

# ── 2. Hoja de trabajo clasificada ──
f2 = OUT / 'dataset_emociones.parquet'
if f2.exists():
    emo = pd.read_parquet(f2); log('dataset_emociones.parquet ya existe:', len(emo), 'titulares')
else:
    v3 = pd.read_parquet(V3, columns=['id', 'item_title', 'origen'] + EMO + ['dominant_emotion'])
    v3 = v3[v3.origen == 'corpus_original'].drop(columns='origen')
    emo = limpio.merge(v3, on=['id', 'item_title'], how='left', validate='one_to_one')
    falta = emo[emo.dominant_emotion.isna()]
    log(f'Probabilidades guardadas en el corpus: {len(emo) - len(falta):,} | por clasificar: {len(falta):,}')
    if len(falta):
        CH = OUT / 'clasificacion_bloques'; CH.mkdir(exist_ok=True)
        from transformers import pipeline
        clf = pipeline('text-classification', model='pysentimiento/robertuito-emotion-analysis', top_k=None, device=-1,
                       batch_size=64, truncation=True, max_length=128)
        B = 4000
        for k in range(0, len(falta), B):
            fb = CH / f'bloque_{k // B:03d}.parquet'
            if fb.exists(): continue
            parte = falta.iloc[k:k + B]
            res = clf(parte.item_title.fillna('').astype(str).tolist())
            p = pd.DataFrame([{d['label']: d['score'] for d in r} for r in res]).reindex(columns=EMO, fill_value=0.0)
            p = p.astype('float32'); p['dominant_emotion'] = p[EMO].idxmax(axis=1); p.insert(0, 'id', parte.id.values)
            p.to_parquet(fb, index=False)
            log(f'  clasificados {min(k + B, len(falta)):,} de {len(falta):,}')
        nuevos = pd.concat([pd.read_parquet(f) for f in sorted(CH.glob('bloque_*.parquet'))], ignore_index=True)
        emo = emo.set_index('id'); nuevos = nuevos.set_index('id')
        emo.loc[nuevos.index, EMO + ['dominant_emotion']] = nuevos[EMO + ['dominant_emotion']]
        emo = emo.reset_index()[list(limpio.columns) + EMO + ['dominant_emotion']]
    for e in EMO: emo[e] = emo[e].astype('float32')
    assert emo.dominant_emotion.notna().all() and len(emo) == len(limpio)
    emo.to_parquet(f2, index=False); log('dataset_emociones.parquet:', len(emo), 'titulares')

# ── 3. Corpus datado por la fecha de publicacion (2014-2024) ──
f3 = OUT / 'dataset_emociones_pub.parquet'
y = emo.item_pub_date.dt.year
pub = emo[y.between(2014, 2024)].copy()
pub['anio_consulta'] = pub['anio'].astype('int64')
pub['anio'] = pub.item_pub_date.dt.year.astype('int64'); pub['anio_pub'] = pub['anio'].astype(str)
pub['mes_pub'] = pub.item_pub_date.dt.month.astype('int64'); pub['anio_mes'] = pub.item_pub_date.dt.strftime('%Y-%m')
pub = pub.reset_index(drop=True)
pub.to_parquet(f3, index=False); log('dataset_emociones_pub.parquet:', len(pub), 'titulares')

# ── Comprobacion con raw_audit.json ──
R = json.load(open(REPO / 'results' / 'raw_audit.json', encoding='utf-8'))
esp = tr[tr.Pais == 'España']; dd = esp.drop_duplicates('item_title')
v3ids = set(pd.read_parquet(V3, columns=['id', 'origen']).query("origen == 'corpus_original'").id)
checks = [
    ('filas de la hoja de trabajo', len(tr), R['tratada_filas']),
    ('país asignado por la tabla', dict(tr.Pais.value_counts()), R['pais_valores']),
    ('titulares de fuentes españolas', len(esp), R['espana_filas']),
    ('sin títulos repetidos', len(dd), R['espana_dedup']),
    ('mismos identificadores que dataset_limpio', set(dd.id) == set(limpio.id), True),
    ('hoja clasificada', len(emo), R['orig_filas']),
    ('publicados en 2014-2024', int(y.between(2014, 2024).sum()), R['orig_en_periodo']),
    ('publicados fuera de 2014-2024', int((~y.between(2014, 2024)).sum()), R['orig_fuera']),
    ('corpus datado por publicación', len(pub), R['pub_filas']),
    ('el corpus de análisis original está en él', v3ids <= set(pub.id), True),
]
ok = True
print('\nComprobación con results/raw_audit.json')
for txt, a, b in checks:
    a = {k: int(v) for k, v in a.items()} if isinstance(a, dict) else a
    bien = a == b; ok &= bien
    print(f"  {'OK   ' if bien else 'FALLO'} {txt}: {a}" + ('' if bien else f' (publicado: {b})'))
print('\nTODO COINCIDE' if ok else '\nHAY DIFERENCIAS')
sys.exit(0 if ok else 1)
