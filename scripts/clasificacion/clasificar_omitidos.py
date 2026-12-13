"""Clasifica con RoBERTuito los titulares de fuentes españolas que la tabla de pais dejo fuera del corpus
(revision ES_MEDIO o ES_INSTITUCION dentro de 'Otro país'), publicados en 2014-2024, sin duplicados de titulo y que no
esten ya en el corpus. Mismo procedimiento que 2_full_emotion_analysis.py (pipeline de transformers sobre item_title,
truncation=True, max_length=128, top_k=None). Es incremental: reutiliza por titulo los ya clasificados en omitidos_clasificados.parquet y guarda los nuevos
por bloques de 4.000 en clasif_omitidos/extra_*.parquet."""
import sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd

sys.stdout.reconfigure(encoding='utf-8'); warnings.filterwarnings('ignore')
HERE = Path(__file__).resolve().parent
ROOT = Path(r'C:\ruta\a\su\carpeta')  # indique aquí la ruta de su carpeta
EMO = ['others', 'joy', 'sadness', 'anger', 'surprise', 'disgust', 'fear']
CH = HERE / 'clasif_omitidos'; CH.mkdir(exist_ok=True)

rev = pd.read_csv(HERE / 'revision_medios.csv', encoding='utf-8-sig')
esp_out = set(rev[(rev.pais_en_la_tabla == 'Otro país') & rev.revision.isin(['ES_MEDIO', 'ES_INSTITUCION'])].medio)
tr = pd.read_parquet(HERE / 'tratada_cache.parquet'); tr['M'] = tr.Medio.str.strip()
pub_titles = set(pd.read_parquet(ROOT / '3_Datos' / 'dataset_emociones_pub.parquet', columns=['item_title']).item_title)
add = tr[(tr.Pais == 'Otro país') & tr.M.isin(esp_out) & tr.item_pub_date.dt.year.between(2014, 2024)]
add = add.drop_duplicates('item_title'); add = add[~add.item_title.isin(pub_titles) & (add.item_title.str.len() > 0)]
add = add.sort_values('id').reset_index(drop=True)
print('Titulares a clasificar:', len(add), flush=True)

prev = pd.read_parquet(HERE / 'omitidos_clasificados.parquet') if (HERE / 'omitidos_clasificados.parquet').exists() else None
if prev is not None:
    hechos = set(prev.item_title)
    falta = add[~add.item_title.isin(hechos)].reset_index(drop=True)
    print('Ya clasificados:', len(prev), '| faltan:', len(falta), flush=True)
else:
    falta = add
from transformers import pipeline
clf = pipeline('text-classification', model='pysentimiento/robertuito-emotion-analysis', top_k=None, device=-1,
               batch_size=64, truncation=True, max_length=128)
STEP = 4000; t0 = time.time(); partes = []
for k, i in enumerate(range(0, len(falta), STEP)):
    f = CH / f'extra_{k:03d}.parquet'
    if f.exists():
        partes.append(pd.read_parquet(f)); continue
    part = falta.iloc[i:i + STEP].copy()
    out = clf(part.item_title.astype(str).tolist())
    P = np.array([[{r['label']: r['score'] for r in rl}.get(e, 0.0) for e in EMO] for rl in out])
    for j, e in enumerate(EMO): part[e] = P[:, j]
    part['dominant_emotion'] = np.array(EMO)[P.argmax(1)]
    part.to_parquet(f, index=False); partes.append(part)
    print(f'  bloque {k}: {min(i + STEP, len(falta))}/{len(falta)}  {time.time() - t0:.0f}s', flush=True)
full = pd.concat(([prev[prev.item_title.isin(set(add.item_title))]] if prev is not None else []) + partes, ignore_index=True)
assert set(full.item_title) == set(add.item_title), 'faltan titulares por clasificar'
full.to_parquet(HERE / 'omitidos_clasificados.parquet', index=False)
print('Hecho', len(full), f'{time.time() - t0:.0f}s')
