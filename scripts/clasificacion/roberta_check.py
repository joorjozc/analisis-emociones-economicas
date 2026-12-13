"""Reclasifica con RoBERTuito una muestra aleatoria de 1.000 titulares (semilla 42) y compara con las probabilidades
guardadas en el dataset. (a) Mismo procedimiento que el script original 2_full_emotion_analysis.py: pipeline de
transformers sobre item_title, truncation=True, max_length=128, top_k=None. (b) pysentimiento.create_analyzer, que
aplica un preprocesado propio del texto. Salida: roberta_check.json"""
import json, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd

sys.stdout.reconfigure(encoding='utf-8'); warnings.filterwarnings('ignore')
HERE = Path(__file__).resolve().parent
P_PUB = Path(r'C:\ruta\a\su\carpeta\3_Datos\dataset_emociones_pub.parquet')  # indique aquí la ruta de su carpeta
EMO = ['others', 'joy', 'sadness', 'anger', 'surprise', 'disgust', 'fear']
N_S = 1000
d = pd.read_parquet(P_PUB, columns=['id', 'item_title'] + EMO + ['dominant_emotion'])
s = d.sample(N_S, random_state=42).reset_index(drop=True)
txt = s.item_title.fillna('').astype(str).tolist()
R = {'n': N_S, 'semilla': 42}

def compare(P, lab):
    old = s[EMO].astype(float).values
    dif = np.abs(P - old)
    dom = np.array(EMO)[P.argmax(1)]
    agree = (dom == s.dominant_emotion.values)
    R[lab] = {'dif_max': float(dif.max()), 'dif_media': float(dif.mean()), 'dif_p99': float(np.quantile(dif.max(1), .99)),
              'dif_por_emocion': {e: float(dif[:, i].max()) for i, e in enumerate(EMO)},
              'dominante_igual': int(agree.sum()), 'dominante_igual_pct': float(100 * agree.mean()),
              'corr_ira': float(np.corrcoef(P[:, EMO.index('anger')], old[:, EMO.index('anger')])[0, 1]),
              'media_ira_nueva': float(P[:, EMO.index('anger')].mean()), 'media_ira_guardada': float(old[:, EMO.index('anger')].mean()),
              'ejemplos_distintos': [[txt[i], s.dominant_emotion[i], dom[i]] for i in np.where(~agree)[0][:8]]}
    print(lab, {k: v for k, v in R[lab].items() if k != 'ejemplos_distintos'}, flush=True)

t0 = time.time()
from transformers import pipeline
clf = pipeline('text-classification', model='pysentimiento/robertuito-emotion-analysis', top_k=None, device=-1,
               batch_size=64, truncation=True, max_length=128)
res = clf(txt)
P = np.array([[{r['label']: r['score'] for r in rl}.get(e, 0.0) for e in EMO] for rl in res])
compare(P, 'pipeline_original')
R['segundos_pipeline'] = time.time() - t0

from pysentimiento import create_analyzer
an = create_analyzer(task='emotion', lang='es')
out = an.predict(txt)
P2 = np.array([[o.probas.get(e, 0.0) for e in EMO] for o in out])
compare(P2, 'pysentimiento')
R['versiones'] = {}
import transformers, torch, pysentimiento
R['versiones'] = {'transformers': transformers.__version__, 'torch': torch.__version__, 'pysentimiento': getattr(pysentimiento, '__version__', '0.7.3')}
(HERE / 'roberta_check.json').write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding='utf-8')
print('Guardado', time.time() - t0)
