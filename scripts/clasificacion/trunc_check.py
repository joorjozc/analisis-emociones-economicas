"""Titulos truncados al pasar el CSV de la extraccion a la hoja Tratada de Dataset.xlsx (titulos con salto de linea)
y filas desplazadas. Salida: trunc.json"""
import json, sys
from pathlib import Path
import pandas as pd
sys.stdout.reconfigure(encoding='utf-8')
HERE = Path(__file__).resolve().parent
ROOT = Path(r'C:\ruta\a\su\carpeta')  # indique aquí la ruta de su carpeta
tr = pd.read_parquet(HERE / 'tratada_cache.parquet')
csv = pd.read_csv(ROOT / '3_Datos' / 'ejercucion-r' / 'noticias_completas_20251203.csv', usecols=['id', 'item_title'])
m = tr[['id', 'item_title', 'Pais']].merge(csv, on='id', suffixes=('', '_c'))
bad = m[m.item_title != m.item_title_c]
pub = pd.read_parquet(ROOT / '3_Datos' / 'dataset_emociones_pub.parquet', columns=['id'])
ids = set(tr.id)
o = {'truncados': len(bad), 'truncados_espana': int((bad.Pais == 'España').sum()), 'truncados_en_corpus': int(bad.id.isin(set(pub.id)).sum()),
     'con_salto_linea_csv': int(bad.item_title_c.str.contains('\n').sum()), 'ejemplos': bad.head(3)[['item_title_c', 'item_title']].values.tolist(),
     'ids_extra': sorted(i for i in ids if i > 1048575), 'ids_faltan': sorted(i for i in range(1, 1048576) if i not in ids)}
(HERE / 'trunc.json').write_text(json.dumps(o, ensure_ascii=False, indent=1), encoding='utf-8')
print({k: v for k, v in o.items() if k != 'ejemplos'})
