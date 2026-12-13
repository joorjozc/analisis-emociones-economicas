"""Afirmaciones del capitulo 6 sobre la extraccion que se pueden comprobar en el CSV en bruto: ultimo titular
recuperado y fechas de descarga reconstruidas por bloque (categoria, año de consulta) a partir del titular mas
reciente de cada bloque (seccion 6.2.5). Salida: extraccion.json"""
import json, sys
from pathlib import Path
import pandas as pd
sys.stdout.reconfigure(encoding='utf-8')
HERE = Path(__file__).resolve().parent
ROOT = Path(r'C:\ruta\a\su\carpeta')  # indique aquí la ruta de su carpeta
c = pd.read_csv(ROOT / '3_Datos' / 'ejercucion-r' / 'noticias_completas_20251203.csv', usecols=['item_pub_date', 'categoria', 'anio'])
c['f'] = pd.to_datetime(c.item_pub_date, errors='coerce')
o = {'ultimo_titular': str(c.f.max().date()), 'fechas_no_validas': int(c.f.isna().sum())}
b = c.groupby(['categoria', 'anio']).f.max()
o['descarga_por_categoria'] = {cat: [str(b[cat].min().date()), str(b[cat].max().date())] for cat in b.index.get_level_values(0).unique()}
o['bloques'] = int(len(b))
(HERE / 'extraccion.json').write_text(json.dumps(o, ensure_ascii=False, indent=1), encoding='utf-8')
print(o)
