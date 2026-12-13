"""Resultados por consulta en la salida en bruto de la extraccion (tras la eliminacion de titulos repetidos dentro de cada bloque).
Salida: extraccion_consultas.json"""
import json, sys
from pathlib import Path
import pandas as pd
sys.stdout.reconfigure(encoding='utf-8')
HERE = Path(__file__).resolve().parent
c = pd.read_csv(HERE.parents[1] / '3_Datos' / 'ejercucion-r' / 'noticias_completas_20251203.csv', usecols=['tema', 'categoria', 'anio', 'id'])
pq = c.groupby('tema').size()
o = {'consultas_con_resultado': int(pq.size), 'consultas_disenadas': 159060, 'media': float(pq.mean()), 'mediana': float(pq.median()),
     'p90': float(pq.quantile(.9)), 'max': int(pq.max()), 'por_categoria': c.groupby('categoria').size().astype(int).to_dict(),
     'bloques': int(c.groupby(['categoria', 'anio']).ngroups), 'id_min': int(c.id.min()), 'id_max': int(c.id.max())}
(HERE / 'extraccion_consultas.json').write_text(json.dumps(o, ensure_ascii=False, indent=1), encoding='utf-8'); print(o)
