"""Auditoria del tratamiento de los datos en bruto, paso a paso (solo lectura).

Cadena: CSV de la extraccion (1.092.072 filas) -> Dataset.xlsx hoja Tratada (1.048.575 filas, con Medio y Pais por
XLOOKUP) -> filtro Pais == 'España' + deduplicacion por titulo (dataset_emociones.parquet, 253.886) -> clasificacion
RoBERTuito -> datacion por publicacion 2014-2024 (dataset_emociones_pub.parquet, 225.608).
Salida: raw_audit.json"""
import json, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd

sys.stdout.reconfigure(encoding='utf-8'); warnings.filterwarnings('ignore')
HERE = Path(__file__).resolve().parent
ROOT = Path(r'C:\ruta\a\su\carpeta')  # indique aquí la ruta de su carpeta
CSV = ROOT / '3_Datos' / 'ejercucion-r' / 'noticias_completas_20251203.csv'
XLSX = Path(r'C:\ruta\a\su\carpeta\Dataset.xlsx')  # indique aquí la ruta de su carpeta
P_ORIG = ROOT / '3_Datos' / 'original' / 'dataset_emociones.parquet'
P_PUB = ROOT / '3_Datos' / 'dataset_emociones_pub.parquet'
CACHE = HERE / 'tratada_cache.parquet'
OUT = HERE / 'raw_audit.json'
R = {}
t0 = time.time()
def log(*a): print(f'[{time.time() - t0:6.0f}s]', *a, flush=True)

# ── Paso 1. CSV de la extraccion ──
csv = pd.read_csv(CSV, usecols=['item_title', 'item_pub_date', 'id', 'categoria', 'anio'], dtype={'id': 'int64', 'categoria': str, 'anio': str})
R['csv_filas'] = len(csv); R['csv_id_unicos'] = int(csv.id.nunique())
R['csv_id_consecutivos'] = bool((csv.id.values == np.arange(1, len(csv) + 1)).all())
lost = csv[csv.id > 1_048_575]
R['excluidos'] = len(lost)
R['excluidos_bloques'] = {f'{k[0]}_{k[1]}': int(v) for k, v in lost.groupby(['categoria', 'anio']).size().items()}
log('CSV', R['csv_filas'], 'excluidos', R['excluidos'])

# ── Paso 2. Hoja Tratada de Dataset.xlsx (valores guardados, incluido el resultado del XLOOKUP de Pais) ──
if CACHE.exists():
    tr = pd.read_parquet(CACHE)
else:
    import openpyxl
    wb = openpyxl.load_workbook(XLSX, read_only=True, data_only=True)
    ws = wb['Tratada']; ws.reset_dimensions()
    rows = []
    for i, row in enumerate(ws.iter_rows(min_row=2, values_only=True)):
        if row[4] is None: continue
        rows.append((row[0], row[2], row[4], row[5], row[6], row[15], row[16]))
        if i % 200000 == 0: log('  Excel fila', i)
    tr = pd.DataFrame(rows, columns=['item_title', 'item_pub_date', 'id', 'categoria', 'anio', 'Medio', 'Pais'])
    tr['id'] = tr['id'].astype('int64'); tr['item_title'] = tr['item_title'].astype(str)
    for c in ['Medio', 'Pais', 'categoria']: tr[c] = tr[c].astype(str)
    tr['anio'] = tr['anio'].astype(str); tr['item_pub_date'] = pd.to_datetime(tr['item_pub_date'], errors='coerce')
    tr.to_parquet(CACHE, index=False)
R['tratada_filas'] = len(tr)
log('Tratada', len(tr))
# Las filas de Tratada son las 1.048.575 primeras del CSV
m = tr[['id', 'item_title']].merge(csv[['id', 'item_title']], on='id', how='left', suffixes=('', '_csv'))
R['tratada_ids_en_csv'] = int(m.item_title_csv.notna().sum())
R['tratada_titulo_igual_csv'] = int((m.item_title == m.item_title_csv).sum())
R['tratada_id_max'] = int(tr.id.max())

# ── Paso 3. Medio a partir del sufijo del titulo ──
suf = tr.item_title.str.rsplit(' - ', n=1).str[-1]
R['medio_sufijo_igual'] = int((suf.str.strip() == tr.Medio.str.strip()).sum())
R['medio_con_sufijo'] = int(tr.item_title.str.contains(' - ').sum())

# ── Paso 4. Pais (XLOOKUP sobre una tabla externa medio -> pais) ──
R['pais_valores'] = tr.Pais.value_counts(dropna=False).to_dict()
mp = tr.groupby('Medio').Pais.nunique()
R['medios_con_mas_de_un_pais'] = int((mp > 1).sum())
R['n_medios_total'] = int(tr.Medio.nunique())
R['n_medios_espana'] = int(tr.loc[tr.Pais == 'España', 'Medio'].nunique())
esp = tr[tr.Pais == 'España']
R['top_espana'] = [[k.strip(), int(v)] for k, v in esp.Medio.value_counts().head(40).items()]
R['top_otro'] = [[k.strip(), int(v)] for k, v in tr[tr.Pais != 'España'].Medio.value_counts().head(40).items()]
# medios clasificados como "Otro pais" con dominio o nombre tipicamente español (para revision)
oth = tr[tr.Pais != 'España'].Medio.value_counts()
flag = [k for k in oth.index if k.strip().lower().endswith('.es') or 'españa' in k.lower() or 'espana' in k.lower()]
R['otro_pais_sospechosos'] = [[k.strip(), int(oth[k])] for k in flag[:40]]
R['otro_pais_sospechosos_titulares'] = int(sum(oth[k] for k in flag))
# medios clasificados como España con nombre tipicamente extranjero (para revision)
eco = esp.Medio.value_counts()
kw = ['cnn', 'bbc', 'méxico', 'mexico', 'argentin', 'chile', 'colombia', 'perú', 'peru', 'venezuel', 'uruguay', 'usa', 'miami', 'infobae', 'dw ', 'france 24', 'euronews', 'rt en']
fl2 = [k for k in eco.index if any(w in k.lower() for w in kw)]
R['espana_sospechosos'] = [[k.strip(), int(eco[k])] for k in fl2[:40]]
R['espana_sospechosos_titulares'] = int(sum(eco[k] for k in fl2))
log('Pais', R['pais_valores'])

# ── Paso 5. Filtro España + deduplicacion por titulo ──
dd = esp.drop_duplicates(subset='item_title', keep='first')
R['espana_filas'] = len(esp); R['espana_duplicados'] = len(esp) - len(dd); R['espana_dedup'] = len(dd)
orig = pd.read_parquet(P_ORIG, columns=['id', 'item_title', 'item_pub_date', 'categoria', 'anio', 'Medio', 'País'] +
                       ['others', 'joy', 'sadness', 'anger', 'surprise', 'disgust', 'fear', 'dominant_emotion'])
R['orig_filas'] = len(orig)
ids_a, ids_b = set(dd.id), set(orig.id)
R['ids_iguales'] = ids_a == ids_b
R['ids_solo_reconstruido'] = len(ids_a - ids_b); R['ids_solo_parquet'] = len(ids_b - ids_a)
mm = dd.merge(orig[['id', 'item_title', 'categoria', 'Medio']], on='id', suffixes=('', '_p'))
R['titulo_igual'] = int((mm.item_title == mm.item_title_p).sum()); R['categoria_igual'] = int((mm.categoria == mm.categoria_p).sum())
R['medio_igual'] = int((mm.Medio.str.strip() == mm.Medio_p.astype(str).str.strip()).sum()); R['comparados'] = len(mm)
R['dup_titulos_global_tratada'] = int(tr.item_title.duplicated().sum())
log('España', R['espana_filas'], 'dedup', R['espana_dedup'], 'parquet', R['orig_filas'], 'ids iguales', R['ids_iguales'])

# ── Paso 6. Registros perdidos al pasar a Excel que eran de medios españoles ──
_t = tr.assign(M=tr.Medio.str.strip()); mapa = _t.drop_duplicates('M').set_index('M')['Pais']
R['medios_espacios_distintos'] = int(_t.groupby('M').Medio.nunique().gt(1).sum())
lost = lost.copy(); lost['Medio'] = lost.item_title.str.rsplit(' - ', n=1).str[-1].str.strip()
lost['Pais'] = lost.Medio.map(mapa)
ly = pd.to_datetime(lost.item_pub_date, errors='coerce').dt.year
le = lost[(lost.Pais == 'España')]
R['perdidos_espana'] = len(le); R['perdidos_espana_2014_2024'] = int(((ly >= 2014) & (ly <= 2024))[lost.Pais == 'España'].sum())
R['perdidos_sin_pais'] = int(lost.Pais.isna().sum())
R['perdidos_espana_2014_2024_dedup'] = int(lost[(lost.Pais == 'España') & ly.between(2014, 2024)].drop_duplicates('item_title').item_title.isin(set(orig.item_title)).__invert__().sum())
log('Perdidos españoles 2014-2024', R['perdidos_espana_2014_2024'])

# ── Paso 7. Datacion por publicacion y paso a dataset_emociones_pub ──
pub = pd.read_parquet(P_PUB, columns=['id', 'item_pub_date', 'anio', 'mes_pub', 'anio_consulta', 'others', 'joy', 'sadness', 'anger', 'surprise', 'disgust', 'fear', 'dominant_emotion'])
yo = orig.item_pub_date.dt.year
R['orig_por_anio_pub'] = {str(int(k)): int(v) for k, v in yo.value_counts().sort_index().items()}
keep = yo.between(2014, 2024)
R['orig_en_periodo'] = int(keep.sum()); R['orig_fuera'] = int((~keep).sum()); R['orig_fuera_2025'] = int((yo == 2025).sum())
R['pub_filas'] = len(pub); R['pub_ids_iguales'] = set(orig.id[keep]) == set(pub.id)
R['pub_anio_es_ano_publicacion'] = int((pub.anio == pub.item_pub_date.dt.year).sum())
R['pub_mes_es_mes_publicacion'] = int((pub.mes_pub == pub.item_pub_date.dt.month).sum())
jj = pub.merge(orig[['id', 'anio'] + ['others', 'joy', 'sadness', 'anger', 'surprise', 'disgust', 'fear', 'dominant_emotion']], on='id', suffixes=('', '_o'))
R['pub_anio_consulta_igual'] = int((jj.anio_consulta == jj.anio_o).sum())
R['pub_probs_dif_max'] = float(max((jj[e].astype(float) - jj[e + '_o'].astype(float)).abs().max() for e in ['others', 'joy', 'sadness', 'anger', 'surprise', 'disgust', 'fear']))
R['pub_dominante_igual'] = int((jj.dominant_emotion == jj.dominant_emotion_o).sum())
R['pub_coincide_consulta_pct'] = 100 * float((orig.anio == yo).mean())
for y in ['2014', '2024']:
    s = orig[orig.anio == int(y)]; R[f'pub_coincide_consulta_{y}'] = 100 * float((s.item_pub_date.dt.year == int(y)).mean())
log('Datación', R['orig_en_periodo'], R['orig_fuera'])

OUT.write_text(json.dumps(R, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o)), encoding='utf-8')
log('Guardado', OUT)
