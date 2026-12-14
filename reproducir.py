# -*- coding: utf-8 -*-
"""Reproduce los resultados de la tesis a partir de este repositorio y los compara con los publicados.

Uso:
    pip install -r requirements.txt
    python reproducir.py

Qué hace:
  1. Comprueba que están los datos de la Release «Datos-tesis» que hacen falta (el corpus y la extracción en bruto)
     y, si no están, los descarga en su carpeta de data/. Comprueba su tamaño y su huella sha256.
  2. Monta en la carpeta reproduccion/ la estructura de carpetas del equipo original, que es la que esperan los
     scripts (3_Datos/, archivos junto a cada script, etc.). Los scripts de scripts/ no se modifican: se copian en
     reproduccion/ y en la copia solo se sustituye la ruta genérica C:\\ruta\\a\\su\\carpeta por la de esa carpeta.
  3. Ejecuta los scripts que pueden repetirse con los datos publicados (unos cinco minutos).
  4. Compara cada resultado con el publicado en results/, data/ y figures/ y escribe reproduccion/informe_reproduccion.md.

Opciones:
    --datos CARPETA   toma los archivos de la Release de CARPETA en lugar de descargarlos.
    --sin-anexo-a     no reestima los 22 modelos ARIMAX del Anexo A.

Devuelve 0 si todo coincide (con la salvedad documentada de los modelos ARIMAX) y 1 si algo no coincide.
No modifica ningún archivo del repositorio fuera de reproduccion/ y de los cuatro archivos de la Release en data/."""
import sys, os, re, json, math, shutil, hashlib, zipfile, subprocess, time, urllib.request
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
TRAB = RAIZ / 'reproduccion'
RUTA_GENERICA = (r'C:\ruta\a\su\carpeta', 'C:/ruta/a/su/carpeta')
RELEASE = 'https://github.com/joorjozc/analisis-emociones-economicas/releases/download/Datos-tesis/'
NECESARIOS = {  # archivos de la Release que usan los scripts repetibles: (ruta en el repositorio, bytes, sha256)
    'dataset_emociones_v3.parquet': ('data/corpus/dataset_emociones_v3.parquet', 163214618,
                                     '4317cc038f14a9f577efba1f1daacc81987c703ead5ffef5e1c78c511b2c57c9'),
    'noticias_completas_20251203.zip': ('data/extraccion/noticias_completas_20251203.zip', 359312131,
                                        '4b04f7204214723c9a3128b85cb7a5d5cfa0c59a980672cfd5d9fec470579263'),
}
# Nombre que da figuras_v3.py a cada figura -> figura publicada con la numeración de la tesis
FIGURAS = {
    'volumen_mensual': 'figura_7_01', 'composicion_tematica': 'figura_7_02', 'emociones_dominantes': 'figura_7_03',
    'cajas_probabilidades': 'figura_7_04', 'evolucion_mensual': 'figura_7_05', 'media_movil': 'figura_7_06',
    'negatividad': 'figura_7_07', 'perfiles_periodo': 'figura_7_08', 'mapa_categorias': 'figura_7_09',
    'tendencias_categoria': 'figura_7_10', 'irf': 'figura_7_12', 'fevd': 'figura_7_13', 'robustez_rezagos': 'figura_7_14',
    'series_quiebres': 'figura_7_15', 'composicion_medios': 'figura_7_16', 'ira_panel_fijo': 'figura_7_17',
    'descomposicion': 'figura_7_18', 'regimen_google': 'figura_7_19', 'robustez_corpus': 'figura_7_20',
    'dominantes_anio': 'figura_7_23', 'dominantes_categoria': 'figura_7_24', 'dominantes_medio': 'figura_7_25',
    'series_mm6': 'figura_7_26', 'correlaciones': 'figura_7_27', 'pre_post': 'figura_7_28', 'radar': 'figura_7_29',
    'granger_pares': 'figura_7_30', 'volumen_negatividad': 'figura_7_31',
}
# figuras_v3.py copia al final tres figuras que dibuja figuras_complementarias.py: se le dan las publicadas
COPIADAS = {'fig_7_19_concordancia_humanomodelo_cohen_ac1_gwet.png': 'figura_7_21',
            'fig_7_20_correlacion_intensidad_spearman_emocion_entre.png': 'figura_7_22',
            'fig_6_01_linea_temporal.png': 'figura_6_01'}

ARGS = sys.argv[1:]
DATOS = Path(ARGS[ARGS.index('--datos') + 1]) if '--datos' in ARGS else None
ANEXO_A = '--sin-anexo-a' not in ARGS
informe, fallos = [], []


def linea(txt=''):
    print(txt); informe.append(txt)


def es(x, d=1):
    """Número con coma decimal y punto de millares, como en la tesis."""
    return f'{x:,.{d}f}'.replace(',', ' ').replace('.', ',').replace(' ', '.')


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def enlazar(src, dst):
    """Enlace duro si se puede (no ocupa espacio); si no, copia."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def copiar_script(src, dst):
    """Copia un script sustituyendo solo la ruta genérica por la carpeta de trabajo."""
    t = src.read_text(encoding='utf-8')
    t = t.replace(RUTA_GENERICA[0], str(TRAB)).replace(RUTA_GENERICA[1], TRAB.as_posix())
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(t, encoding='utf-8')


def ejecutar(nombre, script, args=(), cwd=None):
    cwd = cwd or script.parent
    log = TRAB / 'logs' / f'{nombre}.log'; log.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); print(f'  ejecutando {nombre}...', flush=True)
    env = dict(os.environ, PYTHONIOENCODING='utf-8', MPLBACKEND='Agg', PYTHONPATH=str(script.parent))
    with open(log, 'w', encoding='utf-8') as fh:
        r = subprocess.run([sys.executable, str(script), *map(str, args)], cwd=cwd, stdout=fh, stderr=subprocess.STDOUT, env=env)
    seg = time.time() - t0
    if r.returncode != 0:
        fallos.append(f'{nombre}: el script termina con error (ver {log.relative_to(RAIZ)})')
        linea(f'| {nombre} | ERROR al ejecutar ({seg:.0f} s); ver `{log.relative_to(RAIZ).as_posix()}` |')
    return r.returncode == 0


def hojas(x, p=''):
    """Valores hoja de un JSON, con su ruta."""
    if isinstance(x, dict):
        for k, v in x.items():
            yield from hojas(v, f'{p}/{k}')
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from hojas(v, f'{p}[{i}]')
    else:
        yield p, x


def iguales(a, b, rtol=1e-6):
    if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        return a == b
    if math.isnan(a) and math.isnan(b):
        return True
    return abs(a - b) <= rtol * max(1.0, abs(a), abs(b))


def comparar_json(nombre, publicado, nuevo, aparte=None, esperadas=()):
    """Compara dos JSON hoja a hoja. `aparte`: prefijo de rutas que se resumen por separado (ARIMAX)."""
    P = dict(hojas(json.loads(Path(publicado).read_text(encoding='utf-8'))))
    N = dict(hojas(json.loads(Path(nuevo).read_text(encoding='utf-8'))))
    faltan = [k for k in P if k not in N and not any(k.startswith(e) for e in esperadas)]
    dif = [k for k in P if k in N and not iguales(P[k], N[k])]
    dif_aparte = [k for k in dif if aparte and k.startswith(aparte)]
    dif_resto = [k for k in dif if k not in dif_aparte]
    ok = not faltan and not dif_resto
    txt = f'{es(len(P), 0)} valores; ' + ('todos coinciden' if not dif else f'{len(dif_resto)} distintos')
    if aparte:
        txt += f' fuera de los ARIMAX; {len(dif_aparte)} distintos en los ARIMAX (véase la nota)'
    if faltan:
        txt += f'; faltan {len(faltan)} ({", ".join(faltan[:3])})'
    linea(f'| {nombre} | {"Coincide" if ok else "NO COINCIDE"}: {txt} |')
    if not ok:
        fallos.append(f'{nombre}: {txt}; primeras diferencias: {[(k, P.get(k), N.get(k)) for k in (dif_resto or faltan)[:5]]}')
    return P, N, dif_aparte


def comparar_png(a, b):
    """'idéntica', 'igual salvo 1 px de borde' o None."""
    from PIL import Image
    import numpy as np
    A, B = Image.open(a).convert('RGB'), Image.open(b).convert('RGB')
    if A.size == B.size:
        return 'idéntica' if np.array_equal(np.asarray(A), np.asarray(B)) else None
    if abs(A.size[0] - B.size[0]) <= 1 and abs(A.size[1] - B.size[1]) <= 1:
        w, h = min(A.size[0], B.size[0]), min(A.size[1], B.size[1])
        x = np.asarray(A)[:h, :w].astype(int); y = np.asarray(B)[:h, :w].astype(int)
        if (np.abs(x - y).max(axis=2) > 8).mean() < 0.01:
            return 'igual salvo 1 px de borde'
    return None


def parecida(a, b, umbral=0.08):
    """Misma figura con pequeñas diferencias del ajuste numérico: tras igualar el tamaño, menos del 8 % de los
    píxeles cambia de forma apreciable."""
    from PIL import Image
    import numpy as np
    A = Image.open(a).convert('L'); B = Image.open(b).convert('L').resize(A.size)
    return float((np.abs(np.asarray(A).astype(int) - np.asarray(B).astype(int)) > 60).mean()) < umbral


def buscar(carpeta, prefijo):
    c = sorted(Path(carpeta).glob(prefijo + '*.png'))
    return c[0] if c else None


# ── 1. Datos de la Release ──────────────────────────────────────────────────────────────────────────────────────
print('1. Datos de la Release «Datos-tesis»')
for nombre, (ruta, tam, huella) in NECESARIOS.items():
    destino = RAIZ / ruta
    if not (destino.exists() and destino.stat().st_size == tam):
        if DATOS:
            shutil.copy2(DATOS / nombre, destino)
        else:
            print(f'  descargando {nombre} ({tam / 2**20:.0f} MB)...', flush=True)
            try:
                urllib.request.urlretrieve(RELEASE + nombre, destino)
            except Exception as e:
                sys.exit(f'No se pudo descargar {RELEASE + nombre} ({e}).\n'
                         f'Descárguelo a mano desde la Release «Datos-tesis» y colóquelo en {ruta}.')
    if destino.stat().st_size != tam or sha256(destino) != huella:
        sys.exit(f'{ruta} no coincide con el publicado (tamaño o sha256). Vuelva a descargarlo.')
    print(f'  {ruta}: correcto')

# ── 2. Estructura de trabajo ────────────────────────────────────────────────────────────────────────────────────
print('2. Montando la carpeta reproduccion/')
D = TRAB / '3_Datos'
enlazar(RAIZ / 'data/corpus/dataset_emociones_v3.parquet', D / 'dataset_emociones_v3.parquet')
for f in (RAIZ / 'data/series').glob('econometric_dataset_*.csv'):
    enlazar(f, D / f.name)
enlazar(RAIZ / 'scripts/extraccion/cod_tesis.R', D / 'original/cod_tesis.R')
csv = D / 'ejercucion-r/noticias_completas_20251203.csv'
if not (csv.exists() and csv.stat().st_size == 666601548):
    print('  descomprimiendo la extracción (667 MB)...', flush=True)
    csv.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(RAIZ / NECESARIOS['noticias_completas_20251203.zip'][0]) as z:
        with z.open([n for n in z.namelist() if n.endswith('.csv')][0]) as fi, open(csv, 'wb') as fo:
            shutil.copyfileobj(fi, fo, 1 << 22)
for sub in ['analisis', 'corpus', 'figuras', 'figuras/anexo_a']:
    for f in (RAIZ / 'scripts' / sub).glob('*.py'):
        copiar_script(f, TRAB / 'scripts' / sub / f.name)
for f in (RAIZ / 'data/corpus').glob('lista_*.txt'):           # listas que lee revision_medios.py
    enlazar(f, TRAB / 'scripts/corpus' / f.name)
HV = TRAB / 'results/validacion_humana'                          # calc.py la busca dos carpetas por encima
for f in (RAIZ / 'results/validacion_humana').iterdir():
    if f.suffix in ('.csv', '.xlsx'):
        enlazar(f, HV / f.name)
    elif f.suffix == '.py':
        copiar_script(f, HV / f.name)
for interno, publicada in COPIADAS.items():
    enlazar(buscar(RAIZ / 'figures', publicada), TRAB / '5_Figuras' / interno)
# sensibilidad_corpus.py lee los archivos intermedios que genera regenerar_intermedios.py: figuras_v3.py usa el resultado publicado
enlazar(RAIZ / 'results/sensibilidad_corpus.json', TRAB / 'scripts/figuras/sensibilidad_corpus.json')

# ── 3 y 4. Ejecución y comparación ──────────────────────────────────────────────────────────────────────────────
linea('# Informe de reproducción')
linea()
linea(f'Fecha: {time.strftime("%Y-%m-%d %H:%M")}. Python {sys.version.split()[0]}.')
try:
    import numpy, scipy, pandas, statsmodels, pmdarima
    linea(f'numpy {numpy.__version__}, scipy {scipy.__version__}, pandas {pandas.__version__}, '
          f'statsmodels {statsmodels.__version__}, pmdarima {pmdarima.__version__}.')
except ImportError as e:
    sys.exit(f'Falta una biblioteca ({e}). Instale los requisitos con: pip install -r requirements.txt')
linea()
linea('| Paso | Resultado |')
linea('|---|---|')
print('3. Ejecutando los scripts y comparando con lo publicado')
S = TRAB / 'scripts'

if ejecutar('revision_medios.py', S / 'corpus/revision_medios.py'):
    import pandas as pd
    a = pd.read_csv(RAIZ / 'data/corpus/revision_medios.csv', encoding='utf-8-sig')
    b = pd.read_csv(S / 'corpus/revision_medios.csv', encoding='utf-8-sig')
    ok = a.equals(b)
    linea(f'| revision_medios.py | {"Coincide" if ok else "NO COINCIDE"}: revisión del país de las {es(len(a), 0)} fuentes (Tabla B.1) |')
    if not ok: fallos.append('revision_medios.csv distinto del publicado')

for nombre, script, salida in [('extraccion_check.py', 'corpus/extraccion_check.py', 'extraccion.json'),
                               ('extraccion_consultas.py', 'corpus/extraccion_consultas.py', 'extraccion_consultas.json')]:
    if ejecutar(nombre, S / script):
        comparar_json(nombre, RAIZ / 'results' / salida, (S / script).parent / salida)

arimax = None
if ejecutar('calc.py --corpus v3', S / 'analisis/calc.py', ['--corpus', 'v3']):
    # gemma/n_R5 y gemma/universo_R5 leen dataset_emociones.parquet, que genera regenerar_intermedios.py (dato opcional de calc.py)
    P, N, dif_arimax = comparar_json('calc.py --corpus v3 (Caps. 6 y 7)', RAIZ / 'results/calc_results_v3.json',
                                     S / 'analisis/calc_results_v3.json', aparte='/arimax', esperadas=('/gemma/n_R5', '/gemma/universo_R5'))
    arimax = (P, N, dif_arimax)
    shutil.copy2(S / 'analisis/calc_results_v3.json', S / 'figuras/calc_results_v3.json')
if ejecutar('calc_extra.py --corpus v3', S / 'analisis/calc_extra.py', ['--corpus', 'v3']):
    comparar_json('calc_extra.py --corpus v3', RAIZ / 'results/calc_extra_v3.json', S / 'analisis/calc_extra_v3.json')
if ejecutar('verify.py --corpus v3', S / 'analisis/verify.py', ['--corpus', 'v3']):
    comparar_json('verify.py --corpus v3 (comprobación a mano)', RAIZ / 'results/verify_v3.json', S / 'analisis/verify_v3.json')
salida = TRAB / 'results/estabilidad_ipi.json'
if ejecutar('estabilidad_ipi.py', S / 'analisis/estabilidad_ipi.py',
            [RAIZ / 'data/series/econometric_dataset_global_v3.csv', RAIZ / 'results/calc_results_v3.json', salida]):
    ep = json.loads((RAIZ / 'results/estabilidad_ipi.json').read_text(encoding='utf-8'))['resumen']
    en = json.loads(salida.read_text(encoding='utf-8'))['resumen']
    ok = (abs(ep['aic_min'] - en['aic_min']) < 0.5 and abs(ep['aic_max'] - en['aic_max']) < 0.5
          and ep['ira_positiva_y_significativa_en_todas'] == en['ira_positiva_y_significativa_en_todas']
          and sorted(ep['signos_tristeza']) == sorted(en['signos_tristeza']))
    linea(f'| estabilidad_ipi.py (ARIMAX del IPI, cinco optimizadores) | {"Coincide" if ok else "NO COINCIDE"} en las conclusiones: '
          f'AIC entre {es(en["aic_min"])} y {es(en["aic_max"])} (publicado: {es(ep["aic_min"])} y {es(ep["aic_max"])}); ira positiva y '
          f'significativa en las cinco: {"sí" if en["ira_positiva_y_significativa_en_todas"] else "no"}; tristeza con signo {" y ".join(en["signos_tristeza"]).replace("-", "−")} |')
    if not ok: fallos.append('estabilidad del IPI: cambian las conclusiones')

if ejecutar('_score_validation_v2.py', HV / '_score_validation_v2.py'):
    # El JSON publicado es un resumen redondeado a cuatro decimales; se comparan las mismas métricas
    pub = json.loads((RAIZ / 'results/validacion_humana/resultados_validacion_v2.json').read_text(encoding='utf-8'))
    new = json.loads((HV / 'resultados_validacion_v2.json').read_text(encoding='utf-8'))
    pares = []
    for a in ('A1', 'A2'):
        vp, vn = pub['annotators'][a]['vs_model'], new['annotators'][a]
        pares += [(f'{a} {m}', vp[m], vn['dominant'][m]) for m in ('accuracy', 'cohen_kappa', 'gwet_ac1', 'pabak')]
        pares += [(f'{a} Spearman {e}', vp['intensity_spearman'][e], vn['intensity_spearman'][e]['rho']) for e in vp['intensity_spearman']]
        pares.append((f'{a} Spearman conjunto', vp['intensity_spearman_pooled'], vn['intensity_spearman_pooled']['rho']))
    ip, inn = pub['inter_annotator_A1_vs_A2'], new['inter_rater']
    pares += [('A1-A2 acuerdo', ip['agreement'], inn['dominant']['accuracy']), ('A1-A2 kappa', ip['cohen_kappa'], inn['dominant']['cohen_kappa']),
              ('A1-A2 AC1', ip['gwet_ac1'], inn['dominant']['gwet_ac1']), ('A1-A2 Spearman', ip['intensity_spearman_pooled'], inn['intensity_pooled']['rho'])]
    malos = [p for p in pares if abs(p[1] - round(p[2], 4)) > 1e-9]
    linea(f'| _score_validation_v2.py (anotadores, Tabla 7.29) | {"Coincide" if not malos else "NO COINCIDE"}: '
          f'{len(pares)} métricas, redondeadas a cuatro decimales como en el JSON publicado |')
    if malos: fallos.append(f'validación humana: {malos[:5]}')

if ejecutar('figuras_v3.py', S / 'figuras/figuras_v3.py'):
    res = {}
    for interno, publicada in FIGURAS.items():
        g, p = TRAB / '5_Figuras/v3' / f'{interno}.png', buscar(RAIZ / 'figures', publicada)
        res[publicada] = comparar_png(g, p) if g.exists() and p else None
    ok = [k for k, v in res.items() if v]; mal = [k for k, v in res.items() if not v]
    casi = [k for k, v in res.items() if v and v != 'idéntica']
    linea(f'| figuras_v3.py (Cap. 7) | {"Coincide" if not mal else "NO COINCIDE"}: {len(ok)} de {len(res)} figuras iguales a las publicadas'
          + (f' ({len(ok) - len(casi)} idénticas píxel a píxel; {", ".join(casi)} con 1 px de diferencia en el borde)' if casi else ' (idénticas píxel a píxel)')
          + (f'; distintas: {", ".join(mal)}' if mal else '') + ' |')
    if mal: fallos.append(f'figuras distintas: {mal}')

if ejecutar('figuras_complementarias.py', RAIZ / 'scripts/figuras/figuras_complementarias.py', ['--salida', TRAB / 'figuras_complementarias']):
    res = {}
    for p in [buscar(RAIZ / 'figures', n) for n in ('figura_6_01', 'figura_6_02', 'figura_7_11', 'figura_7_21', 'figura_7_22')]:
        g = TRAB / 'figuras_complementarias' / p.name
        res[p.name[:11]] = None if not g.exists() else (comparar_png(g, p) or ('parecida' if parecida(p, g) else None))
    mal = [k for k, v in res.items() if not v]
    linea(f'| figuras_complementarias.py (Figuras 6.1, 6.2, 7.11, 7.21 y 7.22) | {"Coincide" if not mal else "NO COINCIDE"}: '
          f'{len(res) - len(mal)} de {len(res)} figuras iguales a las publicadas en contenido y diseño'
          + (f'; distintas: {", ".join(mal)}' if mal else '') + ' |')
    if mal: fallos.append(f'figuras complementarias distintas: {mal}')

if ANEXO_A:
    A = TRAB / 'anexo_a'
    for f in ('econometric_dataset_global_v3.csv', 'econometric_dataset_by_category_v3.csv'):
        enlazar(RAIZ / 'data/series' / f, A / '03_Datos' / f)
    enlazar(RAIZ / 'results/calc_results_v3.json', A / '04_Codigo_y_resultados/calc_results_v3.json')
    if ejecutar('refit.py (22 ARIMAX del Anexo A)', S / 'figuras/anexo_a/refit.py', [A, A / 'modelos.pkl']) and \
       ejecutar('figuras_anexo_a.py', S / 'figuras/anexo_a/figuras_anexo_a.py', [A / 'modelos.pkl', A / 'figuras']):
        res = {}
        for p in sorted((RAIZ / 'figures/anexo_a').glob('figura_A_*.png')):
            g = A / 'figuras' / p.name
            res[p.name] = None if not g.exists() else (comparar_png(g, p) or ('parecida' if parecida(p, g) else None))
        mal = [k for k, v in res.items() if not v]
        n_par = sum(v == 'parecida' for v in res.values())
        linea(f'| refit.py y figuras_anexo_a.py (Anexo A) | {"Coincide" if not mal else "NO COINCIDE"}: '
              f'{len(res) - len(mal)} de {len(res)} figuras iguales a las publicadas'
              + (f' ({n_par} con pequeñas diferencias en los valores ajustados, véase la nota sobre los ARIMAX)' if n_par else '')
              + (f'; distintas: {", ".join(mal)}' if mal else '') + ' |')
        if mal: fallos.append(f'figuras del Anexo A distintas: {mal}')
        comparar_json('figuras_anexo_a.json (órdenes y pies)', RAIZ / 'figures/anexo_a/figuras_anexo_a.json', A / 'figuras/figuras_anexo_a.json')

# ── Nota sobre los ARIMAX ───────────────────────────────────────────────────────────────────────────────────────
if arimax:
    P, N, dif = arimax
    bh_p = sorted((d['model'], d['term']) for d in json.loads((RAIZ / 'results/calc_results_v3.json').read_text(encoding='utf-8'))['arimax']['emo_q'])
    bh_n = sorted((d['model'], d['term']) for d in json.loads((S / 'analisis/calc_results_v3.json').read_text(encoding='utf-8'))['arimax']['emo_q'])
    nom = (P.get('/arimax/emo_nominal'), N.get('/arimax/emo_nominal'))
    linea()
    linea('**Nota sobre los ARIMAX.** La selección automática del orden (pmdarima) y la estimación por máxima verosimilitud '
          'dependen del optimizador numérico y, por tanto, de las versiones de numpy, scipy y de la máquina. '
          f'En esta ejecución difieren {len(dif)} valores de los ARIMAX. Coeficientes emocionales significativos sin corregir: '
          f'{nom[0]} publicados y {nom[1]} ahora. Coeficientes que superan la corrección de Benjamini y Hochberg: '
          + ('los mismos (' + '; '.join(f'{m}, {t}' for m, t in bh_p) + ').' if bh_p == bh_n else f'DISTINTOS ({bh_p} frente a {bh_n}).')
          + ' RMSE del IPI sin el primer mes (Tabla 7.12): ' + ' y '.join(
              es((lambda d: math.sqrt((d["n"] * d["rmse_all"] ** 2 - d["first_resid"] ** 2) / (d["n"] - 1)))(json.loads(f.read_text(encoding="utf-8"))["arimax"]["B"]["IPI"]), 2)
              for f in (RAIZ / 'results/calc_results_v3.json', S / 'analisis/calc_results_v3.json')) + ' (publicado y ahora).'
          + ' Por la misma razón, los valores ajustados de las Figuras A.1 a A.21 y algunas estimaciones de `estabilidad_ipi.py` '
          'cambian ligeramente. La tesis lo advierte en el apartado 7.5.2, y `results/estabilidad_ipi.json` muestra la sensibilidad del modelo del IPI.')
    if bh_p != bh_n:
        fallos.append('los coeficientes ARIMAX que superan Benjamini y Hochberg no coinciden')

linea()
linea('**Se ejecutan aparte** (véase el README): la extracción en R (159.060 consultas a Google News), la clasificación con '
      'RoBERTuito (`requirements-clasificacion.txt`, horas de cálculo), la validación con Gemma 3 (requiere Ollama) y los '
      'scripts de la auditoría del corpus, que leen los tres archivos intermedios que genera '
      '`scripts/corpus/regenerar_intermedios.py`. Los valores de las tablas están en `results/`.')
linea()
linea('**Resultado: TODO COINCIDE.**' if not fallos else '**Resultado: HAY DIFERENCIAS.**\n\n' + '\n'.join(f'- {f}' for f in fallos))
(TRAB / 'informe_reproduccion.md').write_text('\n'.join(informe) + '\n', encoding='utf-8')
print(f'\nInforme: {(TRAB / "informe_reproduccion.md").relative_to(RAIZ)}')
sys.exit(1 if fallos else 0)
