"""Figuras de los Capítulos 7 y 8 de la tesis, con el diseño de la versión final (Figuras 7.1, 7.2 y 8.1 a 8.31).

Dibuja cada figura a partir de los datos y resultados del repositorio (data/ y results/) y la guarda con el nombre
y el tamaño de la publicada en figures/ (15 cm de ancho a 300 ppp, Liberation Serif). Las figuras de la versión final
se dibujaron con scripts de trabajo que no se conservaron; este script las rehace con el mismo contenido y diseño, y
reproducir.py comprueba que coinciden con las publicadas (las diferencias se limitan a la posición de algún texto). Los modelos que hacen falta
(ARIMAX del IPC, VAR(6) y panel fijo de medios) se estiman con el mismo procedimiento que calc.py.

Los nombres de archivo y los números que admite el script conservan la numeración de trabajo, un capítulo por debajo de
la versión final de la tesis (figura_6_01 = Figura 7.1; figura_7_12 = Figura 8.12).

Uso: python scripts/figuras/figuras_tesis.py [--salida CARPETA] [números de trabajo, p. ej. 7.1 7.12 para las Figuras 8.1 y 8.12]
Por defecto escribe en reproduccion/figuras_tesis/. Necesita data/corpus/dataset_emociones_v3.parquet (Release «Datos-tesis»)."""
import argparse, json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.ticker import FuncFormatter
from matplotlib import font_manager
from matplotlib.patches import Rectangle, FancyArrowPatch, Circle

warnings.filterwarnings('ignore')
REPO = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument('--salida', type=Path, default=REPO / 'reproduccion' / 'figuras_tesis')
ap.add_argument('figuras', nargs='*')
A = ap.parse_args()
OUT = A.salida; OUT.mkdir(parents=True, exist_ok=True)

# ── Estilo común ──
for f in font_manager.findSystemFonts():
    if 'LiberationSerif' in f: font_manager.fontManager.addfont(f)
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Liberation Serif', 'Times New Roman', 'DejaVu Serif'],
                     'font.size': 10, 'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 9.5, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6,
                     'axes.edgecolor': '#3B3B3B', 'axes.labelcolor': '#333333', 'xtick.color': '#333333',
                     'ytick.color': '#333333', 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                     'axes.grid': False, 'grid.color': '#E3E3E3', 'grid.linewidth': 0.6, 'legend.frameon': False,
                     'savefig.dpi': 300, 'figure.dpi': 300, 'axes.unicode_minus': True,
                     'mathtext.fontset': 'custom', 'mathtext.rm': 'Liberation Serif', 'mathtext.it': 'Liberation Serif:italic',
                     'mathtext.cal': 'Liberation Serif', 'mathtext.sf': 'Liberation Serif', 'mathtext.tt': 'Liberation Serif', 'mathtext.bf': 'Liberation Serif:bold'})
NAVY, AMBAR, MALVA, VERDE, GRIS_C, CARBON, BERMELLON = '#1F4E79', '#E69F00', '#CC79A7', '#009E73', '#BDBDBD', '#3B3B3B', '#D55E00'
EMO_COL = {'anger': '#D55E00', 'sadness': '#1F4E79', 'joy': '#E69F00', 'fear': '#009E73', 'surprise': '#CC79A7',
           'disgust': '#3B3B3B', 'others': '#BDBDBD'}
EMO_ES = {'anger': 'Ira', 'fear': 'Miedo', 'joy': 'Alegría', 'sadness': 'Tristeza', 'surprise': 'Sorpresa', 'disgust': 'Asco', 'others': 'Neutral'}
CAT_ES = {'politica': 'Política', 'deporte': 'Deporte', 'sociedad': 'Sociedad', 'medioambiente': 'Medioambiente', 'economia': 'Economía', 'cultura': 'Cultura'}
CM = 1 / 2.54
NOMBRES = {
    '6.1': 'figura_6_01_linea_temporal_estudio_2014_2024_periodo', '6.2': 'figura_6_02_procedimiento_obtencion_preparacion_datos',
    '7.1': 'figura_7_01_evolucion_mensual_volumen_titulares_2014_2024', '7.2': 'figura_7_02_composicion_tematica_corpus_ano_publicacion',
    '7.3': 'figura_7_03_titulares_su_emocion_dominante_categoria_neutral', '7.4': 'figura_7_04_distribucion_probabilidades_seis_emociones_corpus_diagramas',
    '7.5': 'figura_7_05_evolucion_mensual_seis_emociones_diferenciadas_2014', '7.6': 'figura_7_06_media_movil_centrada_doce_meses_cuatro',
    '7.7': 'figura_7_07_indice_compuesto_negatividad_ira_miedo_tristeza', '7.8': 'figura_7_08_perfil_emocional_medio_periodos_anterior_pandemia',
    '7.9': 'figura_7_09_probabilidad_media_cada_emocion_categoria_tematica', '7.10': 'figura_7_10_evolucion_anual_emociones_principales_categoria_tematica',
    '7.11': 'figura_7_11_diagnostico_arimax_global_serie_observada_ajustada', '7.12': 'figura_7_12_funciones_impulso_respuesta_ortogonalizadas_var_6',
    '7.13': 'figura_7_13_descomposicion_varianza_error_prediccion_ipc_horizontes', '7.14': 'figura_7_14_contraste_portmanteau_escala_logaritmica_coeficientes_ecuacion',
    '7.15': 'figura_7_15_series_emocionales_mensuales_fechas_quiebre_marzo', '7.16': 'figura_7_16_medios_distintos_mes_e_indice_herfindahl',
    '7.17': 'figura_7_17_ira_corpus_completo_panel_fijo_236', '7.18': 'figura_7_18_descomposicion_variacion_2014_2024_cada_emocion',
    '7.19': 'figura_7_19_ira_alegria_mensuales_media_cada_regimen', '7.20': 'figura_7_20_variacion_emociones_2014_2024_contrastes_conjuntos',
    '7.21': 'figura_7_21_concordancia_anotadores_modelo_cohen_ac1_gwet', '7.22': 'figura_7_22_correlacion_spearman_intensidad_asignada_anotadores_probabilidad',
    '7.23': 'figura_7_23_emociones_dominantes_ano_titulares_emocion_diferenciada', '7.24': 'figura_7_24_emociones_dominantes_categoria_tematica_titulares_emocion',
    '7.25': 'figura_7_25_emociones_dominantes_quince_medios_mas_titulares', '7.26': 'figura_7_26_series_mensuales_emociones_principales_media_movil',
    '7.27': 'figura_7_27_correlaciones_pearson_probabilidad_media_mensual_emociones', '7.28': 'figura_7_28_medias_emocionales_mensuales_antes_2014_2019',
    '7.29': 'figura_7_29_perfil_emocional_tres_periodos_coordenadas_polares', '7.30': 'figura_7_30_contrastes_granger_pares_var_6_ordenados',
    '7.31': 'figura_7_31_volumen_mensual_titulares_barras_e_indice'}


def es(x, d=0):
    """Número con formato español (punto de millares y coma decimal)."""
    return f'{x:,.{d}f}'.replace(',', 'X').replace('.', ',').replace('X', '.')


def coma(ax, eje='y', d=None):
    from matplotlib.ticker import FuncFormatter
    fmt = FuncFormatter(lambda v, _: (es(v, d) if d is not None else f'{v:g}'.replace('.', ',')))
    (ax.yaxis if eje == 'y' else ax.xaxis).set_major_formatter(fmt)


def miles(ax, eje='y'):
    from matplotlib.ticker import FuncFormatter
    (ax.yaxis if eje == 'y' else ax.xaxis).set_major_formatter(FuncFormatter(lambda v, _: es(v)))


def guardar(fig, num):
    fig.savefig(OUT / f'{NOMBRES[num]}.png', dpi=300)
    c, k = num.split('.')
    plt.close(fig); print(f'  Figura {int(c) + 1}.{k} (archivo {NOMBRES[num]}.png)')   # número de la tesis


def lienzo(alto_px):
    """Figura de 1.771 px de ancho con coordenadas de píxel (origen arriba a la izquierda)."""
    f = plt.figure(figsize=(1771 / 300, alto_px / 300), dpi=300)
    a = f.add_axes([0, 0, 1, 1]); a.set_xlim(0, 1771); a.set_ylim(alto_px, 0); a.axis('off')
    return f, a


PT = 72 / 300   # puntos por píxel a 300 ppp


def pos(f, a, x0, y0, x1, y1):
    """Coloca unos ejes en píxeles de la figura (origen arriba a la izquierda), como en la versión publicada."""
    W, H = f.get_size_inches() * 300
    a.set_position([x0 / W, 1 - y1 / H, (x1 - x0) / W, (y1 - y0) / H])

# ── Datos ──
J = lambda f: json.load(open(REPO / f, encoding='utf-8'))
_cache = {}
def dato(nombre):
    if nombre not in _cache:
        if nombre == 'R': _cache[nombre] = J('results/calc_results_v3.json')
        elif nombre == 'X': _cache[nombre] = J('results/calc_extra_v3.json')
        elif nombre == 'S': _cache[nombre] = J('results/sensibilidad_corpus.json')
        elif nombre == 'G': _cache[nombre] = J('results/regimen_google.json')
        elif nombre == 'V': _cache[nombre] = J('results/validacion_humana/resultados_validacion_v2.json')
        elif nombre == 'glob':
            g = pd.read_csv(REPO / 'data/series/econometric_dataset_global_v3.csv', parse_dates=['Fecha'], encoding='utf-8-sig').set_index('Fecha').sort_index()
            g.index = pd.DatetimeIndex(g.index).to_period('M').to_timestamp(); _cache[nombre] = g
        elif nombre == 'cat':
            _cache[nombre] = pd.read_csv(REPO / 'data/series/econometric_dataset_by_category_v3.csv', parse_dates=['Fecha'], encoding='utf-8-sig')
        elif nombre == 'v3':
            v = pd.read_parquet(REPO / 'data/corpus/dataset_emociones_v3.parquet')
            v['Fecha'] = pd.to_datetime(v.anio.astype(str) + '-' + v.mes_pub.astype(str).str.zfill(2) + '-01')
            v['M'] = v.Medio.astype(str).str.strip(); _cache[nombre] = v
        elif nombre == 'rev':
            _cache[nombre] = pd.read_csv(REPO / 'data/corpus/revision_medios.csv', encoding='utf-8-sig')
        elif nombre == 'ec':
            _cache[nombre] = J('results/extraccion_consultas.json')
        elif nombre == 'ra':
            _cache[nombre] = J('results/raw_audit.json')
    return _cache[nombre]


# ═══════════════ Capítulo 7 de la tesis (archivos figura_6_*) ═══════════════
def fig_6_1():
    g = dato('glob')
    ini, fin = g.index.min(), g.index.max()
    covid, ucr = g.index[g.D_COVID == 1], g.index[g.D_UCRANIA == 1]
    meses = lambda m: ['enero', 'febrero', 'marzo', 'abril', 'mayo', 'junio', 'julio', 'agosto', 'septiembre', 'octubre', 'noviembre', 'diciembre'][m - 1]
    X0, X1 = 93, 1679
    px = lambda d: X0 + (d.year + (d.month - 1) / 12 - ini.year) * (X1 - X0) / (fin.year + 1 - ini.year)
    f, a = lienzo(744)
    GT = '#555555'
    a.add_patch(Rectangle((X0, 402), X1 - X0, 31, color=NAVY, zorder=2))
    for xx in (X0, X1): a.add_patch(Circle((xx, 417), 11, facecolor='white', edgecolor=NAVY, lw=4 * PT * 3, zorder=4))
    for yr in range(ini.year, fin.year + 2):
        xx = px(pd.Timestamp(yr, 1, 1))
        a.plot([xx, xx], [433, 458], color=CARBON, lw=2.2 * PT * 3 / 3 * 1.0)
        a.text(xx, 488, str(yr), ha='center', va='center', fontsize=37 * PT * 1.0, color='#333333')
    for xx, ha, d0, txt in [(X0, 'left', ini, 'Inicio del corpus'), (X1, 'right', fin, 'Fin del corpus')]:
        a.plot([xx, xx], [345, 402], color=NAVY, lw=1.2)
        a.text(xx, 254, txt, ha=ha, va='center', fontsize=39.5 * PT, color=NAVY, weight='bold')
        a.text(xx, 313, f'{meses(d0.month)} de {d0.year}', ha=ha, va='center', fontsize=34.7 * PT, color=GT)
    for d0, txt, col, ha, caja, nombre in [(covid[0], 'Pandemia de COVID-19', BERMELLON, 'right', covid, 'D_COVID'),
                                          (ucr[0], 'Guerra de Ucrania', CARBON, 'left', ucr, 'D_UCRANIA')]:
        xx = px(d0)
        a.plot([xx, xx], [210, 404], color=col, lw=1.2, zorder=3)
        a.add_patch(Circle((xx, 417), 12, facecolor='white', edgecolor=col, lw=1.6, zorder=5))
        a.text(xx, 118, txt, ha=ha, va='center', fontsize=39.5 * PT, color=col, weight='bold')
        a.text(xx, 177, f'{meses(d0.month)} de {d0.year}', ha=ha, va='center', fontsize=34.7 * PT, color=GT)
        a.plot([xx, xx], [433, 561], color=col, lw=0.9, ls=(0, (1, 2)))
        x1 = px(caja[-1] + pd.offsets.MonthBegin(1))
        a.add_patch(Rectangle((xx, 561), x1 - xx, 61, color=col, alpha=0.85, lw=0))
        a.text((xx + x1) / 2, 589, nombre, ha='center', va='center', fontsize=35 * PT, color='white', weight='bold')
        a.text((xx + x1) / 2, 650, f'{len(caja)} meses', ha='center', va='center', fontsize=35 * PT, color=GT)
    a.text(X0, 589, 'Variables ficticias', ha='left', va='center', fontsize=34.7 * PT, color='#333333', style='italic')
    guardar(f, '6.1')


def fig_6_2():
    EC, RA, R = dato('ec'), dato('ra'), dato('R')
    n_rev, n_mes = len(dato('rev')), len(dato('glob'))
    pasos = [('1', 'Extracción en R', 'desde Google News', f'{es(EC["consultas_disenadas"])} consultas', f'{es(RA["csv_filas"])} registros', False),
             ('2', 'Paso a Excel', 'y medio de cada titular', f'{es(RA["tratada_filas"])} filas', None, False),
             ('3', 'Revisión del país', 'de las fuentes', f'{es(n_rev)} fuentes', 'con 50 titulares o más', False),
             ('4', 'Filtro de medios', 'españoles, 2014-2024', f'{es(R["N"])} titulares', f'{es(R["c6"]["n_medios"])} medios', True),
             ('5', 'Clasificación', 'con RoBERTuito', '7 probabilidades', 'por titular', False),
             ('6', 'Agregación', 'mensual', f'{n_mes} meses', None, False),
             ('7', 'Unión de datos', 'con variables económicas', f'{n_mes} observaciones', None, True)]
    f, a = lienzo(1062)
    W, H, HC = 375, 303, 72
    pos = [(31 + i * 437, 176) for i in range(4)] + [(249 + i * 437, 626) for i in range(3)]
    for (x, y), (n, tit, l1, l2, l3, rel) in zip(pos, pasos):
        a.add_patch(Rectangle((x, y), W, H, facecolor='#E9EEF4' if rel else 'white', edgecolor=NAVY, lw=1.4))
        a.add_patch(Rectangle((x, y), W, HC, facecolor=NAVY, edgecolor=NAVY, lw=1.4))
        a.text(x + 22, y + HC / 2, n, ha='left', va='center', fontsize=41 * PT, color='white', weight='bold')
        a.text(x + W / 2 + 20, y + HC / 2, tit, ha='center', va='center', fontsize=37 * PT, color="white", weight="bold")
        a.text(x + W / 2, y + 110, l1, ha='center', va='center', fontsize=34.7 * PT, color='#333333')
        if l3: a.text(x + W / 2, y + 182, l2, ha='center', va='center', fontsize=34.7 * PT, color=NAVY, weight='bold'); a.text(x + W / 2, y + 238, l3, ha='center', va='center', fontsize=34.7 * PT, color=NAVY)
        else: a.text(x + W / 2, y + 208, l2, ha='center', va='center', fontsize=34.7 * PT, color=NAVY, weight='bold')
    fl = dict(arrowstyle='-|>', mutation_scale=9, color='#8C8C8C', lw=1.2, shrinkA=0, shrinkB=0)
    for i in (0, 1, 2, 4, 5):
        x = pos[i][0] + W; y = pos[i][1] + 151
        a.add_patch(FancyArrowPatch((x + 13, y), (x + 45, y), **fl))
    xa, xb = pos[3][0] + W / 2, pos[4][0] + W / 2
    a.plot([xa, xa, xb], [pos[3][1] + H + 4, 539, 539], color='#8C8C8C', lw=1.2)
    a.add_patch(FancyArrowPatch((xb, 539), (xb, pos[4][1] - 18), **fl))
    for x0, x1, y, yt, txt in [(29, 843, 120, 86, 'Obtención'), (902, 1717, 120, 86, 'Depuración'), (247, 1498, 963, 990, 'Medición y unión')]:
        a.plot([x0, x1], [y, y], color=NAVY, lw=0.9)
        a.text((x0 + x1) / 2, yt, txt, ha='center', va='center', fontsize=34.7 * PT, color=NAVY, style='italic')
    guardar(f, '6.2')


# ═══════════════ Capítulo 8 de la tesis (archivos figura_7_*) ═══════════════
def fig_7_1():
    g = dato('glob')
    f, a = plt.subplots(figsize=(15 * CM, 708 / 300))
    a.bar(g.index, g.n_titulares, width=24, color=NAVY, align='edge')
    a.axvline(pd.Timestamp('2020-03-01'), color=BERMELLON, ls='--', lw=1.3, label='Inicio de la pandemia (marzo de 2020)')
    a.axvline(pd.Timestamp('2022-02-01'), color=CARBON, ls=':', lw=1.3, label='Invasión de Ucrania (febrero de 2022)')
    a.set_ylabel('Titulares por mes'); a.set_ylim(0, 7000); miles(a)
    a.set_xlim(pd.Timestamp('2013-11-25'), pd.Timestamp('2025-01-30'))
    a.grid(axis='y'); a.set_axisbelow(True); a.legend(loc='upper left')
    pos(f, a, 183, 35, 1758, 632); guardar(f, '7.1')


def fig_7_2():
    c = dato('cat'); c['anio'] = c.Fecha.dt.year
    t = c.pivot_table(index='anio', columns='categoria', values='n_titulares', aggfunc='sum')
    t = t.div(t.sum(axis=1), axis=0) * 100
    orden = ['politica', 'deporte', 'sociedad', 'medioambiente', 'cultura', 'economia']
    col = dict(zip(orden, [NAVY, AMBAR, MALVA, VERDE, GRIS_C, CARBON]))
    f, a = plt.subplots(figsize=(15 * CM, 814 / 300))
    base = np.zeros(len(t))
    for k in orden:
        a.bar(t.index.astype(str), t[k], bottom=base, color=col[k], edgecolor='white', lw=0.8, width=0.72, label=CAT_ES[k]); base += t[k].values
    a.set_ylim(0, 100); a.set_ylabel('Titulares del año')
    from matplotlib.ticker import FuncFormatter
    a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:.0f} %'))
    f.legend(*a.get_legend_handles_labels(), loc='center', bbox_to_anchor=(0.531, 0.06), ncol=6, handlelength=1.2, columnspacing=1.3)
    a.spines['bottom'].set_visible(False); a.tick_params(axis='x', length=0)
    pos(f, a, 196, 24, 1682, 669); guardar(f, '7.2')


def fig_7_3():
    v = dato('v3'); d = v.dominant_emotion[v.dominant_emotion != 'others'].value_counts()
    tot = d.sum(); d = d.sort_values()
    f, a = plt.subplots(figsize=(15 * CM, 708 / 300))
    a.barh([EMO_ES[e] for e in d.index], d.values, color=[EMO_COL[e] for e in d.index], height=0.66)
    for i, (e, n) in enumerate(d.items()):
        a.text(n + 90, i, f'{es(n)}  ({es(100 * n / tot, 1)} %)', va='center', fontsize=10, color='#333333')
    a.set_xlim(0, 8600); a.set_xlabel('Titulares'); miles(a, 'x')
    a.grid(axis='x'); a.set_axisbelow(True); a.spines['left'].set_visible(False); a.tick_params(axis='y', length=0)
    f.tight_layout(pad=0.3); guardar(f, '7.3')


def fig_7_4():
    v = dato('v3'); orden = ['anger', 'sadness', 'joy', 'fear', 'surprise', 'disgust']
    f, a = plt.subplots(figsize=(15 * CM, 814 / 300))
    b = a.boxplot([v[e].values for e in orden], showfliers=False, patch_artist=True, widths=0.5,
                  medianprops=dict(color='white', lw=2), whiskerprops=dict(color='#555555', lw=1),
                  capprops=dict(color='#555555', lw=1), boxprops=dict(lw=0))
    for p_, e in zip(b['boxes'], orden): p_.set_facecolor(EMO_COL[e])
    a.set_xticklabels([EMO_ES[e] for e in orden]); a.set_ylim(0, 0.03); coma(a, d=3)
    a.set_ylabel('Probabilidad asignada'); a.grid(axis='y'); a.set_axisbelow(True); a.tick_params(axis='x', length=0)
    f.tight_layout(pad=0.3); guardar(f, '7.4')


PAND, UCR = pd.Timestamp('2020-03-01'), pd.Timestamp('2022-02-01')
GRIS_L = '#909090'
ES_COL = {'Ira': 'anger', 'Miedo': 'fear', 'Alegría': 'joy', 'Tristeza': 'sadness', 'Sorpresa': 'surprise', 'Asco': 'disgust'}


def lineas_eventos(a, rotulos=False, y=None):
    a.axvline(PAND, color=GRIS_L, ls='--', lw=0.9, label='Pandemia (marzo de 2020)')
    a.axvline(UCR, color=GRIS_L, ls=':', lw=1.1, label='Ucrania (febrero de 2022)')
    if rotulos:
        for d, t in [(PAND, 'Pandemia'), (UCR, 'Ucrania')]:
            a.text(d + pd.Timedelta(days=25), y, t, color='#555555', fontsize=9, va='top')


def media_movil(s, n=12):
    return s.rolling(n, center=True).mean()


def fig_7_5():
    g = dato('glob')
    f, axs = plt.subplots(3, 2, figsize=(15 * CM, 1381 / 300), sharex=True, sharey=True)
    for i, (ax, e) in enumerate(zip(axs.ravel(), ['Ira', 'Tristeza', 'Alegría', 'Miedo', 'Sorpresa', 'Asco'])):
        ax.plot(g.index, g[e], color=EMO_COL[ES_COL[e]], lw=1.2)
        lineas_eventos(ax)
        ax.set_title(e, loc='left', fontsize=10, pad=2, x=0.0)
        ax.grid(axis='y'); ax.set_axisbelow(True); ax.set_ylim(0, 0.04); coma(ax, d=2)
        r, c = divmod(i, 2)
        pos(f, ax, 195 + c * 809, 48 + r * 447, 951 + c * 809, 411 + r * 447)
    axs[2, 1].legend(handles=axs[2, 1].lines[1:3], loc='upper left', fontsize=9, handlelength=2.4)
    f.text(10 / 1771, 0.5, 'Probabilidad media mensual', rotation=90, va='center', ha='left', fontsize=10, color='#333333')
    guardar(f, '7.5')


def fig_7_6():
    g = dato('glob')
    f, a = plt.subplots(figsize=(15 * CM, 814 / 300))
    for e in ['Ira', 'Tristeza', 'Alegría', 'Miedo']:
        m = media_movil(g[e]); c = EMO_COL[ES_COL[e]]
        a.plot(g.index, m, color=c, lw=1.8)
        u = m.dropna(); a.text(u.index[-1] + pd.Timedelta(days=60), u.iloc[-1], e, color=c, va='center', fontsize=9.8)
    lineas_eventos(a, rotulos=True, y=0.0352)
    a.set_ylim(0.010, 0.035); a.set_xlim(pd.Timestamp('2014-01-01'), pd.Timestamp('2025-07-15')); coma(a, d=3)
    a.set_ylabel('Media móvil de 12 meses'); a.grid(axis='y'); a.set_axisbelow(True)
    pos(f, a, 183, 24, 1757, 738); guardar(f, '7.6')


def fig_7_7():
    g = dato('glob'); neg = g['Ira'] + g['Miedo'] + g['Tristeza']
    f, (a1, a2) = plt.subplots(2, 1, figsize=(15 * CM, 1275 / 300), sharex=True)
    a1.plot(g.index, neg, color='#A0A0A0', lw=0.9, label='Mensual')
    a1.plot(g.index, media_movil(neg), color=CARBON, lw=1.8, label='Media móvil de 12 meses')
    lineas_eventos(a1, rotulos=True, y=0.0865)
    a1.set_ylim(0.040, 0.085); coma(a1, d=3); a1.set_ylabel('Índice'); a1.grid(axis='y'); a1.set_axisbelow(True)
    a1.legend(handles=a1.lines[:2], loc='lower right', ncol=2, columnspacing=2.5)
    a1.set_title('Índice mensual y media móvil', loc='left', fontsize=10, pad=4)
    base = 0
    for e in ['Ira', 'Miedo', 'Tristeza']:
        m = media_movil(g[e]); c = EMO_COL[ES_COL[e]]
        a2.fill_between(g.index, base, base + m, color=c, alpha=0.9, lw=0)
        u = (base + m / 2).dropna(); a2.text(u.index[-1] + pd.Timedelta(days=40), u.iloc[-1] if e != 'Ira' else u.iloc[-1], e, color=c, va='center', fontsize=9.8)
        base = base + m
    lineas_eventos(a2)
    a2.set_ylim(0, 0.075); coma(a2, d=2); a2.set_ylabel('Media móvil'); a2.grid(axis='y'); a2.set_axisbelow(True)
    a2.set_title('Aportación de cada emoción a la media móvil', loc='left', fontsize=10, pad=4)
    a2.set_xlim(pd.Timestamp('2014-01-01'), pd.Timestamp('2025-07-15'))
    pos(f, a1, 190, 60, 1748, 618); pos(f, a2, 190, 714, 1748, 1199); guardar(f, '7.7')


def periodos(s):
    return [s[(s.index.year >= a) & (s.index.year <= b)].mean() for a, b in [(2014, 2019), (2020, 2021), (2022, 2024)]]


def fig_7_8():
    g = dato('glob')
    f, a = plt.subplots(figsize=(15 * CM, 744 / 300))
    em = ['Ira', 'Tristeza', 'Alegría', 'Miedo']
    for i, e in enumerate(em):
        y = len(em) - 1 - i; c = EMO_COL[ES_COL[e]]; v = periodos(g[e])
        a.plot([min(v), max(v)], [y, y], color=c, alpha=0.55, lw=1.6, zorder=1)
        a.scatter(v[0], y, s=95, facecolor='white', edgecolor=c, lw=1.6, zorder=3, marker='o')
        a.scatter(v[1], y, s=85, facecolor=c, alpha=0.45, edgecolor='none', zorder=3, marker='s')
        a.scatter(v[1], y, s=85, facecolor='none', edgecolor=c, lw=1.6, zorder=4, marker='s')
        a.scatter(v[2], y, s=120, facecolor=c, edgecolor=c, zorder=3, marker='D')
    a.set_yticks(range(len(em))); a.set_yticklabels(em[::-1]); a.set_ylim(-0.6, 3.6)
    a.set_xlim(0.010, 0.033); coma(a, 'x', d=3); a.set_xlabel('Probabilidad media mensual')
    a.grid(axis='x'); a.set_axisbelow(True); a.spines['left'].set_visible(False); a.tick_params(axis='y', length=0)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker='o', ls='', ms=9, mfc='white', mec=CARBON, mew=1.5),
         Line2D([], [], marker='s', ls='', ms=9, mfc='#A0A0A0', mec=CARBON, mew=1.5),
         Line2D([], [], marker='D', ls='', ms=9, mfc=CARBON, mec=CARBON)]
    f.legend(h, ['Antes de la pandemia (2014-2019)', 'Pandemia (2020-2021)', 'Después de la pandemia (2022-2024)'],
             loc='center', bbox_to_anchor=(0.5, 0.045), ncol=3, columnspacing=1.6, handletextpad=0.4, fontsize=9.2)
    pos(f, a, 227, 11, 1544, 522); guardar(f, '7.8')


def fig_7_9():
    v = dato('v3'); orden_e = ['anger', 'sadness', 'joy', 'fear', 'surprise', 'disgust']
    orden_c = ['politica', 'deporte', 'sociedad', 'medioambiente', 'cultura', 'economia']
    t = v.groupby('categoria')[orden_e].mean().loc[orden_c]
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list('b', ['#F4F7FB', NAVY])
    f, a = lienzo(885)
    X0, Y0, CW, RH, G = 280, 66, 246.2, 133.4, 6
    for j, e in enumerate(orden_e):
        col = t[e]; lo, hi = col.min(), col.max()
        a.text(X0 + j * CW + CW / 2, 26, EMO_ES[e], ha='center', va='center', fontsize=10, color='#333333')
        for i, c in enumerate(orden_c):
            z = (col[c] - lo) / (hi - lo)
            a.add_patch(Rectangle((X0 + j * CW + G / 2, Y0 + i * RH + G / 2), CW - G, RH - G, color=cmap(z), lw=0))
            a.text(X0 + j * CW + CW / 2, Y0 + i * RH + RH / 2, es(col[c], 4), ha='center', va='center', fontsize=10,
                   color='white' if z > 0.5 else '#222222', weight='bold' if col[c] == hi else 'normal')
    for i, c in enumerate(orden_c):
        a.text(X0 - 14, Y0 + i * RH + RH / 2, CAT_ES[c], ha='right', va='center', fontsize=10, color='#333333')
    guardar(f, '7.9')


def fig_7_10():
    v = dato('v3'); orden_c = ['politica', 'deporte', 'sociedad', 'medioambiente', 'cultura', 'economia']
    em = ['anger', 'sadness', 'joy', 'fear']
    t = v.groupby(['categoria', 'anio'])[em].mean()
    f, axs = plt.subplots(2, 3, figsize=(15 * CM, 1098 / 300), sharex=True, sharey=True)
    for k, (ax, c) in enumerate(zip(axs.ravel(), orden_c)):
        d = t.loc[c]
        for e in em: ax.plot(d.index, d[e], color=EMO_COL[e], lw=1.4, marker='o', ms=3, label=EMO_ES[e])
        ax.set_title(CAT_ES[c], loc='left', fontsize=10, pad=2)
        ax.set_ylim(0, 0.095); ax.set_yticks([0, 0.02, 0.04, 0.06, 0.08]); coma(ax, d=2)
        ax.set_xticks([2014, 2019, 2024]); ax.grid(axis='y'); ax.set_axisbelow(True)
        r, cc = divmod(k, 3)
        pos(f, ax, 195 + cc * 539, 50 + r * 501, 674 + cc * 539, 457 + r * 501)
    f.legend(*axs[0, 0].get_legend_handles_labels(), loc='center', bbox_to_anchor=(0.43, 0.033), ncol=4, columnspacing=2.2, handlelength=2.2)
    f.text(10 / 1771, 0.53, 'Probabilidad media anual', rotation=90, va='center', ha='left', fontsize=10, color='#333333')
    guardar(f, '7.10')


IPC = 'IPC_ECOICOP Índice General'


def arimax_ipc():
    """ARIMAX global del IPC con el orden y la constante de calc_results_v3.json (procedimiento de refit.py)."""
    from pmdarima import ARIMA
    g, R = dato('glob'), dato('R'); j = R['arimax']['B'][IPC]; order = tuple(j['order'])
    EXO = ['Ira', 'Miedo', 'Tristeza', 'Alegría', 'D_COVID', 'D_UCRANIA']
    mk = g[IPC].notna() & g[EXO].notna().all(axis=1); y, X = g.loc[mk, IPC], g.loc[mk, EXO]
    icpt = j['k'] == X.shape[1] + order[0] + order[2] + 2
    m = ARIMA(order=order, method='lbfgs', maxiter=50, with_intercept=icpt, suppress_warnings=True).fit(y, X=X)
    aj = pd.Series(np.asarray(m.predict_in_sample(X=X)), index=y.index)
    res = (y - aj).iloc[1:] if order[1] == 1 else (y - aj)   # sin el mes de inicialización del filtro
    return y, aj.loc[res.index], res


def fig_7_11():
    from scipy import stats
    y, aj, res = arimax_ipc()
    f, axs = plt.subplots(2, 2, figsize=(15 * CM, 1275 / 300))
    a = axs[0, 0]; a.plot(y.index, y, color=NAVY, lw=1.8, label='Observado'); a.plot(aj.index, aj, color=AMBAR, lw=1.3, ls='--', label='Ajustado')
    a.legend(loc='upper left'); a.set_title('IPC general', loc='left', fontsize=10, pad=3); a.set_yticks([100, 110])
    a = axs[0, 1]; a.plot(res.index, res, color=CARBON, lw=1.0); a.axhline(0, color='#7F7F7F', lw=0.8)
    k = res.idxmax(); a.text(k - pd.Timedelta(days=60), res.max() * 0.93, 'Marzo de 2022' if k == pd.Timestamp('2022-03-01') else f'{k:%m/%Y}', ha='right', va='center', fontsize=9, color='#555555')
    a.set_title('Residuos', loc='left', fontsize=10, pad=3); a.set_yticks([-2, 0, 2])
    a = axs[1, 0]; a.hist(res, bins=25, color=NAVY, alpha=0.85, edgecolor='white', lw=0.6)
    a.set_title('Distribución de los residuos', loc='left', fontsize=10, pad=3); a.set_xlabel('Residuo'); a.set_ylabel('Frecuencia')
    a = axs[1, 1]; (osm, osr), (sl, ic, _) = stats.probplot(res.values, dist='norm')
    a.plot(osm, sl * osm + ic, color='#8C8C8C', lw=1.2); a.scatter(osm, osr, s=9, color=NAVY, zorder=3)
    a.set_title('Gráfico de cuantiles (Q-Q)', loc='left', fontsize=10, pad=3); a.set_xlabel('Cuantiles teóricos de la normal'); a.set_ylabel('Cuantiles de los residuos')
    a.set_yticks([-2, 0, 2])
    for a in axs.ravel():
        a.grid(axis='y'); a.set_axisbelow(True); coma(a)
    coma(axs[1, 0], 'x'); coma(axs[1, 1], 'x')
    for (r, c), a in np.ndenumerate(axs):
        pos(f, a, 134 + c * 899, 53 + r * 619, 862 + c * 895, 526 + r * 619)
    guardar(f, '7.11')


def var6():
    from statsmodels.tsa.api import VAR
    g = dato('glob'); N = ['CPI', 'Anger', 'Fear', 'Sadness', 'Joy']
    L = g[[IPC, 'Ira', 'Miedo', 'Tristeza', 'Alegría']].copy(); L.columns = N; L.index.freq = 'MS'
    X = L.diff().dropna(); X.index.freq = 'MS'
    return N, VAR(X).fit(6)


def fig_7_12():
    N, r6 = var6(); irf = r6.irf(12); se = irf.stderr(orth=True)
    EN = dict(zip(N, ['IPC', 'Ira', 'Miedo', 'Tristeza', 'Alegría'])); CE = dict(zip(N[1:], ['anger', 'fear', 'sadness', 'joy']))
    f, axs = plt.subplots(2, 4, figsize=(15 * CM, 1098 / 300), sharex=True, sharey='row')
    h = np.arange(13)
    for j, emo in enumerate(N[1:]):
        for row, (imp, resp, k) in enumerate([(emo, 'CPI', 1), ('CPI', emo, 1000)]):
            a = axs[row, j]; c = EMO_COL[CE[emo]]
            i_, r_ = N.index(imp), N.index(resp); v = irf.orth_irfs[:, r_, i_] * k; s = se[:, r_, i_] * k
            a.fill_between(h, v - 1.96 * s, v + 1.96 * s, color=c, alpha=0.18, lw=0)
            a.axhline(0, color='#7F7F7F', lw=0.9); a.plot(h, v, color=c, lw=1.8)
            sig = (np.abs(v) > 1.96 * s) & (h > 0); a.scatter(h[sig], v[sig], color=c, s=22, zorder=4)
            t = f'{EN[imp]} → {EN[resp]}' if row == 0 else f'IPC → {EN[resp].lower()}'
            a.set_title(t, loc='left', fontsize=10, pad=3); a.grid(axis='y'); a.set_axisbelow(True)
            a.set_xticks([0, 3, 6, 9, 12]); a.set_xlim(0, 12)
            if row == 1: a.set_xlabel('Meses')
            pos(f, a, 199 + j * 391, 85 + row * 461, 533 + j * 391, 472 + row * 461)
    axs[0, 0].set_ylim(-0.27, 0.25); axs[0, 0].set_yticks([-0.2, 0, 0.2]); coma(axs[0, 0], d=1)
    axs[1, 0].set_ylim(-1.9, 1.9); axs[1, 0].set_yticks([-1, 0, 1]); coma(axs[1, 0], d=1)
    axs[0, 0].set_ylabel('Puntos del IPC'); axs[1, 0].set_ylabel('Probabilidad (milésimas)')
    guardar(f, '7.12')


def fig_7_13():
    fe = dato('R')['var']['fevd']; H = range(1, 13)
    d = pd.DataFrame([fe[str(h)] for h in H], index=list(H), columns=['CPI', 'anger', 'fear', 'sadness', 'joy']) * 100
    f, a = plt.subplots(figsize=(15 * CM, 921 / 300))
    base = np.zeros(12)
    for k, c in [('CPI', '#D3D3D3'), ('anger', EMO_COL['anger']), ('fear', EMO_COL['fear']), ('sadness', EMO_COL['sadness']), ('joy', EMO_COL['joy'])]:
        a.bar(d.index, d[k], bottom=base, color=c, width=0.7, edgecolor='white', lw=0.6); base += d[k].values
    for h in H: a.text(h, 102, es(abs(100 - d.loc[h, 'CPI']), 1), ha='center', va='bottom', fontsize=9, color='#555555')
    ult = d.loc[12]; acum = 0
    for k, nom in [('CPI', 'IPC'), ('anger', 'Ira'), ('fear', 'Miedo'), ('sadness', 'Tristeza'), ('joy', 'Alegría')]:
        yc = acum + ult[k] / 2; acum += ult[k]
        yt = {'CPI': yc, 'anger': yc, 'fear': yc + 1.5, 'sadness': yc + 3.2, 'joy': yc + 4}[k]
        a.text(12.55, yt, f'{nom} {es(ult[k], 1)} %', va='center', fontsize=9.5, color='#333333')
    a.set_xticks(list(H)); a.set_xlim(0.4, 12.6); a.set_ylim(0, 100)
    from matplotlib.ticker import FuncFormatter
    a.set_yticks([0, 25, 50, 75, 100]); a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:.0f} %'))
    a.set_ylabel('Varianza del error del IPC'); a.set_xlabel('Horizonte de predicción (meses)')
    a.spines['bottom'].set_visible(False); a.tick_params(axis='x', length=0)
    pos(f, a, 229, 112, 1214, 773); guardar(f, '7.13')


def fig_7_14():
    pm = {int(k): v for k, v in dato('R')['var']['portm_sweep'].items()}
    f, (a1, a2) = plt.subplots(1, 2, figsize=(15 * CM, 744 / 300))
    o = list(pm); p = list(pm.values())
    a1.plot(o, p, color='#BDBDBD', lw=1.4, zorder=1)
    a1.scatter(o, p, color=['#7F7F7F' if k != 6 else NAVY for k in o], s=16, zorder=3)
    a1.axhline(0.05, color=BERMELLON, ls='--', lw=1.2)
    a1.text(8.35, 0.05 * 1.6, 'p = 0,05', ha='right', va='bottom', fontsize=9, color=BERMELLON)
    a1.text(6, pm[6] * 4, es(pm[6], 3), ha='center', va='bottom', fontsize=9, color=NAVY)
    a1.set_yscale('log'); a1.set_ylim(1e-12, 1); a1.set_yticks([1e-12, 1e-9, 1e-6, 1e-3, 1])
    a1.set_yticklabels([r'$10^{-12}$', r'$10^{-9}$', r'$10^{-6}$', r'$10^{-3}$', '1']); a1.minorticks_off()
    a1.set_xticks(o); a1.set_xlabel('Rezagos del VAR'); a1.set_ylabel('Valor p (escala logarítmica)')
    a1.set_title('Contraste de Portmanteau', loc='left', fontsize=10, pad=3); a1.grid(axis='y'); a1.set_axisbelow(True)
    n = len(dato('glob')) - 1
    r = [(5 * k + 1) / (n - k) for k in o]
    a2.bar(o, r, color=[NAVY if k == 6 else '#BDBDBD' for k in o], width=0.65)
    for k in (2, 4, 6): a2.text(k, r[k - 1] + 0.006, f'{5 * k + 1}/{n - k}', ha='center', va='bottom', fontsize=9, color='#333333')
    a2.set_xticks(o); a2.set_xlabel('Rezagos del VAR'); a2.set_ylabel('Coeficientes / observaciones'); coma(a2, d=1)
    a2.set_yticks([0, 0.1, 0.2, 0.3]); a2.set_title('Parámetros por ecuación', loc='left', fontsize=10, pad=3)
    a2.grid(axis='y'); a2.set_axisbelow(True); a2.spines['bottom'].set_visible(True)
    pos(f, a1, 212, 85, 863, 581); pos(f, a2, 1077, 86, 1728, 581); guardar(f, '7.14')


def fig_7_15():
    g = dato('glob')
    f, axs = plt.subplots(2, 2, figsize=(15 * CM, 1169 / 300), sharex=True, sharey=True)
    for k, (ax, e) in enumerate(zip(axs.ravel(), ['Ira', 'Miedo', 'Tristeza', 'Alegría'])):
        c = EMO_COL[ES_COL[e]]
        ax.plot(g.index, g[e], color=c, lw=0.8, alpha=0.4); ax.plot(g.index, media_movil(g[e]), color=c, lw=1.8)
        ax.axvline(pd.Timestamp('2020-03-01'), color=CARBON, lw=1.0)
        ax.axvline(pd.Timestamp('2021-12-01'), color=CARBON, lw=1.0, ls='--')
        ax.axvline(pd.Timestamp('2022-02-01'), color=CARBON, lw=1.1, ls=':')
        ax.set_title(e, loc='left', fontsize=10, pad=3); ax.set_ylim(0, 0.04); ax.set_yticks([0, 0.02, 0.04]); coma(ax, d=2)
        ax.grid(axis='y'); ax.set_axisbelow(True)
        r, c_ = divmod(k, 2)
        if c_ == 0: ax.set_ylabel('Probabilidad media')
        pos(f, ax, 196 + c_ * 797, 86 + r * 482, 931 + c_ * 797, 462 + r * 482)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=CARBON, lw=1.0), Line2D([], [], color=CARBON, lw=1.0, ls='--'), Line2D([], [], color=CARBON, lw=1.1, ls=':'),
         Line2D([], [], color='#BDBDBD', lw=0.9), Line2D([], [], color='#7F7F7F', lw=1.8)]
    t = ['Marzo de 2020 (Chow)', 'Diciembre de 2021 (sup-F)', 'Febrero de 2022 (Chow)', 'Serie mensual', 'Media móvil de doce meses']
    o = [0, 3, 1, 4, 2]   # la leyenda se rellena por columnas: así queda por filas
    f.legend([h[i] for i in o], [t[i] for i in o], loc='upper left', bbox_to_anchor=(95 / 1771, 1 - 1040 / 1169), ncol=3,
             columnspacing=1.2, handlelength=2.4, fontsize=9)
    guardar(f, '7.15')


def fig_7_16():
    v = dato('v3')
    med = v.groupby('Fecha').M.nunique()
    cuota = v.groupby(['Fecha', 'M']).size() / v.groupby('Fecha').size()
    hhi = (cuota ** 2).groupby(level=0).sum()
    f, (a1, a2) = plt.subplots(2, 1, figsize=(15 * CM, 1098 / 300), sharex=True)
    CIERRE, REGRESO = pd.Timestamp('2014-12-16'), pd.Timestamp('2022-06-21')
    for a, s_ in [(a1, med), (a2, hhi)]:
        a.plot(s_.index, s_, color=NAVY, lw=0.9, alpha=0.45); a.plot(s_.index, media_movil(s_), color=NAVY, lw=1.8)
        a.axvline(CIERRE, color=CARBON, ls='--', lw=1.1); a.axvline(REGRESO, color=CARBON, ls=':', lw=1.1)
        a.grid(axis='y'); a.set_axisbelow(True)
    a1.text(CIERRE + pd.Timedelta(days=45), 520, 'Cierre de Google News\n(diciembre de 2014)', va='top', fontsize=9.5, color='#333333', linespacing=1.0)
    a1.text(REGRESO - pd.Timedelta(days=45), 520, 'Regreso\n(junio de 2022)', va='top', ha='right', fontsize=9.5, color='#333333', linespacing=1.0)
    a1.set_ylim(0, 530); a1.set_yticks([0, 200, 400]); a1.set_ylabel('Medios distintos')
    m = hhi.mean(); a2.axhline(m, color='#7F7F7F', lw=0.9)
    a2.text(pd.Timestamp('2025-03-01'), m + 0.0012, f'media {es(m, 3)}', ha='right', va='bottom', fontsize=9.5, color='#555555')
    a2.set_ylim(0, 0.08); a2.set_yticks([0, 0.02, 0.04, 0.06]); coma(a2, d=2); a2.set_ylabel('Índice de Herfindahl')
    a2.set_xlim(pd.Timestamp('2013-06-01'), pd.Timestamp('2025-07-01'))
    pos(f, a1, 203, 43, 1728, 489); pos(f, a2, 203, 545, 1728, 990); guardar(f, '7.16')


def panel_fijo():
    """Medias mensuales del panel fijo de medios (presentes los once años) con pesos constantes, como calc.py."""
    d = dato('v3')
    ym = d.groupby('Medio')['anio'].nunique(); persist = ym[ym == d['anio'].nunique()].index
    sub = d[d['Medio'].isin(persist)]
    w = sub['Medio'].value_counts(normalize=True)
    sm = sub.groupby(['Fecha', 'Medio'])[['anger', 'fear', 'sadness', 'joy']].mean().reset_index(); sm['w'] = sm['Medio'].map(w)
    fx = sm.groupby('Fecha').apply(lambda g: pd.Series({e: np.average(g[e], weights=g['w']) for e in ['anger', 'fear', 'sadness', 'joy']}))
    return fx, len(persist)


def fig_7_17():
    g = dato('glob'); fx, n = panel_fijo(); fx = fx.reindex(g.index)
    r = g['Ira'].corr(fx['anger']); rj = dato('R')['comp']['corr_fijo_ira'][0]
    assert abs(r - rj) < 1e-6, (r, rj)
    f, a = plt.subplots(figsize=(15 * CM, 797 / 300))
    for s_, c, et in [(g['Ira'], BERMELLON, 'Corpus completo'), (fx['anger'], CARBON, f'Panel fijo ({n} medios, pesos constantes)')]:
        a.plot(s_.index, s_, color=c, lw=0.8, alpha=0.4); a.plot(s_.index, media_movil(s_), color=c, lw=1.8, label=et)
    a.set_ylim(0, 0.039); a.set_yticks([0, 0.01, 0.02, 0.03]); coma(a, d=2); a.set_ylabel('Probabilidad media de ira')
    a.grid(axis='y'); a.set_axisbelow(True); a.legend(loc='lower right')
    pos(f, a, 196, 45, 1728, 689); guardar(f, '7.17')


def fig_7_18():
    dc = dato('R')['comp']['decomp']; em = ['anger', 'fear', 'sadness', 'joy']
    f, a = plt.subplots(figsize=(15 * CM, 921 / 300))
    w = 0.18; partes = [('pers', None), ('within', '#4D4D4D'), ('realloc', '#9E9E9E'), ('inter', '#D3D3D3')]
    for i, e in enumerate(em):
        for k, (clave, col) in enumerate(partes):
            v = dc[e][clave]; x = i + (k - 1.5) * (w + 0.02)
            a.bar(x, v, w, color=col or EMO_COL[e])
            a.text(x, v + (1.2 if v >= 0 else -1.2), es(v, 1).replace('-', '−'), ha='center', va='bottom' if v >= 0 else 'top', fontsize=8.3, color='#333333')
    a.axhline(0, color=CARBON, lw=0.9)
    a.set_xticks(range(4)); a.set_xticklabels([EMO_ES[e] for e in em]); a.tick_params(axis='x', length=0)
    a.set_ylim(-34, 78); a.set_yticks([-20, 0, 20, 40, 60]); a.set_ylabel('Puntos porcentuales sobre 2014')
    a.spines['bottom'].set_visible(False); a.grid(axis='y'); a.set_axisbelow(True); a.set_xlim(-0.55, 3.55)
    from matplotlib.legend_handler import HandlerBase
    class Multi(HandlerBase):
        def create_artists(self, legend, orig, x0, y0, width, height, fontsize, trans):
            return [Rectangle((x0 + width * i / 4, y0), width / 4, height, facecolor=EMO_COL[e], transform=trans) for i, e in enumerate(em)]
    from matplotlib.patches import Patch
    h = [object(), Patch(color='#4D4D4D'), Patch(color='#9E9E9E'), Patch(color='#D3D3D3')]
    a.legend(h, ['Variación total (color de cada emoción)', 'Cambio dentro de cada medio', 'Reparto del volumen entre medios', 'Interacción'],
             handler_map={h[0]: Multi()}, loc='upper right', handlelength=2.6, fontsize=9.3)
    pos(f, a, 189, 45, 1727, 816); guardar(f, '7.18')


def fig_7_19():
    g = dato('glob'); Gr = dato('G'); m = Gr['V3_corregido']['mensual']
    CIERRE, REGRESO = pd.Timestamp(Gr['fechas']['cierre']), pd.Timestamp(Gr['fechas']['regreso'])
    tramos = {'A1': (pd.Timestamp('2014-01-01'), pd.Timestamp('2014-12-01')), 'C': (pd.Timestamp('2015-01-01'), pd.Timestamp('2022-06-01')),
              'A2': (pd.Timestamp('2022-07-01'), pd.Timestamp('2024-12-01'))}
    f, axs = plt.subplots(2, 1, figsize=(15 * CM, 1169 / 300), sharex=True)
    for ax, e, y0 in zip(axs, ['Ira', 'Alegría'], (86, 620)):
        k = ES_COL[e]; c = EMO_COL[k]
        ax.axvspan(CIERRE, REGRESO, color='#EFEFEF', lw=0, zorder=0)
        ax.plot(g.index, g[e], color=c, lw=1.1, alpha=0.65, zorder=2)
        for r, (a0, a1) in tramos.items():
            v = m[k]['medias'][r]; ax.plot([a0, a1], [v, v], color=c, lw=3, solid_capstyle='butt', zorder=3)
            ax.text(a0 + (a1 - a0) / 2, v + 0.0003, es(v, 4), ha='center', va='bottom', fontsize=9.5, color='#222222', zorder=4,
                    bbox=dict(boxstyle='square,pad=0.08', fc='white', ec='none', alpha=0.85))
        ax.set_ylim(0, 0.045); ax.set_yticks([0, 0.01, 0.02, 0.03, 0.04]); coma(ax, d=2); ax.set_ylabel('Probabilidad media')
        ax.set_title(e, loc='left', fontsize=10, pad=3); ax.grid(axis='y'); ax.set_axisbelow(True)
        pos(f, ax, 196, y0 if e == 'Alegría' else 86, 1739, 525 if e == 'Ira' else 1061)
    a = axs[0]
    for x, t in [(pd.Timestamp('2014-07-01'), 'Abierto'), (pd.Timestamp('2018-09-15'), 'Cierre del servicio'), (pd.Timestamp('2023-09-15'), 'Reapertura')]:
        a.text(x, 0.0435, t, ha='center', va='top', fontsize=9.5, color='#555555')
    a.set_xlim(pd.Timestamp('2013-06-01'), pd.Timestamp('2025-07-01'))
    guardar(f, '7.19')


def fig_7_20():
    S = dato('S'); vers = ['V0_publicado', 'V1_sin_extranjeros', 'V2_corregido', 'V3_solo_medios']
    cols = ['#D3D3D3', '#A6A6A6', '#6E6E6E', NAVY]
    etq = ['1. Selección original', '2. Sin fuentes extranjeras', '3. Todas las fuentes españolas', '4. Corpus de análisis']
    em = ['anger', 'fear', 'sadness', 'joy']
    f, (a1, a2) = plt.subplots(1, 2, figsize=(15 * CM, 885 / 300))
    w = 0.2
    for j, v in enumerate(vers):
        for i, e in enumerate(em):
            x = i + (j - 1.5) * w; y = S[v]['cambio'][e]
            a1.bar(x, y, w * 0.95, color=cols[j])
            if e == 'anger' and j in (0, 3): a1.text(x, y + 2, es(y, 1), ha='center', va='bottom', fontsize=8.3, color='#333333')
    a1.axhline(0, color=CARBON, lw=0.9); a1.set_xticks(range(4)); a1.set_xticklabels([EMO_ES[e] for e in em]); a1.tick_params(axis='x', length=0)
    a1.spines['bottom'].set_visible(False); a1.set_ylim(-35, 120); a1.set_yticks([0, 50, 100]); a1.set_xlim(-0.55, 3.55)
    a1.set_ylabel('Variación 2014-2024 (%)'); a1.set_title('Variación de cada emoción', loc='left', fontsize=10, pad=3)
    a1.grid(axis='y'); a1.set_axisbelow(True)
    for j, v in enumerate(vers):
        r = S[v]['var']['6']
        a2.scatter(j + 1 - 0.1, r['e2c_boot'], marker='o', s=30, color=cols[j], edgecolor=CARBON, lw=0.8, zorder=3)
        a2.scatter(j + 1 + 0.1, r['c2e_boot'], marker='s', s=30, color=cols[j], edgecolor=CARBON, lw=0.8, zorder=3)
    a2.axhline(0.05, color=BERMELLON, ls='--', lw=1.1); a2.text(4.45, 0.055, 'p = 0,05', ha='right', va='bottom', fontsize=8.6, color=BERMELLON)
    a2.set_yscale('log'); a2.set_ylim(0.001, 1); a2.set_yticks([0.001, 0.01, 0.1, 1]); a2.set_yticklabels(['0,001', '0,01', '0,1', '1']); a2.minorticks_off()
    a2.set_xlim(0.5, 4.5); a2.set_xticks([1, 2, 3, 4]); a2.set_xlabel('Versión del corpus'); a2.set_ylabel('Valor p (remuestreo, escala log.)')
    a2.set_title('Granger en el VAR(6)', loc='left', fontsize=10, pad=3); a2.grid(axis='y'); a2.set_axisbelow(True)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    h = [Patch(color=c) for c in cols] + [Line2D([], [], ls='', marker='o', mfc='white', mec=CARBON, ms=7), Line2D([], [], ls='', marker='s', mfc='white', mec=CARBON, ms=7)]
    f.legend(h, etq + ['Emociones → IPC', 'IPC → emociones'], loc='upper left', bbox_to_anchor=(150 / 1771, 1 - 750 / 885), ncol=3,
             columnspacing=2.0, handlelength=2.2, fontsize=8.6)
    for a in (a1, a2):
        a.tick_params(labelsize=8.5); a.yaxis.label.set_size(9.3); a.xaxis.label.set_size(9.3); a.title.set_size(9.5)
    pos(f, a1, 189, 86, 990, 608); pos(f, a2, 1217, 85, 1728, 607); guardar(f, '7.20')


def es_hu(v, d):
    """Como es(), pero redondeando hacia arriba los empates del valor publicado con cuatro decimales (0,4195 -> 0,420)."""
    from decimal import Decimal, ROUND_HALF_UP
    return str(Decimal(str(v)).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP)).replace('.', ',')


def fig_7_21():
    V = dato('V'); A1, A2 = V['annotators']['A1']['vs_model'], V['annotators']['A2']['vs_model']
    gr = [A1, A2, V['inter_annotator_A1_vs_A2'], V['consensus_vs_model_optionA']]
    nom = ['Anotadora (Generación\nMillennial) y modelo', 'Anotador (Generación Z)\ny modelo', 'Entre los dos\nanotadores', 'Consenso\ny modelo']
    f, a = plt.subplots(figsize=(15 * CM, 885 / 300))
    a.axhspan(0.61, 0.8, color='#EDF2F6', lw=0, zorder=0)
    a.text(3.52, 0.785, 'Acuerdo sustancial (> 0,61)', ha='right', va='top', fontsize=8.6, color='#555555')
    w = 0.31
    for k, (clave, col, et) in enumerate([('cohen_kappa', '#D3D3D3', 'κ de Cohen'), ('gwet_ac1', NAVY, 'AC1 de Gwet')]):
        x = np.arange(4) + (k - 0.5) * (w + 0.03); v = [g[clave] for g in gr]
        a.bar(x, v, w, color=col, label=et, zorder=2)
        for xi, vi in zip(x, v): a.text(xi, vi + 0.012, es_hu(vi, 3), ha='center', va='bottom', fontsize=8.6, color='#333333')
    a.set_xticks(range(4)); a.set_xticklabels(nom, linespacing=1.0); a.tick_params(axis='x', length=0); a.tick_params(labelsize=8.6); a.yaxis.label.set_size(9.3)
    a.set_ylim(0, 0.8); a.set_yticks(np.arange(0, 0.81, 0.2)); coma(a, d=1); a.set_xlim(-0.55, 3.55)
    a.set_ylabel('Coeficiente de concordancia'); a.grid(axis='y'); a.set_axisbelow(True)
    a.legend(loc='upper left', ncol=2, fontsize=9, handlelength=2.0, columnspacing=2.5, bbox_to_anchor=(0.01, 0.99))
    pos(f, a, 177, 57, 1739, 746); guardar(f, '7.21')


def fig_7_22():
    V = dato('V'); A1, A2 = V['annotators']['A1']['vs_model'], V['annotators']['A2']['vs_model']
    em = ['anger', 'fear', 'joy', 'sadness']
    f, a = plt.subplots(figsize=(15 * CM, 850 / 300))
    w = 0.31
    for i, e in enumerate(em):
        c = EMO_COL[e]
        for k, (A, claro) in enumerate([(A1, True), (A2, False)]):
            x = i + (k - 0.5) * (w + 0.03); v = A['intensity_spearman'][e]
            if claro: a.bar(x, v, w, color=mcolors.to_rgba(c, 0.42), edgecolor=c, lw=1.2, zorder=2)
            else: a.bar(x, v, w, color=c, zorder=2)
            a.text(x, v + 0.006, es_hu(v, 3), ha='center', va='bottom', fontsize=8.6, color='#333333')
    p1, p2 = A1['intensity_spearman_pooled'], A2['intensity_spearman_pooled']
    a.axhline(p1, color='#7F7F7F', ls=':', lw=1.2, zorder=1); a.axhline(p2, color='#7F7F7F', ls='--', lw=1.2, zorder=1)
    a.set_xticks(range(4)); a.set_xticklabels([EMO_ES[e] for e in em]); a.tick_params(axis='x', length=0)
    a.set_ylim(0, 0.45); a.set_yticks(np.arange(0, 0.41, 0.1)); coma(a, d=1); a.set_xlim(-0.55, 3.55)
    a.set_ylabel('ρ de Spearman'); a.grid(axis='y'); a.set_axisbelow(True); a.tick_params(labelsize=8.6); a.yaxis.label.set_size(9.3)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    h = [Patch(fc='#D9D9D9', ec='#9E9E9E', lw=1.2), Patch(color='#9E9E9E'), Line2D([], [], color='#555555', ls=':', lw=1.2), Line2D([], [], color='#555555', ls='--', lw=1.2)]
    a.legend(h, ['Anotadora, Generación Millennial (tono claro)', 'Anotador, Generación Z (tono pleno)',
                 f'Conjunto, anotadora ({es(p1, 3)})', f'Conjunto, anotador ({es(p2, 3)})'], loc='upper right', fontsize=8.6, handlelength=2.4)
    pos(f, a, 176, 45, 1739, 756); guardar(f, '7.22')


E6_ORDEN = ['anger', 'sadness', 'joy', 'fear', 'surprise', 'disgust']


def dominantes(por):
    """% de titulares con emoción diferenciada (dominante distinta de «otros») por año, categoría o medio."""
    v = dato('v3'); d = v[v.dominant_emotion != 'others']
    t = d.groupby(por).dominant_emotion.value_counts().unstack(fill_value=0).reindex(columns=E6_ORDEN, fill_value=0)
    n = t.sum(axis=1)
    return t.div(n, axis=0) * 100, n


def rotulo_segmento(a, x, y, v, e, umbral, letra=9.5):
    if v < umbral: return
    col = '#222222' if e == 'joy' else 'white'
    a.text(x, y, f'{v:.0f}', ha='center', va='center', fontsize=letra, color=col)


def leyenda_e6(f, y_px, alto_px, letra=9.5):
    from matplotlib.patches import Patch
    f.legend([Patch(color=EMO_COL[e]) for e in E6_ORDEN], [EMO_ES[e] for e in E6_ORDEN], loc='center', ncol=6,
             bbox_to_anchor=(0.5 * 1771 / 1771 - 0.025, 1 - y_px / alto_px), columnspacing=1.8, handlelength=1.6, fontsize=letra)


def barras_h(fig_n, por, alto, x0, y0, y1, orden, nombre_fila, xlabel, ley_y, umbral, margen_inf, letra):
    # umbral: porcentaje mínimo de un tramo para rotularlo, el mismo que en la figura de la tesis
    t, n = dominantes(por); t = t.loc[orden]
    f, a = plt.subplots(figsize=(15 * CM, alto / 300))
    for i, fila in enumerate(t.index):
        base = 0
        for e in E6_ORDEN:
            v = t.loc[fila, e]; a.barh(i, v, left=base, height=0.68, color=EMO_COL[e], edgecolor='white', lw=0.6)
            rotulo_segmento(a, base + v / 2, i, v, e, umbral, 8.5); base += v
    a.set_yticks(range(len(t))); a.set_yticklabels([f'{nombre_fila(r)} ({es(n[r])})' for r in t.index]); a.invert_yaxis()
    lx, lt, ll = letra   # letra de las marcas del eje x, de su título y de la leyenda
    a.tick_params(axis='y', length=0, labelsize=9.5); a.tick_params(axis='x', labelsize=lx); a.xaxis.label.set_size(lt)
    a.spines['left'].set_visible(False)
    a.set_xlim(0, 100); a.set_xticks(range(0, 101, 20)); a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:.0f} %'))
    a.set_xlabel(xlabel); a.set_ylim(len(t) - 1 + margen_inf, -0.75)
    pos(f, a, x0, y0, 1678, y1); leyenda_e6(f, ley_y, alto, ll); guardar(f, fig_n)


def fig_7_23():
    t, n = dominantes('anio')
    assert int(n.sum()) == 18914, n.sum()
    f, a = plt.subplots(figsize=(15 * CM, 1098 / 300))
    for x in t.index:
        base = 0
        for e in E6_ORDEN:
            v = t.loc[x, e]; a.bar(x, v, bottom=base, width=0.73, color=EMO_COL[e], edgecolor='white', lw=0.6)
            rotulo_segmento(a, x, base + v / 2, v, e, 7); base += v
    a.set_xticks(t.index); a.tick_params(axis='x', length=0, labelsize=10); a.spines['bottom'].set_visible(False)
    a.set_xlim(t.index.min() - 0.9, t.index.max() + 0.6); a.set_ylim(0, 100); a.set_yticks(range(0, 101, 20))
    a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:.0f} %')); a.set_ylabel('Titulares con emoción diferenciada')
    pos(f, a, 229, 57, 1686, 928); leyenda_e6(f, 1043, 1098); guardar(f, '7.23')


def fig_7_24():
    t, _ = dominantes('categoria')
    barras_h('7.24', 'categoria', 885, 432, 30, 642, list(t.sort_values('anger', ascending=False).index), lambda c: CAT_ES[c],
             'Titulares con emoción diferenciada de cada categoría', 840, 6.5, 0.6, (9, 9.5, 9))


def fig_7_25():
    _, n = dominantes('M')
    barras_h('7.25', 'M', 1381, 379, 67, 1135, list(n.sort_values(ascending=False).head(15).index), lambda m: m,
             'Titulares con emoción diferenciada de cada medio', 1328, 8, 1.105, (9.5, 10, 9.5))


def fig_7_26():
    g = dato('glob'); em = ['Ira', 'Miedo', 'Tristeza', 'Alegría']
    f, (a1, a2) = plt.subplots(2, 1, figsize=(15 * CM, 1381 / 300))
    a1.axvspan(pd.Timestamp('2020-01-01'), pd.Timestamp('2021-06-01'), color='#EFEFEF', lw=0, zorder=0)
    for e in em:
        c = EMO_COL[ES_COL[e]]
        a1.plot(g.index, g[e], color=c, lw=0.8, alpha=0.35); a1.plot(g.index, media_movil(g[e], 6), color=c, lw=1.8, label=e)
        z = g.loc['2020-01-01':'2021-06-01', e]; a2.plot(z.index, z, color=c, lw=1.6, marker='o', ms=4)
    a1.axvline(PAND, color='#7F7F7F', ls='--', lw=1.0); a1.axvline(UCR, color='#7F7F7F', ls=':', lw=1.2)
    for d_, t in [(PAND, 'Pandemia'), (UCR, 'Ucrania')]:
        a1.text(d_ + pd.Timedelta(days=25), 0.0395, t, va='top', fontsize=9, color='#555555')
    a2.axvline(PAND, color='#7F7F7F', ls='--', lw=1.0)
    a2.text(PAND + pd.Timedelta(days=4), 0.0397, 'Marzo de 2020', va='top', fontsize=9, color='#555555')
    for a, t in [(a1, '2014-2024, serie mensual y media móvil de seis meses'), (a2, 'Detalle, enero de 2020 a junio de 2021 (zona sombreada arriba)')]:
        a.set_ylim(0, 0.04); a.set_yticks(np.arange(0, 0.041, 0.01)); coma(a, d=2); a.set_ylabel('Probabilidad media')
        a.set_title(t, loc='left', fontsize=9.5, pad=3); a.grid(axis='y'); a.set_axisbelow(True)
        a.tick_params(labelsize=8.6); a.yaxis.label.set_size(9.5)
    import matplotlib.dates as mdates
    a2.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
    MES = {1: 'ene', 4: 'abr', 7: 'jul', 10: 'oct'}
    a2.xaxis.set_major_formatter(FuncFormatter(lambda v, _: (lambda d: MES[d.month] + (f'\n{d.year}' if d.month == 1 else ''))(mdates.num2date(v))))
    a2.set_xlim(pd.Timestamp('2019-12-01'), pd.Timestamp('2021-06-25'))
    f.legend(*a1.get_legend_handles_labels(), loc='center', ncol=4, bbox_to_anchor=(0.5, 1 - 1322 / 1381), columnspacing=2.0, handlelength=2.2, fontsize=9.3)
    pos(f, a1, 196, 83, 1739, 599); pos(f, a2, 196, 743, 1739, 1156); guardar(f, '7.26')


def fig_7_27():
    g = dato('glob')
    cols = {IPC: 'IPC general', 'ECOICOP_Transporte': 'IPC transporte', 'ECOICOP_Restaurantes y hoteles': 'IPC restaurantes\ny hoteles',
            'ICC': 'ICC', 'ICM': 'ICM', 'IPI': 'IPI'}
    filas = ['Ira', 'Miedo', 'Alegría', 'Tristeza', 'Negatividad']
    cc = g[filas + list(cols)].corr().loc[filas, list(cols)]
    cmap = mcolors.LinearSegmentedColormap.from_list('nb', [NAVY, 'white', BERMELLON])
    f = plt.figure(figsize=(15 * CM, 885 / 300)); a = f.add_axes([0, 0, 1, 1])
    m = a.pcolormesh(cc.values, cmap=cmap, vmin=-1, vmax=1, edgecolors='white', linewidth=2.0)
    for i in range(cc.shape[0]):
        for j in range(cc.shape[1]):
            r = cc.values[i, j]
            a.text(j + 0.5, i + 0.5, es(r, 2).replace('-', '−'), ha='center', va='center', fontsize=9.5,
                   fontweight='bold' if abs(r) >= 0.5 else 'normal', color='white' if abs(r) > 0.6 else '#222222')
    a.set_xlim(0, 6); a.set_ylim(5, 0); a.set_xticks(np.arange(6) + 0.5); a.set_xticklabels(list(cols.values()), linespacing=1.0)
    a.set_yticks(np.arange(5) + 0.5); a.set_yticklabels(filas); a.xaxis.tick_top(); a.tick_params(length=0, labelsize=10); a.tick_params(axis='x', labelsize=9.3)
    for sp in a.spines.values(): sp.set_visible(False)
    a.grid(False)
    cb_ax = f.add_axes([0, 0, 1, 1]); cb = f.colorbar(m, cax=cb_ax); cb.outline.set_visible(False)
    cb.set_ticks([-1, -0.5, 0, 0.5, 1]); cb.set_ticklabels([es(t, 1).replace('-', '−') for t in [-1, -0.5, 0, 0.5, 1]])
    cb.ax.tick_params(labelsize=10, length=3); cb.set_label('r de Pearson', fontsize=10)
    pos(f, a, 253, 138, 1525, 817); pos(f, cb_ax, 1552, 138, 1585, 817); guardar(f, '7.27')


def fig_7_28():
    g = dato('glob'); em = ['Ira', 'Miedo', 'Tristeza', 'Alegría']
    f, a = plt.subplots(figsize=(15 * CM, 814 / 300))
    for i, e in enumerate(em):
        c = EMO_COL[ES_COL[e]]; p0, _, p2 = periodos(g[e])
        a.plot([p0, p2], [i, i], color=c, lw=3.5, alpha=0.5, solid_capstyle='butt', zorder=1)
        a.scatter([p0], [i], s=62, facecolor='white', edgecolor=c, lw=1.8, zorder=3)
        a.scatter([p2], [i], s=62, color=c, zorder=3)
        cambio = 100 * (p2 / p0 - 1)
        a.text(max(p0, p2) + 0.0009, i, ('+' if cambio > 0 else '−') + es(abs(cambio), 1) + ' %', va='center', fontsize=9.5, color='#222222')
    a.set_yticks(range(4)); a.set_yticklabels(em); a.tick_params(axis='y', length=0, labelsize=9.5); a.spines['left'].set_visible(False)
    a.set_ylim(3.593, -0.586); a.set_xlim(0.00802, 0.03605); a.set_xticks(np.arange(0.010, 0.0351, 0.005)); coma(a, 'x', d=3)
    a.set_xlabel('Probabilidad media mensual'); a.grid(axis='x'); a.grid(axis='y', visible=False); a.set_axisbelow(True)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], ls='', marker='o', mfc='white', mec=CARBON, mew=1.5, ms=7), Line2D([], [], ls='', marker='o', color=CARBON, ms=7)]
    a.legend(h, ['2014-2019', '2022-2024'], loc='lower left', bbox_to_anchor=(0.0, 0.0), handletextpad=0.8, fontsize=9.5)
    pos(f, a, 186, 45, 1728, 651); guardar(f, '7.28')


def fig_7_29():
    g = dato('glob'); em = ['Ira', 'Miedo', 'Tristeza', 'Alegría']
    per = {e: periodos(g[e]) for e in em}
    th = np.deg2rad([0, 90, 180, 270]); thc = np.append(th, th[0])
    f = plt.figure(figsize=(15 * CM, 1346 / 300)); a = f.add_axes([0, 0, 1, 1], projection='polar')
    estilos = [('2014-2019', '#8C8C8C', '-', 'o', 'white', 5), ('2020-2021', '#A6A6A6', '--', 's', '#A6A6A6', 5), ('2022-2024', NAVY, '-', 'D', NAVY, 6)]
    for k, (et, c, ls, mk, mfc, ms) in enumerate(estilos):
        r = [per[e][k] for e in em]; rc = r + r[:1]
        if k == 2: a.fill(thc, rc, color=NAVY, alpha=0.08, lw=0)
        a.plot(thc, rc, color=c, ls=ls, lw=1.8, marker=mk, mfc=mfc, mec=c, mew=1.2, ms=ms, label=et, zorder=3 + k)
    a.set_ylim(0, 0.0341); a.set_yticks([0.01, 0.02, 0.03]); a.set_yticklabels(['0,01', '0,02', '0,03'], fontsize=8.5, color='#777777')
    a.set_rlabel_position(97); a.set_xticks(th); a.set_xticklabels([])
    a.grid(color='#D9D9D9', lw=0.8); a.spines['polar'].set_color('#BDBDBD'); a.spines['polar'].set_linewidth(0.9)
    for t in a.get_yticklabels(): t.set_bbox(dict(fc='white', ec='none', pad=0.5, alpha=0.8))
    # nombres de las emociones con sus tres medias, fuera del círculo
    cx, cy, R = 885, 642, 443
    for e, (dx, dy, ha) in zip(em, [(R + 40, 0, 'left'), (0, -R - 55, 'center'), (-R - 40, 0, 'right'), (0, R + 48, 'center')]):
        x, y = (cx + dx) / 1771, 1 - (cy + dy) / 1346
        f.text(x, y + 0.004, e, ha=ha, va='bottom', fontsize=11, fontweight='bold', color=EMO_COL[ES_COL[e]])
        f.text(x, y - 0.004, ' → '.join(es(v, 3) for v in per[e]), ha=ha, va='top', fontsize=9, color='#555555')
    f.legend(*a.get_legend_handles_labels(), loc='center', ncol=3, bbox_to_anchor=(0.5, 1 - 1303 / 1346), columnspacing=2.5, handlelength=3.2, fontsize=9.5)
    pos(f, a, cx - R, cy - R, cx + R, cy + R); guardar(f, '7.29')


def fig_7_30():
    from scipy.stats import f as dist_f
    v6 = dato('R')['var']['6']; pares = sorted(v6['pairs'], key=lambda d: -d['F'])
    k, p_ = 5, 6
    crit = dist_f.ppf(0.95, p_, k * v6['nobs'] - k * (k * p_ + 1))   # gl del contraste de Wald del VAR(6), como statsmodels
    NOM = {'CPI': 'IPC', 'Anger': 'ira', 'Fear': 'miedo', 'Sadness': 'tristeza', 'Joy': 'alegría'}
    ROJO = '#C0392B'
    f, a = plt.subplots(figsize=(15 * CM, 1275 / 300))
    for i, d in enumerate(pares):
        sig = d['p'] < 0.05
        a.barh(i, d['F'], height=0.69, color=ROJO if sig else '#D3D3D3', zorder=2)
        t = es(d['F'], 2) + ('  (q < 0,05)' if d['q'] < 0.05 else '')
        a.text(d['F'] + 0.05, i, t, va='center', fontsize=8.8, color='#222222', fontweight='bold' if d['q'] < 0.05 else 'normal')
    nombres = [NOM[d['cause']].capitalize() + ' → ' + NOM[d['effect']] for d in pares]
    nombres = [n.replace('Ipc', 'IPC') for n in nombres]
    a.set_yticks(range(len(pares))); a.set_yticklabels(nombres); a.tick_params(axis='y', length=0, labelsize=9)
    a.spines['left'].set_visible(False); a.set_ylim(len(pares) - 1 + 0.73, -1.34)
    a.axvline(crit, color=CARBON, ls='--', lw=1.2, zorder=3)
    a.text(crit + 0.06, -1.0, f'Valor crítico al 5 % ({es(crit, 2)})', va='center', fontsize=9, color='#333333')
    a.set_xlim(0, 5.377); a.set_xticks(range(6)); a.set_xlabel('Estadístico F de Wald')
    a.grid(axis='x'); a.grid(axis='y', visible=False); a.set_axisbelow(True)
    from matplotlib.patches import Patch
    a.legend([Patch(color=ROJO), Patch(color='#D3D3D3')], ['Significativo al 5 % sin corregir', 'No significativo'], loc='lower right', fontsize=9)
    pos(f, a, 330, 45, 1728, 1112); guardar(f, '7.30')


def fig_7_31():
    g = dato('glob'); n, neg = g['n_titulares'], g['Negatividad']
    r = n.corr(neg)
    f, (a1, a2) = plt.subplots(2, 1, figsize=(15 * CM, 1098 / 300), sharex=True)
    a1.bar(n.index, n, width=22, color='#BDBDBD', label='Titulares por mes')
    a1.set_ylim(0, 7000); a1.set_yticks([0, 2000, 4000, 6000]); miles(a1); a1.set_ylabel('Titulares por mes')
    a2.plot(neg.index, neg, color='#A6A6A6', lw=1.0, label='Negatividad mensual')
    a2.plot(neg.index, media_movil(neg, 6), color=CARBON, lw=2.0, label='Media móvil de seis meses')
    a2.set_ylim(0.04, 0.085); a2.set_yticks([0.05, 0.06, 0.07, 0.08]); coma(a2, d=2); a2.set_ylabel('Índice de negatividad')
    a2.text(0.99, 0.04, f'r = {es(r, 2)}', transform=a2.transAxes, ha='right', va='bottom', fontsize=10, color='#333333')
    for a in (a1, a2): a.grid(axis='y'); a.set_axisbelow(True)
    a2.set_xlim(pd.Timestamp('2013-06-05'), pd.Timestamp('2025-07-08'))
    h1, l1 = a1.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
    f.legend(h1 + h2, l1 + l2, loc='center', ncol=3, bbox_to_anchor=(0.5, 1 - 1062 / 1098), columnspacing=2.5, handlelength=2.8, fontsize=9.3)
    pos(f, a1, 216, 58, 1728, 456); pos(f, a2, 216, 512, 1728, 926); guardar(f, '7.31')


FIGURAS = {k.replace('fig_', '').replace('_', '.'): v for k, v in list(globals().items()) if k.startswith('fig_')}

if __name__ == '__main__':
    pedidas = A.figuras or list(FIGURAS)
    for n in pedidas: FIGURAS[n]()
    print(len(pedidas), 'figuras en', OUT)
