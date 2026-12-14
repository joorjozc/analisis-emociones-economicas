"""Figuras de la tesis que no generan figuras_v3.py ni los scripts del Anexo A: 6.1, 6.2, 7.11, 7.21 y 7.22.

Estas cinco figuras se elaboraron en su momento fuera de los scripts publicados. Este script las vuelve a dibujar con el
mismo diseño, tomando todas las cifras de los datos y resultados del repositorio:
  6.1   Linea temporal del estudio: periodo del corpus y variables ficticias D_COVID y D_UCRANIA (series mensuales).
  6.2   Procedimiento de obtencion y preparacion de los datos (results/raw_audit.json, extraccion_consultas.json,
        calc_results_v3.json y data/corpus/revision_medios.csv).
  7.11  Diagnostico del ARIMAX global del IPC general: se estima con el orden de calc_results_v3.json, igual que
        refit.py (los valores ajustados pueden variar ligeramente con la version del optimizador, apartado 7.5.2).
  7.21  Concordancia humano-modelo: kappa de Cohen frente a AC1 de Gwet (results/validacion_humana/resultados_validacion_v2.json).
  7.22  Correlacion de Spearman entre la intensidad asignada por los anotadores y la probabilidad del modelo.

Uso: python scripts/figuras/figuras_complementarias.py [--salida CARPETA]   (por defecto, reproduccion/figuras_complementarias)"""
import argparse, json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.ticker import ScalarFormatter
from scipy import stats

warnings.filterwarnings('ignore')
REPO = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument('--salida', type=Path, default=REPO / 'reproduccion' / 'figuras_complementarias')
OUT = ap.parse_args().salida; OUT.mkdir(parents=True, exist_ok=True)
J = lambda f: json.load(open(REPO / f, encoding='utf-8'))
R = J('results/calc_results_v3.json')
glob = pd.read_csv(REPO / 'data/series/econometric_dataset_global_v3.csv', parse_dates=['Fecha'], encoding='utf-8-sig').set_index('Fecha').sort_index()
glob.index = pd.DatetimeIndex(glob.index).to_period('M').to_timestamp()
MESES = ['enero', 'febrero', 'marzo', 'abril', 'mayo', 'junio', 'julio', 'agosto', 'septiembre', 'octubre', 'noviembre', 'diciembre']
mes = lambda d: f'{MESES[d.month - 1]} de {d.year}'
miles = lambda n: f'{n:,}'.replace(',', '.')
TIMES = ['Liberation Serif', 'Times New Roman', 'DejaVu Serif']
hechas = []


def guardar(f, nombre, **kw):
    f.savefig(OUT / nombre, **kw); plt.close(f); hechas.append(nombre)


# ── Figura 6.1. Linea temporal del estudio ──
# Las dos figuras del Capitulo 6 se dibujan en coordenadas de pixel (1.890 px de ancho, como las publicadas).
NAVY, AZUL, CLARO, GRIS = '#1f2a44', '#2e5c8a', '#9db8d6', '#6e6e6e'
plt.rcParams.update(plt.rcParamsDefault)
plt.rcParams.update({'font.family': 'serif', 'font.serif': TIMES})


def lienzo(alto):
    f = plt.figure(figsize=(18.9, alto / 100), dpi=100)
    a = f.add_axes([0, 0, 1, 1]); a.set_xlim(0, 1890); a.set_ylim(alto, 0); a.axis('off')
    return f, a


ini, fin = glob.index.min(), glob.index.max()
covid = glob.index[glob.D_COVID == 1]; ucr = glob.index[glob.D_UCRANIA == 1]
X0, X1, A0 = 82, 1808, ini.year
px = lambda d: X0 + (d.year + (d.month - 1) / 12 - A0) * (X1 - X0) / (fin.year + 1 - A0)
f, a = lienzo(780)
a.add_patch(Rectangle((X0, 362), X1 - X0, 19, color=NAVY, zorder=2))
for yr in range(A0, fin.year + 2):
    xx = px(pd.Timestamp(yr, 1, 1))
    a.plot([xx, xx], [395, 425], color=NAVY, lw=2.2); a.text(xx, 464, str(yr), ha='center', va='center', fontsize=26.6, color=NAVY)
for xx, ha, fecha, txt in [(X0, 'left', mes(ini), 'Inicio del corpus'), (X1, 'right', mes(fin), 'Fin del corpus')]:
    a.plot([xx, xx], [255, 358], color=NAVY, lw=3)
    a.text(xx, 155, fecha, ha=ha, va='center', fontsize=25.4, color=GRIS)
    a.text(xx, 219, txt, ha=ha, va='center', fontsize=28.4, color=NAVY, weight='bold')
for d0, txt in [(covid[0], 'COVID-19'), (ucr[0], 'Guerra de Ucrania')]:
    xx = px(d0)
    a.plot([xx, xx], [203, 362], color=AZUL, lw=2.8, zorder=3)
    a.plot(xx, 371, 'o', ms=16, mfc=AZUL, mec='white', mew=2, zorder=4)
    a.text(xx, 102, mes(d0), ha='center', va='center', fontsize=25.4, color=GRIS)
    a.text(xx, 167, txt, ha='center', va='center', fontsize=28.4, color=NAVY, weight='bold')
for meses, col, nombre, blanco in [(covid, CLARO, 'D_COVID', False), (ucr, AZUL, 'D_UCRANIA', True)]:
    x0, x1 = px(meses[0]), px(meses[-1] + pd.offsets.MonthBegin(1))
    a.plot([x0, x0], [518, 590], color=GRIS, lw=1.6, ls=(0, (2, 2)))
    a.add_patch(Rectangle((x0, 591), x1 - x0, 64, facecolor=col, edgecolor=NAVY, lw=1.6))
    if blanco: a.text((x0 + x1) / 2, 621, nombre, ha='center', va='center', fontsize=25.3, color='white')
    else: a.text(x0 - 20, 621, nombre, ha='right', va='center', fontsize=25.3, color=NAVY)
    a.text((x0 + x1) / 2, 716, f'{len(meses)} meses', ha='center', va='center', fontsize=23.6, color=GRIS)
guardar(f, 'figura_6_01_linea_temporal_estudio_2014_2024_periodo.png', dpi=100)

# ── Figura 6.2. Procedimiento de obtencion y preparacion de los datos ──
EC, RA = J('results/extraccion_consultas.json'), J('results/raw_audit.json')
n_rev = len(pd.read_csv(REPO / 'data/corpus/revision_medios.csv', encoding='utf-8-sig'))
cajas = [('#e3effb', f'Extracción en R\nGoogle News\n{miles(EC["consultas_disenadas"])} consultas\n{miles(RA["csv_filas"])} registros'),
         ('#e3effb', f'Paso a Excel\ny medio del titular\n{miles(RA["tratada_filas"])} filas'),
         ('#fde4e4', f'Revisión del país\nde las fuentes\n{miles(n_rev)} fuentes\n(50 o más titulares)'),
         ('#e3effb', f'Filtro: medios\nespañoles, 2014-2024\n{miles(R["N"])} titulares\n{miles(R["c6"]["n_medios"])} medios'),
         ('#fff0e1', 'RoBERTuito\n7 probabilidades\npor titular'),
         ('#e3f8e1', f'Agregación mensual\n{len(glob)} meses'),
         ('#efe4fb', f'Unión con variables\neconómicas\n{len(glob)} observaciones')]
f, a = lienzo(900)
W, H, PASO = 407, 285, 479
pos = [(8 + i * PASO, 45) for i in range(4)] + [(8 + i * PASO, 555) for i in range(3)]
for (cx, cy), (col, txt) in zip(pos, cajas):
    a.add_patch(Rectangle((cx, cy), W, H, facecolor=col, edgecolor='black', lw=2.6))
    a.text(cx + W / 2, cy + H / 2, txt, ha='center', va='center', fontsize=26.8, linespacing=1.38)
flecha = dict(arrowstyle='-|>', mutation_scale=28, color='#666666', lw=2.6, shrinkA=0, shrinkB=0)
for i in (0, 1, 2, 4, 5):
    (cx, cy), (nx, ny) = pos[i], pos[i + 1]
    a.add_patch(FancyArrowPatch((cx + W, cy + H / 2), (nx, ny + H / 2), **flecha))
xa, xb = pos[3][0] + W / 2, pos[4][0] + W / 2
a.plot([xa, xa, xb], [pos[3][1] + H, 443, 443], color='#666666', lw=2.6)
a.add_patch(FancyArrowPatch((xb, 443), (xb, pos[4][1]), **flecha))
guardar(f, 'figura_6_02_procedimiento_obtencion_preparacion_datos.png', dpi=100)

# ── Figura 7.11. Diagnostico del ARIMAX global del IPC general ──
from pmdarima import ARIMA


class Coma(ScalarFormatter):
    def __call__(self, v, pos=None):
        return super().__call__(v, pos).replace('.', ',')


plt.rcParams.update(plt.rcParamsDefault)
plt.rcParams.update({'font.family': 'serif', 'font.size': 10, 'axes.grid': True, 'grid.alpha': 0.3, 'figure.facecolor': 'white'})
AZ_OSC, AZ, AZ_MED, AZ_CLA = '#08306b', '#2171b5', '#4292c6', '#9ecae1'
IPC, EXO = 'IPC_ECOICOP Índice General', ['Ira', 'Miedo', 'Tristeza', 'Alegría', 'D_COVID', 'D_UCRANIA']
j = R['arimax']['B'][IPC]; order = tuple(j['order'])
mk = glob[IPC].notna() & glob[EXO].notna().all(axis=1); y, X = glob.loc[mk, IPC], glob.loc[mk, EXO]
icpt = j['k'] == X.shape[1] + order[0] + order[2] + 2
m = ARIMA(order=order, method='lbfgs', maxiter=50, with_intercept=icpt, suppress_warnings=True).fit(y, X=X)
ajuste = pd.Series(np.asarray(m.predict_in_sample(X=X)), index=y.index)
res = (y - ajuste).iloc[1:] if order[1] == 1 else (y - ajuste)   # se omite el mes de inicializacion del filtro
rmse = float(np.sqrt(np.mean(res ** 2)))
print(f'ARIMAX{order} del IPC general: RMSE {rmse:.4f} (calc_results_v3.json: {j["rmse"]:.4f})')
f, axs = plt.subplots(2, 2, figsize=(10, 6.5))
a = axs[0, 0]
a.plot(y.index, y.values, color=AZ_OSC, lw=1.5, label='Observado')
a.plot(res.index, (y - res).reindex(res.index).values, color=AZ_MED, lw=1.1, ls='--', label='Ajustado')
a.legend(fontsize=8); a.set_title('IPC general', fontsize=10)
a = axs[0, 1]; a.plot(res.index, res.values, color=AZ, lw=1); a.axhline(0, color='black', lw=0.6); a.set_title('Residuos', fontsize=10)
a = axs[1, 0]; a.hist(res.values, bins=25, color=AZ_CLA, edgecolor='white'); a.set_title('Distribución de los residuos', fontsize=10)
a.set_xlabel('Residuo'); a.set_ylabel('Frecuencia')
a = axs[1, 1]
(osm, osr), (sl, ic, _) = stats.probplot(res.values, dist='norm')
a.scatter(osm, osr, s=12, color=AZ, alpha=0.8, edgecolors='none'); a.plot(osm, sl * osm + ic, color=AZ_OSC, lw=1.3)
a.set_title('Gráfico Q-Q', fontsize=10); a.set_xlabel('Cuantiles teóricos'); a.set_ylabel('Cuantiles de los residuos')
for eje in (axs[0, 0].yaxis, axs[0, 1].yaxis, axs[1, 0].xaxis, axs[1, 1].xaxis, axs[1, 1].yaxis):
    eje.set_major_formatter(Coma())
f.tight_layout()
guardar(f, 'figura_7_11_diagnostico_arimax_global_serie_observada_ajustada.png', dpi=300, bbox_inches='tight')

# ── Figuras 7.21 y 7.22. Validacion humana ──
plt.rcParams.update(plt.rcParamsDefault)
plt.rcParams.update({'font.family': 'serif', 'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
V = J('results/validacion_humana/resultados_validacion_v2.json')   # valores con cuatro decimales, como en la tesis
A1, A2 = V['annotators']['A1']['vs_model'], V['annotators']['A2']['vs_model']


def barras(grupos, s1, s2, n1, n2, c1, c2, titulo, ylabel, ylim, nombre, banda=None):
    f, a = plt.subplots(figsize=(8, 4.6), dpi=200)
    xx = np.arange(len(grupos)); w = 0.38
    for desp, vals, nom, col in [(-w / 2, s1, n1, c1), (w / 2, s2, n2, c2)]:
        b = a.bar(xx + desp, vals, w, label=nom, color=col)
        for r_, v in zip(b, vals):
            a.text(r_.get_x() + r_.get_width() / 2, v + ylim * 0.012, f'{v:.3f}', ha='center', va='bottom', fontsize=9)
    if banda is not None:
        a.axhspan(banda, ylim, color='#2ca02c', alpha=0.07, lw=0)
        a.axhline(banda, color='#2ca02c', ls='--', lw=1, alpha=0.8)
        a.text(np.mean(xx), banda + ylim * 0.065, f'acuerdo sustancial (>{banda:.2f})'.replace('.', ','), ha='center', fontsize=8.5, color='green')
    a.set_xticks(xx); a.set_xticklabels(grupos); a.set_ylim(0, ylim); a.set_ylabel(ylabel); a.set_title(titulo, fontsize=11.5)
    a.legend(frameon=False, loc='upper left' if banda is not None else 'upper right', fontsize=11)
    f.tight_layout(); guardar(f, nombre)


grupos = [A1, A2, V['inter_annotator_A1_vs_A2'], V['consensus_vs_model_optionA']]
barras(['A1\n(Millennial)', 'A2\n(Gen Z)', 'Inter-anotador', 'Consenso'], [g['cohen_kappa'] for g in grupos], [g['gwet_ac1'] for g in grupos],
       'κ de Cohen', 'AC1 de Gwet', '#4c72b0', '#c44e52',
       'Concordancia humano–modelo: κ de Cohen frente a AC1 de Gwet\n(la brecha refleja la paradoja de la prevalencia)',
       'Coeficiente de concordancia', 0.74, 'figura_7_21_concordancia_anotadores_modelo_cohen_ac1_gwet.png', banda=0.61)
emo = ['anger', 'fear', 'joy', 'sadness']
barras(['Ira', 'Miedo', 'Alegría', 'Tristeza'], [A1['intensity_spearman'][e] for e in emo], [A2['intensity_spearman'][e] for e in emo],
       'A1 (Millennial)', 'A2 (Gen Z)', '#55a868', '#8172b2',
       'Correlación de intensidad por emoción\n(positiva y modesta; la ira es la mejor correlacionada)',
       'ρ de Spearman (intensidad humana ↔ prob. del modelo)', 0.46,
       'figura_7_22_correlacion_spearman_intensidad_asignada_anotadores_probabilidad.png')

print(len(hechas), 'figuras en', OUT)
for h in hechas: print('  ', h)
