"""Figuras de los capitulos 6 y 7 con el corpus corregido V3 (5_Figuras/v3/).
Mismo estilo que las figuras de la tesis (serif, paleta tab10). Sin titulo dentro de la imagen: el pie va en el Word.
Lee 3_Datos/dataset_emociones_v3.parquet, econometric_dataset_global_v3.csv y calc_results_v3.json.
Las figuras de la validacion humana no dependen del corpus y se copian de 5_Figuras."""
import json, shutil, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.tsa.api import VAR
from statsmodels.tsa.statespace.sarimax import SARIMAX

sys.stdout.reconfigure(encoding='utf-8'); warnings.filterwarnings('ignore')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / '5_Figuras' / 'v3'; OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family': 'serif', 'font.size': 10, 'axes.grid': True, 'grid.alpha': 0.3, 'savefig.dpi': 300,
                     'savefig.bbox': 'tight', 'figure.facecolor': 'white'})
C = {'anger': '#d62728', 'fear': '#9467bd', 'joy': '#2ca02c', 'sadness': '#1f77b4', 'surprise': '#ff7f0e', 'disgust': '#8c564b', 'others': '#7f7f7f'}
ES = {'anger': 'Ira', 'fear': 'Miedo', 'joy': 'Alegría', 'sadness': 'Tristeza', 'surprise': 'Sorpresa', 'disgust': 'Asco', 'others': 'Otros'}
CAT = {'politica': 'Política', 'deporte': 'Deporte', 'sociedad': 'Sociedad', 'medioambiente': 'Medioambiente', 'cultura': 'Cultura', 'economia': 'Economía'}
E4 = ['anger', 'fear', 'sadness', 'joy']; E6 = ['anger', 'fear', 'joy', 'sadness', 'surprise', 'disgust']
COVID, UCR, BP = pd.Timestamp('2020-03-01'), pd.Timestamp('2022-02-01'), pd.Timestamp('2021-12-01')
CIERRE, REGRESO = pd.Timestamp('2014-12-16'), pd.Timestamp('2022-06-22')

d = pd.read_parquet(ROOT / '3_Datos' / 'dataset_emociones_v3.parquet',
                    columns=['item_pub_date', 'anio', 'mes_pub', 'categoria', 'Medio', 'dominant_emotion'] + list(ES))
for e in ES: d[e] = d[e].astype('float64')
d['M'] = d.Medio.astype(str).str.strip()
d['Fecha'] = pd.to_datetime(d.anio.astype(str) + '-' + d.mes_pub.astype(str).str.zfill(2) + '-01')
g = pd.read_csv(ROOT / '3_Datos' / 'econometric_dataset_global_v3.csv', parse_dates=['Fecha'], encoding='utf-8-sig').set_index('Fecha').sort_index()
R = json.loads((HERE / 'calc_results_v3.json').read_text(encoding='utf-8'))
IPC = 'IPC_ECOICOP Índice General'
mon = d.groupby('Fecha')[list(ES)].mean()
done = []

from matplotlib.ticker import FuncFormatter, ScalarFormatter
_coma = FuncFormatter(lambda x, p: f'{x:g}'.replace('.', ',').replace('-', '−'))

def save(fig, name):
    for ax in fig.axes:
        if getattr(ax, 'name', '') == 'polar':
            continue
        for axis in (ax.xaxis, ax.yaxis):
            if isinstance(axis.get_major_formatter(), ScalarFormatter) and axis.get_converter() is None:
                axis.set_major_formatter(_coma)
    fig.savefig(OUT / f'{name}.png'); plt.close(fig); done.append(name)

def vlines(ax, extra=False):
    ax.axvline(COVID, color='#d62728', ls='--', lw=1, alpha=0.6, label='COVID-19')
    ax.axvline(UCR, color='#e6a817', ls='--', lw=1, alpha=0.7, label='Ucrania')
    if extra: ax.axvline(BP, color='black', ls=':', lw=1, alpha=0.7, label='Quiebre endógeno (dic-2021)')

# ── 6.2 Pipeline ──
fig, ax = plt.subplots(figsize=(13, 2.6)); ax.axis('off'); ax.grid(False)
steps = ['Extracción en R\nGoogle News\n159.060\nconsultas', 'Paso a Excel\ny medio del\ntitular', 'Revisión del país\nde las fuentes', 'Filtro: medios\nespañoles,\n2014-2024',
         'RoBERTuito\n7 probabilidades\npor titular', 'Agregación\nmensual\n(132 meses)', 'Unión con\nvariables\neconómicas']
cols = ['#e5f0fd', '#e5f0fd', '#fde5e5', '#e5f0fd', '#fff1e3', '#e6fbe3', '#f0e6fd']
for i, (s, c) in enumerate(zip(steps, cols)):
    x = i * 1.75
    ax.add_patch(plt.Rectangle((x, 0.15), 1.5, 0.7, fc=c, ec='black', lw=1.2))
    ax.text(x + 0.75, 0.5, s, ha='center', va='center', fontsize=9)
    if i < len(steps) - 1:
        ax.annotate('', xy=(x + 1.74, 0.5), xytext=(x + 1.51, 0.5), arrowprops=dict(arrowstyle='->', lw=1.5, color='grey'))
ax.set_xlim(-0.05, len(steps) * 1.75 - 0.2); ax.set_ylim(-0.1, 1.1)
save(fig, 'pipeline')

# ── 7.1 Volumen mensual ──
vol = d.groupby('Fecha').size()
fig, ax = plt.subplots(figsize=(10, 3.8)); ax.bar(vol.index, vol.values, width=25, color='#7f9fbf')
vlines(ax); ax.set_ylabel('Titulares por mes'); ax.legend(loc='upper left'); save(fig, 'volumen_mensual')

# ── 7.2 Composición temática por año ──
ct = d.groupby(['anio', 'categoria']).size().unstack(fill_value=0); ct = ct.div(ct.sum(axis=1), axis=0) * 100
fig, ax = plt.subplots(figsize=(10, 4)); bottom = np.zeros(len(ct))
for k, col in zip(CAT, plt.cm.tab10.colors):
    ax.bar(ct.index, ct[k], bottom=bottom, label=CAT[k], color=col); bottom += ct[k].values
ax.set_ylabel('% de titulares del año'); ax.set_xticks(ct.index); ax.legend(ncol=6, loc='upper center', bbox_to_anchor=(0.5, -0.08), frameon=False)
save(fig, 'composicion_tematica')

# ── 7.3 Emociones dominantes (sin "otros") ──
dom = d.dominant_emotion.value_counts().drop('others').reindex(E6)
fig, ax = plt.subplots(figsize=(7, 3.8)); ax.bar([ES[e] for e in E6], dom.values, color=[C[e] for e in E6])
for i, v in enumerate(dom.values): ax.text(i, v, f'{v:,}'.replace(',', '.'), ha='center', va='bottom', fontsize=9)
ax.set_ylabel('Titulares'); save(fig, 'emociones_dominantes')

# ── 7.4 Diagramas de caja de las probabilidades ──
fig, ax = plt.subplots(figsize=(8, 4))
bp = ax.boxplot([d[e].values for e in E6], tick_labels=[ES[e] for e in E6], showfliers=False, patch_artist=True)
for patch, e in zip(bp['boxes'], E6): patch.set_facecolor(C[e]); patch.set_alpha(0.6)
ax.set_ylabel('Probabilidad asignada'); save(fig, 'cajas_probabilidades')

# ── 7.5 Evolución mensual de las emociones ──
fig, ax = plt.subplots(figsize=(10, 4.5))
for e in E6: ax.plot(mon.index, mon[e], color=C[e], lw=1.2, label=ES[e])
vlines(ax); ax.set_ylabel('Probabilidad media mensual'); ax.legend(ncol=4, loc='upper left', fontsize=8.5); save(fig, 'evolucion_mensual')

# ── 7.6 Media móvil de 12 meses ──
fig, ax = plt.subplots(figsize=(10, 4))
for e in E4: ax.plot(mon.index, mon[e].rolling(12, center=True).mean(), color=C[e], lw=2, label=ES[e])
vlines(ax); ax.set_ylabel('Media móvil centrada de 12 meses'); ax.legend(ncol=3, fontsize=8.5); save(fig, 'media_movil')

# ── 7.7 Índice de negatividad ──
neg = mon.anger + mon.fear + mon.sadness
fig, ax = plt.subplots(figsize=(10, 3.8)); ax.plot(neg.index, neg, color='grey', lw=1, label='Mensual')
ax.plot(neg.index, neg.rolling(12, center=True).mean(), color='black', lw=2, label='Media móvil de 12 meses')
vlines(ax); ax.set_ylabel('Ira + miedo + tristeza'); ax.legend(fontsize=8.5); save(fig, 'negatividad')

# ── 7.8 Perfiles por periodo ──
per = pd.cut(mon.index.year, [2013, 2019, 2021, 2024], labels=['Pre-COVID (2014-2019)', 'COVID (2020-2021)', 'Post-COVID (2022-2024)'])
pp = mon[E4].groupby(per).mean()
fig, ax = plt.subplots(figsize=(8, 4)); w = 0.25
for i, (lab, row) in enumerate(pp.iterrows()):
    ax.bar(np.arange(4) + (i - 1) * w, row.values, w, label=lab, color=['#9ecae1', '#4292c6', '#08519c'][i])
ax.set_xticks(range(4)); ax.set_xticklabels([ES[e] for e in E4]); ax.set_ylabel('Probabilidad media mensual'); ax.legend(fontsize=8.5)
save(fig, 'perfiles_periodo')

# ── 7.9 Mapa de calor emoción × categoría ──
hm = d.groupby('categoria')[E6].mean().reindex(list(CAT))
fig, ax = plt.subplots(figsize=(8, 4)); im = ax.imshow(hm.values, cmap='YlOrRd', aspect='auto'); ax.grid(False)
ax.set_xticks(range(6)); ax.set_xticklabels([ES[e] for e in E6]); ax.set_yticks(range(6)); ax.set_yticklabels([CAT[c] for c in hm.index])
for i in range(6):
    for j in range(6): ax.text(j, i, f'{hm.values[i, j]:.4f}'.replace('.', ','), ha='center', va='center', fontsize=8)
fig.colorbar(im, ax=ax, label='Probabilidad media'); save(fig, 'mapa_categorias')

# ── 7.10 Tendencias por categoría ──
cm = d.groupby(['categoria', 'anio'])[E4].mean()
fig, axs = plt.subplots(2, 3, figsize=(11, 6), sharex=True)
for ax, c in zip(axs.ravel(), CAT):
    for e in E4: ax.plot(cm.loc[c].index, cm.loc[c][e], color=C[e], marker='o', ms=3, lw=1.3, label=ES[e])
    ax.set_title(CAT[c], fontsize=10)
axs[0, 0].legend(fontsize=7.5); fig.tight_layout(); save(fig, 'tendencias_categoria')

# ── 7.11 Diagnóstico del ARIMAX global ──
A = R['arimax']['B'][IPC]; EXO = ['Ira', 'Miedo', 'Tristeza', 'Alegría', 'D_COVID', 'D_UCRANIA']
m = SARIMAX(g[IPC], exog=g[EXO], order=tuple(A['order']), trend='c' if A['order'][1] == 0 else 't').fit(disp=False)
fit = m.fittedvalues; res = (g[IPC] - fit).iloc[1:]
fig, axs = plt.subplots(2, 2, figsize=(10, 6.5))
axs[0, 0].plot(g.index, g[IPC], color='black', lw=1.5, label='Observado'); axs[0, 0].plot(fit.index[1:], fit.iloc[1:], color='#d62728', lw=1, ls='--', label='Ajustado')
axs[0, 0].legend(fontsize=8); axs[0, 0].set_title('IPC general', fontsize=10)
axs[0, 1].plot(res.index, res, color='#1f77b4', lw=1); axs[0, 1].axhline(0, color='black', lw=0.6); axs[0, 1].set_title('Residuos', fontsize=10)
axs[1, 0].hist(res, bins=25, color='#7f9fbf', edgecolor='white'); axs[1, 0].set_title('Distribución de los residuos', fontsize=10)
stats.probplot(res, dist='norm', plot=axs[1, 1]); axs[1, 1].set_title('Gráfico Q-Q', fontsize=10)
fig.tight_layout(); save(fig, 'arimax_diagnostico')

# ── VAR(6) en diferencias: IRF, FEVD, robustez de rezagos, Granger ──
NAMES = ['CPI', 'Anger', 'Fear', 'Sadness', 'Joy']; EN = dict(zip(NAMES, ['IPC', 'Ira', 'Miedo', 'Tristeza', 'Alegría']))
L = g[[IPC, 'Ira', 'Miedo', 'Tristeza', 'Alegría']].copy(); L.columns = NAMES; L.index.freq = 'MS'
X = L.diff().dropna(); X.index.freq = 'MS'
P = R['var'].get('orden_principal', 6) if isinstance(R['var'].get('orden_principal'), int) else 6
r6 = VAR(X).fit(P); irf = r6.irf(12); se = irf.stderr(orth=True)
CE = {'Anger': C['anger'], 'Fear': C['fear'], 'Sadness': C['sadness'], 'Joy': C['joy']}
fig, axs = plt.subplots(2, 4, figsize=(11, 5))
for j, emo in enumerate(NAMES[1:]):
    for row, (imp, resp) in enumerate([(emo, 'CPI'), ('CPI', emo)]):
        i_, r_ = NAMES.index(imp), NAMES.index(resp); v = irf.orth_irfs[:, r_, i_]; s = se[:, r_, i_]; ax = axs[row, j]
        ax.fill_between(range(13), v - 1.96 * s, v + 1.96 * s, color=CE[emo], alpha=0.15, lw=0); ax.plot(range(13), v, color=CE[emo], lw=1.5)
        ax.axhline(0, color='black', lw=0.5); ax.set_title(f'{EN[imp]} → {EN[resp]}', fontsize=9)
        if row == 1: ax.set_xlabel('Meses')
fig.tight_layout(); save(fig, 'irf')
fe = pd.DataFrame(r6.fevd(12).decomp[0], columns=NAMES, index=range(1, 13))
fig, ax = plt.subplots(figsize=(7, 4)); bottom = np.zeros(12)
for n, col in zip(NAMES, ['#1f77b4', C['anger'], C['fear'], '#ff7f0e', C['joy']]):
    ax.bar(fe.index, fe[n], bottom=bottom, label=EN[n], color=col, alpha=0.85); bottom += fe[n].values
ax.set_xlabel('Horizonte (meses)'); ax.set_ylabel('Proporción de la varianza del IPC'); ax.set_xticks(range(1, 13)); ax.set_ylim(0, 1.15)
ax.legend(ncol=5, fontsize=8, loc='upper center'); save(fig, 'fevd')
pm = {int(k): v for k, v in R['var']['portm_sweep'].items()}
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
axs[0].semilogy(list(pm), list(pm.values()), 'o-', color='black'); axs[0].axhline(0.05, color='#d62728', ls='--', label='p = 0,05')
axs[0].set_xlabel('Orden del VAR'); axs[0].set_ylabel('p del Portmanteau (escala log)'); axs[0].legend(fontsize=8)
axs[1].bar(list(pm), [(5 * p + 1) / (131 - p) for p in pm], color='#7f9fbf'); axs[1].set_xlabel('Orden del VAR'); axs[1].set_ylabel('Coeficientes por ecuación / observaciones')
fig.tight_layout(); save(fig, 'robustez_rezagos')
pr = pd.DataFrame(R['var'][str(P)]['pairs']).sort_values('F')
fig, ax = plt.subplots(figsize=(7, 6))
ax.barh([f"{EN[a]} → {EN[b]}" for a, b in zip(pr.cause, pr.effect)], pr.F, color=['#d62728' if p < 0.05 else '#9ecae1' for p in pr.p])
crit = stats.f.ppf(0.95, R['var'][str(P)]['e2c']['df'][0] // 4, R['var'][str(P)]['e2c']['df'][1])
ax.axvline(crit, color='black', ls='--', lw=1, label='Valor crítico al 5 %'); ax.set_xlabel('Estadístico F (Wald)'); ax.legend(fontsize=8); save(fig, 'granger_pares')

# ── 7.15 Series con quiebres ──
fig, ax = plt.subplots(figsize=(10, 4))
for e in E4: ax.plot(mon.index, mon[e], color=C[e], lw=1.1, label=ES[e])
vlines(ax, extra=True); ax.set_ylabel('Probabilidad media mensual'); ax.legend(ncol=4, fontsize=8); save(fig, 'series_quiebres')

# ── 7.16-7.18 Composición, panel fijo y descomposición ──
gm = d.groupby('Fecha')
comp = pd.DataFrame({'medios': gm.M.nunique(), 'hhi': gm.M.apply(lambda s: (s.value_counts(normalize=True) ** 2).sum())})
fig, ax1 = plt.subplots(figsize=(10, 3.8)); ax1.plot(comp.index, comp.medios, color='#1f77b4', lw=1.4); ax1.set_ylabel('Medios distintos por mes', color='#1f77b4')
ax2 = ax1.twinx(); ax2.plot(comp.index, comp.hhi, color='#d62728', lw=1.2); ax2.set_ylabel('Índice de Herfindahl', color='#d62728'); ax2.grid(False)
for t, lab in [(CIERRE, 'Cierre de Google News'), (REGRESO, 'Regreso')]:
    ax1.axvline(t, color='black', ls=':', lw=1); ax1.text(t, ax1.get_ylim()[1] * 0.95, ' ' + lab, fontsize=8)
save(fig, 'composicion_medios')
yrs = d.groupby('M').anio.nunique(); pers = yrs[yrs == 11].index; sub = d[d.M.isin(pers)]; w = sub.M.value_counts(normalize=True)
sm = sub.groupby(['Fecha', 'M']).anger.mean().reset_index(); sm['w'] = sm.M.map(w)
fixed = sm.groupby('Fecha').apply(lambda x: np.average(x.anger, weights=x.w))
fig, ax = plt.subplots(figsize=(10, 3.8))
ax.plot(mon.index, mon.anger, color=C['anger'], lw=0.7, alpha=0.5); ax.plot(mon.index, mon.anger.rolling(12, center=True).mean(), color=C['anger'], lw=2, label='Corpus completo')
ax.plot(fixed.index, fixed, color='black', lw=0.7, alpha=0.5); ax.plot(fixed.index, fixed.rolling(12, center=True).mean(), color='black', lw=2, label=f'Panel fijo ({len(pers)} medios)')
ax.set_ylabel('Probabilidad media de ira'); ax.legend(fontsize=8.5); save(fig, 'ira_panel_fijo')
dc = R['comp']['decomp']
fig, ax = plt.subplots(figsize=(8, 4)); x = np.arange(4); w_ = 0.27
for i, (k, lab, col) in enumerate([('within', 'Dentro de cada medio', '#1f77b4'), ('realloc', 'Reparto entre medios', '#ff7f0e'), ('inter', 'Interacción', '#7f7f7f')]):
    ax.bar(x + (i - 1) * w_, [dc[e][k] for e in E4], w_, label=lab, color=col)
ax.axhline(0, color='black', lw=0.6); ax.set_xticks(x); ax.set_xticklabels([ES[e] for e in E4]); ax.set_ylabel('Puntos porcentuales sobre 2014'); ax.legend(fontsize=8.5)
save(fig, 'descomposicion')

# ── 7.21-7.23 Emociones dominantes por año, categoría y medio ──
emo = d[d.dominant_emotion != 'others']
for key, grp, order, fname, figsize in [('anio', emo.anio, sorted(emo.anio.unique()), 'dominantes_anio', (10, 4)),
                                         ('categoria', emo.categoria, list(CAT), 'dominantes_categoria', (9, 4))]:
    t = pd.crosstab(grp, emo.dominant_emotion, normalize='index').reindex(order)[E6] * 100
    fig, ax = plt.subplots(figsize=figsize); bottom = np.zeros(len(t))
    for e in E6: ax.bar([CAT.get(i, i) for i in t.index] if key == 'categoria' else t.index, t[e], bottom=bottom, color=C[e], label=ES[e]); bottom += t[e].values
    ax.set_ylabel('% de titulares con emoción'); ax.legend(ncol=6, fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.1), frameon=False)
    if key == 'anio': ax.set_xticks(t.index)
    save(fig, fname)
top = emo.M.value_counts().head(15).index
t = pd.crosstab(emo[emo.M.isin(top)].M, emo[emo.M.isin(top)].dominant_emotion, normalize='index').reindex(top[::-1])[E6] * 100
fig, ax = plt.subplots(figsize=(9, 6)); left = np.zeros(len(t))
for e in E6: ax.barh(t.index, t[e], left=left, color=C[e], label=ES[e]); left += t[e].values
ax.set_xlabel('% de titulares con emoción'); ax.legend(ncol=6, fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.08), frameon=False); save(fig, 'dominantes_medio')

# ── 7.24 Series con media móvil de 6 meses y detalle COVID ──
fig, axs = plt.subplots(2, 1, figsize=(10, 7))
for e in E4:
    axs[0].plot(mon.index, mon[e], color=C[e], lw=0.6, alpha=0.4); axs[0].plot(mon.index, mon[e].rolling(6, center=True).mean(), color=C[e], lw=2, label=ES[e])
    z = mon.loc['2020-01-01':'2021-06-01', e]; axs[1].plot(z.index, z, color=C[e], marker='o', ms=3, label=ES[e])
vlines(axs[0]); axs[0].legend(ncol=3, fontsize=8); axs[0].set_ylabel('Probabilidad media')
axs[1].axvline(COVID, color='black', ls=':', lw=1); axs[1].set_ylabel('Probabilidad media'); axs[1].set_title('Detalle: enero de 2020 a junio de 2021', fontsize=10)
fig.tight_layout(); save(fig, 'series_mm6')

# ── 7.25 Correlaciones ──
cols = {'Ira': 'Ira', 'Miedo': 'Miedo', 'Alegría': 'Alegría', 'Tristeza': 'Tristeza', 'Negatividad': 'Negatividad',
        IPC: 'IPC general', 'ECOICOP_Transporte': 'IPC transporte', 'ECOICOP_Restaurantes y hoteles': 'IPC restaurantes', 'ICC': 'ICC', 'ICM': 'ICM', 'IPI': 'IPI'}
cc = g[list(cols)].corr().loc[['Ira', 'Miedo', 'Alegría', 'Tristeza', 'Negatividad'], list(cols)[5:]]
fig, ax = plt.subplots(figsize=(8, 3.8)); im = ax.imshow(cc.values, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto'); ax.grid(False)
ax.set_xticks(range(cc.shape[1])); ax.set_xticklabels([cols[c] for c in cc.columns], rotation=30, ha='right'); ax.set_yticks(range(5)); ax.set_yticklabels(cc.index)
for i in range(cc.shape[0]):
    for j in range(cc.shape[1]): ax.text(j, i, f'{cc.values[i, j]:.2f}'.replace('.', ','), ha='center', va='center', fontsize=8)
fig.colorbar(im, ax=ax, label='r de Pearson'); save(fig, 'correlaciones')

# ── 7.26-7.27 Pre/post y radar ──
pre, post = mon[mon.index.year <= 2019][E4].mean(), mon[mon.index.year >= 2022][E4].mean()
fig, ax = plt.subplots(figsize=(8, 4)); x = np.arange(4)
ax.bar(x - 0.2, pre.values, 0.4, label='Pre-COVID (2014-2019)', color='#9ecae1'); ax.bar(x + 0.2, post.values, 0.4, label='Post-COVID (2022-2024)', color='#08519c')
for i, e in enumerate(E4): ax.text(i + 0.2, post[e], f'{100 * (post[e] / pre[e] - 1):+.1f} %'.replace('.', ','), ha='center', va='bottom', fontsize=8.5)
ax.set_xticks(x); ax.set_xticklabels([ES[e] for e in E4]); ax.set_ylabel('Probabilidad media mensual'); ax.legend(fontsize=8.5); save(fig, 'pre_post')
ang = np.linspace(0, 2 * np.pi, 4, endpoint=False).tolist(); ang += ang[:1]
fig = plt.figure(figsize=(5.5, 5.5)); ax = fig.add_subplot(111, polar=True)
for (lab, row), col in zip(pp.iterrows(), ['#9ecae1', '#4292c6', '#08519c']):
    v = row.values.tolist(); v += v[:1]; ax.plot(ang, v, color=col, lw=2, label=lab); ax.fill(ang, v, color=col, alpha=0.1)
ax.set_xticks(ang[:-1]); ax.set_xticklabels([ES[e] for e in E4]); ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.1), fontsize=8); save(fig, 'radar')

# ── 7.29 Volumen y negatividad ──
fig, ax1 = plt.subplots(figsize=(10, 3.8)); ax1.bar(vol.index, vol.values, width=25, color='lightgrey'); ax1.set_ylabel('Titulares por mes')
ax2 = ax1.twinx(); ax2.plot(neg.index, neg.rolling(6, center=True).mean(), color='#d62728', lw=2); ax2.set_ylabel('Negatividad (media móvil de 6 meses)', color='#d62728'); ax2.grid(False)
save(fig, 'volumen_negatividad')

# ── Nuevas: regímenes de Google News y robustez a la definición del corpus ──
fig, ax = plt.subplots(figsize=(10, 3.8))
ax.axvspan(CIERRE, REGRESO, color='#f0f0f0', label='Google News cerrado en España')
for e in ['anger', 'joy']:
    ax.plot(mon.index, mon[e], color=C[e], lw=0.8, alpha=0.6)
    for a, b in [(mon.index.min(), pd.Timestamp('2014-12-01')), (pd.Timestamp('2015-01-01'), pd.Timestamp('2022-06-01')), (pd.Timestamp('2022-07-01'), mon.index.max())]:
        ax.hlines(mon.loc[a:b, e].mean(), a, b, color=C[e], lw=2.5)
    ax.plot([], [], color=C[e], lw=2.5, label=f'{ES[e]} (media de cada régimen)')
ax.set_ylabel('Probabilidad media mensual'); ax.legend(fontsize=8, loc='upper left'); save(fig, 'regimen_google')
S = json.loads((HERE / 'sensibilidad_corpus.json').read_text(encoding='utf-8'))
VL = {'V0_publicado': 'Original', 'V1_sin_extranjeros': 'Sin extranjeros', 'V2_corregido': 'Fuentes españolas', 'V3_solo_medios': 'Medios españoles'}
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
x = np.arange(4); w_ = 0.2
for i, (k, lab) in enumerate(VL.items()):
    axs[0].bar(x + (i - 1.5) * w_, [S[k]['cambio'][e] for e in E4], w_, label=lab)
axs[0].axhline(0, color='black', lw=0.6); axs[0].set_xticks(x); axs[0].set_xticklabels([ES[e] for e in E4]); axs[0].set_ylabel('Variación 2014-2024 (%)'); axs[0].legend(fontsize=7.5)
for i, (k, lab) in enumerate(VL.items()):
    axs[1].bar([i - 0.2], [S[k]['var']['6']['e2c_boot']], 0.4, color='#1f77b4', label='Emociones → IPC' if i == 0 else None)
    axs[1].bar([i + 0.2], [S[k]['var']['6']['c2e_boot']], 0.4, color='#ff7f0e', label='IPC → emociones' if i == 0 else None)
axs[1].axhline(0.05, color='#d62728', ls='--', lw=1); axs[1].set_xticks(range(4)); axs[1].set_xticklabels(list(VL.values()), rotation=15, fontsize=8)
axs[1].set_ylabel('p bootstrap, VAR(6)'); axs[1].legend(fontsize=7.5); fig.tight_layout(); save(fig, 'robustez_corpus')

for f in ['fig_7_19_concordancia_humanomodelo_cohen_ac1_gwet.png', 'fig_7_20_correlacion_intensidad_spearman_emocion_entre.png', 'fig_6_01_linea_temporal.png']:
    shutil.copy(ROOT / '5_Figuras' / f, OUT / f)
print(len(done), 'figuras generadas:', ', '.join(done))
