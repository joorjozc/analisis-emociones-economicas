"""Recalculo independiente de las cifras de los capitulos 6 y 7 (solo lectura de datos).

Lee el parquet de titulares, los datasets econometricos, el script de extraccion cod_tesis.R y los Excel de los
anotadores; vuelve a estimar todos los modelos con la misma especificacion y semillas que 6_Codigo y guarda los
resultados en calc_results.json. Uso: python calc.py [--corpus v3] [--fast]. Con --corpus v3 lee el corpus corregido y escribe calc_results_v3.json."""
import json, sys, warnings, itertools, re
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.tsa.vector_ar.vecm import coint_johansen
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.stattools import grangercausalitytests

sys.stdout.reconfigure(encoding='utf-8')
warnings.filterwarnings('ignore')
ROOT = Path(r'C:\ruta\a\su\carpeta')  # indique aquí la ruta de su carpeta
SUF = '_v3' if '--corpus' in sys.argv and sys.argv[sys.argv.index('--corpus') + 1] == 'v3' else ''
PUBF = 'dataset_emociones_v3.parquet' if SUF else 'dataset_emociones_pub.parquet'
OUT = Path(__file__).resolve().parent / f'calc_results{SUF}.json'
HV = Path(__file__).resolve().parents[2] / 'results' / 'validacion_humana'  # clave _answer_key_v2.csv y anotaciones de A1 y A2
FAST = '--fast' in sys.argv
B = 199 if FAST else 1999
NSIM = 200 if FAST else 2000
R = {}

# ════════════ Datos ════════════
d = pd.read_parquet(ROOT / '3_Datos' / PUBF,
                    columns=['item_pub_date', 'tema', 'categoria', 'anio', 'mes_pub', 'Medio', 'Evento', 'item_title',
                             'others', 'joy', 'sadness', 'anger', 'surprise', 'disgust', 'fear', 'dominant_emotion'])
EMO7 = ['anger', 'fear', 'joy', 'sadness', 'surprise', 'disgust', 'others']
for e in EMO7: d[e] = d[e].astype('float64')
N = len(d); R['N'] = N
d['Fecha'] = pd.to_datetime(d['anio'].astype(str) + '-' + d['mes_pub'].astype(str).str.zfill(2) + '-01')
glob = pd.read_csv(ROOT / '3_Datos' / f'econometric_dataset_global{SUF}.csv', parse_dates=['Fecha'], encoding='utf-8-sig').set_index('Fecha').sort_index()
glob.index = pd.DatetimeIndex(glob.index).to_period('M').to_timestamp()
IPC = 'IPC_ECOICOP Índice General'

# Control: agregacion mensual del parquet = dataset econometrico
mon = d.groupby('Fecha')[['anger', 'fear', 'sadness', 'joy']].mean()
R['ctrl_agregacion_maxdiff'] = float(np.abs(mon.values - glob.loc[mon.index, ['Ira', 'Miedo', 'Tristeza', 'Alegría']].values).max())

# ════════════ CAP 6 ════════════
c6 = {}
# 6.1a: terminos de busqueda desde el script R
src = (ROOT / '3_Datos' / 'original' / 'cod_tesis.R').read_text(encoding='utf-8')
def rlist(name):
    block = src.split(name + ' <- list(')[1].split('\n)\n')[0]
    out = {}
    for m in re.finditer(r'(\w+)\s*=\s*c\(([^)]*)\)', block):
        out[m.group(1)] = re.findall(r'"([^"]+)"', m.group(2))
    return out
suj, evn = rlist('sujetos'), rlist('eventos_relacionados')
c6['sujetos'] = {k: len(v) for k, v in suj.items()}
c6['eventos'] = {k: len(v) for k, v in evn.items()}
c6['eventos_distintos'] = len(set(itertools.chain(*evn.values())))
c6['titulares_cat'] = d['categoria'].value_counts().to_dict()
# 6.1b tipo de evento
evs = sorted(set(itertools.chain(*evn.values())), key=len, reverse=True)
d['evento'] = d.tema.map(lambda t: next(e for e in evs if ' '.join(t.split(' ')[:-2]).endswith(' ' + e)))
pos, neu = {'victoria', 'beneficios', 'recuperación económica'}, {'investigación', 'juicio', 'viral', 'trending topic'}
d['tipo'] = d.evento.map(lambda e: 'positivo' if e in pos else 'neutro' if e in neu else 'negativo')
t = d.groupby('tipo').agg(n=('tipo', 'size'), ira=('anger', 'mean'), alegria=('joy', 'mean'), miedo=('fear', 'mean'))
t['pct'] = 100 * t.n / N
c6['tipo_evento'] = t.to_dict(orient='index')
c6['tipo_total'] = {'ira': d.anger.mean(), 'alegria': d.joy.mean(), 'miedo': d.fear.mean()}
c6['n_eventos_tipo'] = {'negativo': len(set(evs) - pos - neu), 'neutro': len(neu), 'positivo': len(pos)}
c6['eventos_sin_titulares'] = sorted(set(evs) - set(d.evento))
yr = d['anio']
share_neg = d.groupby(yr).tipo.apply(lambda s: (s == 'negativo').mean() * 100)
c6['share_neg_min'] = [int(share_neg.idxmin()), share_neg.min()]
c6['share_neg_max'] = [int(share_neg.idxmax()), share_neg.max()]
m_ = d.groupby([yr, 'tipo']).anger.mean().unstack()
c6['ira_cambio_por_tipo'] = (100 * (m_.loc[2024] / m_.loc[2014] - 1)).to_dict()
w14 = d[yr == 2014].tipo.value_counts(normalize=True)
fx = (m_ * w14).sum(axis=1)
c6['ira_reparto_fijo_2014'] = 100 * (fx[2024] / fx[2014] - 1)
# Volumen
c6['anual'] = d.groupby('anio').size().to_dict()
vol = d.groupby('Fecha').size()
c6['vol_mes'] = {'media': vol.mean(), 'min': int(vol.min()), 'min_mes': str(vol.idxmin().date()),
                 'max': int(vol.max()), 'max_mes': str(vol.idxmax().date()), 'n_meses': len(vol),
                 'menos500': [str(x.date())[:7] for x in vol[vol < 500].index]}
mc = d['Medio'].value_counts()
c6['n_medios'] = int(d['Medio'].nunique())
c6['top20'] = [[k, int(v)] for k, v in mc.head(20).items()]
c6['top10_share'] = 100 * mc.head(10).sum() / N
c6['top5_share'] = 100 * mc.head(5).sum() / N
# sufijo " - Medio" coincide con Medio
suf = d['item_title'].str.rsplit(' - ', n=1).str[-1].str.strip()
c6['sufijo_coincide_pct'] = 100 * (suf == d['Medio'].astype(str).str.strip()).mean()
# Panel fijo
years_m = d.groupby('Medio')['anio'].nunique()
persist = years_m[years_m == d['anio'].nunique()].index
sub = d[d['Medio'].isin(persist)]
c6['panel'] = {'n': len(persist), 'share': 100 * len(sub) / N,
               'min_medios_mes': int(sub.groupby('Fecha')['Medio'].nunique().min())}
# Dummies
c6['dcovid'] = [str(glob.index[glob.D_COVID == 1].min().date()), str(glob.index[glob.D_COVID == 1].max().date()), int(glob.D_COVID.sum())]
c6['ducr'] = [str(glob.index[glob.D_UCRANIA == 1].min().date()), str(glob.index[glob.D_UCRANIA == 1].max().date()), int(glob.D_UCRANIA.sum())]
# Ejemplo softmax/argmax: un titular real con ira dominante
ex = d[d.dominant_emotion == 'anger'].sort_values('anger').iloc[len(d[d.dominant_emotion == 'anger']) // 2]
c6['ejemplo_titular'] = {'titulo': ex['item_title'], 'medio': ex['Medio'], 'fecha': str(ex['item_pub_date'].date()),
                         **{e: float(ex[e]) for e in EMO7}, 'dominante': ex['dominant_emotion']}
c6['suma_probs_maxdev'] = float(np.abs(d[EMO7].sum(axis=1) - 1).max())
c6['argmax_coincide_pct'] = 100 * (d[EMO7].idxmax(axis=1) == d['dominant_emotion']).mean()
# Ejemplo de agregacion mensual: enero de 2014
jan = d[d.Fecha == '2014-01-01']
c6['ejemplo_mes'] = {'n': len(jan), 'ira_suma': jan.anger.sum(), 'ira_media': jan.anger.mean(),
                     'neg': jan.anger.mean() + jan.fear.mean() + jan.sadness.mean()}
R['c6'] = c6
print('Cap 6 listo')

# ════════════ CAP 7 descriptivos ════════════
c7 = {}
c7['dominante'] = d['dominant_emotion'].value_counts().to_dict()
pmax = d[EMO7].max(axis=1)
c7['conf'] = {'media': pmax.mean(), 'mediana': pmax.median(), 'gt50': 100 * (pmax > .5).mean(), 'gt80': 100 * (pmax > .8).mean()}
am = d.groupby('anio')[['anger', 'fear', 'sadness', 'joy']].mean()
c7['anual_medias'] = am.to_dict()
c7['others_media_mensual'] = glob['Otros'].mean()
c7['others_media_titular'] = d['others'].mean()
neg_m = glob['Ira'] + glob['Miedo'] + glob['Tristeza']
c7['neg_media'] = neg_m.mean()
c7['neg_anual'] = neg_m.groupby(neg_m.index.year).mean().to_dict()
c7['neg_col_coincide'] = float(np.abs(neg_m - glob['Negatividad']).max())
# Tabla 7.7 pre/post COVID
L = glob[[IPC, 'Ira', 'Miedo', 'Tristeza', 'Alegría']].copy(); L.columns = ['CPI', 'Anger', 'Fear', 'Sadness', 'Joy']
pre = L.index < pd.Timestamp('2020-03-01')
c7['n_pre_post'] = [int(pre.sum()), int((~pre).sum())]
pp = {}
postd = np.where(pre, 0.0, 1.0)
for es in ['Ira', 'Miedo', 'Tristeza', 'Alegría']:
    s = glob[es]
    m = OLS(s.values, add_constant(postd)).fit(cov_type='HAC', cov_kwds={'maxlags': 12})
    pp[es] = {'pre': s[pre].mean(), 'post': s[~pre].mean(), 'delta': 100 * (s[~pre].mean() / s[pre].mean() - 1),
              'ks': stats.ks_2samp(s[pre], s[~pre]).pvalue, 'mw': stats.mannwhitneyu(s[pre], s[~pre]).pvalue,
              'nw': m.pvalues[1]}
c7['prepost'] = pp
# 7.4 categorias
c7['cat_medias'] = d.groupby('categoria')[EMO7].mean().to_dict(orient='index')
cats = sorted(d.categoria.unique())
kw, dunn = {}, {}
from scipy.stats import rankdata, norm
for e in ['anger', 'fear', 'sadness', 'joy']:
    x = d[e].values
    H, p = stats.kruskal(*[x[d.categoria.values == c] for c in cats])
    kw[e] = {'H': H, 'p': p, 'eps2': H * (N + 1) / (N ** 2 - 1)}
    r = rankdata(x)
    _, cnt = np.unique(x, return_counts=True)
    tie = (cnt.astype(float) ** 3 - cnt).sum() / (12 * (N - 1))
    g = pd.DataFrame({'r': r, 'c': d.categoria.values}).groupby('c').r.agg(['mean', 'size'])
    sig, nos = 0, []
    for a, b in itertools.combinations(cats, 2):
        se = np.sqrt((N * (N + 1) / 12 - tie) * (1 / g.loc[a, 'size'] + 1 / g.loc[b, 'size']))
        z = (g.loc[a, 'mean'] - g.loc[b, 'mean']) / se
        pb = min(1, 2 * norm.sf(abs(z)) * 15)
        if pb < .05: sig += 1
        else: nos.append(f'{a}-{b}')
    dunn[e] = {'sig': sig, 'no_sig': nos}
    if e == 'anger':
        c7['kw_rangos_ira'] = g.to_dict(orient='index')
c7['kw'], c7['dunn'] = kw, dunn
# 7.7
emo_d = d[d.dominant_emotion != 'others']
c7['n_emo'] = len(emo_d)
sh = emo_d.groupby('anio').dominant_emotion.value_counts(normalize=True).unstack().fillna(0) * 100
c7['dom_share_year'] = sh.to_dict(orient='index')
# correlaciones de la Fig. 7.25: proporcion mensual (pct_*) frente a indicadores
corr = {}
for a in ['pct_anger', 'pct_joy', 'Ira', 'Alegría']:
    for b in [IPC, 'ECOICOP_Restaurantes y hoteles', 'ECOICOP_Transporte', 'ICC']:
        corr[f'{a}|{b}'] = glob[a].corr(glob[b])
c7['corr'] = corr
pre6 = glob.index.year <= 2019; post6 = glob.index.year >= 2022
c7['prepost_fig'] = {es: 100 * (glob.loc[post6, es].mean() / glob.loc[pre6, es].mean() - 1) for es in ['Ira', 'Miedo', 'Tristeza', 'Alegría']}
c7['prepost_fig_pct'] = {es: 100 * (glob.loc[post6, es].mean() / glob.loc[pre6, es].mean() - 1) for es in ['pct_anger', 'pct_fear', 'pct_sadness', 'pct_joy']}
c7['vol_neg_r'] = glob['n_titulares'].corr(glob['Negatividad'])
c7['vol_neg_r_calc'] = glob['n_titulares'].corr(neg_m)
R['c7'] = c7
print('Descriptivos listos')

# ════════════ 7.5.1 ADF / KPSS ════════════
adf = {}
for c in L.columns:
    a0 = adfuller(L[c], autolag='AIC'); a1 = adfuller(L[c].diff().dropna(), autolag='AIC')
    adf[c] = {'stat': a0[0], 'p': a0[1], 'lags': a0[2], 'nobs': a0[3], 'cv5': a0[4]['5%'], 'stat_d1': a1[0], 'p_d1': a1[1]}
cpi = L['CPI']
for lab, s in [('d2', cpi.diff().diff().dropna())]:
    a = adfuller(s, regression='c', autolag='AIC'); adf['CPI'][f'p_{lab}'] = a[1]
adf['CPI']['kpss'] = {lab: kpss(s, regression='c', nlags='auto')[1] for lab, s in
                      [('lev', cpi), ('d1', cpi.diff().dropna()), ('d2', cpi.diff().diff().dropna())]}
R['adf'] = adf
print('ADF listo')

# ════════════ 7.5.2-4 ARIMAX ════════════
from pmdarima import auto_arima
EXO = ['Ira', 'Miedo', 'Tristeza', 'Alegría', 'D_COVID', 'D_UCRANIA']
def fit_arimax(y, X):
    dpar = 0 if adfuller(y.dropna(), autolag='AIC')[1] <= 0.05 else 1
    m = auto_arima(y, X=X, start_p=0, max_p=5, start_q=0, max_q=5, d=dpar, seasonal=False, stepwise=True,
                   trace=False, error_action='ignore', suppress_warnings=True, information_criterion='aic')
    yp = m.predict_in_sample(X=X)
    res = np.asarray(y) - np.asarray(yp)
    rc = res[1:] if dpar == 1 else res
    names = list(m.arima_res_.param_names); pv = np.asarray(m.arima_res_.pvalues); be = np.asarray(m.arima_res_.params)
    coefs = {n: {'beta': float(b), 'p': float(p)} for n, b, p in zip(names, be, pv) if n in EXO}
    return {'order': list(m.order), 'aic': float(m.aic()), 'llf': float(m.arima_res_.llf), 'k': int(len(be)),
            'rmse_all': float(np.sqrt(np.mean(res ** 2))), 'rmse': float(np.sqrt(np.mean(rc ** 2))),
            'mae': float(np.mean(np.abs(rc))), 'first_resid': float(res[0]), 'coefs': coefs,
            'lb_p': float(acorr_ljungbox(m.resid()[1:] if dpar else m.resid(), lags=[10], return_df=True)['lb_pvalue'].iloc[0])}
ECO = [c for c in glob.columns if c.startswith('ECOICOP_')]
arx = {}
for dep in [IPC] + ECO + ['ICM', 'ICC', 'IPI']:
    mk = glob[dep].notna() & glob[EXO].notna().all(axis=1)
    arx[dep] = fit_arimax(glob.loc[mk, dep], glob.loc[mk, EXO]); arx[dep]['n'] = int(mk.sum())
bycat = pd.read_csv(ROOT / '3_Datos' / f'econometric_dataset_by_category{SUF}.csv', parse_dates=['Fecha'], encoding='utf-8-sig')
C2I = {'economia': IPC, 'politica': 'ICC', 'sociedad': 'ICC', 'deporte': 'ECOICOP_Ocio y cultura',
       'cultura': 'ECOICOP_Ocio y cultura', 'medioambiente': 'ECOICOP_Vivienda, agua, electricidad, gas y otros combustibles'}
arc = {}
for cat, ind in C2I.items():
    dc = bycat[bycat.categoria == cat].set_index('Fecha').sort_index()
    dc.index = pd.DatetimeIndex(dc.index).to_period('M').to_timestamp()
    mm = dc[EXO[:4]].join(glob[[ind, 'D_COVID', 'D_UCRANIA']], how='inner').dropna()
    arc[cat] = fit_arimax(mm[ind], mm[EXO])
# BH sobre B y C (22 modelos)
rows = []
for nm, r_ in list(arx.items()) + [('cat_' + k, v) for k, v in arc.items()]:
    for term, cf in r_['coefs'].items():
        rows.append({'model': nm, 'term': term, 'family': 'dummy' if term.startswith('D_') else 'emo', **cf})
mt = pd.DataFrame(rows)
mt['q'] = np.nan
for fam in ['emo', 'dummy']:
    i = mt.family == fam
    mt.loc[i, 'q'] = multipletests(mt.loc[i, 'p'], method='fdr_bh')[1]
R['arimax'] = {'B': arx, 'C': arc,
               'n_emo': int((mt.family == 'emo').sum()), 'n_dummy': int((mt.family == 'dummy').sum()),
               'emo_nominal': int(((mt.family == 'emo') & (mt.p < .05)).sum()),
               'emo_q': mt[(mt.family == 'emo') & (mt.q < .05)][['model', 'term', 'beta', 'q']].to_dict(orient='records'),
               'dummy_q': mt[(mt.family == 'dummy') & (mt.q < .05)][['model', 'term']].to_dict(orient='records'),
               'min_p_global_emo': float(min(v['p'] for k, v in arx[IPC]['coefs'].items() if not k.startswith('D_'))),
               'd_count': sum(1 for v in list(arx.values()) + list(arc.values()) if v['order'][1] == 1) + 1}
print('ARIMAX listo')

# ════════════ 7.5.5 VAR ════════════
sys.path.insert(0, str(ROOT / '6_Codigo' / 'auditoria_r7' / 'econometria_var'))
from r5_common import gfevd, bootstrap_granger
NAMES = ['CPI', 'Anger', 'Fear', 'Sadness', 'Joy']; EMO = NAMES[1:]
L.index.freq = 'MS'
X = L.diff().dropna(); X.index.freq = 'MS'
sel = VAR(X).select_order(maxlags=8)
var = {'n_diff': len(X), 'selected': {k: int(v) for k, v in sel.selected_orders.items()}}
var['portm_sweep'] = {p: float(VAR(X).fit(p).test_whiteness(nlags=p + 5).pvalue) for p in range(1, 9)}
for p in [2, 4, 6]:
    r = VAR(X).fit(p)
    je = r.test_causality('CPI', EMO, kind='f'); jc = r.test_causality(EMO, ['CPI'], kind='f')
    print(f'  bootstrap VAR({p}) B={B}...')
    be_ = bootstrap_granger(X, p, ['CPI'], EMO, n_boot=B); bc_ = bootstrap_granger(X, p, EMO, ['CPI'], n_boot=B)
    pairs = []
    for ca in NAMES:
        for ef in NAMES:
            if ca != ef:
                tt = r.test_causality(ef, [ca], kind='f')
                pairs.append({'cause': ca, 'effect': ef, 'F': float(tt.test_statistic), 'p': float(tt.pvalue)})
    pr = pd.DataFrame(pairs); pr['q'] = multipletests(pr.p, method='fdr_bh')[1]
    pr = pr.sort_values('p')
    raw_g, g_ = gfevd(r)
    var[p] = {'nobs': int(r.nobs), 'coef_eq': int(r.params.shape[0]), 'portm_p5': float(r.test_whiteness(nlags=p + 5).pvalue),
              'portm_12': float(r.test_whiteness(nlags=12).pvalue), 'root': float(np.max(1 / np.abs(r.roots))),
              'normal_p': float(r.test_normality().pvalue),
              'e2c': {'F': float(je.test_statistic), 'df': [int(x) for x in je.df], 'p': float(je.pvalue), 'boot': float(be_)},
              'c2e': {'F': float(jc.test_statistic), 'df': [int(x) for x in jc.df], 'p': float(jc.pvalue), 'boot': float(bc_)},
              'holm': list(multipletests([je.pvalue, jc.pvalue], method='holm')[1]),
              'holm_boot': list(multipletests([be_, bc_], method='holm')[1]),
              'pairs': pr.to_dict(orient='records'), 'pairs_nom': int((pr.p < .05).sum()), 'pairs_q': int((pr.q < .05).sum()),
              'gfevd': list(g_[0]), 'gfevd_raw_sum': float(raw_g[0].sum()),
              'neg3_to_cpi': float(r.test_causality('CPI', ['Anger', 'Fear', 'Sadness'], kind='f').pvalue)}
r6 = VAR(X).fit(6)
var['fevd'] = {h: list(r6.fevd(12).decomp[0, h - 1, :]) for h in range(1, 13)}
ORD = {'baseline': NAMES, 'joy_first': ['Joy', 'CPI', 'Anger', 'Fear', 'Sadness'], 'joy_second': ['CPI', 'Joy', 'Anger', 'Fear', 'Sadness'],
       'reversed': ['Joy', 'Sadness', 'Fear', 'Anger', 'CPI'], 'emotions_first': ['Anger', 'Fear', 'Sadness', 'Joy', 'CPI']}
var['ord'] = {}
for k, o in ORD.items():
    dec = VAR(X[o]).fit(6).fevd(12).decomp[o.index('CPI'), -1, :]
    var['ord'][k] = {n: float(dec[o.index(n)]) for n in NAMES}
irf = r6.irf(12); se = irf.stderr(orth=True)
var['irf'] = {}
for i, imp in enumerate(NAMES):
    for j, resp in enumerate(NAMES):
        if (imp == 'CPI') != (resp == 'CPI'):
            v = irf.orth_irfs[:, j, i]; lo = v - 1.96 * se[:, j, i]; hi = v + 1.96 * se[:, j, i]
            var['irf'][f'{imp}->{resp}'] = {'v': list(v), 'sig_h': [h for h in range(13) if lo[h] > 0 or hi[h] < 0]}
# ecuacion del IPC: ARCH, HAC, HC3
u = r6.resid['CPI']
Z = pd.concat([X.shift(l).add_suffix(f'_L{l}') for l in range(1, 7)], axis=1).dropna()
y = X['CPI'].loc[Z.index]; Rc = [c for c in Z.columns if not c.startswith('CPI')]
hyp = ' = 0, '.join(Rc) + ' = 0'
var['cpi_eq'] = {'arch_p': float(het_arch(u, nlags=6)[1]),
                 'hac': float(OLS(y, add_constant(Z)).fit(cov_type='HAC', cov_kwds={'maxlags': 6}).f_test(hyp).pvalue),
                 'hc3': float(OLS(y, add_constant(Z)).fit(cov_type='HC3').f_test(hyp).pvalue)}
# Granger bivariante mejor rezago (metodo antiguo, VAR(6))
leg = []
for ca in NAMES:
    for ef in NAMES:
        if ca != ef:
            gc = grangercausalitytests(X[[ef, ca]], maxlag=6, verbose=False)
            leg.append(min(gc[l][0]['ssr_ftest'][1] for l in range(1, 7)))
var['legacy_nom'] = int(sum(p < .05 for p in leg)); var['legacy_holm'] = int((multipletests(leg, method='holm')[1] < .05).sum())
R['var'] = var
print('VAR listo')

# Toda-Yamamoto y Johansen
def wald_lags(res, cols, caused, causing, lags):
    names = list(res.params.index); k = len(cols)
    pv = res.params.values.ravel(order='C'); cov = res.cov_params().values
    sel_ = [names.index(f'L{l}.{c}') * k + cols.index(e) for e in caused for l in lags for c in causing]
    b = pv[sel_]; V = cov[np.ix_(sel_, sel_)]; w = float(b @ np.linalg.solve(V, b))
    return float(1 - stats.chi2.cdf(w, len(sel_)))
Ny = pd.DataFrame({'CPI': L['CPI'], 'Negativity': L[EMO[:3]].sum(axis=1), 'Joy': L['Joy']}); Ny.index.freq = 'MS'
ty = {}
for dm in (1, 2):
    for p in (2, 4, 6):
        r = VAR(L).fit(p + dm); rn = VAR(Ny).fit(p + dm)
        ty[f'{dm}_{p}'] = {'e2c': wald_lags(r, NAMES, ['CPI'], EMO, range(1, p + 1)), 'c2e': wald_lags(r, NAMES, EMO, ['CPI'], range(1, p + 1)),
                           'n2c': wald_lags(rn, list(Ny.columns), ['CPI'], ['Negativity'], range(1, p + 1)),
                           'c2n': wald_lags(rn, list(Ny.columns), ['Negativity'], ['CPI'], range(1, p + 1))}
R['ty'] = ty
joh = []
for k in range(1, 6):
    jo = coint_johansen(L[NAMES], det_order=0, k_ar_diff=k)
    rank = int(next((r_ for r_ in range(5) if jo.lr1[r_] <= jo.cvt[r_, 1]), 5))
    joh.append({'k': k, 'trace0': float(jo.lr1[0]), 'cv0': float(jo.cvt[0, 1]), 'rank': rank})
R['johansen'] = joh
from statsmodels.tsa.stattools import coint
R['eg_cpi_joy'] = float(coint(L['CPI'], L['Joy'])[1])
jj = []
for k in range(1, 7):
    jo = coint_johansen(L[['CPI', 'Joy']], det_order=0, k_ar_diff=k); jj.append(bool(jo.lr1[0] > jo.cvt[0, 1]))
R['joh_cpi_joy'] = jj
# VAR negatividad
Xn = Ny.diff().dropna(); Xn.index.freq = 'MS'
rn6 = VAR(Xn).fit(6)
R['neg'] = {'portm': float(rn6.test_whiteness(nlags=11).pvalue),
            'n2c': float(rn6.test_causality('CPI', ['Negativity'], kind='f').pvalue),
            'c2n': float(rn6.test_causality('Negativity', ['CPI'], kind='f').pvalue),
            'boot': float(bootstrap_granger(Xn, 6, ['CPI'], ['Negativity'], n_boot=B)),
            'sel_aic': int(VAR(Xn).select_order(maxlags=8).selected_orders['aic']),
            'rule': next((p for p in range(1, 9) if VAR(Xn).fit(p).test_whiteness(nlags=p + 5).pvalue > .05), None)}
print('TY/Johansen/negatividad listos')

# ════════════ 7.5.6 quiebres ════════════
def rss(A, b):
    beta = np.linalg.lstsq(A, b, rcond=None)[0]; r = b - A @ beta; return r @ r
def chow(y, X_, bd):
    Xf = add_constant(X_, has_constant='add'); n, k = len(y), Xf.shape[1]; pr_ = y.index < bd
    full = OLS(y, Xf).fit().ssr; r1 = OLS(y[pr_], Xf[pr_]).fit().ssr; r2 = OLS(y[~pr_], Xf[~pr_]).fit().ssr
    F = ((full - r1 - r2) / k) / ((r1 + r2) / (n - 2 * k))
    return {'F': float(F), 'p': float(1 - stats.f.cdf(F, k, n - 2 * k)), 'k': int(k), 'n': int(n), 'rss': [float(full), float(r1), float(r2)]}
def supf(y, Xf, ms=12):
    n, k = Xf.shape; full = rss(Xf, y); best, bi = 0.0, None
    for i in range(ms, n - ms):
        r12 = rss(Xf[:i], y[:i]) + rss(Xf[i:], y[i:]); F = ((full - r12) / k) / (r12 / (n - 2 * k))
        if F > best: best, bi = F, i
    return best, bi
def crit_ar1(Xf, rho, nsim=NSIM, seed=1):
    rng = np.random.default_rng(seed); n = Xf.shape[0]; sims = np.empty(nsim)
    for s in range(nsim):
        eps = rng.standard_normal(n); e = np.empty(n); e[0] = eps[0] / np.sqrt(1 - rho ** 2)
        for t_ in range(1, n): e[t_] = rho * e[t_ - 1] + eps[t_]
        sims[s] = supf(e, Xf)[0]
    return {'cv05': float(np.quantile(sims, .95)), 'cv01': float(np.quantile(sims, .99))}
def block(y, X_, chow_=True):
    Xf = add_constant(X_, has_constant='add').values
    res = OLS(y.values, Xf).fit().resid; rho = float(np.corrcoef(res[:-1], res[1:])[0, 1])
    F, i = supf(y.values, Xf)
    out = {'rho': rho, 'supF': float(F), 'date': str(y.index[i].date())}
    if chow_:
        out['covid'] = chow(y, X_, pd.Timestamp('2020-03-01')); out['ucr'] = chow(y, X_, pd.Timestamp('2022-02-01'))
    out['crit'] = crit_ar1(Xf, min(rho, .99))
    return out
E = L[EMO]
# panel fijo mensual
w = sub['Medio'].value_counts(normalize=True)
sm = sub.groupby(['Fecha', 'Medio'])[['anger', 'fear', 'sadness', 'joy']].mean().reset_index(); sm['w'] = sm['Medio'].map(w)
fixed = sm.groupby('Fecha').apply(lambda g: pd.Series({e: np.average(g[e], weights=g['w']) for e in ['anger', 'fear', 'sadness', 'joy']})).reindex(L.index)
Ef = fixed.copy(); Ef.columns = EMO
brk = {}
print('  simulaciones sup-F...')
brk['emo'] = block(cpi, E)
brk['solo'] = block(cpi, pd.DataFrame(index=cpi.index))
brk['fijo'] = block(cpi, Ef)
infl = (100 * np.log(cpi).diff()).dropna(); infl.index.freq = 'MS'
brk['infl'] = block(infl, pd.DataFrame(index=infl.index))
brk['infl_emo'] = block(infl, E.loc[infl.index])
brk['fixed_corr'] = {e: [float(Ef[e].corr(L[e])), float(Ef[e].diff().corr(L[e].diff()))] for e in EMO}
ppf = {}
for e in EMO:
    s = Ef[e]; m = OLS(s.values, add_constant(postd)).fit(cov_type='HAC', cov_kwds={'maxlags': 12})
    ppf[e] = {'delta': 100 * (s[~pre].mean() / s[pre].mean() - 1), 'nw': float(m.pvalues[1])}
brk['prepost_fijo'] = ppf
Xf5 = pd.concat([cpi, Ef], axis=1).diff().dropna(); Xf5.index.freq = 'MS'
brk['fijo_var'] = {p: {'portm': float(VAR(Xf5).fit(p).test_whiteness(nlags=p + 5).pvalue),
                       'e2c': float(VAR(Xf5).fit(p).test_causality('CPI', EMO, kind='f').pvalue),
                       'c2e': float(VAR(Xf5).fit(p).test_causality(EMO, ['CPI'], kind='f').pvalue)} for p in range(1, 9)}
R['breaks'] = brk
print('Quiebres listos')

# ════════════ 7.5.7 composicion ════════════
g = d.groupby('Fecha')
comp = pd.DataFrame({'n': g.size(), 'medios': g['Medio'].nunique(),
                     'top10': g['Medio'].apply(lambda s: s.value_counts(normalize=True).iloc[:10].sum()),
                     'hhi': g['Medio'].apply(lambda s: (s.value_counts(normalize=True) ** 2).sum())})
cs = d.groupby(['Fecha', 'categoria']).size().unstack(fill_value=0); cs = cs.div(cs.sum(axis=1), axis=0)
comp['share_economia'] = cs['economia']; comp['share_sociedad'] = cs['sociedad']
co = {'medios_ini': int(comp.medios.iloc[0]), 'medios_max': int(comp.medios.max()), 'medios_max_mes': str(comp.medios.idxmax().date()),
      'top10_media': 100 * comp.top10.mean(), 'hhi_media': comp.hhi.mean(), 'ef': 1 / comp.hhi.mean()}
co['breaks'] = {}
for c in ['medios', 'hhi', 'share_economia', 'share_sociedad']:
    co['breaks'][c] = block(comp[c], pd.DataFrame(index=comp.index), chow_=False)
# La Tabla 7.15c (Chow en ene-2015 y jul-2022 con p simulados) se calcula en calc_extra.py
co['corr_fijo_ira'] = [float(L['Anger'].corr(Ef['Anger'])), float(L['Anger'].diff().corr(Ef['Anger'].diff()))]
# shift-share
dec = {}
raw2 = d[['anio', 'Medio', 'anger', 'fear', 'sadness', 'joy']].copy(); raw2['pers'] = raw2.Medio.isin(persist)
for e in ['anger', 'fear', 'sadness', 'joy']:
    a0 = raw2.loc[raw2.anio == 2014, e].mean(); a1 = raw2.loc[raw2.anio == 2024, e].mean()
    sp = raw2[raw2.pers & raw2.anio.isin([2014, 2024])]
    m = sp.groupby(['anio', 'Medio'])[e].agg(['mean', 'size']).reset_index()
    m['s'] = m['size'] / m.groupby('anio')['size'].transform('sum')
    wd = m.pivot(index='Medio', columns='anio', values=['mean', 's'])
    s0, s1, A0, A1 = wd[('s', 2014)], wd[('s', 2024)], wd[('mean', 2014)], wd[('mean', 2024)]
    p0 = (s0 * A0).sum(); p1 = (s1 * A1).sum()
    wi = (s0 * (A1 - A0)).sum(); re_ = (A0 * (s1 - s0)).sum(); it = ((s1 - s0) * (A1 - A0)).sum()
    wf = raw2.loc[raw2.pers, 'Medio'].value_counts(normalize=True)
    ym = raw2[raw2.pers].groupby(['anio', 'Medio'])[e].mean().reset_index(); ym['w'] = ym['Medio'].map(wf)
    fxd = ym.groupby('anio').apply(lambda gg: np.average(gg[e], weights=gg['w']))
    spb = raw2[raw2.pers & raw2.anio.isin([2014, 2015, 2023, 2024])].copy(); spb['win'] = np.where(spb.anio <= 2015, 0, 1)
    mb = spb.groupby(['win', 'Medio'])[e].agg(['mean', 'size']).reset_index(); mb['s'] = mb['size'] / mb.groupby('win')['size'].transform('sum')
    wb = mb.pivot(index='Medio', columns='win', values=['mean', 's']).fillna(0)
    bs0, bs1, ba0, ba1 = wb[('s', 0)], wb[('s', 1)], wb[('mean', 0)], wb[('mean', 1)]; base = (bs0 * ba0).sum()
    dec[e] = {'corpus': 100 * (a1 / a0 - 1), 'pers': 100 * (p1 / p0 - 1), 'p0': p0, 'p1': p1, 'within': 100 * wi / p0, 'realloc': 100 * re_ / p0,
              'inter': 100 * it / p0, 'fixed': 100 * (fxd[2024] / fxd[2014] - 1),
              'pers_b': 100 * ((bs1 * ba1).sum() - base) / base, 'realloc_b': 100 * (ba0 * (bs1 - bs0)).sum() / base}
co['decomp'] = dec
R['comp'] = co
print('Composicion lista')

# ════════════ 7.5.5 robustez al año de inicio ════════════
rob = {}
for y0 in [2014, 2015, 2016, 2017]:
    Ly = L[L.index.year >= y0].copy(); Ly.index.freq = 'MS'
    Xy = Ly.diff().dropna(); Xy.index.freq = 'MS'
    rule = next((p for p in range(1, 9) if VAR(Xy).fit(p).test_whiteness(nlags=p + 5).pvalue > .05), None)
    r = VAR(Xy).fit(6)
    am_ = d[d.anio >= y0].groupby('anio')[['anger', 'joy']].mean()
    volm = d[d.anio >= y0].groupby('Fecha').size()
    cy = Ly['CPI']; Ey = Ly[EMO]
    Fsup, isup = supf(cy.values, add_constant(Ey, has_constant='add').values)
    rob[y0] = {'m500': int((volm < 500).sum()), 'ira': 100 * (am_.anger[2024] / am_.anger[y0] - 1), 'joy': 100 * (am_.joy[2024] / am_.joy[y0] - 1),
               'rule': rule, 'e2c_boot': float(bootstrap_granger(Xy, 6, ['CPI'], EMO, n_boot=199 if FAST else 999)),
               'c2e_boot': float(bootstrap_granger(Xy, 6, EMO, ['CPI'], n_boot=199 if FAST else 999)),
               'gfevd': float(1 - gfevd(r)[1][0, 0]),
               'ty': wald_lags(VAR(Ly).fit(8), NAMES, ['CPI'], EMO, range(1, 7)),
               'chow': [chow(cy, Ey, pd.Timestamp('2020-03-01'))['F'], chow(cy, Ey, pd.Timestamp('2022-02-01'))['F']],
               'supf_date': str(cy.index[isup].date())[:7]}
    print('  inicio', y0, 'listo')
R['rob'] = rob

# ════════════ 7.6 validacion ════════════
cm = np.array([[625, 19, 59, 0, 16, 14], [27, 3, 2, 0, 0, 0], [11, 2, 144, 0, 3, 1], [21, 0, 5, 284, 31, 44], [61, 2, 165, 7, 374, 5], [26, 2, 26, 2, 2, 17]])
n_ = cm.sum(); po = np.trace(cm) / n_; pe = (cm.sum(1) * cm.sum(0)).sum() / n_ ** 2
prec = np.diag(cm) / cm.sum(0); rec = np.diag(cm) / cm.sum(1); f1 = 2 * prec * rec / (prec + rec)
tot = cm + cm.T; nn = tot.sum(); nc = tot.sum(1)
R['gemma'] = {'n': int(n_), 'diag': int(np.trace(cm)), 'po': po, 'pe': pe, 'kappa': (po - pe) / (1 - pe),
              'alpha': 1 - (nn - 1) * (nn - np.trace(tot)) / (nn * nn - (nc ** 2).sum()),
              'rows': cm.sum(1).tolist(), 'cols': cm.sum(0).tolist(), 'prec': prec.tolist(), 'rec': rec.tolist(), 'f1': f1.tolist(),
              'macro': [prec.mean(), rec.mean(), f1.mean()],
              'w_rob': [(prec * cm.sum(1) / n_).sum(), (rec * cm.sum(1) / n_).sum(), (f1 * cm.sum(1) / n_).sum()],
              'w_gem': [(prec * cm.sum(0) / n_).sum(), (rec * cm.sum(0) / n_).sum(), (f1 * cm.sum(0) / n_).sum()]}
# universo de 16.651 (colección de 253.886, antes del filtro de periodo)
try:
    d0 = pd.read_parquet(ROOT / '3_Datos' / 'original' / 'dataset_emociones.parquet', columns=['dominant_emotion'])
    R['gemma']['universo_R5'] = d0['dominant_emotion'].value_counts().to_dict(); R['gemma']['n_R5'] = len(d0)
except Exception as ex:
    R['gemma']['universo_err'] = str(ex)
# validacion humana
from sklearn.metrics import cohen_kappa_score
CATS = ['anger', 'fear', 'joy', 'sadness', 'surprise', 'disgust', 'neutral']
IC = {'anger': 'Ira (0-4)', 'fear': 'Miedo (0-4)', 'joy': 'Alegría (0-4)', 'sadness': 'Tristeza (0-4)'}
key = pd.read_csv(HV / '_answer_key_v2.csv')
a1 = pd.read_excel(HV / 'Anotacion_Humana_v2_A1_Millenial.xlsx', sheet_name='Titulares')
a2 = pd.read_excel(HV / 'Anotacion_Humana_v2_A2_Gen Z.xlsx', sheet_name='Titulares')
mm_ = a1.merge(a2, on='ID', suffixes=('_1', '_2')).merge(key, on='ID')
d1 = mm_['Emoción dominante_1'].astype(str).str.lower(); d2 = mm_['Emoción dominante_2'].astype(str).str.lower(); mod = mm_['dominant'].astype(str).str.lower()
def ac1(x, y_):
    x, y_ = list(x), list(y_); q = len(CATS); n0 = len(x); po_ = np.mean(np.array(x) == np.array(y_))
    pk = np.array([(x.count(c) + y_.count(c)) / (2 * n0) for c in CATS]); pe_ = (pk * (1 - pk)).sum() / (q - 1)
    return po_, (po_ - pe_) / (1 - pe_), (po_ - 1 / q) / (1 - 1 / q), pe_
hv = {}
for lab, x, y_ in [('A1', d1, mod), ('A2', d2, mod), ('A1A2', d1, d2)]:
    po_, a_, pb, pe_ = ac1(x, y_); hv[lab] = {'n': len(x), 'acc': po_, 'kappa': cohen_kappa_score(x, y_, labels=CATS), 'ac1': a_, 'pabak': pb, 'pe_g': pe_}
c_ = (d1 == d2) & d1.isin(CATS)
po_, a_, pb, pe_ = ac1(d1[c_], mod[c_]); hv['cons'] = {'n': int(c_.sum()), 'acc': po_, 'kappa': cohen_kappa_score(d1[c_], mod[c_], labels=CATS), 'ac1': a_, 'pabak': pb}
hv['neutral'] = {'A1': (d1 == 'neutral').mean(), 'A2': (d2 == 'neutral').mean(), 'model': (mod == 'neutral').mean()}
for tag in ['1', '2']:
    hh, ppp = [], []
    for e, col in IC.items():
        h = pd.to_numeric(mm_[f'{col}_{tag}'], errors='coerce')
        hv.setdefault('rho' + tag, {})[e] = stats.spearmanr(h, mm_[e], nan_policy='omit').correlation
        hh += list(h); ppp += list(mm_[e])
    hv['rho' + tag]['pooled'] = stats.spearmanr(hh, ppp, nan_policy='omit').correlation
H1, H2 = [], []
for e, col in IC.items():
    H1 += list(pd.to_numeric(mm_[f'{col}_1'], errors='coerce')); H2 += list(pd.to_numeric(mm_[f'{col}_2'], errors='coerce'))
hv['rho_inter_pooled'] = stats.spearmanr(H1, H2, nan_policy='omit').correlation
cons = mm_[c_]; hh, ppp = [], []
for e, col in IC.items():
    v = (pd.to_numeric(cons[f'{col}_1'], errors='coerce') + pd.to_numeric(cons[f'{col}_2'], errors='coerce')) / 2; ok = v.notna()
    hh += list(v[ok]); ppp += list(cons.loc[ok, e])
hv['rho_cons'] = stats.spearmanr(hh, ppp).correlation
R['human'] = hv
print('Validacion lista')

def conv(o):
    if isinstance(o, dict): return {str(k): conv(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [conv(v) for v in o]
    if isinstance(o, (np.floating, np.integer, np.bool_)): return o.item()
    if isinstance(o, float) and np.isnan(o): return None
    return o
OUT.write_text(json.dumps(conv(R), ensure_ascii=False, indent=1), encoding='utf-8')
print('Guardado', OUT)
