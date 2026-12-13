"""Sensibilidad de los resultados principales a la composicion del corpus (errores en la tabla de pais).

V0 publicado            dataset_emociones_pub.parquet (225.608 titulares)
V1 sin_extranjeros      V0 sin los medios extranjeros que la tabla asigno a 'España'
V2 corregido            V1 + titulares de fuentes españolas que la tabla asigno a 'Otro país' (clasificados con RoBERTuito)
V3 solo_medios          V2 sin las fuentes que no son medios (administraciones, universidades, partidos, clubes, empresas...)
Para cada version se repiten, con la misma especificacion que la tesis, los resultados de 7.3, 7.4, 7.5.1, 7.5.5 y
7.5.6. Salida: sensibilidad_corpus.json"""
import json, sys, warnings, itertools
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant

sys.stdout.reconfigure(encoding='utf-8'); warnings.filterwarnings('ignore')
HERE = Path(__file__).resolve().parent
ROOT = Path(r'C:\ruta\a\su\carpeta')  # indique aquí la ruta de su carpeta
sys.path.insert(0, str(ROOT / '6_Codigo' / 'auditoria_r7' / 'econometria_var'))
from r5_common import gfevd, bootstrap_granger
FAST = '--fast' in sys.argv
B = 199 if FAST else 1999
NSIM = 200 if FAST else 2000
EMO7 = ['others', 'joy', 'sadness', 'anger', 'surprise', 'disgust', 'fear']
E4 = ['anger', 'fear', 'sadness', 'joy']
NAMES = ['CPI', 'Anger', 'Fear', 'Sadness', 'Joy']; EMO = NAMES[1:]

rev = pd.read_csv(HERE / 'revision_medios.csv', encoding='utf-8-sig')
code = {(r.medio, r.pais_en_la_tabla): r.revision for r in rev.itertuples()}
pub = pd.read_parquet(ROOT / '3_Datos' / 'dataset_emociones_pub.parquet', columns=['item_title', 'Medio', 'anio', 'mes_pub', 'categoria'] + EMO7 + ['dominant_emotion'])
pub['M'] = pub.Medio.astype(str).str.strip(); pub['rev'] = pub.M.map(lambda m: code.get((m, 'España'), 'SIN_REVISAR'))
for e in EMO7: pub[e] = pub[e].astype('float64')
V = {'V0_publicado': pub, 'V1_sin_extranjeros': pub[pub.rev != 'EXTRANJERO']}
omf = HERE / 'omitidos_clasificados.parquet'
if omf.exists():
    om = pd.read_parquet(omf)
    om = pd.DataFrame({'item_title': om.item_title, 'Medio': om.Medio, 'M': om.M, 'anio': om.item_pub_date.dt.year.astype(int),
                       'mes_pub': om.item_pub_date.dt.month.astype(int), 'categoria': om.categoria,
                       **{e: om[e].astype('float64') for e in EMO7}, 'dominant_emotion': om.dominant_emotion,
                       'rev': om.M.map(lambda m: code.get((m, 'Otro país'), 'SIN_REVISAR'))})
    V['V2_corregido'] = pd.concat([V['V1_sin_extranjeros'], om], ignore_index=True)
    V['V3_solo_medios'] = V['V2_corregido'][V['V2_corregido'].rev != 'ES_INSTITUCION']

glob = pd.read_csv(ROOT / '3_Datos' / 'econometric_dataset_global.csv', parse_dates=['Fecha'], encoding='utf-8-sig').set_index('Fecha').sort_index()
glob.index = pd.DatetimeIndex(glob.index).to_period('M').to_timestamp()
cpi = glob['IPC_ECOICOP Índice General']

def rss(A, b):
    beta = np.linalg.lstsq(A, b, rcond=None)[0]; r = b - A @ beta; return r @ r
def chow(y, Xm, i):
    n, k = Xm.shape; full = rss(Xm, y); r12 = rss(Xm[:i], y[:i]) + rss(Xm[i:], y[i:])
    return ((full - r12) / k) / (r12 / (n - 2 * k))
def supf(y, Xm):
    best, bi = 0.0, None
    for i in range(12, len(y) - 12):
        F = chow(y, Xm, i)
        if F > best: best, bi = F, i
    return best, bi
def crit(Xm, rho, seed=1):
    rng = np.random.default_rng(seed); n = Xm.shape[0]; s = np.empty(NSIM)
    for b in range(NSIM):
        eps = rng.standard_normal(n); e = np.empty(n); e[0] = eps[0] / np.sqrt(1 - rho ** 2)
        for t in range(1, n): e[t] = rho * e[t - 1] + eps[t]
        s[b] = supf(e, Xm)[0]
    return float(np.quantile(s, .99))
def wald_lags(res, cols, caused, causing, lags):
    names = list(res.params.index); k = len(cols); pv = res.params.values.ravel(order='C'); cov = res.cov_params().values
    sel = [names.index(f'L{l}.{c}') * k + cols.index(e) for e in caused for l in lags for c in causing]
    b = pv[sel]; Vb = cov[np.ix_(sel, sel)]; w = float(b @ np.linalg.solve(Vb, b))
    return float(1 - stats.chi2.cdf(w, len(sel)))

OUT = {}
ref_mon = None
for name, d in V.items():
    print('==', name, len(d), flush=True)
    r = {'n': len(d), 'n_medios': int(d.M.nunique())}
    r['por_rev'] = d.rev.value_counts().to_dict()
    r['anual_n'] = {int(k): int(v) for k, v in d.anio.value_counts().sort_index().items()}
    am = d.groupby('anio')[E4].mean()
    r['anual'] = {e: {int(y): float(am.loc[y, e]) for y in am.index} for e in E4}
    r['cambio'] = {e: float(100 * (am.loc[2024, e] / am.loc[2014, e] - 1)) for e in E4}
    r['alegria_max'] = [int(am.joy.idxmax()), float(100 * (am.loc[2024, 'joy'] / am.joy.max() - 1))]
    r['dominante_pct'] = {k: float(100 * v) for k, v in d.dominant_emotion.value_counts(normalize=True).items()}
    cm = d.groupby('categoria')[EMO7].mean()
    r['cat_max'] = {e: cm[e].idxmax() for e in ['anger', 'sadness', 'joy', 'fear', 'others']}
    r['cat_ira'] = cm.anger.to_dict()
    x = d.anger.values; cats = d.categoria.values; N = len(x)
    H = stats.kruskal(*[x[cats == c] for c in np.unique(cats)]).statistic; r['kw_ira_eps2'] = float(H / (N - 1))
    d2 = d.copy(); d2['Fecha'] = pd.to_datetime(d2.anio.astype(str) + '-' + d2.mes_pub.astype(int).astype(str).str.zfill(2) + '-01')
    mon = d2.groupby('Fecha')[E4].mean().reindex(glob.index)
    if ref_mon is None: ref_mon = mon
    r['corr_con_publicado'] = {e: [float(mon[e].corr(ref_mon[e])), float(mon[e].diff().corr(ref_mon[e].diff()))] for e in E4}
    r['meses_min_titulares'] = int(d2.groupby('Fecha').size().min())
    pre = mon.index < '2020-03-01'; post = np.where(pre, 0.0, 1.0)
    r['prepost'] = {}
    for e in E4:
        s = mon[e]; m = OLS(s.values, add_constant(post)).fit(cov_type='HAC', cov_kwds={'maxlags': 12})
        r['prepost'][e] = {'delta': float(100 * (s[~pre].mean() / s[pre].mean() - 1)), 'nw_p': float(m.pvalues[1]),
                           'mw_p': float(stats.mannwhitneyu(s[pre], s[~pre]).pvalue)}
    r['adf_p'] = {e: float(adfuller(mon[e], autolag='AIC')[1]) for e in E4}
    L = pd.concat([cpi.rename('CPI'), mon.rename(columns=dict(zip(E4, EMO)))], axis=1)[NAMES]; L.index.freq = 'MS'
    X = L.diff().dropna(); X.index.freq = 'MS'
    sel = VAR(X).select_order(maxlags=8).selected_orders
    r['criterios'] = {k: int(v) for k, v in sel.items()}
    r['portm'] = {p: float(VAR(X).fit(p).test_whiteness(nlags=p + 5).pvalue) for p in range(1, 9)}
    r['orden_regla'] = next((p for p in range(1, 9) if r['portm'][p] > .05), None)
    r['var'] = {}
    for p in [2, 4, 6]:
        res = VAR(X).fit(p)
        pairs = [float(res.test_causality(ef, [ca], kind='f').pvalue) for ca in NAMES for ef in NAMES if ca != ef]
        r['var'][p] = {'e2c': float(res.test_causality('CPI', EMO, kind='f').pvalue), 'c2e': float(res.test_causality(EMO, ['CPI'], kind='f').pvalue),
                       'e2c_boot': float(bootstrap_granger(X, p, ['CPI'], EMO, n_boot=B)), 'c2e_boot': float(bootstrap_granger(X, p, EMO, ['CPI'], n_boot=B)),
                       'pares_nominales': int(sum(q < .05 for q in pairs)), 'gfevd_emo': float(1 - gfevd(res)[1][0, 0]),
                       'neg3_e2c': float(res.test_causality('CPI', ['Anger', 'Fear', 'Sadness'], kind='f').pvalue)}
        print('  VAR', p, r['var'][p], flush=True)
    r['ty_d2'] = {p: {'e2c': wald_lags(VAR(L).fit(p + 2), NAMES, ['CPI'], EMO, range(1, p + 1)),
                      'c2e': wald_lags(VAR(L).fit(p + 2), NAMES, EMO, ['CPI'], range(1, p + 1))} for p in [2, 4, 6]}
    Xm = add_constant(L[EMO]).values; y = L['CPI'].values; i_c = int(pre.sum()); i_u = int((L.index < '2022-02-01').sum())
    res_ = y - Xm @ np.linalg.lstsq(Xm, y, rcond=None)[0]; rho = float(np.corrcoef(res_[:-1], res_[1:])[0, 1])
    F, bi = supf(y, Xm)
    r['quiebres'] = {'chow_covid': float(chow(y, Xm, i_c)), 'chow_ucrania': float(chow(y, Xm, i_u)), 'supF': float(F),
                     'supF_fecha': str(L.index[bi].date())[:7], 'crit01': crit(Xm, min(rho, .99))}
    print('  ', {k: r[k] for k in ['cambio', 'orden_regla', 'quiebres']}, flush=True)
    OUT[name] = r
(HERE / 'sensibilidad_corpus.json').write_text(json.dumps(OUT, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
print('Guardado')
