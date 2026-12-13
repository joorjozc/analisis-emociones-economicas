"""¿Difiere el tono emocional entre los periodos con Google News abierto y cerrado en España?

Regimenes (fechas de la seccion 6.2.3 de la tesis):
  A1 abierto   : hasta el 15-12-2014        (mensual: ene-2014 a dic-2014, 12 meses)
  C  cerrado   : 16-12-2014 a 21-06-2022    (mensual: ene-2015 a jun-2022, 90 meses)
  A2 reabierto : desde el 22-06-2022        (mensual: jul-2022 a dic-2024, 30 meses)
Niveles de analisis
  1. Titular a titular: ANOVA de un factor, ANOVA de Welch, Kruskal-Wallis, eta^2 y epsilon^2, Games-Howell.
  2. Mensual: ANOVA, Welch, Kruskal-Wallis, Levene y Shapiro-Wilk de los residuos; regresion con indicadores de
     regimen y errores Newey-West (12 rezagos).
  3. Mensual con controles: regimen + tendencia lineal + D_COVID + D_UCRANIA (Newey-West); Chow de cambio de nivel en
     ene-2015 y jul-2022 con p simulado bajo AR(1) (2.000 replicas, semilla 1), sobre la serie y sobre la serie
     sin tendencia.
  4. Lo mismo con el panel fijo de 134 medios (composicion constante).
Se aplica a las versiones del corpus disponibles (V0 publicado y, si existe, V2 corregido). Salida: regimen_google.json"""
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant

sys.stdout.reconfigure(encoding='utf-8'); warnings.filterwarnings('ignore')
HERE = Path(__file__).resolve().parent
ROOT = Path(r'C:\ruta\a\su\carpeta')  # indique aquí la ruta de su carpeta
NSIM = 200 if '--fast' in sys.argv else 2000
E4 = ['anger', 'fear', 'sadness', 'joy']; ES = {'anger': 'Ira', 'fear': 'Miedo', 'sadness': 'Tristeza', 'joy': 'Alegría', 'neg': 'Negatividad'}
CIERRE, REGRESO = pd.Timestamp('2014-12-16'), pd.Timestamp('2022-06-22')
REG = ['A1', 'C', 'A2']

glob = pd.read_csv(ROOT / '3_Datos' / 'econometric_dataset_global.csv', parse_dates=['Fecha'], encoding='utf-8-sig').set_index('Fecha').sort_index()
glob.index = pd.DatetimeIndex(glob.index).to_period('M').to_timestamp()
rev = pd.read_csv(HERE / 'revision_medios.csv', encoding='utf-8-sig')
code = {(r.medio, r.pais_en_la_tabla): r.revision for r in rev.itertuples()}

def load_versions():
    pub = pd.read_parquet(ROOT / '3_Datos' / 'dataset_emociones_pub.parquet', columns=['item_pub_date', 'Medio', 'anio', 'mes_pub', 'categoria'] + E4)
    for e in E4: pub[e] = pub[e].astype('float64')
    pub['M'] = pub.Medio.astype(str).str.strip(); pub['rev'] = pub.M.map(lambda m: code.get((m, 'España'), 'SIN_REVISAR'))
    V = {'V0_publicado': pub}
    f3 = ROOT / '3_Datos' / 'dataset_emociones_v3.parquet'
    if f3.exists():
        v3 = pd.read_parquet(f3, columns=['item_pub_date', 'Medio', 'anio', 'mes_pub', 'categoria'] + E4)
        for e in E4: v3[e] = v3[e].astype('float64')
        v3['M'] = v3.Medio.astype(str).str.strip(); v3['rev'] = 'V3'
        V['V3_corregido'] = v3
    f = HERE / 'omitidos_clasificados.parquet'
    if f.exists():
        om = pd.read_parquet(f)
        om = pd.DataFrame({'item_pub_date': om.item_pub_date, 'Medio': om.Medio, 'M': om.M, 'anio': om.item_pub_date.dt.year.astype(int),
                           'mes_pub': om.item_pub_date.dt.month.astype(int), 'categoria': om.categoria, **{e: om[e].astype('float64') for e in E4},
                           'rev': om.M.map(lambda m: code.get((m, 'Otro país'), 'SIN_REVISAR'))})
        V['V2_corregido'] = pd.concat([pub[pub.rev != 'EXTRANJERO'], om], ignore_index=True)
    return V

def welch_anova(groups):
    k = len(groups); n = np.array([len(g) for g in groups]); m = np.array([g.mean() for g in groups]); v = np.array([g.var(ddof=1) for g in groups])
    w = n / v; mw = (w * m).sum() / w.sum()
    A = (w * (m - mw) ** 2).sum() / (k - 1)
    tmp = ((1 - w / w.sum()) ** 2 / (n - 1)).sum()
    Bf = 1 + 2 * (k - 2) / (k ** 2 - 1) * tmp
    F = A / Bf; df2 = (k ** 2 - 1) / (3 * tmp)
    return float(F), float(k - 1), float(df2), float(1 - stats.f.cdf(F, k - 1, df2))

def games_howell(groups, labels):
    out = {}
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            a, b = groups[i], groups[j]; va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
            t = (a.mean() - b.mean()) / np.sqrt(va + vb)
            df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
            q = abs(t) * np.sqrt(2)
            p = float(stats.studentized_range.sf(q, len(groups), df))
            out[f'{labels[i]}-{labels[j]}'] = {'dif': float(a.mean() - b.mean()), 'p': p}
    return out

def eta_eps(groups):
    allv = np.concatenate(groups); gm = allv.mean()
    ssb = sum(len(g) * (g.mean() - gm) ** 2 for g in groups); sst = ((allv - gm) ** 2).sum()
    H = stats.kruskal(*groups).statistic
    return float(ssb / sst), float(H / (len(allv) - 1))

def rss1(y, i):
    one = np.ones((len(y), 1))
    def r(a, b):
        be = np.linalg.lstsq(a, b, rcond=None)[0]; e = b - a @ be; return e @ e
    full = r(one, y); r12 = r(one[:i], y[:i]) + r(one[i:], y[i:])
    return (full - r12) / (r12 / (len(y) - 2))

def chow_sim(y, idxs):
    y = np.asarray(y, float); n = len(y); res = y - y.mean(); rho = float(min(np.corrcoef(res[:-1], res[1:])[0, 1], .99))
    Fs = [rss1(y, i) for i in idxs]; rng = np.random.default_rng(1); cnt = np.zeros(len(idxs))
    for _ in range(NSIM):
        eps = rng.standard_normal(n); e = np.empty(n); e[0] = eps[0] / np.sqrt(1 - rho ** 2)
        for t in range(1, n): e[t] = rho * e[t - 1] + eps[t]
        cnt += np.array([rss1(e, i) for i in idxs]) >= np.array(Fs)
    return [{'F': float(F), 'p_sim': float(c / NSIM)} for F, c in zip(Fs, cnt)], rho

def monthly_tests(series, label):
    s = series.dropna(); idx = s.index
    reg = np.where(idx < '2015-01-01', 'A1', np.where(idx < '2022-07-01', 'C', 'A2'))
    g = [s.values[reg == r] for r in REG]
    out = {'medias': {r: float(x.mean()) for r, x in zip(REG, g)}, 'n_meses': {r: int(len(x)) for r, x in zip(REG, g)}}
    out['anova'] = {'F': float(stats.f_oneway(*g).statistic), 'p': float(stats.f_oneway(*g).pvalue)}
    out['welch'] = dict(zip(['F', 'df1', 'df2', 'p'], welch_anova(g)))
    out['kruskal'] = {'H': float(stats.kruskal(*g).statistic), 'p': float(stats.kruskal(*g).pvalue)}
    out['levene_p'] = float(stats.levene(*g, center='median').pvalue)
    resid = np.concatenate([x - x.mean() for x in g]); out['shapiro_p'] = float(stats.shapiro(resid).pvalue)
    out['autocorr_resid_1'] = float(pd.Series(np.concatenate([x - x.mean() for x in g])).autocorr(1))
    out['eta2'] = eta_eps(g)[0]
    D = pd.DataFrame({'C': (reg == 'C').astype(float), 'A2': (reg == 'A2').astype(float)}, index=idx)
    m = OLS(s.values, add_constant(D)).fit(cov_type='HAC', cov_kwds={'maxlags': 12})
    out['nw_sin_controles'] = {'b_C': float(m.params['C']), 'p_C': float(m.pvalues['C']), 'b_A2': float(m.params['A2']), 'p_A2': float(m.pvalues['A2']),
                               'p_conjunto': float(m.f_test('C = 0, A2 = 0').pvalue)}
    Dc = D.copy(); Dc['tendencia'] = np.arange(len(idx)) / 12.0
    Dc['D_COVID'] = glob.loc[idx, 'D_COVID'].values; Dc['D_UCRANIA'] = glob.loc[idx, 'D_UCRANIA'].values
    m2 = OLS(s.values, add_constant(Dc)).fit(cov_type='HAC', cov_kwds={'maxlags': 12})
    out['nw_con_controles'] = {'b_C': float(m2.params['C']), 'p_C': float(m2.pvalues['C']), 'b_A2': float(m2.params['A2']), 'p_A2': float(m2.pvalues['A2']),
                               'p_conjunto': float(m2.f_test('C = 0, A2 = 0').pvalue), 'b_tendencia_anual': float(m2.params['tendencia']),
                               'p_tendencia': float(m2.pvalues['tendencia']), 'r2': float(m2.rsquared)}
    i1, i2 = int((idx < '2015-01-01').sum()), int((idx < '2022-07-01').sum())
    ch, rho = chow_sim(s.values, [i1, i2]); out['chow_nivel'] = {'ene2015': ch[0], 'jul2022': ch[1], 'rho': rho}
    t = np.arange(len(s)); det = s.values - np.polyval(np.polyfit(t, s.values, 1), t)
    ch2, rho2 = chow_sim(det, [i1, i2]); out['chow_sin_tendencia'] = {'ene2015': ch2[0], 'jul2022': ch2[1], 'rho': rho2}
    print(f'   {label}: medias {out["medias"]} | ANOVA p={out["anova"]["p"]:.2g} | NW con controles p_conj={out["nw_con_controles"]["p_conjunto"]:.3f} '
          f'| Chow sin tendencia p={ch2[0]["p_sim"]:.3f}/{ch2[1]["p_sim"]:.3f}', flush=True)
    return out

OUT = {'fechas': {'cierre': str(CIERRE.date()), 'regreso': str(REGRESO.date())}, 'nsim': NSIM}
for name, d in load_versions().items():
    print('==', name, len(d), flush=True)
    r = {}
    reg = np.where(d.item_pub_date < CIERRE, 'A1', np.where(d.item_pub_date < REGRESO, 'C', 'A2'))
    r['titulares_por_regimen'] = {k: int((reg == k).sum()) for k in REG}
    r['medios_por_regimen'] = {k: int(d.M[reg == k].nunique()) for k in REG}
    d = d.assign(neg=d.anger + d.fear + d.sadness)
    r['titular'] = {}
    for e in E4 + ['neg']:
        g = [d[e].values[reg == k] for k in REG]
        F = stats.f_oneway(*g); eta2, eps2 = eta_eps(g)
        r['titular'][e] = {'medias': {k: float(x.mean()) for k, x in zip(REG, g)}, 'anova_F': float(F.statistic), 'anova_p': float(F.pvalue),
                           'welch': dict(zip(['F', 'df1', 'df2', 'p'], welch_anova(g))), 'kruskal_H': float(stats.kruskal(*g).statistic),
                           'kruskal_p': float(stats.kruskal(*g).pvalue), 'eta2': eta2, 'eps2': eps2, 'games_howell': games_howell(g, REG)}
    print('   titular, ira:', {k: round(v, 5) for k, v in r['titular']['anger']['medias'].items()}, 'eta2', round(r['titular']['anger']['eta2'], 5), flush=True)
    d2 = d.assign(Fecha=pd.to_datetime(d.anio.astype(str) + '-' + d.mes_pub.astype(int).astype(str).str.zfill(2) + '-01'))
    mon = d2.groupby('Fecha')[E4 + ['neg']].mean().reindex(glob.index)
    r['mensual'] = {e: monthly_tests(mon[e], f'{ES[e]} mensual') for e in E4 + ['neg']}
    yrs = d2.groupby('M').anio.nunique(); pers = yrs[yrs == 11].index; sub = d2[d2.M.isin(pers)]
    w = sub.M.value_counts(normalize=True)
    sm = sub.groupby(['Fecha', 'M'])[E4 + ['neg']].mean().reset_index(); sm['w'] = sm.M.map(w)
    fixed = sm.groupby('Fecha').apply(lambda x: pd.Series({e: np.average(x[e], weights=x['w']) for e in E4 + ['neg']})).reindex(glob.index)
    r['panel_fijo_medios'] = int(len(pers))
    r['panel_fijo'] = {e: monthly_tests(fixed[e], f'{ES[e]} panel fijo') for e in E4 + ['neg']}
    OUT[name] = r
(HERE / 'regimen_google.json').write_text(json.dumps(OUT, ensure_ascii=False, indent=1), encoding='utf-8')
print('Guardado')
