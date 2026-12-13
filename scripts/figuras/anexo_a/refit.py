"""Reestima los 22 ARIMAX del Cap. 7 (corpus V3) con el mismo procedimiento de calc.py
y los compara con calc_results_v3.json. Guarda observados, ajustados y residuos en pickle."""
import json, sys, pickle, warnings
import numpy as np, pandas as pd
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.diagnostic import acorr_ljungbox
from pmdarima import auto_arima, ARIMA
warnings.filterwarnings('ignore')

D = sys.argv[1]  # carpeta metodologia-resultados-conclusiones-discusion
OUT = sys.argv[2]
R = json.load(open(f'{D}/04_Codigo_y_resultados/calc_results_v3.json', encoding='utf-8'))['arimax']
glob = pd.read_csv(f'{D}/03_Datos/econometric_dataset_global_v3.csv', parse_dates=['Fecha'], encoding='utf-8-sig').set_index('Fecha').sort_index()
glob.index = pd.DatetimeIndex(glob.index).to_period('M').to_timestamp()
IPC = 'IPC_ECOICOP Índice General'
EXO = ['Ira', 'Miedo', 'Tristeza', 'Alegría', 'D_COVID', 'D_UCRANIA']

def fit(y, X, order, aic_ref, k_ref):
    """Orden fijado en el JSON (seleccionado por auto_arima en calc.py). Se prueban varios
    con la constante que indica k, el optimizador lbfgs y 50 iteraciones (valores por defecto de auto_arima)."""
    dpar = order[1]
    icpt = k_ref == X.shape[1] + order[0] + order[2] + 2  # constante incluida si k lo indica
    # Mismo optimizador y límite de iteraciones que auto_arima por defecto (lbfgs, 50)
    m = ARIMA(order=tuple(order), method='lbfgs', maxiter=50, with_intercept=icpt, suppress_warnings=True).fit(y, X=X)
    yp = pd.Series(np.asarray(m.predict_in_sample(X=X)), index=y.index)
    res = y - yp
    rc = res.iloc[1:] if dpar == 1 else res
    lb = float(acorr_ljungbox(m.resid()[1:] if dpar else m.resid(), lags=[10], return_df=True)['lb_pvalue'].iloc[0])
    return dict(order=list(m.order), aic=float(m.aic()), rmse=float(np.sqrt(np.mean(rc ** 2))), lb_p=lb,
                y=y, fit=yp.loc[rc.index], res=rc, d=dpar, icpt=icpt,
                # Figuras: también se omite el primer mes en un modelo en niveles sin constante cuya serie está lejos
                # de cero (el filtro arranca en 0 y el primer residuo es casi el nivel). Solo afecta al IPI.
                res_fig=res.iloc[1:] if (dpar == 1 or (not icpt and abs(y.mean()) > 3 * y.std())) else res)

out, rows = {}, []
for dep in [IPC] + [c for c in glob.columns if c.startswith('ECOICOP_')] + ['ICM', 'ICC', 'IPI']:
    mk = glob[dep].notna() & glob[EXO].notna().all(axis=1)
    r = fit(glob.loc[mk, dep], glob.loc[mk, EXO], R['B'][dep]['order'], R['B'][dep]['aic'], R['B'][dep]['k']); out[('B', dep)] = r
    j = R['B'][dep]; rows.append(('B', dep, r['order'], j['order'], r['aic'], j['aic'], r['rmse'], j['rmse'], r['lb_p'], j['lb_p']))
bycat = pd.read_csv(f'{D}/03_Datos/econometric_dataset_by_category_v3.csv', parse_dates=['Fecha'], encoding='utf-8-sig')
C2I = {'economia': IPC, 'politica': 'ICC', 'sociedad': 'ICC', 'deporte': 'ECOICOP_Ocio y cultura',
       'cultura': 'ECOICOP_Ocio y cultura', 'medioambiente': 'ECOICOP_Vivienda, agua, electricidad, gas y otros combustibles'}
for cat, ind in C2I.items():
    dc = bycat[bycat.categoria == cat].set_index('Fecha').sort_index()
    dc.index = pd.DatetimeIndex(dc.index).to_period('M').to_timestamp()
    mm = dc[EXO[:4]].join(glob[[ind, 'D_COVID', 'D_UCRANIA']], how='inner').dropna()
    r = fit(mm[ind], mm[EXO], R['C'][cat]['order'], R['C'][cat]['aic'], R['C'][cat]['k']); r['ind'] = ind; out[('C', cat)] = r
    j = R['C'][cat]; rows.append(('C', cat, r['order'], j['order'], r['aic'], j['aic'], r['rmse'], j['rmse'], r['lb_p'], j['lb_p']))

ok = True
for g, k, o, oj, a, aj, rm, rmj, lb, lbj in rows:
    flag = (o == oj) and abs(a - aj) < 0.05 and abs(rm - rmj) < 5e-3
    ok &= flag
    print(f"{'OK ' if flag else 'XX '}{g} {k[:45]:45s} {o} vs {oj}  AIC {a:8.2f} vs {aj:8.2f}  RMSE {rm:.3f} vs {rmj:.3f}  LB {lb:.4f}")
print('TODO COINCIDE' if ok else 'HAY DIFERENCIAS')
pickle.dump(out, open(OUT, 'wb'))
