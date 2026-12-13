"""Estabilidad numérica del ARIMAX del índice de producción industrial (IPI), Cap. 7 (7.5.2).

Reestima el ARIMAX(1,0,1) del IPI con las cuatro emociones y las dos variables ficticias, con el
orden y la constante de calc_results_v3.json, cambiando solo el método de optimización. Guarda,
para cada método, el AIC y el coeficiente y el valor p de cada emoción.

Uso: python estabilidad_ipi.py data/series/econometric_dataset_global_v3.csv results/calc_results_v3.json results/estabilidad_ipi.json
"""
import json
import sys
import warnings

import pandas as pd
from pmdarima import ARIMA

warnings.filterwarnings('ignore')
DATA, CALC, OUT = sys.argv[1], sys.argv[2], sys.argv[3]

EXO = ['Ira', 'Miedo', 'Tristeza', 'Alegría', 'D_COVID', 'D_UCRANIA']
ref = json.load(open(CALC, encoding='utf-8'))['arimax']['B']['IPI']
order = tuple(ref['order'])
# Constante incluida si el número de parámetros del JSON lo indica (exógenas + AR + MA + constante + varianza)
icpt = ref['k'] == len(EXO) + order[0] + order[2] + 2

g = pd.read_csv(DATA, encoding='utf-8-sig', parse_dates=['Fecha']).set_index('Fecha').sort_index()
y, X = g['IPI'], g[EXO]

metodos = [('lbfgs', 50), ('lbfgs', 500), ('bfgs', 500), ('nm', 2000), ('powell', 2000)]
res = {'orden': list(order), 'constante': bool(icpt), 'aic_calc_results_v3': ref['aic'], 'estimaciones': []}
for metodo, iters in metodos:
    m = ARIMA(order=order, method=metodo, maxiter=iters, with_intercept=icpt, suppress_warnings=True).fit(y, X=X)
    nombres = list(m.arima_res_.param_names)
    b = dict(zip(nombres, m.arima_res_.params))
    p = dict(zip(nombres, m.arima_res_.pvalues))
    res['estimaciones'].append({
        'metodo': metodo, 'iteraciones': iters, 'aic': float(m.aic()),
        'coeficientes': {e: {'beta': float(b[e]), 'p': float(p[e])} for e in EXO[:4]}})

aics = [e['aic'] for e in res['estimaciones']]
res['resumen'] = {
    'aic_min': min(aics), 'aic_max': max(aics),
    'ira_positiva_y_significativa_en_todas': all(e['coeficientes']['Ira']['beta'] > 0 and e['coeficientes']['Ira']['p'] < 0.05
                                                 for e in res['estimaciones']),
    'signos_tristeza': sorted({'+' if e['coeficientes']['Tristeza']['beta'] > 0 else '-' for e in res['estimaciones']}),
}
json.dump(res, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
print(json.dumps(res['resumen'], ensure_ascii=False))
