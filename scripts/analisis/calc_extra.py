"""Tabla 7.15c con el mismo procedimiento que t_epi_google_regime.py (una semilla por serie, p = media(sims >= F))."""
import json, sys, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(r'C:\ruta\a\su\carpeta')  # indique aquí la ruta de su carpeta
SUF = '_v3' if '--corpus' in sys.argv and sys.argv[sys.argv.index('--corpus') + 1] == 'v3' else ''
PUBF = 'dataset_emociones_v3.parquet' if SUF else 'dataset_emociones_pub.parquet'
d = pd.read_parquet(ROOT/'3_Datos'/PUBF, columns=['anio','mes_pub','Medio','anger','fear','sadness','joy'])
d['anger']=d['anger'].astype('float64')
d['Fecha'] = pd.to_datetime(d['anio'].astype(str)+'-'+d['mes_pub'].astype(str).str.zfill(2)+'-01')
g = d.groupby('Fecha')
comp = pd.DataFrame({'n': g.size(), 'medios': g['Medio'].nunique(),
    'top10': g['Medio'].apply(lambda s: s.value_counts(normalize=True).iloc[:10].sum()),
    'hhi': g['Medio'].apply(lambda s: (s.value_counts(normalize=True)**2).sum())})
yrs = d.groupby('Medio')['anio'].nunique(); pers = yrs[yrs==11].index; sub = d[d.Medio.isin(pers)]
w = sub['Medio'].value_counts(normalize=True)
sm = sub.groupby(['Fecha','Medio'])['anger'].mean().reset_index(); sm['w']=sm.Medio.map(w)
fixed = sm.groupby('Fecha').apply(lambda x: np.average(x['anger'], weights=x['w']))
gap = d.groupby('Fecha')['anger'].mean() - fixed
def rss(A,b):
    beta=np.linalg.lstsq(A,b,rcond=None)[0]; r=b-A@beta; return r@r
def chow_mean(y,i):
    n=len(y); one=np.ones((n,1)); full=rss(one,y); r12=rss(one[:i],y[:i])+rss(one[i:],y[i:]); return (full-r12)/(r12/(n-2))
def ar1(n,rho,rng):
    eps=rng.standard_normal(n); e=np.empty(n); e[0]=eps[0]/np.sqrt(1-rho**2)
    for t in range(1,n): e[t]=rho*e[t-1]+eps[t]
    return e
out={}
for name,s in [('n',comp.n),('medios',comp.medios),('top10',comp.top10.round(5)),('hhi',comp.hhi.round(5)),('gap',gap)]:
    y=s.values.astype(float); n=len(y); res=y-y.mean(); rho=float(min(np.corrcoef(res[:-1],res[1:])[0,1],.99))
    ic=int(np.searchsorted(s.index,pd.Timestamp('2015-01-01'))); ir=int(np.searchsorted(s.index,pd.Timestamp('2022-07-01')))
    fc,fr=chow_mean(y,ic),chow_mean(y,ir); rng=np.random.default_rng(1)
    sims=np.array([[chow_mean(e,ic),chow_mean(e,ir)] for e in (ar1(n,rho,rng) for _ in range(2000))])
    out[name]={'2015':{'F':fc,'p':float((sims[:,0]>=fc).mean())},'2022':{'F':fr,'p':float((sims[:,1]>=fr).mean())},'rho':rho}
    print(name, round(fc,1), out[name]['2015']['p'], round(fr,1), out[name]['2022']['p'])
(Path(__file__).resolve().parent / f'calc_extra{SUF}.json').write_text(json.dumps(out,indent=1),encoding='utf-8')
