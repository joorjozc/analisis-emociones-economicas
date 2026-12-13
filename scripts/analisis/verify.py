"""Verificacion cruzada: cada estadistico clave se recalcula 'a mano' (algebra matricial con numpy, siguiendo la
formula escrita) y se compara con el valor que da la libreria usada en calc.py. Si la formula del documento y la
implementacion de la libreria coinciden, la diferencia es del orden del error de coma flotante.
Salida: verify.json"""
import json, sys, itertools, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
from statsmodels.stats.multitest import multipletests
from sklearn.metrics import cohen_kappa_score

sys.stdout.reconfigure(encoding='utf-8'); warnings.filterwarnings('ignore')
ROOT = Path(r'C:\ruta\a\su\carpeta')  # indique aquí la ruta de su carpeta
SUF = '_v3' if '--corpus' in sys.argv and sys.argv[sys.argv.index('--corpus') + 1] == 'v3' else ''
PUBF = 'dataset_emociones_v3.parquet' if SUF else 'dataset_emociones_pub.parquet'
OUT = Path(__file__).resolve().parent / f'verify{SUF}.json'
V = []

def add(nombre, formula, lib, mano):
    V.append({'nombre': nombre, 'formula': formula, 'lib': float(lib), 'mano': float(mano), 'dif': float(abs(lib - mano))})
    print(f'{nombre:55s} lib={lib:.10g} mano={mano:.10g} dif={abs(lib - mano):.2e}')

glob = pd.read_csv(ROOT / '3_Datos' / f'econometric_dataset_global{SUF}.csv', parse_dates=['Fecha'], encoding='utf-8-sig').set_index('Fecha').sort_index()
L = glob[['IPC_ECOICOP Índice General', 'Ira', 'Miedo', 'Tristeza', 'Alegría']].copy()
L.columns = ['CPI', 'Anger', 'Fear', 'Sadness', 'Joy']; L.index.freq = 'MS'
X = L.diff().dropna(); X.index.freq = 'MS'
Y = X.values; T, K = Y.shape

# 1. Estimador OLS del VAR(6) y test de Granger conjunto (Wald F)
p = 6
Z = np.column_stack([np.ones(T - p)] + [Y[p - l:T - l, j] for l in range(1, p + 1) for j in range(K)])
Yd = Y[p:]
Bhat = np.linalg.solve(Z.T @ Z, Z.T @ Yd)                 # B = (Z'Z)^-1 Z'Y
U = Yd - Z @ Bhat
n = T - p; Sig = U.T @ U / (n - K * p - 1)                 # Sigma_u con correccion de g.l.
res = VAR(X).fit(p)
add('VAR(6): coeficientes OLS (dif. máxima)', 'B̂ = (Z′Z)⁻¹ Z′Y', 0.0, np.abs(Bhat - res.params.values).max())
add('VAR(6): Σ̂_u[IPC, IPC]', 'Σ̂_u = Û′Û / (T − Kp − 1)', res.sigma_u.values[0, 0], Sig[0, 0])
idx = [1 + (l - 1) * K + j for l in range(1, p + 1) for j in range(1, 5)]   # rezagos de las 4 emociones
b = Bhat[idx, 0]
Vb = np.linalg.inv(Z.T @ Z)[np.ix_(idx, idx)] * Sig[0, 0]
W = b @ np.linalg.solve(Vb, b); Nr = len(idx)
Fm = W / Nr; pm = 1 - stats.f.cdf(Fm, Nr, K * (n - K * p - 1))
tc = res.test_causality('CPI', ['Anger', 'Fear', 'Sadness', 'Joy'], kind='f')
add('Granger emociones → IPC: F', 'F = λ_W / N,  λ_W = b′[V̂(b)]⁻¹b', tc.test_statistic, Fm)
add('Granger emociones → IPC: p', 'p = 1 − F_{N, K(T−Kp−1)}(F)', tc.pvalue, pm)
# raices: modulo de los autovalores de la matriz compañera
A = [Bhat[1 + (l - 1) * K:1 + l * K, :].T for l in range(1, p + 1)]
C = np.zeros((K * p, K * p)); C[:K] = np.hstack(A); C[K:, :-K] = np.eye(K * (p - 1))
add('VAR(6): módulo de la raíz mayor', 'max |λ(F)|, F = matriz compañera', np.max(1 / np.abs(res.roots)), np.abs(np.linalg.eigvals(C)).max())

# 2. FEVD Cholesky y generalizada a mano
H = 12
Phi = [np.eye(K)]
for h in range(1, H):
    Phi.append(sum(Phi[h - l] @ A[l - 1] for l in range(1, min(h, p) + 1)))
P_ = np.linalg.cholesky(res.sigma_u.values)
Th = [F_ @ P_ for F_ in Phi]
num = sum(Th[h][0, :] ** 2 for h in range(H)); fe = num / num.sum()
lib_fe = res.fevd(H).decomp[0, -1, :]
add('FEVD Cholesky h = 12, alegría', 'ω = Σ_h (e′Θ_h e_k)² / Σ_h e′Θ_hΘ_h′e', lib_fe[4], fe[4])
add('FEVD Cholesky h = 12, IPC propio', 'ídem', lib_fe[0], fe[0])
Sg = res.sigma_u.values
raw = np.array([sum((Phi[h][0] @ Sg[:, j]) ** 2 for h in range(H)) / Sg[j, j] for j in range(K)]) / sum(Phi[h][0] @ Sg @ Phi[h][0] for h in range(H))
sys.path.insert(0, str(ROOT / '6_Codigo' / 'auditoria_r7' / 'econometria_var'))
from r5_common import gfevd
rr, gg = gfevd(res)
add('GFEVD: suma bruta de la fila del IPC', 'θᵍ_j = σ_jj⁻¹ Σ_h (e′Φ_hΣe_j)² / Σ_h e′Φ_hΣΦ_h′e', rr[0].sum(), raw.sum())
add('GFEVD normalizada: emociones', '1 − θ̃ᵍ_IPC,IPC', 1 - gg[0, 0], 1 - raw[0] / raw.sum())

# 3. ADF a mano (IPC en niveles, rezagos elegidos por la libreria)
y = L['CPI'].values
a = adfuller(y, autolag='AIC'); k = a[2]
dy = np.diff(y); yy = dy[k:]
Xa = np.column_stack([np.ones(len(yy)), y[k:-1]] + [dy[k - i:-i] for i in range(1, k + 1)])
bb, *_ = np.linalg.lstsq(Xa, yy, rcond=None); e = yy - Xa @ bb
s2 = e @ e / (len(yy) - Xa.shape[1]); se = np.sqrt(s2 * np.linalg.inv(Xa.T @ Xa)[1, 1])
add('ADF IPC en niveles: estadístico τ', 'τ = γ̂ / ee(γ̂) en Δy_t = α + γy_{t−1} + Σδ_iΔy_{t−i} + ε_t', a[0], bb[1] / se)

# 4. Chow a mano
def rssm(Xm, yv):
    bt = np.linalg.lstsq(Xm, yv, rcond=None)[0]; r = yv - Xm @ bt; return r @ r
Xc = np.column_stack([np.ones(len(L)), L[['Anger', 'Fear', 'Sadness', 'Joy']].values]); yc = L['CPI'].values
i = int((L.index < '2020-03-01').sum()); kk = Xc.shape[1]; nn = len(yc)
Fc = ((rssm(Xc, yc) - rssm(Xc[:i], yc[:i]) - rssm(Xc[i:], yc[i:])) / kk) / ((rssm(Xc[:i], yc[:i]) + rssm(Xc[i:], yc[i:])) / (nn - 2 * kk))
Xs = add_constant(L[['Anger', 'Fear', 'Sadness', 'Joy']])
Fs = ((OLS(yc, Xs).fit().ssr - OLS(yc[:i], Xs[:i]).fit().ssr - OLS(yc[i:], Xs[i:]).fit().ssr) / kk) / ((OLS(yc[:i], Xs[:i]).fit().ssr + OLS(yc[i:], Xs[i:]).fit().ssr) / (nn - 2 * kk))
add('Chow COVID (IPC ~ emociones)', 'F = [(RSS_T − RSS₁ − RSS₂)/k] / [(RSS₁+RSS₂)/(T−2k)]', Fs, Fc)

# 5. Newey-West a mano (ira, pre/post marzo de 2020)
s = L['Anger'].values; post = (L.index >= '2020-03-01').astype(float)
Xn = np.column_stack([np.ones(len(s)), post]); bn = np.linalg.solve(Xn.T @ Xn, Xn.T @ s); un = s - Xn @ bn
Lg = 12; Sx = (Xn * un[:, None]).T @ (Xn * un[:, None])
for l in range(1, Lg + 1):
    w = 1 - l / (Lg + 1); G = (Xn[l:] * un[l:, None]).T @ (Xn[:-l] * un[:-l, None]); Sx += w * (G + G.T)
XXi = np.linalg.inv(Xn.T @ Xn); Vn = XXi @ Sx @ XXi
mlib = OLS(s, add_constant(post)).fit(cov_type='HAC', cov_kwds={'maxlags': 12})
add('Newey-West: error estándar de β (ira)', 'V = (X′X)⁻¹[Σ_l w_l Γ_l](X′X)⁻¹, w_l = 1 − l/(L+1)', mlib.bse[1], np.sqrt(Vn[1, 1]))

# 6. Kruskal-Wallis con correccion por empates, a mano
d = pd.read_parquet(ROOT / '3_Datos' / PUBF, columns=['categoria', 'anger'])
x = d['anger'].astype('float64').values; cat = d['categoria'].values; N = len(x)
r = stats.rankdata(x)
Hraw = 12 / (N * (N + 1)) * sum(((cat == c).sum()) * (r[cat == c].mean() - (N + 1) / 2) ** 2 for c in np.unique(cat))
_, t = np.unique(x, return_counts=True); Cc = 1 - (t.astype(float) ** 3 - t).sum() / (N ** 3 - N)
Hm = Hraw / Cc
Hl = stats.kruskal(*[x[cat == c] for c in np.unique(cat)]).statistic
add('Kruskal-Wallis H (ira)', 'H = [12/(N(N+1)) Σ n_j(R̄_j − R̄)²] / [1 − Σ(t³−t)/(N³−N)]', Hl, Hm)
add('ε² = H(N+1)/(N²−1) frente a H/(N−1)', 'identidad algebraica', Hl * (N + 1) / (N ** 2 - 1), Hl / (N - 1))

# 7. Spearman = Pearson de los rangos
xs = L['Anger'].values; ys = L['CPI'].values
add('Spearman = Pearson de los rangos', 'ρ = corr(rango(x), rango(y))', stats.spearmanr(xs, ys).correlation, np.corrcoef(stats.rankdata(xs), stats.rankdata(ys))[0, 1])
add('Pearson a mano (ira, IPC)', 'r = Σ(x−x̄)(y−ȳ) / √[Σ(x−x̄)² Σ(y−ȳ)²]', np.corrcoef(xs, ys)[0, 1],
    ((xs - xs.mean()) * (ys - ys.mean())).sum() / np.sqrt(((xs - xs.mean()) ** 2).sum() * ((ys - ys.mean()) ** 2).sum()))

# 8. Kappa, Krippendorff con datos expandidos de la matriz de confusion
cm = np.array([[625, 19, 59, 0, 16, 14], [27, 3, 2, 0, 0, 0], [11, 2, 144, 0, 3, 1], [21, 0, 5, 284, 31, 44], [61, 2, 165, 7, 374, 5], [26, 2, 26, 2, 2, 17]])
a1, a2 = [], []
for ii in range(6):
    for jj in range(6):
        a1 += [ii] * cm[ii, jj]; a2 += [jj] * cm[ii, jj]
a1, a2 = np.array(a1), np.array(a2); n2 = len(a1)
po = (a1 == a2).mean(); pe = sum((a1 == c).mean() * (a2 == c).mean() for c in range(6))
add('κ de Cohen: sklearn frente a fórmula', 'κ = (p_o − p_e)/(1 − p_e)', cohen_kappa_score(a1, a2), (po - pe) / (1 - pe))
vals = np.concatenate([a1, a2]); nv = len(vals); nc = np.array([(vals == c).sum() for c in range(6)])
Do = (a1 != a2).sum() * 2 / nv; De = (nv * nv - (nc ** 2).sum()) / (nv * (nv - 1))
tot = cm + cm.T; nn_ = tot.sum(); ncc = tot.sum(1)
alpha_calc = 1 - (nn_ - 1) * (nn_ - np.trace(tot)) / (nn_ * nn_ - (ncc ** 2).sum())
add('α de Krippendorff: fórmula de calc.py frente a D_o/D_e', 'α = 1 − D_o/D_e', alpha_calc, 1 - Do / De)

# 9. Holm y Benjamini-Hochberg a mano
pv = np.array(pd.DataFrame([res.test_causality(e, [c], kind='f').pvalue for c in L.columns for e in L.columns if c != e])[0])
o = np.argsort(pv); m = len(pv); bh = np.empty(m); run = 1.0
for rnk in range(m - 1, -1, -1):
    run = min(run, pv[o[rnk]] * m / (rnk + 1)); bh[o[rnk]] = run
add('Benjamini-Hochberg: q mínimo de los 20 pares', 'q_(i) = min_{j≥i} m·p_(j)/j', multipletests(pv, method='fdr_bh')[1].min(), bh.min())
ph = [tc.pvalue, res.test_causality(['Anger', 'Fear', 'Sadness', 'Joy'], 'CPI', kind='f').pvalue]
s_ = sorted(ph); hm = [min(1, 2 * s_[0]), max(min(1, 2 * s_[0]), s_[1])]
add('Holm: p ajustado del test emociones → IPC', 'p_(1)·m, max(p_(1)·m, p_(2)·(m−1))', multipletests(ph, method='holm')[1][0], hm[0] if ph[0] <= ph[1] else hm[1])

# 10. Portmanteau a mano (VAR(6), 11 rezagos)
h_ = 11; C0 = U.T @ U / n; C0i = np.linalg.inv(C0); Q = 0
for j in range(1, h_ + 1):
    Cj = U[j:].T @ U[:-j] / n; Q += np.trace(Cj.T @ C0i @ Cj @ C0i)
Q *= n; dfq = K * K * (h_ - p)
add('Portmanteau VAR(6), 11 rezagos: Q', 'Q_h = T Σ_j tr(Ĉ_j′Ĉ₀⁻¹Ĉ_jĈ₀⁻¹)', res.test_whiteness(nlags=11).test_statistic, Q)
add('Portmanteau VAR(6): p', 'p = 1 − χ²_{K²(h−p)}(Q)', res.test_whiteness(nlags=11).pvalue, 1 - stats.chi2.cdf(Q, dfq))

OUT.write_text(json.dumps(V, ensure_ascii=False, indent=1), encoding='utf-8')
print('máx. diferencia:', max(v['dif'] for v in V))
