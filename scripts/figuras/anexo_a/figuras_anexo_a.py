"""Figuras del Anexo A: diagnóstico de los 21 ARIMAX del Cap. 7 que no tienen figura propia
(15 por variable dependiente y 6 por categoría). Lee modelos.pkl (refit.py). En los modelos con d = 1
y en los estimados sin constante se omite el primer mes, que es la observación de inicialización del filtro."""
import sys, pickle, json
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
from matplotlib.ticker import ScalarFormatter, MaxNLocator


class Coma(ScalarFormatter):
    """Formato numérico de los ejes con coma decimal, como en el texto de la tesis."""
    def __call__(self, x, pos=None):
        return super().__call__(x, pos).replace('.', ',')

M = pickle.load(open(sys.argv[1], 'rb'))
OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family': 'serif', 'font.size': 10, 'axes.grid': True, 'grid.alpha': 0.3,
                     'savefig.dpi': 300, 'savefig.bbox': 'tight', 'figure.facecolor': 'white'})
AZ_OSC, AZ, AZ_MED, AZ_CLA = '#08306b', '#2171b5', '#4292c6', '#9ecae1'

# (grupo, clave, título del panel, texto para el pie, sufijo del archivo) en el orden de las Tablas 7.12 y 7.13
B = [('ECOICOP_Alimentos y bebidas no alcohólicas', 'Alimentos y bebidas', 'del IPC de alimentos y bebidas no alcohólicas', 'alimentos_bebidas'),
     ('ECOICOP_Bebidas alcohólicas y tabaco', 'Bebidas alcohólicas y tabaco', 'del IPC de bebidas alcohólicas y tabaco', 'bebidas_alcoholicas_tabaco'),
     ('ECOICOP_Vestido y calzado', 'Vestido y calzado', 'del IPC de vestido y calzado', 'vestido_calzado'),
     ('ECOICOP_Vivienda, agua, electricidad, gas y otros combustibles', 'Vivienda y suministros', 'del IPC de vivienda, agua, electricidad, gas y otros combustibles', 'vivienda_suministros'),
     ('ECOICOP_Muebles, artículos del hogar y artículos para el mantenimiento corriente del hogar', 'Muebles y hogar', 'del IPC de muebles, artículos del hogar y artículos para el mantenimiento corriente del hogar', 'muebles_hogar'),
     ('ECOICOP_Sanidad', 'Sanidad', 'del IPC de sanidad', 'sanidad'),
     ('ECOICOP_Transporte', 'Transporte', 'del IPC de transporte', 'transporte'),
     ('ECOICOP_Comunicaciones', 'Comunicaciones', 'del IPC de comunicaciones', 'comunicaciones'),
     ('ECOICOP_Ocio y cultura', 'Ocio y cultura', 'del IPC de ocio y cultura', 'ocio_cultura'),
     ('ECOICOP_Enseñanza', 'Enseñanza', 'del IPC de enseñanza', 'ensenanza'),
     ('ECOICOP_Restaurantes y hoteles', 'Restaurantes y hoteles', 'del IPC de restaurantes y hoteles', 'restaurantes_hoteles'),
     ('ECOICOP_Otros bienes y servicios', 'Otros bienes y servicios', 'del IPC de otros bienes y servicios', 'otros_bienes_servicios'),
     ('ICM', 'ICM', 'del índice de comercio al por menor (ICM)', 'icm'),
     ('ICC', 'ICC', 'del índice de confianza del consumidor (ICC)', 'icc'),
     ('IPI', 'IPI', 'del índice de producción industrial (IPI)', 'ipi')]
C = [('economia', 'Economía e IPC general', 'de la categoría economía con el IPC general', 'economia_ipc'),
     ('politica', 'Política e ICC', 'de la categoría política con el ICC', 'politica_icc'),
     ('sociedad', 'Sociedad e ICC', 'de la categoría sociedad con el ICC', 'sociedad_icc'),
     ('deporte', 'Deporte e IPC de ocio y cultura', 'de la categoría deporte con el IPC de ocio y cultura', 'deporte_ocio_cultura'),
     ('cultura', 'Cultura e IPC de ocio y cultura', 'de la categoría cultura con el IPC de ocio y cultura', 'cultura_ocio_cultura'),
     ('medioambiente', 'Medioambiente e IPC de vivienda y suministros', 'de la categoría medioambiente con el IPC de vivienda y suministros', 'medioambiente_vivienda')]

def fig(r, titulo, path):
    y, res = r['y'], r['res_fig']
    fit = (y - res).reindex(res.index)
    f, axs = plt.subplots(2, 2, figsize=(10, 6.5))
    a = axs[0, 0]
    a.plot(y.index, y.values, color=AZ_OSC, lw=1.5, label='Observado')
    a.plot(fit.index, fit.values, color=AZ_MED, lw=1.1, ls='--', label='Ajustado')
    a.legend(fontsize=8); a.set_title(titulo, fontsize=10)
    a = axs[0, 1]
    a.plot(res.index, res.values, color=AZ, lw=1); a.axhline(0, color='black', lw=0.6); a.set_title('Residuos', fontsize=10)
    a = axs[1, 0]
    a.hist(res.values, bins=25, color=AZ_CLA, edgecolor='white'); a.set_title('Distribución de los residuos', fontsize=10)
    a.set_xlabel('Residuo'); a.set_ylabel('Frecuencia')
    a = axs[1, 1]
    (osm, osr), (sl, ic, _) = stats.probplot(res.values, dist='norm')
    a.scatter(osm, osr, s=12, color=AZ, alpha=0.8, edgecolors='none'); a.plot(osm, sl * osm + ic, color=AZ_OSC, lw=1.3)
    a.set_title('Gráfico Q-Q', fontsize=10); a.set_xlabel('Cuantiles teóricos'); a.set_ylabel('Cuantiles de los residuos')
    for eje in (axs[0, 0].yaxis, axs[0, 1].yaxis, axs[1, 0].xaxis, axs[1, 0].yaxis, axs[1, 1].xaxis, axs[1, 1].yaxis):
        eje.set_major_formatter(Coma())
    yt = axs[1, 0].get_yticks()
    if np.any(np.abs(yt - np.round(yt)) > 1e-9):  # frecuencias enteras si las marcas por defecto no lo son
        axs[1, 0].yaxis.set_major_locator(MaxNLocator(integer=True))
    f.tight_layout(); f.savefig(path); plt.close(f)

lista, n = [], 0
for grupo, items in [('B', B), ('C', C)]:
    for clave, titulo, pie, suf in items:
        n += 1; r = M[(grupo, clave)]
        name = f'figura_A_{n:02d}_diagnostico_arimax_{suf}.png'
        fig(r, titulo, OUT / name)
        o = r['order']
        lista.append({'n': n, 'grupo': grupo, 'archivo': name, 'orden': o,
                      'pie': f'Diagnóstico del ARIMAX({o[0]},{o[1]},{o[2]}) {pie}',
                      'n_obs': int(len(r['y'])), 'sin_constante': not r['icpt'], 'omite_primer_mes': len(r['res_fig']) < len(r['y']), 'inicio': str(r['y'].index[0].date()), 'fin': str(r['y'].index[-1].date())})
json.dump(lista, open(OUT / 'figuras_anexo_a.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print(n, 'figuras')
