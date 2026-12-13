"""Revision manual del pais de los medios (XLOOKUP de Dataset.xlsx).

Se revisaron uno a uno los 256 medios que la tabla asigna a 'España' con 50 titulares o mas (95,9 % de los titulares
de ese grupo) y los 1.614 que asigna a 'Otro país' con 50 o mas (90,8 %),
en dos tandas (1.038 con 100 o mas y 576 con 50-99). Codigos:
  ES_MEDIO        medio de comunicacion español
  ES_INSTITUCION  fuente española que no es un medio (administracion, universidad, partido, club, empresa, ONG...)
  EXTRANJERO      medio o institucion de otro pais
  AMBIGUO         el nombre corresponde a medios de varios paises (El Economista, El Correo...): no se reclasifica
Los indices remiten a lista_es.txt, lista_otro.txt y lista_otro_50.txt (medios ordenados por numero de titulares).
Salida: revision_medios.csv"""
import pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent

ES_X = [9, 26, 34, 36, 43, 52, 53, 62, 80, 94, 97, 100, 106, 108, 137, 143, 154, 160, 165, 167, 169, 194, 207, 211, 212, 240]
ES_A = [58, 72, 103, 121, 139, 164, 179, 180, 213, 234, 245]
ES_I = [19, 25, 27, 44, 49, 51, 54, 55, 56, 57, 64, 76, 78, 83, 87, 90, 91, 93, 96, 104, 107, 111, 112, 116, 119, 120, 122, 130,
        132, 136, 144, 148, 155, 156, 161, 170, 173, 178, 189, 196, 199, 200, 204, 215, 216, 217, 219, 221, 222, 226, 228, 229,
        230, 237, 238, 243, 248, 253, 254]
OT_S = [2, 9, 15, 16, 19, 30, 36, 38, 44, 49, 52, 64, 65, 68, 69, 71, 78, 80, 84, 87, 91, 101, 103, 121, 123, 131, 139, 163, 170,
        171, 174, 187, 188, 200, 201, 202, 205, 207, 212, 228, 243, 245, 249, 252, 258, 267, 268, 270, 273, 275, 281, 283, 291,
        293, 299, 301, 303, 304, 306, 320, 323, 336, 339, 349, 358, 362, 366, 370, 381, 385, 391, 392, 395, 396, 403, 404, 426,
        427, 437, 439, 447, 448, 465, 467, 471, 477, 478, 487, 491, 493, 504, 507, 510, 514, 522, 524, 529, 533, 538, 541, 543,
        545, 552, 555, 558, 568, 569, 576, 582, 588, 589, 590, 594, 598, 601, 610, 619, 621, 625, 629, 630, 636, 637, 641, 642,
        646, 659, 660, 661, 663, 671, 675, 678, 679, 681, 691, 692, 697, 703, 707, 715, 720, 726, 735, 743, 752, 755, 756, 760,
        761, 762, 770, 773, 781, 787, 806, 807, 811, 818, 828, 831, 832, 833, 835, 836, 837, 843, 848, 851, 855, 864, 878, 880,
        889, 892, 895, 908, 911, 913, 919, 920, 927, 930, 931, 938, 939, 942, 945, 947, 950, 951, 955, 956, 964, 982, 1003, 1006,
        1009, 1013, 1022, 1025]
OT_I = [45, 112, 151, 235, 248, 307, 377, 401, 409, 416, 422, 444, 497, 502, 512, 513, 525, 700, 705, 738, 742, 789, 854, 869, 910,
        914, 936, 940, 998, 1015, 1031]
OT_A = [10, 12, 14, 23, 31, 40, 47, 70, 129, 137, 140, 203, 217, 218, 229, 238, 240, 344, 350, 357, 386, 399, 466, 593, 604, 686,
        702, 727, 728, 731, 746, 793, 797, 799, 805, 812, 824, 884, 912, 943, 969, 976, 977, 989, 1032]
O50_S = [3, 8, 20, 25, 27, 32, 43, 44, 48, 49, 50, 54, 62, 65, 67, 69, 79, 87, 95, 100, 106, 114, 119, 125, 134, 137, 153, 161, 169, 177,
         179, 184, 192, 206, 216, 220, 222, 224, 242, 250, 251, 252, 254, 258, 268, 269, 270, 273, 274, 288, 293, 310, 317, 318, 321,
         327, 329, 330, 337, 340, 344, 345, 348, 352, 353, 361, 362, 366, 367, 371, 377, 381, 384, 392, 399, 430, 437, 439, 441, 451,
         454, 455, 460, 482, 488, 497, 507, 524, 537, 548, 551]
O50_I = [7, 10, 15, 24, 56, 77, 98, 99, 160, 176, 182, 186, 199, 208, 247, 261, 279, 311, 343, 350, 397, 407, 427, 461, 487, 508, 510,
         526, 527, 550, 555, 570]
O50_A = [13, 17, 22, 26, 36, 81, 92, 101, 103, 105, 112, 128, 135, 231, 241, 256, 302, 319, 355, 410, 418, 420, 472, 475, 477, 478, 484,
         489, 519, 529, 536, 540, 547, 558, 567]

rows = []
for fn, pais, rules, default in [('lista_es.txt', 'España', [(ES_X, 'EXTRANJERO'), (ES_A, 'AMBIGUO'), (ES_I, 'ES_INSTITUCION')], 'ES_MEDIO'),
                                 ('lista_otro.txt', 'Otro país', [(OT_S, 'ES_MEDIO'), (OT_I, 'ES_INSTITUCION'), (OT_A, 'AMBIGUO')], 'EXTRANJERO'),
                                 ('lista_otro_50.txt', 'Otro país', [(O50_S, 'ES_MEDIO'), (O50_I, 'ES_INSTITUCION'), (O50_A, 'AMBIGUO')], 'EXTRANJERO')]:
    for line in (HERE / fn).read_text(encoding='utf-8').splitlines():
        i, m, n = line.split('\t'); i = int(i)
        code = next((c for idx, c in rules if i in idx), default)
        rows.append({'medio': m, 'titulares_excel': int(n), 'pais_en_la_tabla': pais, 'revision': code})
df = pd.DataFrame(rows)
for lst, nm in [(ES_X + ES_A + ES_I, 'es'), (OT_S + OT_I + OT_A, 'otro'), (O50_S + O50_I + O50_A, 'otro50')]:
    assert len(set(lst)) == len(lst), f'indices repetidos en {nm}'
df.to_csv(HERE / 'revision_medios.csv', index=False, encoding='utf-8-sig')
print(df.groupby(['pais_en_la_tabla', 'revision']).agg(medios=('medio', 'size'), titulares=('titulares_excel', 'sum')))
