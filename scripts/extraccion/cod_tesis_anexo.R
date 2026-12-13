# ============================================================
# GENERADOR DEL CORPUS DE TITULARES ESPAÑOLES (2014-2024)
# Consultas al RSS de búsqueda de Google News, resolución del
# enlace al medio original y puntuación AFINN-ES ponderada.
#
# Versión para el Anexo C de la tesis. Respecto a cod_tesis.R:
#  (a) se han quitado los emojis de comentarios y mensajes;
#  (b) la ruta personal de setwd() se sustituye por una relativa;
#  (c) se activa el bucle de descarga (en el original estaba
#      comentado porque los .rds ya existían);
#  (d) se añade el paso 5b (unión de los .rds en noticias_total
#      y creación de id), que el original daba por hecho.
# La lógica de consulta, descarga y puntuación no cambia.
# El paso 6 no intervino en la exportación final (3-dic-2025):
# el archivo de salida no contiene fuente_url ni medio, y el
# medio se tomó después del sufijo del título (" - EL PAÍS").
# ============================================================

# ------------------------------------------------------------
# 0. CONFIGURACIÓN INICIAL
# ------------------------------------------------------------

setwd(".")  # carpeta de trabajo del proyecto
cat("Carpeta de trabajo:", getwd(), "\n")

# ------------------------------------------------------------
# 1. LIBRERÍAS
# ------------------------------------------------------------

library(tidyRSS)
library(dplyr)
library(stringr)
library(tidytext)
library(openxlsx)
library(httr)

# ------------------------------------------------------------
# 2. CATEGORÍAS, SUJETOS Y EVENTOS
# ------------------------------------------------------------

sujetos <- list(
  politica = c("Pedro Sánchez", "Mariano Rajoy", "Pablo Iglesias", "Santiago Abascal",
               "Yolanda Díaz", "Isabel Díaz Ayuso", "Feijóo", "PSOE", "PP", "VOX",
               "Podemos", "Gobierno", "Congreso", "Senado", "Cataluña",
               "independentismo", "Moncloa", "elecciones generales"),

  sociedad = c("jóvenes", "mujeres", "inmigrantes", "menores", "policía", "profesores",
               "sanitarios", "trabajadores", "familias", "estudiantes", "pensionistas",
               "sanidad pública", "educación", "violencia de género", "paro",
               "manifestaciones"),

  economia = c("Amazon", "Mercadona", "Inditex", "Repsol", "Banco Santander", "BBVA",
               "Telefónica", "Iberdrola", "CNMC", "inflación", "PIB", "consumo digital",
               "coste de vida", "hogares españoles", "crisis económica"),

  cultura = c("Netflix", "YouTube", "TikTok", "Twitter", "Facebook", "Instagram",
              "Rosalía", "Shakira", "Ibai Llanos", "El Rubius", "Belén Esteban",
              "Elon Musk", "Greta Thunberg", "Javier Milei"),

  medioambiente = c("COVID-19", "OMS", "Ministerio de Sanidad", "científicos", "vacuna",
                    "Pfizer", "clima", "calor", "sequía", "contaminación",
                    "cambio climático", "incendios", "inundaciones", "pandemia"),

  deporte = c("Real Madrid", "FC Barcelona", "Atlético de Madrid", "Vinicius", "Mbappé",
              "Messi", "Cristiano Ronaldo", "Rubiales", "Luis Enrique",
              "Carlo Ancelotti", "Xavi Hernández", "Selección Española",
              "Liga de Campeones", "UEFA", "FIFA", "Juegos Olímpicos", "Tenis",
              "Rafa Nadal", "Carlos Alcaraz", "Fernando Alonso")
)

eventos_relacionados <- list(
  politica = c("corrupción", "escándalo", "dimisión", "fraude", "mentira", "odio",
               "protestas", "investigación", "polémica", "juicio", "crisis política"),

  sociedad = c("crisis", "manifestaciones", "protestas", "violencia", "discriminación",
               "suicidio", "asesinato", "acoso", "miedo", "tensión social", "odio",
               "xenofobia"),

  economia = c("paro", "recesión", "subida de precios", "beneficios", "despidos",
               "inflación", "fraude fiscal", "colapso", "deuda", "estafa",
               "recuperación económica"),

  cultura = c("escándalo", "acusación", "cancelación", "odio", "censura", "fake news",
              "viral", "trending topic", "controversia", "insulto", "acoso online",
              "boicot"),

  medioambiente = c("emergencia", "alerta", "muerte", "crisis sanitaria", "colapso",
                    "catástrofe", "protestas", "tragedia", "desastre", "fallecidos",
                    "alarma", "rebrote", "confinamiento"),

  deporte = c("victoria", "derrota", "escándalo", "sanción", "acusación", "polémica",
              "lesión", "violencia", "protestas", "tragedia", "investigación",
              "corrupción", "dimisión", "crisis", "acusaciones de racismo")
)

# ------------------------------------------------------------
# 3. COMBINACIONES SUJETO x EVENTO x MES x AÑO (2014-2024)
#    1.205 pares sujeto-evento x 132 meses = 159.060 consultas
# ------------------------------------------------------------

meses <- c("enero", "febrero", "marzo", "abril", "mayo", "junio",
           "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre")
anios <- 2014:2024

combinaciones <- bind_rows(lapply(names(sujetos), function(categoria) {
  expand.grid(
    sujeto    = sujetos[[categoria]],
    evento    = eventos_relacionados[[categoria]],
    categoria = categoria,
    stringsAsFactors = FALSE
  )
}))

# Sin columnas comunes, merge(all = TRUE) da el producto cartesiano
combinaciones_finales <- merge(
  combinaciones,
  expand.grid(mes = meses, anio = anios),
  all = TRUE
)

combinaciones_finales$busqueda <- paste(
  combinaciones_finales$sujeto,
  combinaciones_finales$evento,
  combinaciones_finales$mes,
  combinaciones_finales$anio
)

cat("Total combinaciones generadas:", nrow(combinaciones_finales), "\n")

# ------------------------------------------------------------
# 4. FUNCIÓN DE DESCARGA (TAREA LARGA)
# ------------------------------------------------------------

crear_url <- function(tema) {
  base  <- "https://news.google.com/rss/search?q="
  query <- gsub(" ", "+", tema)
  paste0(base, query, "&hl=es&gl=ES&ceid=ES:es")
}

scrapear_categoria_anio <- function(nombre_categoria, anio_filtro) {
  cat("\nProcesando categoría:", nombre_categoria, "| Año:", anio_filtro, "\n")

  combinaciones_filtradas <- combinaciones_finales %>%
    filter(categoria == nombre_categoria, anio == anio_filtro)

  temas <- combinaciones_filtradas$busqueda

  lista_noticias <- lapply(seq_along(temas), function(i) {
    tema <- temas[i]
    cat("  -> [", i, "/", length(temas), "]", tema, "\n")
    Sys.sleep(runif(1, 1, 2))  # pausa aleatoria de 1-2 s para evitar bloqueos

    url  <- crear_url(tema)
    feed <- tryCatch(tidyfeed(url), error = function(e) data.frame())
    if (nrow(feed) == 0) return(NULL)

    colnames(feed) <- tolower(colnames(feed))
    if ("entry_title"     %in% colnames(feed)) feed$item_title    <- feed$entry_title
    if ("entry_link"      %in% colnames(feed)) feed$item_link     <- feed$entry_link
    if ("entry_published" %in% colnames(feed)) feed$item_pub_date <- feed$entry_published

    if (!all(c("item_title", "item_link", "item_pub_date") %in% colnames(feed)))
      return(NULL)

    feed %>%
      select(item_title, item_link, item_pub_date) %>%
      mutate(tema = tema)
  })

  lista_noticias <- Filter(Negate(is.null), lista_noticias)
  if (length(lista_noticias) == 0) return(NULL)

  noticias <- bind_rows(lista_noticias) %>%
    distinct(item_title, .keep_all = TRUE) %>%
    mutate(
      categoria = nombre_categoria,
      anio      = anio_filtro
    )

  # Guardado incremental: un archivo por categoría y año (6 x 11 = 66)
  saveRDS(noticias, paste0("noticias_", nombre_categoria, "_", anio_filtro, ".rds"))
  cat("Guardado: noticias_", nombre_categoria, "_", anio_filtro, "\n")
  return(noticias)
}

# ------------------------------------------------------------
# 5. BUCLE DE DESCARGA (se puede omitir si ya existen los .rds)
# ------------------------------------------------------------

categorias <- names(sujetos)
for (cat in categorias) {
  for (a in anios) {
    tryCatch({
      scrapear_categoria_anio(cat, a)
    }, error = function(e) {
      cat("Error en:", cat, "-", a, "|", conditionMessage(e), "\n")
    })
  }
}

# ------------------------------------------------------------
# 5b. UNIÓN DE LOS ARCHIVOS .rds (paso añadido en esta versión)
#     Reproduce la numeración del archivo exportado: id
#     consecutivo con los bloques en orden alfabético.
# ------------------------------------------------------------

archivos_rds   <- list.files(pattern = "^noticias_.*\\.rds$")
noticias_total <- bind_rows(lapply(archivos_rds, readRDS)) %>%
  mutate(id = row_number())

# ------------------------------------------------------------
# 6. FUENTE REAL: SEGUIMIENTO DE LA REDIRECCIÓN
#    (no intervino en la exportación final; ver cabecera)
# ------------------------------------------------------------

resolver_fuente <- function(link_google) {
  if (is.na(link_google)) return(NA)

  # seguir la redirección del enlace de Google News (máx. 5 s)
  resp <- tryCatch(
    httr::GET(link_google, timeout(5)),
    error = function(e) return(NA)
  )

  # URL final después de la redirección
  final_url <- tryCatch(resp$url, error = function(e) NA)
  return(final_url)
}

cat("\nResolviendo fuentes reales (esto puede tardar)...\n")

noticias_total$fuente_url <- sapply(noticias_total$item_link, resolver_fuente)

# Dominio del medio
noticias_total <- noticias_total %>%
  mutate(
    dominio_real = str_extract(fuente_url, "(?<=//)[^/]+"),
    dominio_real = tolower(str_replace(dominio_real, "^www\\.", "")),
    medio        = dominio_real
  )

cat("\nEjemplo de fuentes detectadas:\n")
print(head(noticias_total[, c("item_title", "medio")], 10))

# ------------------------------------------------------------
# 7. TOKENIZACIÓN + AFINN-ES (PONDERADO)
# ------------------------------------------------------------

afinn_es <- read.csv("lexico_afinn.csv", stringsAsFactors = FALSE, encoding = "UTF-8")

# Columnas: palabra, puntuacion, word
names(afinn_es) <- c("palabra", "puntuacion", "word")

afinn_es <- afinn_es %>%
  mutate(
    palabra    = tolower(palabra),
    puntuacion = as.numeric(puntuacion)
  ) %>%
  distinct(palabra, .keep_all = TRUE)

titulares <- noticias_total %>%
  filter(!is.na(item_title) & nchar(item_title) > 3) %>%
  mutate(item_title = str_replace_all(item_title, "[^[:alnum:]\\s]", " ")) %>%
  unnest_tokens(palabra, item_title)

sentimiento_afinn <- titulares %>%
  inner_join(afinn_es, by = "palabra") %>%
  group_by(id) %>%
  summarise(
    palabras_encontradas  = n(),
    suma_sentimientos     = sum(puntuacion, na.rm = TRUE),
    sentimiento_ponderado = suma_sentimientos / palabras_encontradas,
    .groups = "drop"
  )

# ------------------------------------------------------------
# 8. EXPORTACIÓN FINAL (EXCEL)
# ------------------------------------------------------------

noticias_afinn <- noticias_total %>%
  left_join(sentimiento_afinn, by = "id") %>%
  mutate(
    sentimiento_ponderado = ifelse(is.na(sentimiento_ponderado), 0,
                                   sentimiento_ponderado),
    item_pub_date = as.Date(item_pub_date),
    anio_pub      = format(item_pub_date, "%Y"),
    mes_pub       = format(item_pub_date, "%m")
  )

cat("\nPrimeras filas del dataset final:\n")
print(head(noticias_afinn))

fecha_actual <- format(Sys.Date(), "%Y%m%d")

write.xlsx(noticias_afinn, paste0("noticias_completas_", fecha_actual, "_PONDERADO.xlsx"))

cat("\nExportado:", nrow(noticias_afinn), "titulares.\n")

# ------------------------------------------------------------
# 9. EXPORTACIÓN A CSV COMPLETO (SIN LÍMITE DE FILAS)
# ------------------------------------------------------------

nombre_csv <- paste0("noticias_completas_", fecha_actual, ".csv")

write.csv(noticias_afinn, file = nombre_csv, row.names = FALSE, fileEncoding = "UTF-8")

cat("CSV generado:", nombre_csv, "| filas:", nrow(noticias_afinn), "\n")

# ------------------------------------------------------------
# 10. EXPORTACIÓN A TXT (separado por tabuladores)
# ------------------------------------------------------------

nombre_tsv <- paste0("noticias_completas_", fecha_actual, ".txt")

write.table(noticias_afinn, file = nombre_tsv, sep = "\t", row.names = FALSE,
            quote = TRUE, fileEncoding = "UTF-8")

cat("TXT generado:", nombre_tsv, "\n")

# ------------------------------------------------------------
# 11. EXPORTACIÓN A TXT COMPRIMIDO (GZIP)
# ------------------------------------------------------------

nombre_txt_gz <- paste0("noticias_completas_", fecha_actual, ".txt.gz")

gz_con <- gzfile(nombre_txt_gz, "w")
write.table(noticias_afinn, gz_con, sep = "\t", row.names = FALSE,
            quote = TRUE, fileEncoding = "UTF-8")
close(gz_con)

cat("TXT comprimido generado:", nombre_txt_gz, "\n")

# ============================================================
# FIN
# ============================================================
