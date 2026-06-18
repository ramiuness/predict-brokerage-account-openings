# Regenerate every figure the deck uses, into figs/.
# Fits the weekly openings INGARCH model in three stages (baseline -> + seasonality
# -> + covariates) on 2022-2026, then writes diagnostics, tables, attribution and
# the rolling-forecast backtest.  Run:  Rscript src/make_figures.R
# (vars_1/2/3.png are hand-authored deck assets and are not produced here.)

suppressPackageStartupMessages({
  library(tscount)
  library(tseries)
})

# paths resolved relative to this script
.args   <- commandArgs(trailingOnly = FALSE)
.file   <- sub("^--file=", "", .args[grep("^--file=", .args)])
SRC     <- if (length(.file)) dirname(normalizePath(.file)) else getwd()
ROOT    <- normalizePath(file.path(SRC, ".."))
DATA    <- file.path(ROOT, "data")
FIGS    <- file.path(ROOT, "figs")
MKTFILE <- file.path(DATA, "file-marketing.xlsx")
dir.create(FIGS, showWarnings = FALSE)
source(file.path(SRC, "model.R"))

fig <- function(name) file.path(FIGS, name)

# ---- data ------------------------------------------------------------------
dat <- read.csv(file.path(DATA, "design_matrix.csv"), check.names = FALSE)
dat$week_end <- as.Date(dat$week_end)
dat <- dat[order(dat$week_end), ]
dat <- dat[dat$week_end > "2022-05-01", ]

y         <- dat$n_openings
seas_full <- grep("^sin_|^cos_|^seas_|^jan_|^feb_", names(dat), value = TRUE)
macro     <- grep("_lag1$", names(dat), value = TRUE)
macro     <- setdiff(macro, grep("^macro_pca|^weekly_rv|^mkt_scale_", macro, value = TRUE))
mkt       <- grep("^mkt_scale_", names(dat), value = TRUE)
evt       <- "promo_evt_4"

cat(sprintf("weeks: %d  from %s to %s | mean(n_openings): %.1f  var/mean: %.2f\n",
            length(y), min(dat$week_end), max(dat$week_end),
            mean(y), var(y) / mean(y)))

# ---- three-stage fit -------------------------------------------------------
fit1 <- select_pq(y, distr = "nbinom")$fit                          # baseline
fit2 <- select_pq(y, xreg = as.matrix(dat[seas_full]), distr = "nbinom")$fit  # + seasonality

# BIC backward selection over macro + marketing + launch (jan_effect the only
# seasonality candidate), then re-select (p,q) on the chosen covariates
seas  <- c("jan_effect")
sel3  <- backward_select(y, as.matrix(dat[c(macro, seas, mkt, evt)]),
                         model = fit2$model, distr = "nbinom",
                         keep = NULL, criterion = "BIC")
vars3 <- sel3$vars
s3    <- select_pq(y, xreg = as.matrix(dat[vars3]), distr = "nbinom")
fit3  <- s3$fit
cat("selected covariates:", paste(vars3, collapse = ", "), "\n")

# ---- diagnostic plots ------------------------------------------------------
png(fig("final_2_bis.png"), width = 8, height = 4, units = "in", res = 150)
plot_resid_acf(fit3); dev.off()

png(fig("final_3.png"), width = 8, height = 4, units = "in", res = 150)
plot_pit_marcal(fit3); dev.off()

png(fig("final_4.png"), width = 8, height = 4, units = "in", res = 150)
plot_resid_interventions(residuals(fit3, type = "response"), as.Date(dat$week_end),
                         marketing_path = MKTFILE)
dev.off()

# ---- tables ----------------------------------------------------------------
save_table_png(s3$ic,            fig("final_1.png"), rows = TRUE)
save_table_png(coef_table(fit3), fig("final_2.png"), rows = TRUE)

stat <- resid_stationarity(list(`1 baseline` = fit1, `2 + seasonality` = fit2,
                                `3 + covariates` = fit3))
save_table_png(stat, fig("final_5.png"), rows = FALSE)

# ---- marketing attribution -------------------------------------------------
spend_by_year <- c(`2022` = 2.0, `2023` = 2.3, `2024` = 1.9, `2025` = 1.2, `2026` = 1.35)

r     <- residuals(fit3, type = "response")
wk    <- as.Date(dat$week_end)
camps <- campaign_windows(MKTFILE, series_end = max(wk))
camps$year <- as.integer(regmatches(camps$name, regexpr("20\\d{2}", camps$name)))

camps$weeks      <- vapply(seq_len(nrow(camps)),
                           function(i) sum(wk >= camps$start[i] & wk <= camps$end[i]), 0L)
camps$attributed <- vapply(seq_len(nrow(camps)),
                           function(i) sum(r[wk >= camps$start[i] & wk <= camps$end[i]]), 0)
share        <- ave(camps$weeks, camps$year, FUN = function(w) w / sum(w))  # spend split by active weeks
camps$spend  <- share * unname(spend_by_year[as.character(camps$year)])
camps$CAC            <- ifelse(camps$attributed > 0, camps$spend / camps$attributed, NA)
camps$open_per_spend <- camps$attributed / camps$spend

ord <- order(camps$start)
attr_tbl <- camps[ord, c("name", "start", "end", "scale", "weeks",
                         "attributed", "spend", "CAC", "open_per_spend")]
attr_tbl$start <- format(attr_tbl$start); attr_tbl$end <- format(attr_tbl$end)
attr_tbl[c("attributed", "spend", "CAC", "open_per_spend")] <-
  lapply(attr_tbl[c("attributed", "spend", "CAC", "open_per_spend")], round, 3)
colnames(attr_tbl) <- c("Campaign", "Start", "End", "Scale", "Weeks",
                        "Attr. openings", "Spend", "CAC", "Open/spend")
save_table_png(attr_tbl, fig("final_6.png"), rows = FALSE)

png(fig("final_7.png"), width = 8, height = 3.5, units = "in", res = 150)
par(mar = c(7, 4, 3, 1))
barplot(camps$open_per_spend[ord], names.arg = camps$name[ord], las = 2, cex.names = 0.6,
        ylab = "openings per spend unit", main = "Marketing efficiency by campaign")
abline(h = 0, col = "grey60")
dev.off()

# ---- out-of-sample backtest ------------------------------------------------
# bt2 uses fit2's full seasonality design; bt3 uses the selected set (the final_2 model)
bt1 <- walk_forward(y, NULL,                      fit1$model)
bt2 <- walk_forward(y, as.matrix(dat[seas_full]), fit2$model)
bt3 <- walk_forward(y, as.matrix(dat[vars3]),     fit3$model)
sn  <- within(bt3[c("origin", "lead", "actual")],                # seasonal-naive reference
              {pred <- y[origin + lead - 52]; lower <- NA; upper <- NA})

rows <- list(`baseline` = bt1, `+seasonality` = bt2,
             `+covariates` = bt3, `seasonal-naive` = sn)
tab1 <- do.call(rbind, lapply(names(rows), function(nm)
  data.frame(model = nm, lead = 1, t(round(metrics(rows[[nm]], 1), 3)), row.names = NULL)))
tab1 <- tab1[order(tab1$RMSE), ]
save_table_png(tab1, fig("final_8.png"), rows = FALSE)

png(fig("final_9.png"), width = 8, height = 4, units = "in", res = 150)
plot_backtest(bt3, as.Date(dat$week_end), "Rolling 1-step forecast vs actual (+covariates)")
dev.off()

cat("wrote figures to", FIGS, "\n")
