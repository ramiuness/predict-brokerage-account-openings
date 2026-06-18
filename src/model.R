# model.R — helpers for the weekly account-openings INGARCH model (tscount, log-linear
# Negative Binomial), driven by src/make_figures.R.
# Requires: tscount, tseries, readxl, gridExtra.


# ---- Model selection -------------------------------------------------------

# Drop zero-variance covariate columns (degenerate dummies make the design singular).
drop_constant <- function(X) {
  if (is.null(X)) return(NULL)
  keep <- apply(X, 2, function(z) sd(z) > 0)
  if (!all(keep))
    cat("dropped constant covariate(s):", paste(colnames(X)[!keep], collapse = ", "), "\n")
  if (!any(keep)) return(NULL)
  X[, keep, drop = FALSE]
}

# Sweep past_obs = 1:p, past_mean = 0:q, rank by BIC; return the IC table + BIC-best fit.
select_pq <- function(y, xreg = NULL, distr = "nbinom", P = 4, Q = 4) {
  xreg  <- drop_constant(xreg)
  specs <- list()
  for (p in 1:P) for (q in 0:Q)
    specs[[length(specs) + 1L]] <- list(past_obs = 1:p,
                                        past_mean = if (q > 0) 1:q else NULL)
  fits <- lapply(specs, function(m) tryCatch(
    tsglm(y, model = m, xreg = xreg, link = "log", distr = distr),
    error = function(e) NULL))
  ic <- do.call(rbind, Map(function(m, f) if (!is.null(f)) data.frame(
    p = max(m$past_obs), q = if (is.null(m$past_mean)) 0L else max(m$past_mean),
    AIC = AIC(f), BIC = BIC(f)), specs, fits))
  ic   <- ic[order(ic$BIC), ]
  best <- fits[[which.min(vapply(fits, function(f) if (is.null(f)) Inf else BIC(f), 0))]]
  list(ic = ic, fit = best)
}

# Stepwise covariate selection at a FIXED lag order `model`, scored by BIC/AIC. `keep`
# columns are forced in. Ties resolve to the first move, so re-runs reproduce.
# Returns list(vars, fit, trace).
stepwise_vars <- function(y, X, model, distr = "nbinom",
                          direction = c("forward", "backward", "both"),
                          criterion = c("BIC", "AIC"),
                          keep = NULL, tol = 1e-6, trace = TRUE) {
  direction <- match.arg(direction); criterion <- match.arg(criterion)
  IC       <- if (criterion == "AIC") AIC else BIC
  model    <- list(past_obs = model$past_obs, past_mean = model$past_mean)  # lag spec only
  all_cols <- colnames(X)
  keep     <- intersect(keep, all_cols)
  cand     <- setdiff(all_cols, keep)

  score_fit <- function(cols) {   # failed/singular fit -> Inf
    Xc <- drop_constant(if (length(cols)) as.matrix(X[, cols, drop = FALSE]) else NULL)
    f  <- tryCatch(tsglm(y, model = model, xreg = Xc, link = "log", distr = distr),
                   error = function(e) NULL)
    if (is.null(f)) return(list(ic = Inf, fit = NULL))
    list(ic = IC(f), fit = f)
  }

  current  <- if (direction == "backward") all_cols else keep
  best     <- score_fit(current)
  trace_df <- data.frame(step = 0L, action = "start", var = NA_character_,
                         ic = best$ic, stringsAsFactors = FALSE)
  if (trace) cat(sprintf("start  %s=%.3f  | %s\n", criterion, best$ic,
                         paste(setdiff(current, keep), collapse = ", ")))

  step <- 1L
  repeat {
    moves <- list()
    if (direction != "backward")               # ADD moves
      for (v in setdiff(cand, current))
        moves[[length(moves) + 1L]] <- list("add", v, score_fit(c(current, v))$ic)
    if (direction != "forward")                # DROP moves
      for (v in setdiff(current, keep))
        moves[[length(moves) + 1L]] <- list("drop", v, score_fit(setdiff(current, v))$ic)
    if (!length(moves)) break

    ic_vals <- vapply(moves, function(m) m[[3]], 0)
    j       <- which.min(ic_vals)              # ties -> first
    if (ic_vals[j] >= best$ic - tol) break

    mv      <- moves[[j]]
    current <- if (mv[[1]] == "add") c(current, mv[[2]]) else setdiff(current, mv[[2]])
    best    <- score_fit(current)
    trace_df <- rbind(trace_df, data.frame(step = step, action = mv[[1]],
                                           var = mv[[2]], ic = best$ic))
    if (trace) cat(sprintf("%-4s %-26s %s=%.3f\n", mv[[1]], mv[[2]], criterion, best$ic))
    step <- step + 1L
  }

  names(trace_df)[names(trace_df) == "ic"] <- criterion
  list(vars = current, fit = best$fit, trace = trace_df)
}

forward_select  <- function(y, X, model, ...) stepwise_vars(y, X, model, direction = "forward",  ...)
backward_select <- function(y, X, model, ...) stepwise_vars(y, X, model, direction = "backward", ...)


# ---- Reporting: equations & coefficient tables -----------------------------

# Covariate column -> LaTeX symbol (unknown names fall back to an escaped \text{}).
LABELS <- c(
  sin_1 = "\\sin_{1,t}", cos_1 = "\\cos_{1,t}",
  sin_2 = "\\sin_{2,t}", cos_2 = "\\cos_{2,t}",
  sin_3 = "\\sin_{3,t}", cos_3 = "\\cos_{3,t}",
  seas_year_end = "\\text{yearend}_t",
  tfsa_jan = "\\text{tfsa}_t", rrsp_crunch = "\\text{rrsp}_t",
  news_sentiment_eow_lag1 = "\\text{news}_{t-1}",
  fed_funds_eow_lag1      = "\\text{fed}_{t-1}",
  vix_avg_lag1            = "\\text{vix}_{t-1}",
  sp500_ret_avg_lag1      = "\\text{sp500}_{t-1}",
  tsx_ret_avg_lag1        = "\\text{tsx}_{t-1}",
  btc_ret_avg_lag1        = "\\text{btc}_{t-1}",
  ndx_ret_avg_lag1        = "\\text{ndx}_{t-1}",
  xeg_ret_avg_lag1        = "\\text{xeg}_{t-1}",
  sox_ret_avg_lag1        = "\\text{sox}_{t-1}",
  mkt_scale_1 = "\\text{mkt}^{(1)}_t", mkt_scale_2 = "\\text{mkt}^{(2)}_t",
  mkt_scale_3 = "\\text{mkt}^{(3)}_t",
  promo_evt_4 = "\\text{promo}_{4,t}")

# Emit (results='asis') the fully-expanded log-linear NegBin conditional mean for `fit`.
ingarch_equation <- function(fit, labels = LABELS, per_line = 4) {
  po <- fit$model$past_obs
  pm <- fit$model$past_mean
  ar <- paste0("\\beta_{", seq_along(po), "}\\log(Y_{t-", po, "}+1)")
  fb <- if (length(pm))
    paste0("\\alpha_{", seq_along(pm), "}\\log\\lambda_{t-", pm, "}") else character(0)

  cov_nm <- setdiff(names(coef(fit)),
                    c("(Intercept)", paste0("beta_", seq_along(po)),
                      if (length(pm)) paste0("alpha_", seq_along(pm))))
  sym <- ifelse(cov_nm %in% names(labels), labels[cov_nm],
                paste0("\\text{", gsub("_", "\\\\_", cov_nm), "}_t"))
  cov <- if (length(cov_nm)) paste0("\\gamma_{", seq_along(cov_nm), "}", sym) else character(0)

  terms <- c("\\beta_0", ar, fb, cov)
  body <- terms[1]
  for (k in seq_along(terms)[-1]) {              # line break every `per_line` terms
    sep <- if ((k - 1) %% per_line == 0) " \\\\\n  &\\quad + " else " + "
    body <- paste0(body, sep, terms[k])
  }
  cat("$$\n\\begin{aligned}\n\\log\\lambda_t &= ", body,
      " \\\\\n Y_t \\mid \\mathcal{F}_{t-1} &\\sim \\mathrm{NegBin}(\\lambda_t, \\phi)\n",
      "\\end{aligned}\n$$\n", sep = "")
}

# Coefficient table with significance stars and exp(estimate). SEs from vcov()
# (degrade to NA if the information matrix is singular).
coef_table <- function(fit) {
  est <- coef(fit)
  se  <- tryCatch(sqrt(diag(vcov(fit))), error = function(e) rep(NA_real_, length(est)))
  if (length(se) != length(est)) se <- rep(NA_real_, length(est))
  z <- est / se; p <- 2 * pnorm(-abs(z))
  signif <- as.character(cut(p, c(-Inf, .001, .01, .05, .1, Inf),
                             labels = c("***", "**", "*", ".", "")))
  signif[is.na(signif)] <- ""
  data.frame(Estimate = round(est, 4), Std.Error = round(se, 4),
             z = round(z, 2), p = round(p, 4), signif = signif,
             `exp(Est)` = round(exp(est), 3), check.names = FALSE,
             row.names = names(est))
}

# ADF (H0: unit root) + KPSS (H0: stationary) on each fit's response residuals.
resid_stationarity <- function(fits) do.call(rbind, lapply(names(fits), function(nm) {
  r    <- residuals(fits[[nm]], type = "response")
  adf  <- suppressWarnings(adf.test(r))
  kpss <- suppressWarnings(kpss.test(r))
  data.frame(model = nm,
             ADF_stat = round(adf$statistic, 3),  ADF_p  = round(adf$p.value, 3),
             KPSS_stat = round(kpss$statistic, 3), KPSS_p = round(kpss$p.value, 3),
             stationary = ifelse(adf$p.value < 0.05 & kpss$p.value > 0.05, "yes", "check"),
             row.names = NULL)
}))

# ---- Diagnostics -----------------------------------------------------------

plot_resid_acf <- function(fit, lag.max = 60, main = "ACF of response residuals")
  acf(residuals(fit, type = "response"), lag.max = lag.max, main = main)

plot_pit_marcal <- function(fit) {
  op <- par(mfrow = c(1, 2)); on.exit(par(op))
  pit(fit, main = "PIT"); marcal(fit, main = "Marginal calibration")
}

# Full tscount diagnostic panel (returns the scoring rules).
diagnose <- function(fit) {
  plot_resid_acf(fit)
  plot(fitted(fit), residuals(fit, type = "response")^2, pch = 20, cex = 0.5,
       xlab = "Fitted values", ylab = "Squared response residuals",
       main = "Mean-variance relationship")
  abline(0, 1, col = "red")   # var = mean (Poisson)
  plot_pit_marcal(fit)
  round(scoring(fit), 4)
}


# ---- Backtesting -----------------------------------------------------------

# Rolling-origin backtest: refit a W-week window, forecast H ahead, record every lead.
# Window-constant covariates are dropped; a failed fit skips that origin.
walk_forward <- function(y, X, model, W = 104, H = 13) {
  N <- length(y); out <- list()
  m <- list(past_obs = model$past_obs, past_mean = model$past_mean)
  for (o in W:(N - H)) {
    tr <- (o - W + 1):o; fwin <- (o + 1):(o + H)
    Xtr <- Xnew <- NULL
    if (!is.null(X)) {
      keep <- apply(X[tr, , drop = FALSE], 2, function(z) sd(z) > 0)
      Xtr  <- X[tr,   keep, drop = FALSE]
      Xnew <- X[fwin, keep, drop = FALSE]
    }
    fc <- tryCatch({
      f <- tsglm(y[tr], model = m, xreg = Xtr, link = "log", distr = "nbinom")
      predict(f, n.ahead = H, newxreg = Xnew, level = 0.9, global = FALSE)
    }, error = function(e) NULL)
    if (is.null(fc)) next
    out[[length(out) + 1L]] <- data.frame(
      origin = o, lead = 1:H, actual = y[fwin], pred = fc$pred,
      lower = fc$interval[, 1], upper = fc$interval[, 2])
  }
  do.call(rbind, out)
}

# Forecast metrics at lead L (R2 is OOS vs the held-out mean, can go negative).
metrics <- function(bt, L) {
  d <- bt[bt$lead == L, ]
  c(n = nrow(d), RMSE = sqrt(mean((d$actual - d$pred)^2)),
    MAE = mean(abs(d$actual - d$pred)),
    R2  = 1 - sum((d$actual - d$pred)^2) / sum((d$actual - mean(d$actual))^2),
    cover90 = mean(d$actual >= d$lower & d$actual <= d$upper))
}


# ---- Plotting --------------------------------------------------------------

# Rolling lead-1 forecast vs actual with the 90% band. `dates` aligns to the series index.
plot_backtest <- function(bt, dates, main = "Rolling 1-step forecast vs actual") {
  d1 <- bt[bt$lead == 1, ]; wk <- dates[d1$origin + 1]
  plot(wk, d1$actual, type = "l", col = "grey50", xlab = "", ylab = "weekly openings",
       main = main)
  matlines(wk, d1[c("lower", "upper")], col = "blue", lty = 2)
  lines(wk, d1$pred, col = "blue", lwd = 2)
  legend("topleft", c("actual", "1-step forecast", "90% PI"),
         col = c("grey50", "blue", "blue"), lty = c(1, 1, 2), lwd = c(1, 2, 1), bty = "n")
}

# Campaign windows from file-marketing.xlsx (sheet "marketing"): year from the Campaign
# label, month/day from the date cells, "Ongoing" -> series_end, end-before-start -> next year.
campaign_windows <- function(marketing_path, series_end) {
  mk <- as.data.frame(readxl::read_excel(marketing_path, sheet = "marketing"))
  to_date <- function(x)
    if (inherits(x, "POSIXct")) as.Date(format(x, "%Y-%m-%d", tz = "UTC"))
    else if (inherits(x, "Date")) x
    else as.Date(as.numeric(x), origin = "1899-12-30")   # Excel serial
  md <- function(d) as.integer(format(d, "%m")) * 100L + as.integer(format(d, "%d"))
  rows <- lapply(seq_len(nrow(mk)), function(i) {
    yr <- as.integer(regmatches(mk$Campaign[i], regexpr("20\\d{2}", mk$Campaign[i])))
    s  <- to_date(mk$`Start Date`[i])
    start <- as.Date(sprintf("%04d-%02d-%02d", yr, as.integer(format(s, "%m")), as.integer(format(s, "%d"))))
    e_raw <- mk$`End Date`[i]
    if (grepl("ongoing", e_raw, ignore.case = TRUE)) {
      end <- as.Date(series_end)
    } else {
      e  <- to_date(e_raw)
      ey <- if (md(e) >= md(s)) yr else yr + 1L
      end <- as.Date(sprintf("%04d-%02d-%02d", ey, as.integer(format(e, "%m")), as.integer(format(e, "%d"))))
    }
    data.frame(name = mk$Campaign[i], start = start, end = end,
               scale = mk$Scale[i], stringsAsFactors = FALSE)
  })
  do.call(rbind, rows)
}

# Residual series with promotional events (vlines, sheet "event") and campaign windows
# (shaded bands). `resid` and `dates` must be aligned; only overlapping interventions drawn.
plot_resid_interventions <- function(resid, dates,
                                     marketing_path = "../data/file-marketing.xlsx",
                                     main = "Response residuals with events & marketing campaigns") {
  dates <- as.Date(dates); rng <- range(dates)
  camps <- campaign_windows(marketing_path, series_end = rng[2])
  ev <- as.data.frame(readxl::read_excel(marketing_path, sheet = "event"))
  ev$Date <- as.Date(format(as.POSIXct(ev$Date, tz = "UTC"), "%Y-%m-%d"))
  ev <- ev[ev$Date >= rng[1] & ev$Date <= rng[2], , drop = FALSE]

  plot(dates, resid, type = "n", xlab = "", ylab = "response residual", main = main)
  yl  <- par("usr")[3:4]
  pal <- grDevices::adjustcolor(grDevices::hcl.colors(max(nrow(camps), 2L), "Set2"), alpha.f = 0.30)
  for (i in seq_len(nrow(camps))) {                # clipped campaign bands
    a <- max(camps$start[i], rng[1]); b <- min(camps$end[i], rng[2])
    if (a <= b) rect(a, yl[1], b, yl[2], col = pal[i], border = NA)
  }
  abline(h = 0, col = "grey60", lty = 3)
  lines(dates, resid, col = "grey25")
  if (nrow(ev)) {                                  # event vlines + rotated labels
    abline(v = ev$Date, col = "#DC143C", lty = 2, lwd = 1.2)
    text(ev$Date, yl[2], labels = ev$Evénement, col = "#DC143C",
         srt = 90, adj = c(1, -0.3), cex = 0.7)
  }
  legend("bottomleft", c("residual", "event", "campaign window"),
         col = c("grey25", "#DC143C", pal[1]), lty = c(1, 2, NA),
         pch = c(NA, NA, 15), pt.cex = 1.6, bty = "n", cex = 0.8)
  invisible(camps)
}


# ---- Table rendering -------------------------------------------------------

# Render a data.frame to PNG (auto-sized). rows=TRUE keeps row names as a leading column.
save_table_png <- function(df, path, rows = TRUE, res = 150, pad = 0.4) {
  if (!requireNamespace("gridExtra", quietly = TRUE))
    stop("save_table_png() needs the 'gridExtra' package")
  rn <- if (rows) rownames(df) else NULL
  g  <- gridExtra::tableGrob(df, rows = rn)
  # measure the grob inside a throwaway device (else grid spawns a stray Rplots.pdf)
  tmp <- tempfile(fileext = ".png")
  png(tmp, width = 1, height = 1, units = "in", res = res)
  w <- grid::convertWidth(sum(g$widths),   "in", valueOnly = TRUE) + pad
  h <- grid::convertHeight(sum(g$heights), "in", valueOnly = TRUE) + pad
  dev.off(); unlink(tmp)
  png(path, width = w, height = h, units = "in", res = res)
  grid::grid.newpage(); grid::grid.draw(g)
  dev.off()
}
