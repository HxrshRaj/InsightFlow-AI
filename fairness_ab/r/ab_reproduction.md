A/B testing toolkit: reproduced in R (tidyverse)
================

This report re-implements every number in
`fairness_ab/results/ab_results.json` (produced by the Python toolkit,
`fairness_ab/ab.py`) independently in R with the tidyverse, and checks
each one against Python with a stated tolerance. If any check fails,
rendering stops with an error, so a rendered copy of this report means
everything matched.

- **Deterministic results** (z-test, confidence interval, sample sizes,
  accuracies, McNemar) must match to floating-point precision.
- **Monte Carlo results** (bootstrap CI, peeking simulation) use R’s own
  random numbers, which can’t reproduce NumPy’s draws, so they must
  agree **within Monte Carlo error**. The tolerance is written next to
  each check.

The per-row model predictions come from
`python -m fairness_ab.export_predictions`, which uses the same split,
features and models as `ab.py`. R re-derives everything from those rows.

``` r
py <- read_json(here("results", "ab_results.json"))
preds <- read_csv(here("results", "offline_predictions.csv"), col_types = "iii")
checks <- tibble(metric = character(), python = double(), r = double(), tolerance = double(), kind = character())
add_check <- function(metric, python, r, tolerance, kind = "exact") {
  checks <<- add_row(checks, metric = metric, python = python, r = r, tolerance = tolerance, kind = kind)
}
glimpse(preds)
```

    ## Rows: 14,652
    ## Columns: 3
    ## $ y      <int> 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, …
    ## $ pred_a <int> 0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, …
    ## $ pred_b <int> 0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, …

## 1. Two-proportion z-test (480/4000 vs 540/4000)

``` r
two_proportion_ztest <- function(x1, n1, x2, n2, alpha = 0.05) {
  tibble(p1 = x1 / n1, p2 = x2 / n2) |>
    mutate(pooled = (x1 + x2) / (n1 + n2),
           se0    = sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2)),
           diff   = p2 - p1,
           z      = diff / se0,
           p_value = 2 * (1 - pnorm(abs(z))),
           se     = sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2),
           ci_low = diff - qnorm(1 - alpha / 2) * se,
           ci_high = diff + qnorm(1 - alpha / 2) * se)
}
zt <- two_proportion_ztest(480, 4000, 540, 4000)
zt |> select(p1, p2, diff, z, p_value, ci_low, ci_high)
```

    ## # A tibble: 1 × 7
    ##      p1    p2   diff     z p_value   ci_low ci_high
    ##   <dbl> <dbl>  <dbl> <dbl>   <dbl>    <dbl>   <dbl>
    ## 1  0.12 0.135 0.0150  2.01  0.0443 0.000386  0.0296

``` r
pz <- py$z_test_example
add_check("z-test: difference", pz$diff, zt$diff, 1e-12)
add_check("z-test: z", pz$z, zt$z, 1e-12)
add_check("z-test: p-value", pz$p_value, zt$p_value, 1e-12)
add_check("z-test: 95% CI low", pz$ci[[1]], zt$ci_low, 1e-12)
add_check("z-test: 95% CI high", pz$ci[[2]], zt$ci_high, 1e-12)

# Same test via base R's prop.test (chi-square without continuity correction = z^2).
pt <- prop.test(c(540, 480), c(4000, 4000), correct = FALSE)
add_check("z-test: p-value via prop.test", pz$p_value, pt$p.value, 1e-9)
```

## 2. Sample size per arm (baseline 10%, α = 0.05, power 0.8)

``` r
sample_size_per_arm <- function(p_base, mde, alpha = 0.05, power = 0.8) {
  p2 <- p_base + mde
  pbar <- (p_base + p2) / 2
  num <- (qnorm(1 - alpha / 2) * sqrt(2 * pbar * (1 - pbar)) +
          qnorm(power) * sqrt(p_base * (1 - p_base) + p2 * (1 - p2)))^2
  ceiling(num / mde^2)
}
ss <- tibble(mde = c(0.01, 0.02)) |>
  mutate(r_formula = map_dbl(mde, \(d) sample_size_per_arm(0.10, d)),
         r_power_prop_test = map_dbl(mde, \(d) ceiling(power.prop.test(p1 = 0.10, p2 = 0.10 + d, power = 0.8)$n)),
         python = c(py$sample_size_per_arm$`baseline_10pct_detect_+1pt`, py$sample_size_per_arm$`baseline_10pct_detect_+2pt`))
ss
```

    ## # A tibble: 2 × 4
    ##     mde r_formula r_power_prop_test python
    ##   <dbl>     <dbl>             <dbl>  <int>
    ## 1  0.01     14751             14751  14751
    ## 2  0.02      3841              3841   3841

``` r
add_check("sample size, +1 pt", ss$python[1], ss$r_formula[1], 0)
add_check("sample size, +2 pt", ss$python[2], ss$r_formula[2], 0)
```

`power.prop.test` uses a slightly different variance formula, so it is
shown for reference only. Same formula, same answer.

## 3. Offline model comparison (logistic regression A vs gradient boosting B, UCI Adult test set)

``` r
po <- py$offline_model_comparison
acc <- preds |>
  summarise(rows = n(), acc_a = mean(y == pred_a), acc_b = mean(y == pred_b),
            a_right_b_wrong = sum(pred_a == y & pred_b != y),
            a_wrong_b_right = sum(pred_a != y & pred_b == y))
acc
```

    ## # A tibble: 1 × 5
    ##    rows acc_a acc_b a_right_b_wrong a_wrong_b_right
    ##   <int> <dbl> <dbl>           <int>           <int>
    ## 1 14652 0.849 0.868             326             596

``` r
mcnemar_p <- binom.test(acc$a_wrong_b_right, acc$a_wrong_b_right + acc$a_right_b_wrong, p = 0.5)$p.value

add_check("test rows", po$test_rows, acc$rows, 0)
add_check("accuracy A (logreg)", po$acc_A_logreg, acc$acc_a, 1e-12)
add_check("accuracy B (gradient boosting)", po$acc_B_gradient_boosting, acc$acc_b, 1e-12)
add_check("observed accuracy difference", po$accuracy_diff_B_minus_A$observed_diff, acc$acc_b - acc$acc_a, 1e-12)
add_check("McNemar: A right, B wrong", po$mcnemar$A_right_B_wrong, acc$a_right_b_wrong, 0)
add_check("McNemar: A wrong, B right", po$mcnemar$A_wrong_B_right, acc$a_wrong_b_right, 0)
add_check("McNemar exact p-value (log10)", log10(po$mcnemar$p_value), log10(mcnemar_p), 1e-6)
```

### Paired bootstrap of the accuracy difference (2,000 resamples)

Every resample uses the *same* rows for both models (paired), as in
`ab.py`. Percentiles use type 7, which is NumPy’s default linear
interpolation.

``` r
set.seed(20261222)
n <- nrow(preds)
correct_a <- preds$y == preds$pred_a
correct_b <- preds$y == preds$pred_b
boot <- tibble(i = 1:2000) |>
  mutate(diff = map_dbl(i, \(i) { idx <- sample.int(n, n, replace = TRUE); mean(correct_b[idx]) - mean(correct_a[idx]) }))
ci <- quantile(boot$diff, c(0.025, 0.975), type = 7)
ci
```

    ##       2.5%      97.5% 
    ## 0.01433251 0.02231948

``` r
# Monte Carlo tolerance: the bootstrap SD is about 0.002, and a 2.5th/97.5th percentile from
# 2,000 resamples moves by about 0.0003 between seeds; 0.001 (0.1 accuracy points) is well clear of that.
add_check("bootstrap 95% CI low", po$accuracy_diff_B_minus_A$ci95[[1]], ci[[1]], 0.001, "monte carlo")
add_check("bootstrap 95% CI high", po$accuracy_diff_B_minus_A$ci95[[2]], ci[[2]], 0.001, "monte carlo")

ggplot(boot, aes(diff * 100)) +
  geom_histogram(bins = 40, fill = "#257de0", colour = "white") +
  geom_vline(xintercept = c(ci[[1]], ci[[2]]) * 100, linetype = "dashed") +
  geom_vline(xintercept = unlist(po$accuracy_diff_B_minus_A$ci95) * 100, colour = "#f47230") +
  labs(title = "Paired bootstrap: accuracy B - A (R draws)",
       subtitle = "dashed = R 95% CI, orange = Python 95% CI", x = "accuracy difference (points)", y = "resamples") +
  theme_minimal()
```

![](ab_reproduction_files/figure-gfm/bootstrap-1.png)<!-- -->

## 4. Peeking simulation (A/A tests, 4,000 simulations, 10 looks, 4,000 users per arm)

Both arms have the same true 10% rate, so every “significant” result is
a false positive.

``` r
set.seed(7)
looks <- 10; n_total <- 4000; alpha <- 0.05
checkpoints <- as.integer(seq(n_total / looks, n_total, length.out = looks))
one_sim <- function() {
  a <- cumsum(runif(n_total) < 0.1)[checkpoints]
  b <- cumsum(runif(n_total) < 0.1)[checkpoints]
  pooled <- (a + b) / (2 * checkpoints)
  se0 <- sqrt(pooled * (1 - pooled) * (2 / checkpoints))
  z <- ifelse(se0 > 0, (b - a) / checkpoints / se0, 0)
  p <- 2 * (1 - pnorm(abs(z)))
  c(single_look = p[looks] < alpha, peek_any = min(p) < alpha, peek_bonferroni = min(p) < alpha / looks)
}
sims <- map(1:4000, \(i) one_sim()) |> do.call(what = rbind)
peek <- tibble(rule = c("single look at the end", "stop at first p < 0.05", "Bonferroni-corrected peeks"),
               r = colMeans(sims),
               python = c(py$peeking_simulation_A_vs_A$single_look, py$peeking_simulation_A_vs_A$`peek_any_p<0.05`,
                          py$peeking_simulation_A_vs_A$peek_bonferroni)) |>
  mutate(mc_se = sqrt(python * (1 - python) / 4000 * 2))  # SE of a difference of two independent 4,000-sim estimates
peek
```

    ## # A tibble: 3 × 4
    ##   rule                            r python   mc_se
    ##   <chr>                       <dbl>  <dbl>   <dbl>
    ## 1 single look at the end     0.0455 0.0485 0.00480
    ## 2 stop at first p < 0.05     0.192  0.197  0.00889
    ## 3 Bonferroni-corrected peeks 0.0225 0.025  0.00349

``` r
# Tolerance: 4 standard errors of the difference between two independent simulation runs.
pwalk(peek, \(rule, r, python, mc_se) add_check(paste("peeking:", rule), python, r, 4 * mc_se, "monte carlo"))

peek |>
  pivot_longer(c(r, python), names_to = "implementation", values_to = "rate") |>
  ggplot(aes(rate * 100, fct_rev(rule), colour = implementation)) +
  geom_vline(xintercept = 5, colour = "grey60") +
  geom_point(size = 3) +
  scale_colour_manual(values = c(python = "#f47230", r = "#257de0")) +
  labs(title = "False-positive rate of an A/A test", x = "% of simulations declared significant", y = NULL,
       subtitle = "grey line = the 5% a single look is designed to give") +
  theme_minimal()
```

![](ab_reproduction_files/figure-gfm/peeking-1.png)<!-- -->

## Result: every number, Python vs R

``` r
result <- checks |> mutate(abs_diff = abs(python - r), match = abs_diff <= tolerance)
knitr::kable(result, digits = 10)
```

| metric | python | r | tolerance | kind | abs_diff | match |
|:---|---:|---:|---:|:---|---:|:---|
| z-test: difference | 1.500000e-02 | 1.500000e-02 | 0.000000000 | exact | 0.0000000000 | TRUE |
| z-test: z | 2.011261e+00 | 2.011261e+00 | 0.000000000 | exact | 0.0000000000 | TRUE |
| z-test: p-value | 4.429789e-02 | 4.429789e-02 | 0.000000000 | exact | 0.0000000000 | TRUE |
| z-test: 95% CI low | 3.862701e-04 | 3.862701e-04 | 0.000000000 | exact | 0.0000000000 | TRUE |
| z-test: 95% CI high | 2.961373e-02 | 2.961373e-02 | 0.000000000 | exact | 0.0000000000 | TRUE |
| z-test: p-value via prop.test | 4.429789e-02 | 4.429789e-02 | 0.000000001 | exact | 0.0000000000 | TRUE |
| sample size, +1 pt | 1.475100e+04 | 1.475100e+04 | 0.000000000 | exact | 0.0000000000 | TRUE |
| sample size, +2 pt | 3.841000e+03 | 3.841000e+03 | 0.000000000 | exact | 0.0000000000 | TRUE |
| test rows | 1.465200e+04 | 1.465200e+04 | 0.000000000 | exact | 0.0000000000 | TRUE |
| accuracy A (logreg) | 8.494403e-01 | 8.494403e-01 | 0.000000000 | exact | 0.0000000000 | TRUE |
| accuracy B (gradient boosting) | 8.678679e-01 | 8.678679e-01 | 0.000000000 | exact | 0.0000000000 | TRUE |
| observed accuracy difference | 1.842752e-02 | 1.842752e-02 | 0.000000000 | exact | 0.0000000000 | TRUE |
| McNemar: A right, B wrong | 3.260000e+02 | 3.260000e+02 | 0.000000000 | exact | 0.0000000000 | TRUE |
| McNemar: A wrong, B right | 5.960000e+02 | 5.960000e+02 | 0.000000000 | exact | 0.0000000000 | TRUE |
| McNemar exact p-value (log10) | -1.834339e+01 | -1.834339e+01 | 0.000001000 | exact | 0.0000000000 | TRUE |
| bootstrap 95% CI low | 1.446901e-02 | 1.433251e-02 | 0.001000000 | monte carlo | 0.0001365001 | TRUE |
| bootstrap 95% CI high | 2.252252e-02 | 2.231948e-02 | 0.001000000 | monte carlo | 0.0002030440 | TRUE |
| peeking: single look at the end | 4.850000e-02 | 4.550000e-02 | 0.019214109 | monte carlo | 0.0030000000 | TRUE |
| peeking: stop at first p \< 0.05 | 1.967500e-01 | 1.922500e-01 | 0.035557215 | monte carlo | 0.0045000000 | TRUE |
| peeking: Bonferroni-corrected peeks | 2.500000e-02 | 2.250000e-02 | 0.013964240 | monte carlo | 0.0025000000 | TRUE |

``` r
write_json(result, "r_results.json", digits = NA, pretty = TRUE)
cat(sprintf("%d of %d checks match.\n", sum(result$match), nrow(result)))
```

    ## 20 of 20 checks match.

``` r
stopifnot(all(result$match))
```

``` r
sessionInfo()
```

    ## R version 4.6.2 (2026-10-29)
    ## Platform: x86_64-pc-linux-gnu
    ## Running under: Ubuntu 26.04.1 LTS
    ## 
    ## Matrix products: default
    ## BLAS:   /usr/lib/x86_64-linux-gnu/openblas-pthread/libblas.so.3 
    ## LAPACK: /usr/lib/x86_64-linux-gnu/openblas-pthread/libopenblasp-r0.3.32.so;  LAPACK version 3.12.0
    ## 
    ## locale:
    ##  [1] LC_CTYPE=C.UTF-8       LC_NUMERIC=C           LC_TIME=C.UTF-8       
    ##  [4] LC_COLLATE=C.UTF-8     LC_MONETARY=C.UTF-8    LC_MESSAGES=C.UTF-8   
    ##  [7] LC_PAPER=C.UTF-8       LC_NAME=C              LC_ADDRESS=C          
    ## [10] LC_TELEPHONE=C         LC_MEASUREMENT=C.UTF-8 LC_IDENTIFICATION=C   
    ## 
    ## time zone: UTC
    ## tzcode source: system (glibc)
    ## 
    ## attached base packages:
    ## [1] stats     graphics  grDevices utils     datasets  methods   base     
    ## 
    ## other attached packages:
    ##  [1] jsonlite_2.0.0  lubridate_1.9.5 forcats_1.0.1   stringr_1.6.0  
    ##  [5] dplyr_1.2.1     purrr_1.3.0     readr_2.2.0     tidyr_1.3.2    
    ##  [9] tibble_3.3.1    ggplot2_4.0.5   tidyverse_2.0.0
    ## 
    ## loaded via a namespace (and not attached):
    ##  [1] bit_4.6.0          gtable_0.3.6       crayon_1.5.3       compiler_4.6.2    
    ##  [5] tidyselect_1.2.1   parallel_4.6.2     scales_1.4.0       yaml_2.3.12       
    ##  [9] fastmap_1.2.0      R6_2.6.1           labeling_0.4.3     generics_0.1.4    
    ## [13] knitr_1.52         pillar_1.11.1      RColorBrewer_1.1-3 tzdb_0.5.0        
    ## [17] rlang_1.3.0        utf8_1.2.6         stringi_1.8.9      xfun_0.64         
    ## [21] S7_1.0.1           bit64_4.8.6        otel_0.3.0         timechange_0.4.0  
    ## [25] cli_3.6.6          withr_3.0.3        magrittr_2.0.5     digest_0.6.39     
    ## [29] grid_4.6.2         vroom_1.7.1        hms_1.1.4          lifecycle_1.0.5   
    ## [33] vctrs_0.7.4        evaluate_1.0.5     glue_1.8.1         farver_2.1.2      
    ## [37] rmarkdown_2.32     tools_4.6.2        pkgconfig_2.0.3    htmltools_0.5.9
