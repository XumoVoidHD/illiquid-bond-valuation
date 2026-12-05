# 03 — Mathematical & Textbook Reference

Primary quantitative reference: Chan, Guo, Lee, Li (2024), *Financial Mathematics, Derivatives and Structured Products* (Springer), stored locally in `resources/`.

- **In Scope:** Chapter 3 (Sec. 3.1, 3.5, 3.6, 3.7), Chapter 4 (Sec. 4.4), and Chapter 15 (Sec. 15.3).
- **Explicitly Excluded:** Chapters 20, 21, and 22 (exotic option hedging, equity Monte Carlo, and binomial/trinomial trees).

---

## 1. Day-Count Conventions & Bond Pricing (Ch. 3.1 & 3.5)

### Day-Count Year Fractions
- **`ACT/365`:** $\tau(d_1, d_2) = \frac{d_2 - d_1}{365}$.
- **`30/360`:** $\tau(d_1, d_2) = \frac{360(Y_2 - Y_1) + 30(M_2 - M_1) + (D_2' - D_1')}{360}$, with $D_1' = \min(D_1, 30)$ and $D_2' = \min(D_2, 30)$ if $D_1' = 30$.
- **`ACT/ACT` (ICMA coupon-period fraction for bond pricing):**
  For settlement $t$ inside coupon period $[t_{\text{prev}}, t_{\text{next}}]$:
  $$w = \frac{t_{\text{next}} - t}{t_{\text{next}} - t_{\text{prev}}} \in [0, 1], \qquad 1 - w = \frac{t - t_{\text{prev}}}{t_{\text{next}} - t_{\text{prev}}}.$$

### Dirty Price, Accrued Interest, Clean Price & YTM
For a fixed-rate bond with face value $F = 100$, annual coupon rate $C$ (%), frequency $m \in \{1, 2\}$, coupon per period $c = C / m$, remaining coupon dates $n$, and annualized yield-to-maturity $y$ (decimal):
$$P_{\text{dirty}}(y) = \sum_{k=0}^{n-1} \frac{c}{(1 + y/m)^{k + w}} + \frac{F}{(1 + y/m)^{n - 1 + w}},$$
$$\text{AI} = c \cdot (1 - w), \qquad P_{\text{clean}}(y) = P_{\text{dirty}}(y) - \text{AI}.$$
For zero-coupon bonds ($m = 0$, $C = 0$): $\text{AI} = 0$ and $P_{\text{clean}}(y) = P_{\text{dirty}}(y) = \frac{F}{(1 + y)^{\tau(t, T)}}$.

### Risk Sensitivities (Phase 2 Target)
- **Macaulay Duration:** $D_{\text{mac}} = \frac{1}{P_{\text{dirty}}} \sum_{i} t_i \cdot \text{PV}(CF_i)$, where $t_i = (i + w)/m$ in years.
- **Modified Duration:** $D_{\text{mod}} = \frac{D_{\text{mac}}}{1 + y/m}$.
- **Convexity:** $\text{Conv} = \frac{1}{P_{\text{dirty}} (1 + y/m)^2} \sum_i \frac{CF_i}{(1 + y/m)^{t_i m}} \cdot \frac{(t_i m)(t_i m + 1)}{m^2}$.
- **DV01 (per 100 face value, +1 bp parallel shift):** $\text{DV01} \approx D_{\text{mod}} \cdot P_{\text{dirty}} \cdot 10^{-4}$ (or exact central finite difference $\frac{P(y - 1\text{bp}) - P(y + 1\text{bp})}{2}$).

### Example 3.1 Golden Parity Benchmark
- Instrument: 3% semi-annual `ACT/ACT` bond, maturity `2017-11-15`, settled `2017-01-05`, YTM = `4.0%`.
- Period `[2016-11-15, 2017-05-15]` has 181 days; 51 days elapsed ($w = 130/181$).
- Expected values: `dirty_price ≈ 99.5833%`, `accrued_interest ≈ 0.4227%`, `clean_price ≈ 99.1607%`.

---

## 2. Structural Liquidity Drivers (Ch. 3.5.1 & 3.7)
- **Seniority (`Senior` vs. `Subordinated`):** Subordinated claims carry higher loss-given-default and lower secondary liquidity, justifying a `+35` to `+75` bps structural spread premium over senior debt.
- **Issue Size (`issue_size_cr`):** Smaller issues (`50`–`300` INR Cr) suffer thinner dealer inventory and wider bid-ask spreads, modeled via both a modest liquidity spread premium and higher trade-masking probability.

---

## 3. Yield Curve Interpolation (Ch. 4.4.2)
**Piecewise Constant-Forward-Rate Interpolation on Discount Factors:**
Given adjacent curve pillars $t_1 < t < t_2$ with continuously compounded zero/benchmark yields $y_1, y_2$ (decimal):
$$P(t_k) = e^{-y_k t_k}, \qquad f = \frac{\ln\big(P(t_1)/P(t_2)\big)}{t_2 - t_1}, \qquad P(t) = P(t_1)\, e^{-f(t - t_1)}, \qquad y(t) = -\frac{\ln P(t)}{t}.$$
- **Flat End-Point Clamping:** Maturities outside `[0.25, 15.0]` clamp flatly to the nearest boundary pillar (`0.25Y` or `15.0Y`), preventing unstable spline overshoot on 30-year bonds.

---

## 4. Stochastic Processes for Simulation & Staleness (Ch. 15.3)
- **Benchmark Curve Factors (Ornstein–Uhlenbeck):**
  $$dX_t = -\kappa X_t\,dt + \sigma\,dW_t \qquad (\Delta t = 1/252).$$
- **Credit Spreads (Cox–Ingersoll–Ross, CIR):**
  $$dX_t = (a - b X_t)\,dt + \sigma \sqrt{X_t}\,dW_t,$$
  with Feller condition $a \ge \sigma^2 / 2$ enforced at every Euler step (`x >= 0.05%`), guaranteeing **strictly positive** credit spreads and automatic heteroscedasticity ($\text{Vol}(X_t) \propto \sqrt{X_t}$ so `BBB` spreads fluctuate more than `AAA`).
- **OU-Scaled Staleness Transform:**
  $$s_{\text{OU}}(\Delta t) = 1 - e^{-2\kappa \Delta t / 252} \quad (\kappa = 3.0;\; s_{\text{OU}} = 1.0 \text{ for cold-start}).$$
  Models smooth variance saturation as trades grow stale rather than unbounded $\sqrt{\Delta t}$ divergence.

---

## 5. Conformalized Quantile Regression (CQR & Weighted CQR)
For nominal miscoverage $\alpha \in \{0.50, 0.20, 0.10, 0.05\}$ (corresponding to 50%, 80%, 90%, 95% intervals):
- **Non-conformity score on calibration set:**
  $$E_i = \max\big(\hat{q}_{\alpha/2}(x_i) - y_i,\;\; y_i - \hat{q}_{1-\alpha/2}(x_i)\big).$$
- **Standard CQR adjustment:** $Q_{1-\alpha}(E)$ at finite-sample level $\frac{\lceil (1-\alpha)(n+1) \rceil}{n}$:
  $$\big[\hat{q}_{\alpha/2}(x) - Q_{1-\alpha},\;\; \hat{q}_{1-\alpha/2}(x) + Q_{1-\alpha}\big].$$
- **Regime-Adaptive Weighted CQR:** Assigns exponentially decaying weights $w_i \propto \gamma^{(t_{\max} - t_i)}$ ($\gamma \in (0, 1)$) over calibration residuals and takes the weighted $(1-\alpha)$ quantile of $\{E_i\}$.
- **Proper Scoring Rules & Metrics:**
  - **PICP:** $\frac{1}{N}\sum_i \mathbf{1}\{y_i \in [\hat{L}_i, \hat{U}_i]\}$.
  - **Winkler Score ($\alpha = 0.10$):** $(\hat{U}_i - \hat{L}_i) + \frac{2}{\alpha}(\hat{L}_i - y_i)\mathbf{1}\{y_i < \hat{L}_i\} + \frac{2}{\alpha}(y_i - \hat{U}_i)\mathbf{1}\{y_i > \hat{U}_i\}$.
  - **Pinball Loss ($\tau$):** $\max\big(\tau(y_i - \hat{q}_\tau),\; (\tau - 1)(y_i - \hat{q}_\tau)\big)$.
