# Mathematical & Statistical Specification (Enter-LDSC v2.0.0)

## 1. Classical & Two-Step LDSC (`enter_ldsc/regress/segmented_ims.py`)
For summary statistics $\chi^2_j = Z_j^2$, sample size $N_j$, regression LD score $\ell_j$, weighting LD score $\ell^{(w)}_j$, and model SNP count $M$:
$$\mathbb{E}[\chi^2_j \mid \ell_j] = a + \frac{N_j h^2}{M}\,\ell_j.$$
Heteroscedasticity and LD-overcounting weights follow Bulik-Sullivan et al. (2015):
$$w_j = \frac{1}{2\bigl(a + \frac{N_j \hat{h}^2_{\mathrm{init}}}{M}\max(\ell^{(w)}_j, 1)\bigr)^2 \max(\ell^{(w)}_j, 1)}.$$
In **two-step mode** (`two_step_threshold = 30.0`, engaged when at least 50% of SNPs lie below the threshold and at least one SNP exceeds it):
1. Step 1 fits $(h^2_{(1)}, \hat{a})$ by WLS on $\{j : \chi^2_j < 30\}$.
2. Step 2 fixes $\hat{a}$ and estimates $\hat{h}^2$ by WLS of $\chi^2_j - \hat{a}$ on $(N_j / M)\ell_j$ across all SNPs.
3. Standard errors are computed by chromosome-aware delete-block jackknife over the **full two-step estimator** (`genomic_block_jackknife`).

## 2. Genetic Covariance, Ratio-Jackknife $r_g$, and Genomic SEM $(S, V)$
For harmonized signed traits $(Z_{1j}, Z_{2j})$:
$$\mathbb{E}[Z_{1j} Z_{2j} \mid \ell_j] = \frac{\rho_s N_s}{\sqrt{N_{1j} N_{2j}}} + \frac{\sqrt{N_{1j} N_{2j}}\,\rho_g}{M}\,\ell_j.$$
Genetic correlation $\hat{r}_g = \hat{\rho}_g / \sqrt{\hat{h}^2_1 \hat{h}^2_2}$ is reported as `Lifted.missing(NONPOSITIVE_DENOMINATOR)` whenever $\hat{h}^2_1 \le 0$ or $\hat{h}^2_2 \le 0$, and is **never clipped** to $[-1, 1]$. Uncertainty uses either coordinated delete-block ratio jackknife (`RATIO_JACKKNIFE`, default) or full $3 \times 3$ covariance delta method (`FULL_COVARIANCE_DELTA`). For $K$ traits, `assemble_genomic_sem_sv` computes the full $q \times q$ ($q = K(K+1)/2$) coordinated jackknife sampling covariance matrix $V$.

## 3. Numerics & Floor-Free Uncertainty (`enter_ldsc/numerics/wls.py`)
Weighted least squares solves $\min_\beta \|\mathrm{diag}(\sqrt{w})(X\beta - y)\|_2$ via QR/SVD after **exact exclusion** of rows with $w_j \le 0$ (zero-weight rows never receive a synthetic epsilon). Variance-to-SE conversion (`evaluate_se_from_variance`) returns `Lifted.missing` for negative, degenerate-zero, or non-finite variance instead of clamping to a synthetic floor.

## 4. Chunked Windowed LD & SUMMIT+ RP (`enter_ldsc/ld/summit_rp.py`)
Exact windowed LD scores compute unbiased Bulik-Sullivan $r^2_{\mathrm{adj}} = r^2 - (1 - r^2)/(N - 2)$ over $|p_i - p_j| \le W$ in bounded-memory chunks (`chunk_size`), avoiding $O(M^2)$ dense allocation. SUMMIT+ RP estimates full-genome LD via batched Sylvester-Hadamard (or tiled Sylvester-Hadamard for $M > 4096$) / Rademacher probes with empirical exact-subset validation (`RPValidationReport`).

## 5. Partitioned Pleiotropy (J-PEP & PHBC) (`enter_ldsc/pleiotropy/phbc_jpep.py`)
- Unconstrained J-PEP regresses raw $\chi^2_j - 1$ (no zero-clipping) on scaled annotation LD scores $(N_j / M_k)\ell_{jk}$.
- Simplex-constrained J-PEP (`PartitionConstraint.NONNEGATIVE_COMPONENTS`) solves the nonnegative QP with optional sum cap $\sum_k \tau_k \le U$ via active-set / projected-gradient optimization and verifies primal nonnegativity, dual slack nonnegativity, and complementarity residual (`ConeDualCertificate`).
- PHBC checks auxiliary covariance conditioning (`SubspaceRankAudit`), blocks double liability transformation (`ScaleMetadata`), and returns `Lifted.missing(SHARED_FRACTION_UNDEFINED)` whenever $h^2_{\mathrm{target}} \le 0$.
