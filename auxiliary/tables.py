"""Auxiliary functions for the creation of tables in the main notebook."""

import pandas as pd
# import statsmodels as sm
# import statsmodels.regression.linear_model
# import numpy as np
# from linearmodels.iv import IV2SLS

# AI Agent's translation of the stata code
"""def mmoulton(
    df: pd.DataFrame,
    depvar: str,
    exog_vars: list[str],
    cluvar: str,
    endog_vars: list[str] | None = None,
    inst_vars: list[str] | None = None,
    weights: str | None = None,
) -> pd.DataFrame:
    Computes OLS or 2SLS regression with Moulton (1986) clustered standard errors.

    Direct translation of Simone Schaner's mmoulton.ado.
    
    is_2sls = endog_vars is not None and len(endog_vars) > 0
    endog_vars = endog_vars or []
    inst_vars = inst_vars or []

    # 1. Sample selection (equivalent to Stata's `marksample touse`)
    cols = [depvar] + endog_vars + exog_vars + inst_vars + [cluvar]
    if weights:
        cols.append(weights)
    cols = list(dict.fromkeys(cols))  # Deduplicate while preserving order

    data = df[cols].dropna().copy()
    N = len(data)
    w = data[weights].to_numpy() if weights else np.ones(N)
    clusters = data[cluvar]

    # 2. First/Main Regression & Residuals
    if not is_2sls:
        # Ordering in Stata: [indepvars, constant]
        X_names = exog_vars
        X = sm.add_constant(data[X_names], has_constant="add")
        y = data[depvar]

        if weights:
            model = sm.WLS(y, X, weights=w).fit()
        else:
            model = sm.OLS(y, X).fit()

        params = model.params
        base_cov = model.cov_params().to_numpy()
        res = model.resid.to_numpy()
        r2 = model.rsquared
        r2_adj = model.rsquared_adj
        rmse = np.sqrt(model.mse_resid)
        kr = len(X_names) + 1  # df_m + 1 (includes constant)

    else:
        # Ordering in Stata ivreg: [endog, exog, constant]
        X_names = endog_vars + exog_vars
        y = data[depvar]
        exog_df = sm.add_constant(data[exog_vars], has_constant="add")
        endog_df = data[endog_vars]
        inst_df = data[inst_vars]

        iv_mod = IV2SLS(
            dependent=y,
            exog=exog_df,
            endog=endog_df,
            instruments=inst_df,
            weights=w if weights else None,
        ).fit(cov_type="unadjusted")

        # Align parameter order to match Stata: [endog, exog, const]
        ordered_cols = endog_vars + exog_vars + ["const"]
        params = iv_mod.params[ordered_cols]
        base_cov = iv_mod.cov.loc[ordered_cols, ordered_cols].to_numpy()
        res = iv_mod.resids.to_numpy()
        r2 = iv_mod.rsquared
        r2_adj = iv_mod.rsquared_adj
        rmse = np.sqrt(iv_mod.s2)
        kr = len(X_names) + 1

    # Helper: Vectorized Moulton ICC (rho) calculator (Moulton 1986, Eq. 1)
    def compute_icc(u: np.ndarray, var_u: float) -> float:
        df_tmp = pd.DataFrame({"c": clusters, "u": u, "w": w})
        df_tmp["wu"] = df_tmp["w"] * df_tmp["u"]

        # Within-cluster sum of residuals (weighted if applicable)
        sum_j = df_tmp.groupby("c")["wu"].transform("sum").to_numpy()
        # Double sum within group for i != k: u_i * (sum_j - u_i)
        sum_k = u * (sum_j - u)

        # Collapse by cluster using weights
        df_tmp["w_sum_k"] = df_tmp["w"] * sum_k
        grp = df_tmp.groupby("c").agg(sum_jk=("w_sum_k", "sum"), m=("w", "sum"))

        denom = (grp["m"] * (grp["m"] - 1)).sum()
        num = grp["sum_jk"].sum()
        return num / (var_u * denom)

    # 3. Step 1: Cluster size stats (mbar, varm)
    cluster_counts = pd.Series(w).groupby(clusters.to_numpy()).sum()
    mbar = cluster_counts.mean()
    varm = cluster_counts.var(ddof=1)  # Stata's r(Var) uses sample variance (N-1)
    cluster_factor = (varm / mbar) + mbar - 1

    # 4. Step 2: Residual ICC (rho_e)
    var_v = np.sum(w * (res**2)) / (N - kr)
    rho_e = compute_icc(res, var_v)

    # 5. Step 3: Regressor ICCs (rho_x) via Frisch-Waugh partialing out
    if not is_2sls:
        X_partial_df = data[exog_vars].copy()
    else:
        # First-stage fitted values for endogenous variables
        Z = sm.add_constant(data[exog_vars + inst_vars], has_constant="add")
        fitted_endog = {}
        for ev in endog_vars:
            fs_mod = (
                sm.WLS(data[ev], Z, weights=w).fit()
                if weights
                else sm.OLS(data[ev], Z).fit()
            )
            fitted_endog[ev] = fs_mod.fittedvalues
        X_partial_df = pd.concat(
            [pd.DataFrame(fitted_endog, index=data.index), data[exog_vars]], axis=1
        )

    moulton_factors = np.ones(kr)
    rho_x_dict = {}

    for idx, col in enumerate(X_names):
        other_cols = [c for c in X_names if c != col]
        X_other = sm.add_constant(X_partial_df[other_cols], has_constant="add")
        y_target = X_partial_df[col]

        aux_mod = (
            sm.WLS(y_target, X_other, weights=w).fit()
            if weights
            else sm.OLS(y_target, X_other).fit()
        )
        res_x = aux_mod.resid.to_numpy()

        # Matches Schaner's exact denominator: r(N) - kr - 1
        var_vx = np.sum(w * (res_x**2)) / (N - kr - 1)
        rho_x = compute_icc(res_x, var_vx)
        rho_x_dict[col] = rho_x

        moulton_factors[idx] = np.sqrt(1 + cluster_factor * rho_e * rho_x)

    # Constant term adjustment (rho_x = 1 for intercept)
    moulton_factors[-1] = np.sqrt(1 + cluster_factor * rho_e * 1.0)

    # 6. Adjust standard errors and format output
    base_se = np.sqrt(np.diag(base_cov))
    moulton_se = base_se * moulton_factors
    t_stats = params.to_numpy() / moulton_se

    results = pd.DataFrame(
        {
            "Coef.": params.to_numpy(),
            "Base SE": base_se,
            "Moulton SE": moulton_se,
            "Moulton Factor": moulton_factors,
            "t / z": t_stats,
            "rho_x": list(rho_x_dict.values()) + [1.0],
        },
        index=list(X_names) + ["_cons"],
    )

    reg_type = "2SLS" if is_2sls else "OLS"
    print(f"\n{reg_type} Regression with Moulton (1986) Clustered SEs")
    print(f"Number of obs = {N} | Clusters ({cluvar}) = {len(cluster_counts)}")
    print(f"R-squared = {r2:.4f} | Adj R-squared = {r2_adj:.4f} | Root MSE = {rmse:.4g}")
    print(f"Residual ICC (rho_e) = {rho_e:.4f}\n")

    return results

"""
# Table 2 code
data = pd.read_stata("data/final5.dta")
print(data.columns)
data.loc[data["avgverb"] > 100, "avgverb"] -= 100
data.loc[data["avgmath"] > 100, "avgverb"] -= 100
func1 = data.loc[:, "c_size"] / (((data.loc[:, "c_size"] - 1) / 40).astype(int) + 1)
func2 = data["cohsize"] / ((data["cohsize"] / 40).astype(int) + 1)
data.loc[data["verbsize"] == 0, "avgverb"] = pd.NA
data.loc[data["verbsize"] == 0, "passverb"] = pd.NA
data.loc[data["mathsize"] == 0, "avgmath"] = pd.NA
data.loc[data["mathsize"] == 0, "passmath"] = pd.NA
df = data[(data["classize"] > 1) & (data["classize"] < 45) & (data["c_size"] > 5)]
df = df[(df["c_leom"] == 1) & (df["c_pik"] < 3)]
print(data["avgmath"].sum())
print(data["avgverb"].sum())
print(df.describe())
