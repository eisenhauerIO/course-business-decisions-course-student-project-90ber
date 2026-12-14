"""Auxiliary functions for the creation of tables in the main notebook."""

# import statsmodels as sm
# import statsmodels.regression.linear_model
# import numpy as np
# from linearmodels.iv import IV2SLS
import numpy as np
import pandas as pd
import statsmodels.api as sm
from linearmodels.iv import IV2SLS


def mmoulton_in_progress(df, y, X, cluster, is_2sls):
    # TODO:Rewrite mmoulton in your own words
    if not is_2sls:
        # Step 0, here we run OLS like normal
        allcols = np.append(X, [y, cluster])
        data = df.loc[:, allcols]
        data = data.dropna()
        num = len(data)
        covariates1 = data[X]
        outcome = data[y]
        covariates2 = sm.add_constant(data[X])
        results = sm.OLS(outcome, covariates2).fit()
        est_parm = results.params  # the coefficients
        resid = results.resid  # residuals
        covs = results.cov_params()
        num_vars = len(X) + 1  # this one is the intercept term
        var_res = np.sum(resid**2) / (num - num_vars)
        # Step 1, getting the multiplier,
        group_num = data.groupby(cluster).size()  # gets the size of each cluster
        n_bar = group_num.mean()
        var_n = group_num.var()
        tao = 1 + (var_n / n_bar + n_bar - 1)  # The multiplier

        # Step 2, ICC

        s = resid.groupby(data[cluster]).sum()


def _compute_icc(
    values: np.ndarray, clusters: np.ndarray, denom_pairs: float, variance: float
) -> float:
    """
    Replicates Stata's pairwise double-sum shortcut for Intraclass Correlation (Moulton 1986, Eq. 1).
    """
    df_tmp = pd.DataFrame({"val": values, "clu": clusters})

    # Sum within each cluster: sum_j
    cluster_sums = df_tmp.groupby("clu")["val"].transform("sum").to_numpy()

    # Pairwise product within cluster (i != j): val_i * (sum_j - val_i)
    pairwise_prod = values * (cluster_sums - values)

    num = np.sum(pairwise_prod)
    return num / (variance * denom_pairs)


def mmoulton(
    df: pd.DataFrame,
    y_col: str,
    x_cols: list[str],
    clu_col: str,
    endog_cols: list[str] | None = None,
    inst_cols: list[str] | None = None,
):
    """
    Python translation of Simone Schaner's mmoulton.ado (Moulton 1986/1990 cluster-adjusted SEs).

    Parameters
    ----------
    df : pd.DataFrame
    y_col : str
        Dependent variable name.
    x_cols : list[str]
        Exogenous regressors (do NOT include constant; it is added automatically at the end to match Stata).
    clu_col : str
        Cluster identifier column.
    endog_cols : list[str], optional
        Endogenous regressors (for 2SLS).
    inst_cols : list[str], optional
        Excluded instruments (for 2SLS).
    """
    is_2sls = bool(endog_cols and inst_cols)
    all_cols = [y_col, clu_col] + x_cols + (endog_cols or []) + (inst_cols or [])

    # Drop missing values (equivalent to marksample touse & keep if touse)
    data = df[all_cols].dropna().copy()
    N = len(data)
    clusters = data[clu_col].to_numpy()

    # ---------------------------------------------------------
    # STEP 0: Baseline OLS or 2SLS Regression
    # ---------------------------------------------------------
    if not is_2sls:
        # Put intercept LAST in X matrix to match Stata's e(b) and e(V) column ordering
        X = data[x_cols].copy()
        X["_cons"] = 1.0
        y = data[y_col]

        model = sm.OLS(y, X).fit()
        params = model.params.copy()
        cov_mat = model.cov_params().to_numpy().copy()
        res = model.resid.to_numpy()
        kr = len(x_cols) + 1  # df_m + 1

        # Regressor matrix used for partialling out in Step 3
        X_step3 = data[x_cols].copy()

    else:
        # 2SLS via linearmodels (unadjusted homoskedastic covariance to match Stata ivreg)
        exog_df = data[x_cols].copy()
        exog_df["_cons"] = 1.0

        iv_mod = IV2SLS(
            dependent=data[y_col],
            exog=exog_df,
            endog=data[endog_cols],
            instruments=data[inst_cols],
        ).fit(cov_type="unadjusted", debiased=True)

        # Reorder params and cov matrix to match Stata: [endog..., exog..., _cons]
        ordered_names = endog_cols + x_cols + ["_cons"]
        params = iv_mod.params.loc[ordered_names]
        cov_mat = iv_mod.cov.loc[ordered_names, ordered_names].to_numpy().copy()
        res = iv_mod.resids.to_numpy()
        kr = len(ordered_names)

        # First-stage predicted values for endogenous variables (Step 3 setup in Stata)
        Z = pd.concat([data[x_cols], data[inst_cols]], axis=1)
        Z["_cons"] = 1.0
        fitted_endog = {}
        for col in endog_cols:
            fs_mod = sm.OLS(data[col], Z).fit()
            fitted_endog[col] = fs_mod.fittedvalues

        X_step3 = pd.concat(
            [pd.DataFrame(fitted_endog, index=data.index), data[x_cols]], axis=1
        )

    # Residual variance s^2 = sum(res^2) / (N - kr)
    var_v = np.sum(res**2) / (N - kr)

    # ---------------------------------------------------------
    # STEP 1: Cluster Size Summary Stats (mbar, varm, denom)
    # ---------------------------------------------------------
    cluster_counts = data.groupby(clu_col).size().to_numpy()
    mbar = np.mean(cluster_counts)
    varm = np.var(cluster_counts, ddof=1)  # ddof=1 matches Stata r(Var)
    denom_pairs = np.sum(cluster_counts * (cluster_counts - 1))

    # Moulton cluster size multiplier: (Var(m)/mbar + mbar - 1)
    size_factor = (varm / mbar) + mbar - 1.0

    # ---------------------------------------------------------
    # STEP 2: ICC of Residuals (rho_e)
    # ---------------------------------------------------------
    rho_e = _compute_icc(res, clusters, denom_pairs, var_v)  # overall correlation

    # ---------------------------------------------------------
    # STEP 3: ICC of Partialled-Out Regressors (rho_x) & Adjustment
    # ---------------------------------------------------------
    slope_cols = list(X_step3.columns)  # is dataset columns
    moulton_factors = {}
    rho_x_dict = {}

    for idx, target_col in enumerate(slope_cols):
        other_cols = [c for c in slope_cols if c != target_col]
        X_other = X_step3[other_cols].copy()  # all columns EXCEPT target column
        X_other["_cons"] = 1.0

        # Partial out other X variables
        aux_mod = sm.OLS(X_step3[target_col], X_other).fit()  # Fit an OLS
        res_x = aux_mod.resid.to_numpy()  # Calculate the residuals without that column

        # Matches Stata line: local var_v`i' = r(sum) / (r(N) - `kr' - 1)
        var_vx = np.sum(res_x**2) / (
            N - kr - 1
        )  # Calculate the variance for that regressor

        rho_x = _compute_icc(
            res_x, clusters, denom_pairs, var_vx
        )  # compute the interlaced correlation
        m_factor = np.sqrt(
            1.0 + size_factor * rho_e * rho_x
        )  # moulton factor for Standard errors

        rho_x_dict[target_col] = (
            rho_x  # keep track of which variable has correlation coeff
        )
        moulton_factors[target_col] = (
            m_factor  # Put it in a matrix for storing the standard error adjustments
        )

        # Update diagonal of variance-covariance matrix
        cov_mat[idx, idx] *= (
            m_factor**2
        )  # Apply moulton factor to variance matrix that gives variance

    # Constant term adjustment (rho_x = 1 for intercept, stored in final slot kr - 1)
    m_factor_cons = np.sqrt(1.0 + size_factor * rho_e * 1.0)
    moulton_factors["_cons"] = m_factor_cons
    cov_mat[kr - 1, kr - 1] *= m_factor_cons**2

    # Build summary output table
    adjusted_se = np.sqrt(np.diag(cov_mat))
    summary_df = pd.DataFrame(
        {
            "Coef.": params.values,
            "Moulton SE": adjusted_se,
        },
        index=params.index,
    )
    return summary_df


# return {
#     "summary": summary_df,
#     "cov_matrix": pd.DataFrame(cov_mat, index=params.index, columns=params.index),
#     "rho_e": rho_e,
#     "nobs": N,
#     "n_clusters": len(cluster_counts),
# }
# Input below into parameters of making summary dataframe if you want more information
# "t / z": params.values / adjusted_se,
#            "Moulton Factor": [moulton_factors[c] for c in params.index],
#            "rho_x": [rho_x_dict.get(c, 1.0) for c in params.index],


def process_data(data: pd.DataFrame) -> pd.DataFrame:
    data.loc[data["avgverb"] > 100, "avgverb"] -= 100
    data.loc[data["avgmath"] > 100, "avgmath"] -= 100
    func1 = data.loc[:, "c_size"] / (((data.loc[:, "c_size"] - 1) / 40).astype(int) + 1)
    func2 = data["cohsize"] / ((data["cohsize"] / 40).astype(int) + 1)
    data.loc[data["verbsize"] == 0, "avgverb"] = pd.NA
    data.loc[data["verbsize"] == 0, "passverb"] = pd.NA
    data.loc[data["mathsize"] == 0, "avgmath"] = pd.NA
    data.loc[data["mathsize"] == 0, "passmath"] = pd.NA
    df = data[(data["classize"] > 1) & (data["classize"] < 45) & (data["c_size"] > 5)]
    df = df[
        (df["c_leom"] == 1) & (df["c_pik"] < 3)
    ]  # restrict to Jewish public schools (c_leom=1) and <3 excludes independent/religious schools
    df = df[df["avgverb"].notna()]
    print(len(df[df["avgverb"].notna()]))
    return df


# Table 2 code
def calc_table_2(data: pd.DataFrame):
    """
    filters through the data and prints out the summary of basic OLS
    """
    df = process_data(data)

    print("TABLE RESULT SUMMARY")

    reg1 = mmoulton(df, "avgverb", ["classize"], clu_col="schlcode")
    reg2 = mmoulton(df, "avgverb", ["classize", "tipuach"], clu_col="schlcode")
    reg3 = mmoulton(
        df, "avgverb", ["classize", "tipuach", "c_size"], clu_col="schlcode"
    )
    reg4 = mmoulton(df, "avgmath", ["classize"], clu_col="schlcode")
    reg5 = mmoulton(df, "avgmath", ["classize", "tipuach"], clu_col="schlcode")
    reg6 = mmoulton(
        df, "avgmath", ["classize", "tipuach", "c_size"], clu_col="schlcode"
    )
    running_tab = pd.concat([reg1, reg2, reg3, reg4, reg5, reg6], axis=1)
    col_names = [
        "read1",
        "SE R1",
        "read2",
        "SE R2",
        "read3",
        "SE R3",
        "math1",
        "SE M1",
        "math2",
        "SE M2",
        "math3",
        "SE M3",
    ]
    running_tab.columns = col_names
    return running_tab


def calc_table3(data: pd.DataFrame):
    df = process_data(data)
    func1 = data.loc[:, "c_size"] / (((data.loc[:, "c_size"] - 1) / 40).astype(int) + 1)
    df["func1"] = func1
    df = df[df["avgverb"].notna()]
    disc = df[
        ((df["c_size"] >= 36) & (df["c_size"] <= 45))
        | ((df["c_size"] >= 76) & (df["c_size"] <= 85))
        | ((df["c_size"] >= 116) & (df["c_size"] <= 125))
    ]  # This dataframe holds the discontinuity samples in the chart
    empty = []
    regressors = ["classize", "avgverb", "avgmath"]
    for i in range(len(regressors)):
        print("FULL DATASET")
        empty.append(mmoulton(df, regressors[i], ["func1", "tipuach"], "schlcode"))
        empty.append(
            mmoulton(df, regressors[i], ["func1", "tipuach", "c_size"], "schlcode")
        )
        print("Discontinuity dataset")
        empty.append(mmoulton(disc, regressors[i], ["func1", "tipuach"], "schlcode"))
        empty.append(
            mmoulton(disc, regressors[i], ["func1", "tipuach", "c_size"], "schlcode")
        )
    tableIII = pd.concat(empty, axis=1)
    return tableIII


def calc_tableIV(data):
    """
    Computes table IV and V
    """
    df = process_data(data)
    df = df[df["avgverb"].notna()]
    func1 = data.loc[:, "c_size"] / (((data.loc[:, "c_size"] - 1) / 40).astype(int) + 1)
    df["func1"] = func1  # predicted class sizes
    disc = df[
        ((df["c_size"] >= 36) & (df["c_size"] <= 45))
        | ((df["c_size"] >= 76) & (df["c_size"] <= 85))
        | ((df["c_size"] >= 116) & (df["c_size"] <= 125))
    ]
    df["c_size2"] = (df["c_size"].astype(int) ** 2) / 100
    df["trend"] = df["c_size"] * 1.0
    df.loc[df["c_size"] > 160, "trend"] = np.nan
    mask1 = (df["c_size"] >= 41) & (df["c_size"] <= 80)
    mask2 = (df["c_size"] >= 81) & (df["c_size"] <= 120)
    mask3 = (df["c_size"] >= 121) & (df["c_size"] <= 160)
    df.loc[mask1, "trend"] = 20 + df.loc[mask1, "c_size"] / 2
    df.loc[mask2, "trend"] = (100 / 3) + df.loc[mask2, "c_size"] / 3
    df.loc[mask3, "trend"] = (130 / 3) + df.loc[mask3, "c_size"] / 4
    print((df["c_size"] > 160).sum())
    outputs = ["avgverb", "avgmath"]
    parts = np.empty([12], dtype=pd.DataFrame)
    index = -1
    for i in range(len(outputs)):
        print("FULL DATASET")
        index += 1
        parts[index] = mmoulton(
            df, outputs[i], ["tipuach"], "schlcode", ["classize"], ["func1"]
        )
        index += 1
        parts[index] = mmoulton(
            df,
            outputs[i],
            ["tipuach", "c_size"],
            "schlcode",
            ["classize"],
            ["func1"],
        )
        index += 1
        parts[index] = mmoulton(
            df,
            outputs[i],
            ["tipuach", "c_size", "c_size2"],
            "schlcode",
            ["classize"],
            ["func1"],
        )
        index += 1
        parts[index] = mmoulton(
            df, outputs[i], ["trend"], "schlcode", ["classize"], ["func1"]
        )
        print("DISCONTINUITY")
        index += 1
        parts[index] = mmoulton(
            disc, outputs[i], ["tipuach"], "schlcode", ["classize"], ["func1"]
        )
        index += 1
        parts[index] = mmoulton(
            disc,
            outputs[i],
            ["tipuach", "c_size"],
            "schlcode",
            ["classize"],
            ["func1"],
        )
    tableIV = pd.concat(parts, axis=1)
    cols = [
        "RF1",
        "SER1",
        "RF2",
        "SER2",
        "RF3",
        "SER3",
        "RF4",
        "SER4",
        "RD5",
        "SERD5",
        "RD6",
        "SERD6",
        "MF1",
        "SEM1",
        "MF2",
        "SEM2",
        "MF3",
        "SEM3",
        "MF4",
        "SEM4",
        "MD5",
        "SEMD5",
        "MD6",
        "SEMD6",
    ]
    tableIV.columns = cols
    return tableIV
