"""Auxiliary functions for plotting which are used in the main notebook."""

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def rule_plot(data: pd.DataFrame):
    func1 = data.loc[:, "c_size"] / (((data.loc[:, "c_size"] - 1) / 40).astype(int) + 1)
    print(data.columns)
    # data = data.dropna()
    sns.lineplot(data, x="c_size", y="classize")
    sns.lineplot(data, x="c_size", y=func1)
    plt.show()


# Predicted vs average

"""data = pd.read_stata("data/final5.dta")
func2 = data["cohsize"] / ((data["cohsize"] / 40).astype(int) + 1)
data.loc[data["avgverb"] > 100, "avgverb"] -= 100
data.loc[data["avgmath"] > 100, "avgverb"] -= 100
data.loc[data["verbsize"] == 0, "avgverb"] = pd.NA
data.loc[data["verbsize"] == 0, "passverb"] = pd.NA
data.loc[data["mathsize"] == 0, "avgmath"] = pd.NA
data.loc[data["mathsize"] == 0, "passmath"] = pd.NA
df = data[(data["classize"] > 1) & (data["classize"] < 45) & (data["c_size"] > 5)]
df = df[(df["c_leom"] == 1) & (df["c_pik"] < 3)]
sns.lineplot(df, x="c_size", y=func2)
# sns.lineplot(df,x="c_size",y="avgverb")
plt.show()
"""
