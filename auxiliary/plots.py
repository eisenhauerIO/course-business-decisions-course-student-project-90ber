"""Auxiliary functions for plotting which are used in the main notebook."""

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def rule_plot(data: pd.DataFrame, title: str):
    func1 = data.loc[:, "c_size"] / (((data.loc[:, "c_size"] - 1) / 40).astype(int) + 1)
    sns.lineplot(data, x="c_size", y="classize")
    sns.lineplot(data, x="c_size", y=func1, dashes=True)
    plt.title(title)
    plt.xlabel("Enrollment")
    plt.ylabel("Class size")
    plt.show()
