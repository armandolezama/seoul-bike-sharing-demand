from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import f_oneway, kruskal, ttest_ind, mannwhitneyu


@dataclass
class TestResult:
    test: str
    group_col: str
    target_col: str
    p_value: float
    effect_size: float | None = None
    effect_name: str | None = None
    notes: str | None = None


def eta_squared_anova(groups: list[np.ndarray]) -> float:
    # eta^2 = SS_between / SS_total
    all_vals = np.concatenate(groups)
    grand_mean = all_vals.mean()
    ss_total = ((all_vals - grand_mean) ** 2).sum()
    ss_between = sum(len(g) * (g.mean() - grand_mean) ** 2 for g in groups)
    return float(ss_between / ss_total) if ss_total > 0 else float("nan")


def anova_oneway(df: pd.DataFrame, group_col: str, target_col: str) -> TestResult:
    groups = [g[target_col].dropna().to_numpy() for _, g in df.groupby(group_col)]
    stat, p = f_oneway(*groups)
    eta2 = eta_squared_anova(groups)
    return TestResult(
        test="ANOVA (one-way)",
        group_col=group_col,
        target_col=target_col,
        p_value=float(p),
        effect_size=eta2,
        effect_name="eta_squared",
        notes=f"F={stat:.3f}",
    )


def kruskal_oneway(df: pd.DataFrame, group_col: str, target_col: str) -> TestResult:
    groups = [g[target_col].dropna().to_numpy() for _, g in df.groupby(group_col)]
    stat, p = kruskal(*groups)
    return TestResult(
        test="Kruskal-Wallis",
        group_col=group_col,
        target_col=target_col,
        p_value=float(p),
        notes=f"H={stat:.3f}",
    )


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(float)
    b = b.astype(float)
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return float("nan")
    s1 = a.std(ddof=1)
    s2 = b.std(ddof=1)
    sp = np.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2))
    return float((a.mean() - b.mean()) / sp) if sp > 0 else float("nan")


def two_group_test(
    df: pd.DataFrame,
    group_col: str,
    target_col: str,
    group_a,
    group_b,
    method: Literal["t-test", "mannwhitney"] = "t-test",
) -> TestResult:
    a = df.loc[df[group_col] == group_a, target_col].dropna().to_numpy()
    b = df.loc[df[group_col] == group_b, target_col].dropna().to_numpy()

    if method == "t-test":
        stat, p = ttest_ind(a, b, equal_var=False)
        d = cohens_d(a, b)
        return TestResult(
            test="t-test (Welch)",
            group_col=group_col,
            target_col=target_col,
            p_value=float(p),
            effect_size=d,
            effect_name="cohens_d",
            notes=f"t={stat:.3f}",
        )

    stat, p = mannwhitneyu(a, b, alternative="two-sided")
    d = cohens_d(a, b)
    return TestResult(
        test="Mann-Whitney U",
        group_col=group_col,
        target_col=target_col,
        p_value=float(p),
        effect_size=d,
        effect_name="cohens_d",
        notes=f"U={stat:.3f}",
    )
