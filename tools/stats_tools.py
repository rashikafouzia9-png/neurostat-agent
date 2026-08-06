"""
Real statistical functions the agent calls as tools.
No hallucinated numbers -- every result here comes from actual computation.
"""
import numpy as np
from scipy import stats


def check_normality(data: list[float]) -> dict:
    """Check whether a sample looks normally distributed (Shapiro-Wilk test).
    Used by the agent to decide between parametric and non-parametric tests.
    """
    data = np.array(data)
    stat, p_value = stats.shapiro(data)
    return {
        "test": "Shapiro-Wilk",
        "statistic": round(float(stat), 4),
        "p_value": round(float(p_value), 4),
        "likely_normal": bool(p_value > 0.05),
        "n": len(data),
    }


def bootstrap_diff_means(
    group_a: list[float], group_b: list[float], n_resamples: int = 10000
) -> dict:
    """Bootstrap resampling test for a difference in means between two groups.
    Doesn't assume normality -- appropriate for small/skewed electrophysiology samples.
    """
    a, b = np.array(group_a), np.array(group_b)
    observed_diff = float(np.mean(a) - np.mean(b))

    rng = np.random.default_rng(seed=42)
    boot_diffs = np.empty(n_resamples)
    for i in range(n_resamples):
        resample_a = rng.choice(a, size=len(a), replace=True)
        resample_b = rng.choice(b, size=len(b), replace=True)
        boot_diffs[i] = np.mean(resample_a) - np.mean(resample_b)

    ci_low, ci_high = np.percentile(boot_diffs, [2.5, 97.5])
    p_value = float(2 * min(np.mean(boot_diffs >= 0), np.mean(boot_diffs <= 0)))

    return {
        "test": "Bootstrap resampling (difference in means)",
        "observed_diff": round(observed_diff, 4),
        "ci_95": [round(float(ci_low), 4), round(float(ci_high), 4)],
        "p_value": round(p_value, 4),
        "n_resamples": n_resamples,
        "group_a_n": len(a),
        "group_b_n": len(b),
    }


def independent_ttest(group_a: list[float], group_b: list[float]) -> dict:
    """Standard independent-samples t-test. Only appropriate when both groups
    are roughly normally distributed -- the agent should check this first."""
    a, b = np.array(group_a), np.array(group_b)
    t_stat, p_value = stats.ttest_ind(a, b)
    pooled_std = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    cohens_d = float((a.mean() - b.mean()) / pooled_std)
    return {
        "test": "Independent t-test",
        "t_statistic": round(float(t_stat), 4),
        "p_value": round(float(p_value), 4),
        "cohens_d": round(cohens_d, 4),
    }


def mann_whitney_u(group_a: list[float], group_b: list[float]) -> dict:
    """Non-parametric alternative to the t-test, for non-normal data."""
    a, b = np.array(group_a), np.array(group_b)
    u_stat, p_value = stats.mannwhitneyu(a, b, alternative="two-sided")
    return {
        "test": "Mann-Whitney U",
        "u_statistic": round(float(u_stat), 4),
        "p_value": round(float(p_value), 4),
    }


# Tool schemas for the Anthropic API -- this is what tells Claude what it can call
TOOL_DEFINITIONS = [
    {
        "name": "check_normality",
        "description": "Test whether a numeric sample is normally distributed. ALWAYS call this before choosing between a t-test and a non-parametric test.",
        "input_schema": {
            "type": "object",
            "properties": {"data": {"type": "array", "items": {"type": "number"}}},
            "required": ["data"],
        },
    },
    {
        "name": "bootstrap_diff_means",
        "description": "Bootstrap test for difference in means between two groups. Safe default for small or non-normal samples (e.g. electrophysiology data).",
        "input_schema": {
            "type": "object",
            "properties": {
                "group_a": {"type": "array", "items": {"type": "number"}},
                "group_b": {"type": "array", "items": {"type": "number"}},
            },
            "required": ["group_a", "group_b"],
        },
    },
    {
        "name": "independent_ttest",
        "description": "Independent-samples t-test. Only use if both groups pass the normality check.",
        "input_schema": {
            "type": "object",
            "properties": {
                "group_a": {"type": "array", "items": {"type": "number"}},
                "group_b": {"type": "array", "items": {"type": "number"}},
            },
            "required": ["group_a", "group_b"],
        },
    },
    {
        "name": "mann_whitney_u",
        "description": "Non-parametric test for difference between two groups. Use when normality check fails.",
        "input_schema": {
            "type": "object",
            "properties": {
                "group_a": {"type": "array", "items": {"type": "number"}},
                "group_b": {"type": "array", "items": {"type": "number"}},
            },
            "required": ["group_a", "group_b"],
        },
    },
]

TOOL_FUNCTIONS = {
    "check_normality": check_normality,
    "bootstrap_diff_means": bootstrap_diff_means,
    "independent_ttest": independent_ttest,
    "mann_whitney_u": mann_whitney_u,
}
