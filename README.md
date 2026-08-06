# NeuroStat Agent

An agent that answers plain-English statistical questions about neuroscience
data by **choosing and running the correct test itself** — not by generating
plausible-sounding numbers.

## Why this is different from a typical "AI agent" demo

Most LLM agent projects wrap a single API call in a system prompt. This one
makes real decisions: it checks distributional assumptions, picks between a
t-test, bootstrap resampling, or a non-parametric test based on that check,
and never reports a statistic it didn't actually compute.

## How it works

1. You give it a research question plus two groups of numeric data
2. It calls `check_normality` on both groups
3. Based on that result, it decides which comparison test is valid and calls it
4. It reports the result with effect size / confidence intervals, and explains its reasoning

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
export ANTHROPIC_API_KEY=your_key_here
python agent.py
```

## Example

```
Question: Is the mean EPSC amplitude significantly different between the
mutant and wild-type groups?

  [tool call] check_normality({'data': [...]}) -> {"likely_normal": true, ...}
  [tool call] check_normality({'data': [...]}) -> {"likely_normal": true, ...}
  [tool call] independent_ttest({'group_a': [...], 'group_b': [...]}) -> {...}

Agent's answer:
Both groups pass the normality check, so I used an independent t-test rather
than a non-parametric alternative. The mutant group shows significantly
lower EPSC amplitude than wild-type (p = 0.0002, Cohen's d = -3.1)...
```

## Roadmap

- [ ] Swap synthetic data for a public electrophysiology dataset (Allen Institute)
- [ ] Add a `paired_ttest` tool for within-subject comparisons
- [ ] Add a small Streamlit front-end for live demo
- [ ] Log every tool call + result to a run history file for reproducibility
