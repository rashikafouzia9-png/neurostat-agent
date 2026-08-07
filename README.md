# NeuroStat Agent

I built this because I wanted to see whether an LLM agent could do something
harder than answer a question: actually pick the right statistical test for
a dataset, the way I'd have to when analyzing electrophysiology data, and
show its work instead of just producing a plausible-sounding number.

Most "AI agent" demos are a single API call with a system prompt attached.
This isn't that. The model has to look at the data, decide whether it's
normally distributed, and only then choose between a parametric test
(t-test) or a non-parametric one (bootstrap resampling, Mann-Whitney U). If
it skips the normality check or picks the wrong test, the output is wrong
in a way a domain expert would actually notice — which is the point. I
wanted a project where "the agent got it wrong" is checkable, not vibes.

## What it does

Give it two groups of numbers and a plain-English question. It:

1. Runs a Shapiro-Wilk normality test on both groups (`check_normality`)
2. Based on that result, decides whether a t-test is valid or whether it
   needs a non-parametric alternative
3. Runs the actual test and reports the real numbers back — it's not
   allowed to state a p-value or effect size it didn't get from a tool call
4. Explains why it picked the test it picked

The tools are plain Python/NumPy/SciPy functions. The agent doesn't touch
the data directly — it only sees whatever the tool functions return.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Get a free API key at [aistudio.google.com/apikey](https://aistudio.google.com/apikey)
(no card required), then:

```bash
export GEMINI_API_KEY=your_key_here
python agent.py
```

## Actual output from a real run

This is unedited, from the synthetic EPSC dataset in `agent.py`:

```
Question: Is the mean EPSC amplitude significantly different between the
mutant and wild-type groups?

  [tool call] check_normality({'data': [12.3, 14.1, 11.8, 15.2, 13.0, 12.7, 16.1, 13.5]})
  [tool call] check_normality({'data': [18.2, 17.5, 19.0, 16.8, 18.9, 17.1, 19.5, 18.0]})
  [tool result] check_normality -> {'test': 'Shapiro-Wilk', 'statistic': 0.9482, 'p_value': 0.6928, 'likely_normal': True, 'n': 8}
  [tool result] check_normality -> {'test': 'Shapiro-Wilk', 'statistic': 0.9584, 'p_value': 0.7946, 'likely_normal': True, 'n': 8}
  [tool call] independent_ttest({'group_a': [...], 'group_b': [...]})
  [tool result] independent_ttest -> {'test': 'Independent t-test', 't_statistic': -7.2987, 'p_value': 0.0, 'cohens_d': -3.6493}

Agent's answer:
Both groups passed the Shapiro-Wilk normality test, so an independent
t-test was used rather than bootstrap resampling or Mann-Whitney U. The
mutant group shows significantly lower EPSC amplitude than wild-type
(t = -7.30, p < 0.0001, Cohen's d = -3.65) — a very large effect.
```

One thing worth noting: SciPy returned `p_value: 0.0` here, not because the
p-value is literally zero but because it underflowed past floating-point
precision — with n=8 per group and this large an effect, the real p-value
is something like 1e-15, not zero. The agent's write-up correctly reports
this as `p < 0.0001` rather than repeating the raw `0.0`, which matters:
a tool that blindly echoes `p = 0.0` back to a researcher is giving a
technically false statement.

## Why Gemini and not a framework

I used the Anthropic API originally, then Gemini's free tier once I hit a
billing wall I didn't want to deal with mid-build. I didn't use LangChain
or any agent framework — the tool-calling loop here is maybe 30 lines, and
writing it directly meant I actually understand what happens when the
model requests a tool, rather than trusting a framework's abstraction.

## What's not done yet

- The dataset in `agent.py` is synthetic, generated to have a clear effect.
  Next step is swapping in real public electrophysiology data (Allen
  Institute has open datasets) so the "real problem" claim is fully earned,
  not just structurally true.
- `paired_ttest` isn't implemented — only independent-samples comparisons
  currently work. Within-subject designs (before/after on the same cells)
  aren't supported yet.
- No CLI yet — you currently have to edit the data arrays in `agent.py`
  directly rather than passing a file or command-line arguments.
- No test suite for the stats functions themselves, which is the part I'd
  actually want tested most rigorously given they're the source of truth
  the agent relies on.
