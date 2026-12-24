# Autofit

**A data science agent for better predictions with TabPFN, the tabular
foundation model.**

Autofit by Prior Labs is an open-source Claude Code plugin for prediction
problems on tables, such as churn, demand, delivery times, conversion or
pricing. [TabPFN](https://docs.priorlabs.ai/overview) is Prior Labs' foundation
model for tabular data: it gives strong predictions on a new table in one pass,
with no training on your data and no hyperparameter tuning.

## How it works

Give Claude Code a CSV and say what to predict. Autofit sets up the metric and
the validation with you and scores plain TabPFN as a baseline. Then an agent
runs experiments to beat it, one idea at a time: features from what you know
about the data, lookups into other tables, target transformations and TabPFN
settings. Every experiment is scored on the same validation rows, fixed before
the first one runs. The best experiments are blended into an ensemble, and you
get a model you can use, a report and commands to predict new rows.

The run happens in the background. A sidebar lists every experiment with its
score, you can steer the agent in the chat, and you can approve each experiment
before it runs.

![An Autofit session in Claude Code: the chat with a steering note and progress updates, an experiment waiting for approval with its code change, and the sidebar with every experiment's score and one earlier experiment opened to its diff](plugins/autofit/docs/screenshot.png)

## Install

In Claude Code:

```text
/plugin marketplace add PriorLabs/autofit
/plugin install autofit@priorlabs
```

Autofit's agent runs commands on your machine without asking and without a
sandbox; see [What runs on your machine](plugins/autofit/README.md#what-runs-on-your-machine).

The requirements, sign-in, updates, cost and where your data goes are in the
plugin's [README](plugins/autofit/README.md). The documentation is at
[docs.priorlabs.ai/autofit](https://docs.priorlabs.ai/autofit).

## This repository

| Path | Contents |
| --- | --- |
| `plugins/autofit/` | The plugin, the only folder that installs |
| `tests/`, `qa/` | Tests and live test scenarios |

[CONTRIBUTING.md](CONTRIBUTING.md) covers development and releases, and
[SECURITY.md](SECURITY.md) how to report a security problem. Autofit is licensed
under [Apache 2.0](LICENSE).
