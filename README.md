# Cost-Aware Portfolio Learning

> **What if a model learned to make good portfolio decisions, instead of good forecasts?**

Most quantitative portfolios are built in two steps: predict returns, then optimize. The forecasting step never sees what the optimizer does with its errors, or what trading on them will cost.

This project closes that loop. Gradients flow through a constrained optimizer, from month to month, with transaction costs inside the training objective.

Then it faces the opponents that matter: the classic two-step pipeline, and three allocation rules that forecast nothing at all.

**Seven ETFs. Five strategies. 1,260 configurations. One uncomfortable question: does the extra intelligence pay for itself?**

Place your bet, then [read the findings](docs/findings.md).

## Under the hood

- Decision-focused learning with hand-derived gradients through the optimizer
- Long-only, monthly rebalancing, next-day execution, 10 bps trading costs
- Rolling out-of-sample evaluation with a gap that keeps future data out
- An audit that tries to break its own conclusion

## Run the tests

```bash
pip install -r requirements.txt
python -m unittest discover -s tests
```

The full pipeline is described in the [findings](docs/findings.md#reproduce).

---

Inspired by Jensen, Kelly, Malamud and Pedersen (2026), [Machine Learning and the Implementable Efficient Frontier](https://doi.org/10.1093/rfs/hhag022). This is an independent, simplified experiment, not a replication.
