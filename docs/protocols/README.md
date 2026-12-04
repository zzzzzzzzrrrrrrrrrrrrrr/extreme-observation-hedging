# Fixed-market stock-shock rehearsal

Run [the shock-v2 notebook](../../notebooks/development-shock-v2.ipynb) from the project environment. It fits on 2006–2009 and rehearses on 2010–2011 using the observed SPY path. The [v2 amendment](step7-shock-v2.locked.md) inherits the [original acceptance rules](step7-shock-acceptance-v1.locked.md). Both notebooks verify their protocol checksums before fitting.

The notebook expects the team's authorized local cohort, annual stock/SPY observations and daily risk-free series, plus three local predecessor directories under `reports/`. The opening and calibration cells name the exact frozen runs. These supply:

- The conditional simulator's selection configuration, training anchors and market innovation bank.
- The fixed-market background fit, paired rehearsal roster and reference distances.
- The calibrated-interventions training marks, fit and provenance manifests. The [v1 notebook](../../notebooks/development-calibrated-interventions.ipynb) contains their calibration procedure.

Use the corresponding frozen inputs when replaying the experiment. Each run writes a separate local results directory. The historical rehearsal source is preserved at commit `dbea94e`. In the branch version the notebooks read their protocol under `docs/protocols/`; the stock-shock module has the same Python syntax tree after formatting.
