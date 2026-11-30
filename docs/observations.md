# Preparing research observations

The [research design](research-design.md#stocks-and-observable-data) defines
the sample and returns. The [architecture](architecture.md#interface-contracts)
defines their consumers. The interfaces below accept in-memory fixtures and local data.

## Membership and acquisition

Use `hedging.real_data.cohort_io.load_fixed_cohort(path)` with the saved membership
Parquet. It preserves row order and formation metadata and checks for 500
distinct, positive integral PERMNOs excluding SPY. Ticker changes, absent
records and exits leave those identities in the expected population.
`hedging.real_data.universe.formation_eligible_pool` reconstructs the historical
eligibility screen from the formation snapshot, history and market calendar.
`audit_fixed_membership` checks the saved names against that pool and verifies
the size ranks, strata and quotas using independently computed denominators.
When supplied, the separate `recorded_membership` also checks the exact set
of PERMNOs, regardless of row order. The coverage report looks for the
companion `selected_stocks_2005.csv` and records whether it could check that
copy. Eligibility and quotas alone allow some same-stratum substitutions. The separate
`select_cohort` function is available for historical draw reproduction.

For an authorized acquisition, `hedging.real_data.wrds_cohort.extract_cohort` accepts
a phase, a new output directory and, for the study phase, the cohort file.
Pass an open object with `query(sql, *, params)` to supply a caller-owned
source. With no injected source, the extractor opens and closes a WRDS
adapter. Requests use date, membership and result-size bounds. Each completed
extract includes the query text, bounds, retrieval time, SPY identity and
row counts. New formation extracts retain the candidate CIZ history, the
formation SPY rows in `market.parquet` and dated RF in `factors.parquet`.
The historical `calendar.parquet` lists dates with a SPY record. Reconcile
these dates with an independent session calendar before assuming complete
market coverage. Preserve the original membership and raw extract alongside any
derived data. Real requests require [authorized data access](data-access.md).

Use `python -m hedging.real_data.wrds_cohort --help` to inspect the
acquisition CLI without opening a connection. This replaces
`python -m hedging.wrds_cohort` with the same arguments.

## Read the saved 500-stock study

Supply an ordered `TradingCalendar(sessions, previous_session=...)` based
on a market calendar that covers the requested period. Use timezone-free
session dates for a real study or integer session labels for synthetic paths.
A session names the **ending close** of a one-market-session return.
`calendar.shift(t, 2)` looks up the second subsequent market session even
during a stock suspension. It returns `None` beyond the supplied clock.
The optional predecessor identifies the beginning of the first interval.

For an existing study extract, read its saved membership and select the
requested return period at the Parquet boundary. The loader requires the
extract's `manifest.json`, checks `spy_permno`, and verifies the requested
session dates against `date_bounds` and `inclusive_end`. A date outside the
declared range raises an error. A covered date without a row stays in the
result as `absent`. The optional predecessor can precede the extract. Earlier
exits within the extract preserve known trading prohibitions when the requested
window starts after a delisting.

Run this example from the project environment with the saved local extract.
The notebook or script chooses the data directory and passes the sessions,
preceding close and verified RF unit. Here the two ending closes are Friday
January 3 and Monday January 6, 2014. For a longer period, supply all sessions
from an independently checked trading calendar, including dates when a stock
or the hedge has no row. The coverage notebook checks the extract's membership
copy against the original saved draw.

```python
from hedging.observations import TradingCalendar
from hedging.real_data import load_study_observations
from hedging.paths import data_root

directory = data_root() / "cohort_2005_ciz" / "study"
clock = TradingCalendar(["2014-01-03", "2014-01-06"], previous_session="2014-01-02")
rf_unit = input("Verified RF unit for this extract (decimal/percent): ").strip()
prepared = load_study_observations(directory, calendar=clock, rf_unit=rf_unit)

print(len(prepared.history.series_ids), prepared.history.market_id)  # 500, 84398
```

The loader reads the original members from the extract's `cohort.parquet`,
their CIZ records and SPY from `daily/`, and dated RF from `factors.parquet`.
The manifest records the source queries and acquisition bounds. Confirm the
RF unit against the factor source metadata before running this example.

## Explore a stock with a market of your choice

This standalone, offline example supplies one stock (101) and its hedge
(900). The returns and flags are synthetic CIZ inputs. The stock has a 3%
total return on Friday and no Monday record. The hedge has a record on both
days. In this fixture RF is 0.10 percentage points per session.

```python
import pandas as pd

from hedging.observations import TradingCalendar
from hedging.real_data import prepare_ciz_observations

prev, fri, mon = "2014-01-02", "2014-01-03", "2014-01-06"
clock = TradingCalendar([fri, mon], previous_session=prev)
daily = pd.DataFrame(
    [(101, fri, prev, 0.03), (900, fri, prev, 0.02), (900, mon, fri, -0.01)],
    columns=["permno", "dlycaldt", "dlyprevdt", "dlyret"],
).assign(
    dlyvol=100, tradingstatusflg="A", dlydelflg="N", dlyprcflg="TR",
    conditionaltype="RW", dlyretmissflg="NA", dlyretdurflg="D1",
)
factors = pd.DataFrame({"date": [fri, mon], "rf": [0.10, 0.10]})
prepared = prepare_ciz_observations(
    daily, factors, [101], market_id=900, calendar=clock, rf_unit="percent"
)
```

For several stocks sharing a hedge, pass their PERMNOs as `stock_ids` and
supply their records and the hedge records for that window. The expected
population comes from `stock_ids`, so even a stock with no records retains
its place on the clock. Stocks with a different hedge use a separate history
with that hedge's actual returns. Both CIZ entry points return a
`CizPreparation` with a common `history` and separate `market_facts`.

## Return and availability semantics

The adapter checks each leg's duration, previous session, return and
missing-return flag. An unknown exit flag leaves an otherwise verified return
available. The leg's terminal status remains unknown, as does its trading
screen unless another trading condition rules it out. The adapter subtracts
the same dated RF from each verified simple total return.
RF accepts `"decimal"` or `"percent"` (percentage points). A missing RF
makes excess returns unavailable while leaving independently verified total
returns available for return-based valuation. A verified −100% total return
is valid. Both preparation routes mark a first return with no supplied
predecessor as an unverified interval. The extract lacks publication vintages.
Its adapter assumes values were available by their session close. An exit
notice known before its payoff would require separate release times and
additional source evidence. This interface accepts one vintage per record.

Synthetic data enter through
`hedging.observations.prepare_observations(calendar, series_ids, stock, market,
market_id=...)`. One history contains series sharing **one market-return
realization**. The real adapter retains the source PERMNO in `history.market_id`.
A synthetic history can carry its own market identity or remain unnamed. Create
a separate history for a path with a different market realization. The
explicit population may include a stock or path with no available returns.

| Sparse input field | Contract |
| --- | --- |
| `session`, `available_at` | Ending session and first market close at which the record is known. A release may fall after the requested window. Supply one vintage per leg and interval. |
| `series_id` | Stock or path identity on stock records. Market records are keyed by session alone. |
| `excess_return` | A finite decimal excess return for a verified single session, missing otherwise. The producer certifies the interval against its trading clock. |
| `status` | `observed`, `missing` (a reported missing input), `invalid`, `non_session` (a known interval mismatch) or `unverified_interval` (insufficient duration evidence). |
| `is_terminal` | Observed exit flag, true, false or unknown, with the same release time as the return record. Required for a stock. Omitting it on a market input declares a continuing market series. |

The observable boundary accepts only these fields and discards arbitrary
DataFrame attributes when constructing a history. Simulation truth, family
membership and future outcomes belong to a separate artifact. Omit an absent
source row. A view reports `absent` for both an absent record and one that
has yet to arrive. It withholds the latter's value, date of publication and
terminal status until release.

For example, a simulated path can supply a session-1 return first known at
close 2. The simulator keeps its labels separately. Its observable output
can go through the same history interface as prepared CIZ returns.

```python
import pandas as pd

from hedging.observations import TradingCalendar, prepare_observations

clock = TradingCalendar([1, 2], previous_session=0)
stock = pd.DataFrame({
    "series_id": ["path-a"], "session": [1], "excess_return": [0.029],
    "status": ["observed"], "available_at": [2], "is_terminal": [False],
})
market = pd.DataFrame({
    "session": [1, 2], "excess_return": [0.019, -0.011],
    "status": ["observed", "observed"], "available_at": [1, 2],
})
path_history = prepare_observations(clock, ["path-a"], stock, market, market_id="market-a")
at_signal = path_history.at_close(1)  # The session-1 stock return is still unavailable.
at_release = path_history.at_close(2)  # The same interval now has its reported return.
```

## Use the prepared history

Continue from either CIZ example. The caller chooses the stock and the vintage.
The joint view already pairs each stock with its hedge on the ending session.

```python
history = prepared.history
stock_id = history.series_ids[0]
last = history.calendar.sessions[-1]
rows = history.at_session_closes()
stock_rows = rows.loc[rows["series_id"].eq(stock_id)]
print(stock_rows[["session", "stock_excess", "market_excess", "stock_status"]])

market_rows = history.market_at_close(last)
stock_facts = prepared.market_facts.loc[prepared.market_facts["series_id"].eq(stock_id)]
```

For stock 101 the two excess-return pairs are `(0.029, 0.019)` and
`(missing, -0.011)`. Monday retains the hedge return and an `absent` stock
status. A reference estimator can consume `stock_rows` in session order and
apply the research selections described below. Simulator calibration will
consume development-period reference outputs and one market series, such as
`market_rows` at the development cutoff. Execution and valuation use
`stock_facts` separately.

- `history.at_session_closes()` returns the expected series-by-session grid.
  Each row contains what was known at **that row's own close**. Sequential
  updates can use this view without retroactively inserting late data.
- `history.at_close(t)` returns the history through `t` as known at that
  close. A record for Monday first released Wednesday appears in Wednesday's
  historical view. Monday's original signal still uses Monday's vintage.
- `history.market_at_close(t)` returns one row per market session. Use this
  for market-only summaries, so stocks sharing SPY do not multiply its weight.

The joint views give the series, ending session, preceding close
(`interval_start`), separate stock and market excess returns, statuses and
release dates and terminal flags (`is_terminal` for the stock and
`market_is_terminal` for the hedge). `paired_return_available` is true when
both single-session excess returns are observed in the requested vintage,
including verified terminal returns.

An application of the research protocol selects observations for a specific
purpose with `hedging.observations.PairSelection`. Its four required keyword
arguments, `stock_terminal`, `stock_unknown`, `market_terminal` and
`market_unknown`, specify whether to include each state. A known continuing leg
qualifies. Both legs must qualify and the pair must be available.
`selection.mask(rows)` returns a boolean selection mask on the original index.
Use independently specified selections for measuring the current
prediction residual, updating the reference state and computing formation
statistics. The formal choices for these uses await research approval. A
selected pair still needs a ready prior estimate to yield a prediction
residual. Estimator state and trading screens have their own owners.

`prepared.market_facts` has the same series/session keys. For each leg it
provides a nullable `can_trade` screen, the verified simple total return and
`return_valuation_available` (with `stock_` or `market_` prefix). A verified
terminal return can value a held position when the leg cannot trade. Absent
price evidence and confirmed trading prohibition remain distinguishable.
`share_valuation_available` is false for this extract. Execution needs its
own instruction, actual positions and the price, cash-flow and corporate-action
inputs specified in the study design.

For a formation audit, call `hedging.real_data.universe.formation_coverage` with
the saved cohort, eligible pool and an observable history identified as SPY
(PERMNO 84398). The caller supplies `min_paired_sessions` and the
formation-specific `pair_selection`. The per-security output records membership,
SIC, available and selected pair counts, the selection used, correlation and
its availability reason. It uses the
vintage at the formation close. An older extract may cover only the saved
cohort with the required interval evidence. Other eligible securities retain
an explicit coverage reason. A descriptive correlation does not supply a
daily beta training label.

## Resume from a prepared view

Pass `stock_rows` to the next caller or save it. This example uses a temporary
directory. For a team handoff, use a durable local artifact directory with
the input version, clock, population, RF convention and code revision recorded
in the run metadata.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

with TemporaryDirectory() as folder:
    path = Path(folder) / "stock-at-session-closes.parquet"
    stock_rows.assign(market_id=history.market_id).to_parquet(path, index=False)
    resumed = pd.read_parquet(path)
```

The filename identifies the own-close view. Each row retains the stock,
market and session identities. The downstream reader can resume analysis of
these rows directly. To reconstruct later vintages, retain the history or
reopen the sparse source records with the original population and clock. A
saved own-close view omits later releases.
