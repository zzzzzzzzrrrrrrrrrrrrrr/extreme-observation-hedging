# Fixed cohort acquisition audit

This audit concerns the saved CRSP CIZ formation and stock–SPY study extracts of November 19, 2026. The last study date is December 31, 2025. On that close, 185 of the 500 original securities have a daily record. Each of the other 315 PERMNOs has one explicit daily delisting flag on its last record. That explains the 37% record retention within this extract. It provides no estimate of the proportion of companies that went bankrupt.

## Identities and query evidence

The earliest available membership artifact is the saved formation Parquet. Its PERMNO, PERMCO, formation ticker, exchange, industry, capitalization, quintile and eligibility counts reconcile by PERMNO with the independent reconstruction from formation records and the companion CSV. The two saved membership Parquets have identical bytes. The CSV contains ten columns including the formation date and no company name. PERMNO identifies the security and PERMCO identifies the issuer. This draw has 500 distinct values of each. The companion copy corroborates membership. The original external upload, if any, and a server log of the bound parameter arrays were unavailable.

The December 30, 2005 formation snapshot selected active regular-way US-incorporated ordinary common shares on the specified exchanges with positive capitalization. The saved SQL returned 4,757 rows against its 20,001-row limit. In the 252-session lookback, the two 200-day eligibility screens use valid return days and positive-volume days respectively. There were 4,251 eligible securities. Capitalization and PERMNO break the ranks into groups of 851, 850, 850, 850 and 850. Each contains 100 saved members. The documented original seed is 2005. The audit reconciles the existing draw against the ranks and all three saved copies. It makes no replacement draw.

The archived study manifest gives the exact selection from the 2005–2025 daily table.

```sql
SELECT permno, dlycaldt, dlyprevdt, dlyret, dlyvol, dlyprcflg, conditionaltype,
       tradingstatusflg, dlydelflg, dlyretmissflg, dlyretdurflg
FROM crsp.dsf_v2
WHERE permno = ANY(%s) AND dlycaldt >= %s AND dlycaldt < %s
ORDER BY permno, dlycaldt
```

The recorded date bounds are January 1, 2005 inclusive through January 1, 2026 exclusive. The actual 17 daily shards contain exactly the expected groups of 30 sorted security IDs, with the last group containing 21. Together they contain all 500 members and the designated SPY hedge. There is no name, ticker, active-status, final-listing, or joined-table condition in the study query. RF comes from a separate date-bounded query to `ff.factors_daily`. The archived SQL predates the row caps in the current extractor. The manifest, both retained lists and the IDs actually returned agree. They cannot authenticate an earlier list outside the archive.

The study daily table omits names and tickers. A change in either cannot split this PERMNO query. Dated name, ticker or issuer changes for individual securities are not observable throughout the extract. A separate November 2 exploratory cache queried 27 instruments, including instruments identified by ticker. Only three of the fixed members plus SPY overlap. All 20,124 overlapping daily keys agree on returns, volume, trading status and the delisting flag. The two acquisitions have different populations.

## Exits and annual coverage

The sets of endpoint absences and daily-flagged PERMNOs have 315 members each, their intersection has 315, and both differences are empty. Every flagged security ends on its flagged daily row. No security omits a complete market-session row between its own first and last records on the reconciled SPY/RF clock. The separately saved per-security table retains the listed, formation and downloaded IDs, formation issuer/ticker, first and last observed dates, first and last verified returns, last trading evidence, daily terminal flag date and reported terminal return or missing status.

The final regular-way active trade-price record with positive volume precedes the daily exit flag by one market session for 307 members and two sessions for eight. The corresponding calendar gap ranges from one to five days. CRSP assigns the daily delisting observation to the trading day following the delisting date. The daily row alone does not establish the event date, settlement date or cash received for an individual security. [CRSP daily convention](https://www.crsp.org/wp-content/uploads/appendix/FlagType_MU.html)

Of 315 flagged daily rows, 314 hold a numeric total return. Under the existing single-session checks, 85 are observed, 218 have unverified duration, nine are multi-session and three carry missing-return flags. Of those three, two still contain a numeric field and one has no number. The last verified return falls on the flagged session for 85 securities, earlier for 230. The study did not extract the reason for any of the 315 exits. All flagged exits in the annual table have unknown cause. An event history is needed to distinguish mergers, bankruptcies and other outcomes. Treat unverified terminal values as unknown for the relevant interval.

A valid stock below has at least one verified single-session total return in the year. Year-end presence counts the last market session. A terminal record itself counts as a record, including when it happens to fall on the last session of the year.

| Year | With a valid return | Year-end records | Newly flagged, cause unknown | Cumulative flagged |
| --- | ---: | ---: | ---: | ---: |
| 2005 | 500 | 500 | 0 | 0 |
| 2006 | 499 | 467 | 33 | 33 |
| 2007 | 465 | 420 | 47 | 80 |
| 2008 | 418 | 390 | 30 | 110 |
| 2009 | 386 | 367 | 23 | 133 |
| 2010 | 362 | 342 | 25 | 158 |
| 2011 | 338 | 324 | 18 | 176 |
| 2012 | 320 | 308 | 16 | 192 |
| 2013 | 305 | 297 | 11 | 203 |
| 2014 | 296 | 286 | 11 | 214 |
| 2015 | 285 | 275 | 11 | 225 |
| 2016 | 274 | 263 | 12 | 237 |
| 2017 | 263 | 247 | 16 | 253 |
| 2018 | 247 | 234 | 13 | 266 |
| 2019 | 234 | 226 | 9 | 275 |
| 2020 | 225 | 217 | 8 | 283 |
| 2021 | 217 | 209 | 8 | 291 |
| 2022 | 208 | 202 | 7 | 298 |
| 2023 | 202 | 196 | 6 | 304 |
| 2024 | 195 | 189 | 7 | 311 |
| 2025 | 189 | 185 | 4 | 315 |

## Coverage, units and remaining evidence

| Period | Market sessions | Stocks with a row | Stocks with a usable pair | Stock rows | Usable stock/session pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initialization 2005 | 252 | 500 | 500 | 125,860 | 125,855 |
| Development 2006–2014 | 2,265 | 500 | 499 | 832,674 | 825,001 |
| Validation 2015–2019 | 1,258 | 286 | 286 | 321,224 | 320,253 |
| Final 2020–2025 | 1,508 | 225 | 225 | 305,446 | 304,878 |

A pair requires a stock and SPY return passing the common one-session checks, plus a finite dated risk-free observation. These counts precede any terminal-return selection, estimation window or model-readiness filter. One member's only development row is a flagged terminal row with unverified duration. The final period was used exclusively for data coverage. Across 2005–2025 the study has 1,590,487 daily rows including SPY, 5,283 factor dates, 8,947 stock rows with the nontrading price flag and 20 stock rows with P-series return duration. The 140 absent sessions before a member's first record all occur in initialization. The SPY and RF dates agree, including the expected predecessor of each SPY interval. This is a cross-check of the two saved clocks.

The study daily keys, factor dates, 4,757 formation snapshot keys, 1,260,755 formation history keys and 274 formation calendar dates are unique. Counts agree with the extraction manifests. These retained files give no before-image or deletion log for the reported 167 removed rows. A clean retained table cannot establish that every removed row matched on every field. The optional before-image check compares all columns, detects conflicting keys and verifies whether removing exact duplicates reproduces the retained file.

CIZ defines `DlyRet` as a total-return ratio and `DlyVol` as raw shares. The study contains a price-type flag but does not contain price levels. Its RF values range from 0 to 0.0002. All 5,031 overlapping RF observations from the earlier extraction agree, but both copies come from the same WRDS series. Neither the archived query nor the Parquet metadata documents its scale. Obtain the WRDS field definition or compare nonzero dated records against an independently unit-documented source before converting RF for formal calibration. Session-dated extracts also lack historical release timestamps. [CRSP CIZ field definitions](https://www.crsp.org/wp-content/uploads/guides/CRSP_US_Stock_%26_Indexes_Database_Guide_Flat_File_Format_2.0.pdf#page=17) · [WRDS factor catalog](https://wrds-www.wharton.upenn.edu/pages/about/data-vendors/fama-french-portfolios-factors/)

| Classification | Disposition |
| --- | --- |
| Confirmed data error | The audit found no wrong member, unexplained endpoint absence, duplicate retained key or conflicting same-key record in the fixed extract. |
| Unverified provenance | Obtain the upstream original roster if it exists and the pre-cleaning table or removed rows for the 167-record claim. Detailed name/ticker histories and event reasons are absent. |
| Observed security lifecycle | The last-record flag accounts for every endpoint absence within the delivered panel. Cause and company survival require separate evidence. |
| Formal M3 calibration gates | Establish the RF scale, accepted data vintage, reference/terminal selection and permitted initialization. In 2005 each stock has 209–252 usable pairs, and 495 have all 252. Earlier formation data include 22 December 2004 session labels but the archived extract has no separate formation SPY returns or RF file. Request only the required earlier span if the chosen warm-up needs it. |
| M4 share-level replay gates | Obtain verified execution/valuation prices for stock and SPY, split and distribution factors, ex/payment dates, settlement values and dates, and financing/borrow and cost assumptions. The observed total return already includes distributions. |
| Nonblocking for synthetic model engineering | The frozen membership and role/clock contracts suffice to test fitting, probability calibration and forecast handoffs with artificial data. Those tests do not identify market states or validate the DGP. |

For an exit attribution supplement, limit the CRSP delisting event request to the 315 flagged PERMNOs around their observed ends. Include `DelistingDt`, `DelActionType`, `DelStatusType`, `DelReasonType`, `DelPaymentType`, payment date, value and available return flags. Allow later payment dates for events inside the sample. To check historical names, query effective-dated security and issuer history for the fixed IDs over their observed lives. Confirm the university WRDS table aliases and data permissions before retrieval. These are bounded follow-ups. The existing membership and complete daily panel do not need to be regenerated. [CRSP table cross-reference](https://www.crsp.org/wp-content/uploads/guides/CRSP_Cross_Reference_Guide_1.0_to_2.0.pdf#page=9)

## Reproduce from authorized local inputs

From the repository root, run with the project's Python environment. The second command accepts `--before-dedup PATH` for a genuine original Parquet with matching columns. Omit `--earlier-cache` if the separate exploratory cache is unavailable.

```bash
python scripts/audit_cohort.py --input data/cohort_2005_ciz --output reports/m3-acquisition
python scripts/audit_observation_quality.py --cohort-dir data/cohort_2005_ciz \
  --earlier-cache data/coverage_20261102T183115109597Z --output-dir reports/m3-quality
```

The first command writes `securities.csv`, `annual.csv` and `summary.json` with membership hashes and archived SQL. The second writes `periods.csv` and `quality.json` with all-field duplicate checks, return-status counts and comparisons to the earlier extraction. Keep the per-security evidence with authorized data. Both scripts read local files and compute coverage only.

## Inputs for calibration and account replay

The local study manifest dates the `ff.factors_daily` extract to 2026-11-19 15:35 UTC. The archived factor file has only `date` and `rf`. Its SHA-256 is `5ac83bbc7e7f7df5c5595310c5045f50f76099a548bf36e6cff4fe409e7b8587`. The 5,283 dates align with SPY. The three distinct stored values are 0, 0.0001 and 0.0002. This granularity is consistent with decimal daily returns. The factor archive does not record the upstream release identifier, the WRDS scaling dictionary or a historical publication timestamp. French identifies Ibbotson as the source of the one-month Treasury bill series through May 2024 and the ICE BofA US 1-Month Treasury Bill Index from June 2024. The data library also documents the change in the CRSP input format for US research returns in January 2025. Neither change dates the WRDS copy to a specific French release. [French factor definition](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/f-f_factors.html) · [French data library vintages](https://mba.tuck.dartmouth.edu/pages/Faculty/ken.french/data_library.html)

For a unit check, obtain the table dictionary or a small versioned daily reference sample on development dates with nonzero RF and documented units. The quality script takes `--rf-reference-csv` (columns `date,rf`), `--rf-reference-unit`, `--rf-reference-version` and `--rf-decimal-atol` together. It compares both interpretations after converting the reference to decimal, retains both errors, and reports ambiguous or inconsistent evidence. The saved-study loader takes an explicit `rf_unit`. Percentage points are divided by 100 once. Decimal input is passed through. Use the date-matched realized rate for ex-post excess returns. For causal signals, the RF vintage and both return releases must already be available at the signal close. Without release-time evidence, an explicit retrospective-close assumption or a separately verified as-of series is needed. The dataset is not evidence that a November 2026 factor delivery was available on historical closes.

| Terminal record at the end of a security's history | Supported calculation |
| --- | --- |
| 85 verified single-session returns | Eligible for an idealized one-session outcome with matched SPY/RF. Admission to residuals, reference updates and calibration uses three explicit research selections. The return alone cannot settle a share claim. |
| 218 uncertain intervals and 9 multi-session returns | Keep the stated duration and raw value. A single-session residual or loss requires verified interval attribution. A verified multi-session outcome would need a correspondingly matched, separately specified estimand. |
| 3 missing-coded returns | Carry the missing status even when a numeric value is present. Unknown exit value stays an outstanding unvalued claim until independently verified. |

**Bounded supplement for a future authorized request.** The following are CIZ table and field names. Resolve the institution's WRDS schema aliases in the dictionary before submitting SQL. The original fixed cohort and all previously acquired return columns can be reused.

| Source and keys | Fields and bounds | Use |
| --- | --- | --- |
| `crsp.dsf_v2` / CIZ `StkDlySecurityData`, PERMNO and `DlyCalDt` | Add `DlyPrc` and, if the cost protocol needs quotes, `DlyBid,DlyAsk`. Reuse the stored date, predecessor, price/trading flags and volume. For the initial development replay, request the last pre-opening mark (2005-12-30 for a 2006 opening) through 2014-12-31 or each security's last record, whichever comes first. Use only the frozen subset of the 500 PERMNOs plus SPY 84398. Extend dates only for the authorized comparison or outstanding hedge. | Raw close and price type support an explicitly assumed close-price fill and independent valuation. A nontrade quote can serve a declared mark. An actual auction fill requires a separate execution source. |
| `crsp.stkdistributions` / `StkDistributions`, PERMNO, `DisExDt,DisSeqNbr` | For those same securities plus SPY, request ex-dates while held, `DisType,DisPaymentType,DisDetailType,DisDivAmt,DisFacShr,DisFacPr,DisDeclareDt,DisRecordDt,DisPayDt,DisOrigCurType,DisPERMNO`. Follow the payment/settlement of those identified events beyond the scoring window where needed. | Separate split multipliers, ex-date entitlement and payment. Verify the orientation of each share adjustment, event currency and whether delivery is cash or securities. |
| `crsp.stkdelists` / `StkDelists`, PERMNO and `DelistingDt` | Restrict to the 315 flagged IDs. Match `DelDlyDt` to each flagged session or inspect the interval from that security's last regular trade through the flag. Request `DelDtPrc,DelDtPrcFlg,DelActionType,DelStatusType,DelReasonType,DelPaymentType,DelRet,DelRetMissType,DelNextDt,DelNextPrc,DelNextPrcFlg,DelAmtDt,DelDivAmt,DelPERMNO`. Keep later settlement information tied to the original event ID. | Reconcile the legal date, last tradable mark, later quote and payment. `DelAmtDt` dates the return-calculation amount. Evidence of actual cash receipt or successor consideration must establish the settlement amount and time. |
| `ff.factors_daily`, date | Dictionary/release metadata and the small development control above. If the chosen initialization requires pre-2005 paired returns, obtain only the missing SPY/RF/stock sessions before 2005 for the affected securities. | Freeze RF units, availability and permitted warm-up before real calibration. |
| Execution and financing inputs | Match the replay sessions and held legs to authorized spreads/slippage, fee terms, stock-loan and cash financing rates. An assumed cost/rate needs a version and sensitivity analysis. | Close prices alone do not establish available liquidity, actual fills, borrow availability or financing terms. |

The simulator's candidate initialization example is synthetic. For real calibration, freeze the lookback, minimum eligible residual count and treatment of terminal/unknown observations in measurement, updating and calibration. Existing 2005 data cover 209–252 usable pairs per security before those filters. The cash ledger can book a documented split, an ex-date cash claim and its actual payment, or a verified terminal cash settlement. For a stock-for-stock merger, spinoff or unresolved noncash consideration, retain an unvalued claim until a permitted valuation and settlement convention and corresponding evidence are available. A successor identifier does not add a new member to the study. [CRSP field guide, exit and distribution records](https://www.crsp.org/wp-content/uploads/guides/CRSP_US_Stock_%26_Indexes_Database_Guide_Flat_File_Format_2.0.pdf#page=11) · [CRSP daily price fields](https://www.crsp.org/wp-content/uploads/guides/CRSP_US_Stock_%26_Indexes_Database_Guide_Flat_File_Format_2.0.pdf#page=17)
