"""Check point-in-time selection and coverage independently of provider access."""

import unittest

import pandas as pd

from hedging.real_data.cohort_io import SPY_PERMNO
from hedging.observations import PairSelection, TradingCalendar, prepare_observations
from hedging.real_data.universe import (
    audit_fixed_membership,
    cohort_composition,
    cohort_coverage,
    formation_coverage,
    formation_eligible_pool,
    select_cohort,
)

_CONTINUING_PAIRS = PairSelection(
    stock_terminal=False,
    stock_unknown=False,
    market_terminal=False,
    market_unknown=False,
)


class FixedMembershipAuditTests(unittest.TestCase):
    def setUp(self):
        # Among the other tied caps, PERMNO 2 is first. PERMNO 1 is largest.
        # The first of the five strata receives the extra eligible security.
        ranked_ids = [*range(2, 507), 1]
        self.pool = pd.DataFrame(
            {
                "permno": ranked_ids,
                "dlycap": [2**53] * 505 + [2**53 + 1],
                "dlycaldt": pd.Timestamp("2005-12-30"),
                "siccd": 3571,
                "permco": ranked_ids,
                "return_days": 248,
                "trading_days": 240,
            }
        ).sample(frac=1, random_state=8)
        selected = []
        offset = 0
        for stratum, size in enumerate([102, 101, 101, 101, 101], start=1):
            # Take the last 100 from each block, independently of a seeded draw.
            for rank in range(offset + size - 99, offset + size + 1):
                selected.append((ranked_ids[rank - 1], rank, stratum, size))
            offset += size
        self.saved = (
            pd.DataFrame(
                selected,
                columns=["permno", "size_rank", "size_stratum", "stratum_eligible"],
            )
            .merge(self.pool, on="permno")
            .sample(frac=1, random_state=17)
        )

    def test_ranks_and_denominators_come_from_all_eligible_securities(self):
        audited = audit_fixed_membership(self.saved, self.pool)
        self.assertEqual(audited.size_rank.tolist(), list(range(1, 507)))
        self.assertEqual(audited.permno.tolist(), [*range(2, 507), 1])
        self.assertEqual(
            audited.groupby("size_stratum").size().tolist(), [102, 101, 101, 101, 101]
        )
        self.assertEqual(
            set(audited.loc[audited.in_saved_cohort, "permno"]), set(self.saved.permno)
        )
        pd.testing.assert_frame_equal(
            audited, audit_fixed_membership(self.saved[["permno"]], self.pool)
        )

    def test_corrupt_saved_metadata_fails_even_when_quotas_and_membership_are_correct(
        self,
    ):
        for column in (
            "stratum_eligible",
            "size_rank",
            "size_stratum",
            "return_days",
            "trading_days",
            "dlycap",
            "siccd",
            "permco",
        ):
            with self.subTest(column=column):
                stale = self.saved.copy()
                stale.loc[stale.index[0], column] += 1
                with self.assertRaisesRegex(ValueError, column):
                    audit_fixed_membership(stale, self.pool)

    def test_size_quotas_are_checked_before_using_saved_labels(self):
        wrong = self.saved[["permno", "size_stratum"]].copy()
        # PERMNO 2 is unselected in stratum 1. Replace a member of stratum 5
        # while retaining its saved label, keeping all five claimed quotas.
        wrong.loc[wrong.index[wrong.size_stratum.eq(5)][0], "permno"] = 2
        self.assertEqual(wrong.size_stratum.value_counts().tolist(), [100] * 5)
        with self.assertRaisesRegex(ValueError, "100"):
            audit_fixed_membership(wrong, self.pool)

    def test_companion_detects_an_eligible_replacement_within_the_correct_stratum(self):
        recorded = self.saved[["permno"]].sample(frac=1, random_state=23)
        verified = audit_fixed_membership(
            self.saved, self.pool, recorded_membership=recorded
        )
        self.assertEqual(
            set(verified.loc[verified.in_saved_cohort, "permno"]), set(recorded.permno)
        )
        changed = self.saved.copy()
        row = changed.index[changed.size_rank.eq(3)][0]
        # Both archives could replace rank 3 with equally eligible rank 1,
        # preserving all stored attributes, all quotas, and both file sizes.
        changed.loc[row, ["permno", "permco", "size_rank"]] = [2, 2, 1]
        numerical_audit = audit_fixed_membership(changed, self.pool)
        self.assertEqual(
            numerical_audit.groupby("size_stratum").in_saved_cohort.sum().tolist(),
            [100] * 5,
        )
        with self.assertRaisesRegex(ValueError, "recorded membership"):
            audit_fixed_membership(changed, self.pool, recorded_membership=recorded)

    def test_companion_requires_all_500_unique_members(self):
        duplicate = self.saved[["permno"]].astype(str).copy()
        duplicate.iloc[1, 0] = "0" + duplicate.iloc[0, 0]
        with self.assertRaisesRegex(ValueError, "unique PERMNOs"):
            audit_fixed_membership(self.saved, self.pool, recorded_membership=duplicate)
        with self.assertRaisesRegex(ValueError, "recorded membership"):
            audit_fixed_membership(
                self.saved, self.pool, recorded_membership=self.saved.iloc[:-1]
            )

    def test_membership_size_eligibility_and_formation_vintage(self):
        with self.assertRaisesRegex(ValueError, "500"):
            audit_fixed_membership(self.saved.iloc[:-1], self.pool)
        outsider = self.saved.copy()
        outsider.loc[outsider.index[0], "permno"] = 999
        with self.assertRaisesRegex(ValueError, "outside"):
            audit_fixed_membership(outsider, self.pool)
        with self.assertRaisesRegex(ValueError, "formation date"):
            audit_fixed_membership(self.saved, self.pool.assign(dlycaldt="2006-01-03"))


class UniverseTests(unittest.TestCase):
    def setUp(self):
        self.sessions = pd.date_range("2005-12-27", "2005-12-30")
        ids = range(1, 17)
        self.snapshot = pd.DataFrame(
            {
                "permno": ids,
                "dlycaldt": self.sessions[-1],
                "ticker": "SAME",
                "dlycap": [100_000] * 16,
                "siccd": 3571,
                "securitytype": "EQTY",
                "securitysubtype": "COM",
                "sharetype": "NS",
                "issuertype": "CORP",
                "usincflg": "Y",
                "primaryexch": "N",
                "conditionaltype": "RW",
                "tradingstatusflg": "A",
                "dlydelflg": "N",
            }
        )
        self.snapshot.loc[self.snapshot["permno"].eq(4), "issuertype"] = "ACOR"
        self.snapshot.loc[self.snapshot["permno"].eq(11), "usincflg"] = "N"
        self.snapshot.loc[self.snapshot["permno"].eq(12), "primaryexch"] = "R"
        self.snapshot.loc[self.snapshot["permno"].eq(13), "conditionaltype"] = "WI"
        self.snapshot.loc[self.snapshot["permno"].eq(16), "dlycaldt"] = self.sessions[
            -2
        ]

        self.history = (
            pd.MultiIndex.from_product(
                [ids, self.sessions], names=["permno", "dlycaldt"]
            )
            .to_frame(index=False)
            .assign(
                dlyret=0.0,
                dlyvol=1000.0,
                conditionaltype="RW",
                tradingstatusflg="A",
                dlydelflg="N",
                dlyretdurflg="D1",
            )
        )
        self.history.loc[self.history["permno"].eq(14), "dlyretdurflg"] = "P1"
        self.history.loc[self.history["permno"].eq(15), "dlyvol"] = 0

    def select(self, target=10, *, snapshot=None, history=None, sessions=None):
        return select_cohort(
            self.snapshot if snapshot is None else snapshot,
            self.history if history is None else history,
            self.sessions if sessions is None else sessions,
            lookback_sessions=4,
            min_return_days=3,
            min_trading_days=3,
            target_size=target,
        )

    def test_filters_and_reproducible_rank_strata(self):
        selected = self.select()
        self.assertEqual(selected["permno"].tolist(), list(range(1, 11)))
        self.assertEqual(
            selected["size_stratum"].tolist(), [1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
        )
        self.assertTrue(selected["return_days"].eq(4).all())
        self.assertTrue(selected["trading_days"].eq(4).all())
        self.assertTrue(selected["stratum_eligible"].eq(2).all())

        expected = self.select(5)
        shuffled = self.select(
            5,
            snapshot=self.snapshot.sample(frac=1, random_state=1),
            history=self.history.sample(frac=1, random_state=2),
        )
        pd.testing.assert_frame_equal(expected, shuffled)
        self.assertEqual(expected["size_stratum"].tolist(), [1, 2, 3, 4, 5])
        self.assertEqual(expected["permno"].tolist(), [1, 4, 6, 7, 10])

    def test_pool_contains_all_eligible_names_before_the_draw(self):
        pool = formation_eligible_pool(
            self.snapshot,
            self.history,
            self.sessions,
            lookback_sessions=4,
            min_return_days=3,
            min_trading_days=3,
        )
        self.assertEqual(pool["permno"].tolist(), list(range(1, 11)))
        replay = self.select(5)
        pd.testing.assert_frame_equal(
            pool.loc[pool["permno"].isin(replay["permno"])].reset_index(drop=True),
            replay[pool.columns],
        )

    def test_capitalization_ranks_preserve_integer_precision(self):
        snapshot = self.snapshot.copy()
        snapshot.loc[snapshot["permno"].eq(1), "dlycap"] = 2**53 + 1
        snapshot.loc[snapshot["permno"].eq(2), "dlycap"] = 2**53
        selected = self.select(snapshot=snapshot)
        self.assertEqual(selected["permno"].iloc[-2:].tolist(), [2, 1])
        self.assertEqual(selected["dlycap"].iloc[-1], 2**53 + 1)

    def test_formation_screen_rejects_boolean_returns_and_temporal_cap(self):
        with self.assertRaisesRegex(ValueError, "real numeric"):
            self.select(history=self.history.assign(dlyret=True))
        with self.assertRaisesRegex(ValueError, "real numeric"):
            self.select(snapshot=self.snapshot.assign(dlycap=self.sessions[-1]))

    def test_eligibility_thresholds_are_positive_integral_counts(self):
        for field in ("min_return_days", "min_trading_days"):
            for invalid in (True, 2.5, float("nan")):
                with self.subTest(field=field, invalid=invalid):
                    counts = {
                        "lookback_sessions": 4,
                        "min_return_days": 3,
                        "min_trading_days": 3,
                    }
                    counts[field] = invalid
                    with self.assertRaisesRegex(ValueError, "positive integers"):
                        formation_eligible_pool(
                            self.snapshot, self.history, self.sessions, **counts
                        )

    def test_future_rows_and_calendar_do_not_change_membership(self):
        future_date = pd.Timestamp("2006-01-03")
        future = self.history.loc[self.history["dlycaldt"].eq(self.sessions[-1])].copy()
        future.loc[:, "dlycaldt"] = future_date
        future.loc[:, "dlyret"] = 0.75
        history = pd.concat([self.history, future], ignore_index=True)
        selected = self.select(
            5, history=history, sessions=[*self.sessions, future_date]
        )
        pd.testing.assert_frame_equal(selected, self.select(5))

    def test_incomplete_inputs_fail_instead_of_silently_shrinking_cohort(self):
        with self.assertRaisesRegex(ValueError, "Only 10 eligible securities"):
            self.select(11)
        with self.assertRaisesRegex(ValueError, "omits entire sessions"):
            self.select(
                history=self.history.loc[self.history["dlycaldt"].ne(self.sessions[0])]
            )
        with self.assertRaisesRegex(ValueError, "repeated PERMNO/date"):
            self.select(history=pd.concat([self.history, self.history.iloc[:1]]))

    def test_composition_preserves_unknown_sic_group(self):
        cohort = self.select()
        cohort.loc[0, "siccd"] = None
        groups = cohort_composition(cohort)
        self.assertEqual(groups["securities"].sum(), len(cohort))
        self.assertEqual(
            groups.loc[groups["sic_major_group"].isna(), "securities"].item(), 1
        )

    def formation_inputs(
        self, *, future_return=0.09, delay_market=False, market_id=SPY_PERMNO
    ):
        dates = [*self.sessions, pd.Timestamp("2006-01-03")]
        calendar = TradingCalendar(dates, previous_session="2005-12-23")
        stock = pd.DataFrame(
            [
                (1, dates[0], -0.02, "observed", dates[0], False),
                (1, dates[1], -0.04, "observed", dates[1], False),
                (1, dates[2], -0.08, "observed", dates[3], False),
                (1, dates[3], -1.0, "observed", dates[3], True),
                (2, dates[0], 0.03, "observed", dates[0], False),
                (2, dates[1], future_return, "observed", dates[4], False),
                (2, dates[4], future_return, "observed", dates[4], False),
                (3, dates[0], 0.05, "observed", dates[0], False),
                (3, dates[1], 0.05, "observed", dates[1], False),
                (3, dates[2], 0.05, "observed", dates[2], False),
                (6, dates[1], None, "non_session", dates[1], False),
                (6, dates[2], None, "missing", dates[2], True),
            ],
            columns=[
                "series_id",
                "session",
                "excess_return",
                "status",
                "available_at",
                "is_terminal",
            ],
        )
        market = pd.DataFrame(
            {
                "session": dates,
                "excess_return": [0.01, 0.02, 0.04, 0.03, future_return],
                "status": "observed",
                "available_at": dates,
            }
        )
        if delay_market:
            market.loc[0, "available_at"] = dates[4]
        history = prepare_observations(
            calendar, [1, 2, 3, 4, 6], stock, market, market_id=market_id
        )
        pool = pd.DataFrame(
            {
                "permno": [6, 5, 4, 3, 2, 1],
                "siccd": [None, 120, 3571, 3571, 120, 3571],
                "dlycaldt": dates[3],
            }
        )
        return pd.DataFrame({"permno": [6, 3, 1]}), pool, history

    def test_formation_audits_saved_subset_and_every_eligible_security(self):
        report = formation_coverage(
            *self.formation_inputs(),
            pair_selection=_CONTINUING_PAIRS,
            min_paired_sessions=3,
        ).set_index("permno")
        self.assertEqual(report.index.tolist(), list(range(1, 7)))
        self.assertEqual(report.index[report["in_saved_cohort"]].tolist(), [1, 3, 6])
        self.assertEqual(
            report["sic_major_group"].iloc[:5].tolist(), [35, 1, 35, 35, 1]
        )
        self.assertTrue(pd.isna(report.loc[6, "sic_major_group"]))
        self.assertTrue(report["calendar_sessions"].eq(4).all())
        self.assertTrue(report["market_return_sessions"].eq(4).all())
        self.assertEqual(report["stock_record_sessions"].tolist(), [4, 1, 3, 0, 0, 2])
        self.assertEqual(report["stock_return_sessions"].tolist(), [4, 1, 3, 0, 0, 0])
        self.assertEqual(report["terminal_sessions"].tolist(), [1, 0, 0, 0, 0, 1])
        self.assertEqual(report["paired_sessions"].tolist(), [3, 1, 3, 0, 0, 0])
        self.assertEqual(
            report["correlation_status"].tolist(),
            [
                "available",
                "insufficient_history",
                "undefined_correlation",
                "no_stock_records",
                "history_not_supplied",
                "no_eligible_pairs",
            ],
        )
        self.assertAlmostEqual(report.loc[1, "stock_spy_correlation"], -1)
        self.assertTrue(report.loc[2:, "stock_spy_correlation"].isna().all())

    def test_formation_lookback_and_information_cutoff(self):
        report = formation_coverage(
            *self.formation_inputs(),
            pair_selection=_CONTINUING_PAIRS,
            min_paired_sessions=3,
        )
        changed = formation_coverage(
            *self.formation_inputs(future_return=-0.8),
            pair_selection=_CONTINUING_PAIRS,
            min_paired_sessions=3,
        )
        pd.testing.assert_frame_equal(report, changed)
        short = formation_coverage(
            *self.formation_inputs(),
            pair_selection=_CONTINUING_PAIRS,
            min_paired_sessions=2,
            lookback_sessions=2,
        ).set_index("permno")
        self.assertTrue(short["window_start"].eq(self.sessions[2]).all())
        self.assertEqual(short.loc[1, "paired_sessions"], 1)
        self.assertEqual(short.loc[1, "correlation_status"], "insufficient_history")

    def test_formation_without_any_pairs_retains_population(self):
        _, pool, history = self.formation_inputs()
        pool = pool[pool["permno"].isin([4, 5, 6])]
        result = formation_coverage(
            pool[["permno"]],
            pool,
            history,
            pair_selection=_CONTINUING_PAIRS,
            min_paired_sessions=2,
        )
        self.assertTrue(result["in_saved_cohort"].all())
        self.assertTrue(result["stock_spy_correlation"].isna().all())
        self.assertTrue(result["paired_sessions"].eq(0).all())
        self.assertTrue(result["market_return_sessions"].eq(4).all())

    def test_formation_checks_the_market_identity_before_naming_a_spy_correlation(self):
        for market_id in (None, 99999):
            with (
                self.subTest(market_id=market_id),
                self.assertRaisesRegex(ValueError, "SPY"),
            ):
                formation_coverage(
                    *self.formation_inputs(market_id=market_id),
                    pair_selection=_CONTINUING_PAIRS,
                    min_paired_sessions=3,
                )

    def test_declared_terminal_rule_changes_formation_denominator(self):
        members, pool, history = self.formation_inputs()
        observed_terminal = PairSelection(
            stock_terminal=True,
            stock_unknown=False,
            market_terminal=False,
            market_unknown=False,
        )
        continuing = formation_coverage(
            members,
            pool,
            history,
            pair_selection=_CONTINUING_PAIRS,
            min_paired_sessions=4,
        ).set_index("permno")
        inclusive = formation_coverage(
            members,
            pool,
            history,
            pair_selection=observed_terminal,
            min_paired_sessions=4,
        ).set_index("permno")
        self.assertEqual(continuing.loc[1, "paired_return_sessions"], 4)
        self.assertEqual(inclusive.loc[1, "paired_return_sessions"], 4)
        self.assertEqual(continuing.loc[1, "paired_sessions"], 3)
        self.assertEqual(inclusive.loc[1, "paired_sessions"], 4)
        self.assertEqual(
            continuing.loc[1, "correlation_status"], "insufficient_history"
        )
        self.assertEqual(inclusive.loc[1, "correlation_status"], "available")
        for name in (
            "stock_terminal",
            "stock_unknown",
            "market_terminal",
            "market_unknown",
        ):
            self.assertTrue(
                inclusive[f"pair_{name}"].eq(getattr(observed_terminal, name)).all()
            )

    def test_delayed_market_release_masks_pairs_for_all_stocks_at_formation(self):
        report = formation_coverage(
            *self.formation_inputs(delay_market=True),
            pair_selection=_CONTINUING_PAIRS,
            min_paired_sessions=3,
        ).set_index("permno")
        self.assertTrue(report["market_return_sessions"].eq(3).all())
        self.assertEqual(report.loc[1, "stock_return_sessions"], 4)
        self.assertEqual(report.loc[1, "paired_sessions"], 2)
        self.assertEqual(report.loc[2, "correlation_status"], "no_eligible_pairs")

    def test_formation_rejects_wrong_date_and_inconsistent_membership(self):
        members, pool, history = self.formation_inputs()
        with self.assertRaisesRegex(ValueError, "outside the formation eligible pool"):
            formation_coverage(
                pd.DataFrame({"permno": [999]}),
                pool,
                history,
                pair_selection=_CONTINUING_PAIRS,
                min_paired_sessions=2,
            )
        with self.assertRaisesRegex(ValueError, "formation date"):
            formation_coverage(
                members,
                pool.assign(dlycaldt="2006-01-03"),
                history,
                pair_selection=_CONTINUING_PAIRS,
                min_paired_sessions=2,
            )
        with self.assertRaisesRegex(ValueError, "at least two paired sessions"):
            formation_coverage(
                members,
                pool,
                history,
                pair_selection=_CONTINUING_PAIRS,
                min_paired_sessions=1,
            )
        with self.assertRaisesRegex(ValueError, "SPY"):
            formation_coverage(
                members,
                pool.replace({"permno": {5: 84398}}),
                history,
                pair_selection=_CONTINUING_PAIRS,
                min_paired_sessions=2,
            )

    def test_numeric_labels_cannot_be_interpreted_as_calendar_dates(self):
        with self.assertRaisesRegex(ValueError, "dates"):
            self.select(snapshot=self.snapshot.assign(dlycaldt=0))
        with self.assertRaisesRegex(ValueError, "dates"):
            self.select(sessions=[0, *self.sessions])

    def test_coverage_keeps_exits_and_never_observed_members(self):
        sessions = ["2006-01-03", "2006-01-04", "2007-01-03", "2007-01-04"]
        cohort = pd.DataFrame({"permno": [1, 2, 3]})
        daily = pd.DataFrame(
            {
                "permno": [1, 1, 3, 4],
                "dlycaldt": sessions,
                "dlyret": [0.02, -1.0, None, 0.03],
                "dlydelflg": ["N", "Y", "N", "N"],
                "dlyretdurflg": ["D1", "DD", "D1", "D1"],
            }
        )
        report = cohort_coverage(cohort, daily, sessions).set_index(["permno", "year"])
        self.assertEqual(len(report), 6)
        self.assertEqual(report.loc[(1, 2006), "observed_returns"], 2)
        self.assertEqual(report.loc[(1, 2006), "delisting_returns"], 1)
        self.assertEqual(report.loc[(1, 2007), "absent_sessions"], 2)
        self.assertEqual(report.loc[(2, 2006), "observed_rows"], 0)
        self.assertEqual(report.loc[(3, 2007), "missing_returns"], 1)
        self.assertEqual(report.loc[(3, 2007), "absent_sessions"], 1)


if __name__ == "__main__":
    unittest.main()
