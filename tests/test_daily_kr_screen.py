# -*- coding: utf-8 -*-
"""Offline tests for scripts/daily_kr_screen.py (synthetic price data only)."""

import importlib.util
import unittest
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

_SPEC = importlib.util.spec_from_file_location(
    "daily_kr_screen", Path(__file__).resolve().parents[1] / "scripts" / "daily_kr_screen.py"
)
screen = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(screen)


def _frame(closes, volumes=None, spread=1.0):
    volumes = volumes or [1000] * len(closes)
    return pd.DataFrame(
        {
            "Close": closes,
            "High": [c + spread for c in closes],
            "Low": [c - spread for c in closes],
            "Volume": volumes,
        }
    )


def _uptrend_with_breakout():
    # Rising with small pullbacks (a pure straight line would be overheated, RSI 100),
    # then a last-day jump above the prior 20-day high on 2.5x volume.
    closes = [100.0]
    for i in range(69):
        closes.append(closes[-1] + (1.0 if i % 2 == 0 else -0.6))
    closes.append(closes[-1] + 2.0)
    volumes = [1000] * 70 + [2500]
    return _frame(closes, volumes)


class TestDailyKrScreen(unittest.TestCase):
    def test_not_enough_rows_returns_none(self):
        self.assertIsNone(screen.compute_indicators(_frame([100.0] * 30)))

    def test_breakout_with_volume_is_selected_with_reasons(self):
        ind = screen.compute_indicators(_uptrend_with_breakout())
        result = screen.score_stock(ind)
        self.assertIsNotNone(result)
        self.assertGreaterEqual(result["score"], screen.MIN_SCORE)
        self.assertIn("20일 고점 돌파", result["reasons"])
        self.assertTrue(any(r.startswith("거래량") for r in result["reasons"]))

    def test_close_below_ma60_is_excluded(self):
        closes = [200 - i * 0.5 for i in range(70)] + [150.0]
        ind = screen.compute_indicators(_frame(closes, [1000] * 70 + [3000]))
        self.assertIsNone(screen.score_stock(ind))

    def test_overheated_rsi_is_excluded(self):
        ind = screen.compute_indicators(_uptrend_with_breakout())
        ind["rsi"] = 80
        self.assertIsNone(screen.score_stock(ind))

    def test_levels_are_ordered_and_stop_is_not_negative(self):
        ind = screen.compute_indicators(_uptrend_with_breakout())
        levels = screen.build_levels(ind)
        self.assertLess(levels["stop"], levels["support"])
        self.assertLess(levels["support"], levels["close"])
        self.assertGreater(levels["resistance"], levels["close"])
        self.assertGreaterEqual(levels["stop"], 0)

    def test_select_candidates_ranks_and_limits(self):
        universe = [{"symbol": f"00000{i}.KS", "name": f"S{i}"} for i in range(5)]
        history = {u["symbol"]: _uptrend_with_breakout() for u in universe[:4]}
        picks = screen.select_candidates(universe, history, 2)
        self.assertEqual(len(picks), 2)

    def test_weak_signals_fill_up_to_top_n_after_strong_ones(self):
        universe = [{"symbol": f"00000{i}.KS", "name": f"S{i}"} for i in range(4)]
        history = {u["symbol"]: _uptrend_with_breakout() for u in universe}
        scores = {"S0": 2, "S1": 5, "S2": 1, "S3": 3}
        original = screen.score_stock
        names = iter(["S0", "S1", "S2", "S3"])
        screen.score_stock = lambda ind: {"score": scores[next(names)], "reasons": ["테스트"]}
        try:
            picks = screen.select_candidates(universe, history, 3)
        finally:
            screen.score_stock = original
        self.assertEqual([p["name"] for p in picks], ["S1", "S3", "S0"])
        self.assertEqual([p["strong"] for p in picks], [True, False, False])
        text = screen.format_message(picks, datetime(2026, 12, 3, 8, 5, tzinfo=ZoneInfo("Asia/Seoul")), 100)
        self.assertEqual(text.count("약한 신호(참고)"), 2)

    def test_message_puts_each_price_on_its_own_line_without_recommendation_wording(self):
        picks = screen.select_candidates(
            [{"symbol": "005930.KS", "name": "Sample"}], {"005930.KS": _uptrend_with_breakout()}, 1
        )
        text = screen.format_message(picks, datetime(2026, 12, 3, 8, 5, tzinfo=ZoneInfo("Asia/Seoul")), 100)
        for label in ("💰 종가", "🛡 지지선", "🎯 저항선", "🛑 이탈 기준"):
            self.assertEqual(sum(1 for line in text.split("\n") if label in line), 1)
        self.assertIn("투자 권유나 매수·매도 추천이 아닙니다", text)
        self.assertNotIn("추천 종목", text)

    def test_message_when_no_candidates(self):
        text = screen.format_message([], datetime(2026, 12, 3, 8, 5, tzinfo=ZoneInfo("Asia/Seoul")), 100)
        self.assertIn("조건을 충족한 후보가 없어요", text)


if __name__ == "__main__":
    unittest.main()
