"""Tests for the FPL scraper utilities and FPLScraper."""

from __future__ import annotations

import json
import time

import pandas as pd

from fpl.scraper import FPLScraper
from fpl.utils import RateLimiter, retry_request
from fpl.solver import compute_selling_price


# --- Helpers for FPLScraper tests ---

def _scraper_config(tmp_path):
    """Config dict pointing data_dir at tmp_path."""
    return {
        "scraper": {
            "rate_limit": 0,
            "max_retries": 1,
            "backoff_factor": 1,
            "data_dir": str(tmp_path / "data"),
        }
    }


BOOTSTRAP_RESPONSE = {
    "elements": [
        {
            "id": 1, "code": 100, "web_name": "Salah",
            "element_type": 3, "team_code": 10, "team": 5,
            "now_cost": 130, "total_points": 150, "minutes": 900,
            "chance_of_playing_next_round": 75,
            "form": "8.0", "points_per_game": "7.5",
            "selected_by_percent": "45.0",
        },
    ],
    "teams": [
        {"id": 5, "code": 10, "name": "Liverpool", "short_name": "LIV"},
    ],
    "events": [],
}

FIXTURES_RESPONSE = [
    {
        "id": 1, "event": 1, "team_h": 5, "team_a": 3,
        "team_h_difficulty": 2, "team_a_difficulty": 4,
        "finished": False, "started": False,
        "extra_col": "should_be_dropped",
    },
]


def test_rate_limiter_enforces_delay():
    limiter = RateLimiter(min_interval=0.1)

    start = time.time()
    limiter.wait()
    limiter.wait()
    elapsed = time.time() - start

    # Second call should wait ~0.1s
    assert elapsed >= 0.09


def test_rate_limiter_no_delay_first_call():
    limiter = RateLimiter(min_interval=1.0)

    start = time.time()
    limiter.wait()
    elapsed = time.time() - start

    # First call should not wait (or minimal)
    assert elapsed < 0.1


# --- FPLScraper tests (mocked HTTP) ---


def _mock_retry(mocker, tmp_path, bootstrap=None, fixtures=None):
    """Set up a mocked retry_request that returns different data per URL."""
    bs = bootstrap or BOOTSTRAP_RESPONSE
    fx = fixtures or FIXTURES_RESPONSE

    def side_effect(url, **kwargs):
        resp = mocker.MagicMock()
        if "bootstrap-static" in url:
            resp.json.return_value = bs
        elif "fixtures" in url:
            resp.json.return_value = fx
        else:
            resp.json.return_value = {}
        return resp

    mock = mocker.patch("fpl.scraper.retry_request", side_effect=side_effect)
    return FPLScraper(config=_scraper_config(tmp_path)), mock


def test_fetch_bootstrap_caches(mocker, tmp_path):
    scraper, mock = _mock_retry(mocker, tmp_path)
    scraper.fetch_bootstrap()
    scraper.fetch_bootstrap()
    assert mock.call_count == 1


def test_fetch_bootstrap_returns_data(mocker, tmp_path):
    scraper, _ = _mock_retry(mocker, tmp_path)
    data = scraper.fetch_bootstrap()
    assert "elements" in data
    assert data["elements"][0]["web_name"] == "Salah"


def test_get_players_df_transforms(mocker, tmp_path):
    scraper, _ = _mock_retry(mocker, tmp_path)
    df = scraper.get_players_df()
    assert len(df) == 1
    row = df.iloc[0]
    assert row["element_id"] == 1
    assert row["position"] == "MID"  # element_type=3
    assert row["cost"] == 13.0  # 130/10
    assert row["chance_of_playing"] == 0.75  # 75/100


def test_get_players_df_fills_missing_cop(mocker, tmp_path):
    bs = {
        "elements": [{
            **BOOTSTRAP_RESPONSE["elements"][0],
            "chance_of_playing_next_round": None,
        }],
        "teams": BOOTSTRAP_RESPONSE["teams"],
        "events": [],
    }
    scraper, _ = _mock_retry(mocker, tmp_path, bootstrap=bs)
    df = scraper.get_players_df()
    assert df.iloc[0]["chance_of_playing"] == 1.0


def test_fetch_fixtures_selects_columns(mocker, tmp_path):
    scraper, _ = _mock_retry(mocker, tmp_path)
    df = scraper.fetch_fixtures()
    assert "extra_col" not in df.columns
    assert "event" in df.columns
    assert "team_h_difficulty" in df.columns


def test_get_player_history_from_cache(mocker, tmp_path):
    scraper, _ = _mock_retry(mocker, tmp_path)
    # Write a cache file
    details_dir = tmp_path / "data" / "player_details"
    details_dir.mkdir(parents=True)
    cache = {"history": [{"round": 1, "total_points": 7}]}
    (details_dir / "42.json").write_text(json.dumps(cache))

    df = scraper.get_player_history(42)
    assert len(df) == 1
    assert df.iloc[0]["total_points"] == 7


def test_get_player_history_empty(mocker, tmp_path):
    scraper, _ = _mock_retry(mocker, tmp_path)
    details_dir = tmp_path / "data" / "player_details"
    details_dir.mkdir(parents=True)
    (details_dir / "99.json").write_text(json.dumps({"history": []}))

    df = scraper.get_player_history(99)
    assert df.empty


def test_save_data_writes_csvs(mocker, tmp_path):
    scraper, _ = _mock_retry(mocker, tmp_path)
    scraper.save_data()
    data_dir = tmp_path / "data"
    assert (data_dir / "players.csv").exists()
    assert (data_dir / "fixtures.csv").exists()
    assert (data_dir / "teams.csv").exists()
    # Verify players CSV has the expected row
    df = pd.read_csv(data_dir / "players.csv")
    assert len(df) == 1
    assert df.iloc[0]["web_name"] == "Salah"
