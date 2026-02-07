"""Tests for auth.load_squad — YAML squad loading."""

from __future__ import annotations

import pandas as pd
import pytest

from fpl.auth import load_squad


def test_load_squad_basic(tmp_path):
    squad_file = tmp_path / "squad.yaml"
    squad_file.write_text(
        "bank: 20\n"
        "ft_balance: 3\n"
        "players:\n"
        "  - element_id: 1\n"
        "    purchase_price: 50\n"
        "    selling_price: 55\n"
        "  - element_id: 2\n"
        "    purchase_price: 60\n"
        "    selling_price: 60\n"
    )
    state = load_squad(squad_path=squad_file)
    assert state.bank == 20
    assert state.ft_balance == 3
    assert len(state.squad) == 2
    assert state.squad[0]["element_id"] == 1
    assert state.squad[0]["purchase_price"] == 50
    assert state.squad[0]["selling_price"] == 55


def test_load_squad_missing_purchase_price_uses_current(tmp_path):
    squad_file = tmp_path / "squad.yaml"
    squad_file.write_text(
        "bank: 10\n"
        "ft_balance: 1\n"
        "players:\n"
        "  - element_id: 1\n"
        "  - element_id: 2\n"
        "    purchase_price: 70\n"
    )
    players_df = pd.DataFrame({
        "element_id": [1, 2],
        "now_cost": [55, 80],
    })
    state = load_squad(squad_path=squad_file, players_df=players_df)
    # Player 1: no purchase_price → falls back to now_cost=55
    assert state.squad[0]["purchase_price"] == 55
    # Player 2: explicit purchase_price=70 is used
    assert state.squad[1]["purchase_price"] == 70


def test_load_squad_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_squad(squad_path=tmp_path / "nonexistent.yaml")


def test_load_squad_missing_players_key_raises(tmp_path):
    squad_file = tmp_path / "squad.yaml"
    squad_file.write_text("bank: 10\n")
    with pytest.raises(ValueError, match="players"):
        load_squad(squad_path=squad_file)


def test_load_squad_defaults_bank_and_ft(tmp_path):
    squad_file = tmp_path / "squad.yaml"
    squad_file.write_text(
        "players:\n"
        "  - element_id: 1\n"
    )
    state = load_squad(squad_path=squad_file)
    assert state.bank == 0
    assert state.ft_balance == 1


def test_load_squad_selling_price_defaults_to_purchase(tmp_path):
    squad_file = tmp_path / "squad.yaml"
    squad_file.write_text(
        "bank: 0\n"
        "players:\n"
        "  - element_id: 1\n"
        "    purchase_price: 60\n"
    )
    state = load_squad(squad_path=squad_file)
    # No selling_price in YAML → defaults to purchase_price
    assert state.squad[0]["selling_price"] == 60


def test_load_squad_parses_chip_config(tmp_path):
    squad_file = tmp_path / "squad.yaml"
    squad_file.write_text(
        "bank: 10\n"
        "players:\n"
        "  - element_id: 1\n"
        "chips:\n"
        "  triple_captain: true\n"
        "  bench_boost:\n"
        "    gw: 30\n"
        "    allowed_gws: [30, 31]\n"
        "  wildcard: [29, 30]\n"
        "  free_hit: 28\n"
    )
    state = load_squad(squad_path=squad_file)
    assert state.chips["triple_captain"]["available"] is True
    assert state.chips["bench_boost"]["available"] is True
    assert state.chips["bench_boost"]["forced_gw"] == 30
    assert state.chips["bench_boost"]["allowed_gws"] == [30, 31]
    assert state.chips["wildcard"]["allowed_gws"] == [29, 30]
    assert state.chips["free_hit"]["forced_gw"] == 28


def test_load_squad_chip_list_form(tmp_path):
    squad_file = tmp_path / "squad.yaml"
    squad_file.write_text(
        "players:\n"
        "  - element_id: 1\n"
        "chips:\n"
        "  bench_boost: [28, 29]\n"
    )
    state = load_squad(squad_path=squad_file)
    assert state.chips["bench_boost"]["available"] is True
    assert state.chips["bench_boost"]["allowed_gws"] == [28, 29]
