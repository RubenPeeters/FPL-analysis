"""Tests for CLI helper logic."""

from __future__ import annotations

import pytest
from click import ClickException

from fpl.cli import (
    _apply_chip_overrides,
    _validate_chip_override_combo,
    _validate_chip_override_gw,
    _validate_transfer_regularization,
)


def test_apply_chip_overrides_sets_forced_gws():
    chips = {
        "triple_captain": {"available": True, "allowed_gws": [30, 31]},
        "bench_boost": {"available": False},
    }
    out = _apply_chip_overrides(
        chips,
        triple_captain_gw=29,
        bench_boost_gw=28,
        wildcard_gw=27,
        free_hit_gw=26,
    )

    assert out["triple_captain"]["available"] is True
    assert out["triple_captain"]["forced_gw"] == 29
    assert out["triple_captain"]["allowed_gws"] == [29]
    assert out["bench_boost"]["available"] is True
    assert out["bench_boost"]["forced_gw"] == 28
    assert out["bench_boost"]["allowed_gws"] == [28]
    assert out["wildcard"]["forced_gw"] == 27
    assert out["free_hit"]["forced_gw"] == 26
    # Original input must remain unchanged.
    assert chips["triple_captain"]["allowed_gws"] == [30, 31]


def test_validate_chip_override_gw_in_horizon():
    _validate_chip_override_gw("Triple Captain", forced_gw=26, current_gw=25, horizon=3)


def test_validate_chip_override_gw_outside_horizon():
    with pytest.raises(ClickException, match="outside optimization horizon"):
        _validate_chip_override_gw("Bench Boost", forced_gw=29, current_gw=25, horizon=3)


def test_validate_chip_override_combo_disallows_same_week():
    with pytest.raises(ClickException, match="Multiple chips forced to the same GW"):
        _validate_chip_override_combo(
            {
                "triple_captain": 30,
                "bench_boost": 30,
                "wildcard": None,
                "free_hit": None,
            }
        )


def test_validate_transfer_regularization_non_negative():
    _validate_transfer_regularization(0.0)
    _validate_transfer_regularization(0.5)


def test_validate_transfer_regularization_rejects_negative():
    with pytest.raises(ClickException, match="must be non-negative"):
        _validate_transfer_regularization(-0.1)
