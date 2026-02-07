import pandas as pd

from fpl.openfpl import compute_league_ranks_from_matches


def test_compute_league_ranks_from_matches():
    matches = pd.DataFrame(
        {
            "gw": [1, 1, 2, 2],
            "team": [1, 2, 1, 2],
            "team_goals_scored": [2, 0, 1, 3],
            "team_goals_conceded": [0, 2, 1, 1],
        }
    )
    ranks = compute_league_ranks_from_matches(matches)
    assert {"team", "gw", "team_league_rank"}.issubset(ranks.columns)
    gw2 = ranks[ranks["gw"] == 2].set_index("team")["team_league_rank"].to_dict()
    assert gw2[2] == 1
    assert gw2[1] == 2
