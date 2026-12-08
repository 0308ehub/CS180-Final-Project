from app import should_replace_matches


def test_live_hysteresis_keeps_near_tie_and_accepts_clear_gain():
    assert should_replace_matches(4, 0.61, None, None, 0.02)
    assert should_replace_matches(4, 0.61, 4, 0.61, 0.02)
    assert not should_replace_matches(5, 0.61, 4, 0.60, 0.02)
    assert should_replace_matches(5, 0.63, 4, 0.60, 0.02)


def test_stabilize_matches_holds_previous_top_only_while_near_tied():
    from app import stabilize_matches

    matches = [{"index": 5, "score": 0.61}, {"index": 4, "score": 0.60}, {"index": 9, "score": 0.50}]

    held = stabilize_matches(matches, 4, 0.02)
    replaced = stabilize_matches(matches, 9, 0.02)
    absent = stabilize_matches(matches, 77, 0.02)

    assert [match["index"] for match in held] == [4, 5, 9]
    assert [match["index"] for match in replaced] == [5, 4, 9]
    assert absent == matches
