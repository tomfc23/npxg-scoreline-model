"""Model A engineered-feature constants loaded by the inference engine."""
EW_STATS = (
    ('box_shots', 'shots_inside_box', 5.0),
    ('corners', 'corners', 5.0),
    ('big_chances', 'big_chance', 1.3),
    ('possession', 'BallPossesion', 50.0),
    ('open_play_xg', 'expected_goals_open_play', 1.0),
)
GAINS = (0.02, 0.04, 0.07, 0.1)
CARRIES = (0.65, 0.85, 1.0)
CONFIGS = tuple((ga, gd, carry) for ga in GAINS for gd in GAINS for carry in CARRIES)
