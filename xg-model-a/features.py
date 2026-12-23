"""Model A rolling-feature constants loaded by the inference engine."""
PRIOR_NPXG = 1.3
PRIOR_SHOTS = 11.0
PRIOR_QUALITY = 0.1
PRIOR_WEIGHT = 20.0
ROLL_PRIOR_WEIGHT = 5.0
LEARNING_RATE = 0.03
WINDOWS = (5, 10, 20)
ROLL_STATS = ('npxg_for', 'npxg_against', 'shots_for', 'shots_against', 'quality_for', 'quality_against')
ROLL_PRIORS = (PRIOR_NPXG, PRIOR_NPXG, PRIOR_SHOTS, PRIOR_SHOTS, PRIOR_QUALITY, PRIOR_QUALITY)
