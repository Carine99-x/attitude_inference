"""Simulation parameters for the attitude inference package."""

# WC: weight of content, WP: weight of politeness (WC + WP = 1)
WC = 0.7
WP = 0.3

# Attitude thresholds for Q = WC * content + WP * politeness
TAU_LOW  = 1/3 - 2/3 * WC
TAU_HIGH = 2/3 - 1/3 * WC

# length (log-normal distribution)
LENGTH_PARAMS = {
    "friendly":    {"mu": 3.9, "sigma": 0.6},
    "indifferent": {"mu": 3.2, "sigma": 0.7},
    "hostile":     {"mu": 2.5, "sigma": 0.6},
}

# latency (log-normal distribution)
LATENCY_PARAMS = {
    "friendly":    {"mu": 0.1, "sigma": 0.4},
    "indifferent": {"mu": 1.4, "sigma": 0.5},
    "hostile":     {"mu": 2.9, "sigma": 0.4},
}

# sentiment (beta distribution, range 0–1)
SENTIMENT_PARAMS = {
    "friendly":    {"alpha": 6, "beta": 2},
    "indifferent": {"alpha": 3, "beta": 3},
    "hostile":     {"alpha": 6, "beta": 2},
}
