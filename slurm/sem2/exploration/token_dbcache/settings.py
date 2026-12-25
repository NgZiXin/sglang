FRONTS = tuple(range(1, 9))
GAPS = (1, 2, 4, 6, 8)
LAGS = (1, 4, 8)
CAPTURE_LAGS = tuple(sorted(set(GAPS) | set(LAGS)))
