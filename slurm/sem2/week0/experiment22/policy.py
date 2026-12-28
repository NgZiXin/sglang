"""Schedule columns and fixed scales for 46% overall refresh including forced steps."""
WARMUP = 4
POLICIES = {
    "raw_e": ("e_delta", 11.6232315024),
    "poly_e": ("e_poly", 7.7130644688),
    "poly_e0": ("e0_poly", 9.7672396034),
}

POLICIES["raw_e_sigma"] = POLICIES["raw_e"]
POLICIES["dynamic_sigma"] = POLICIES["raw_e"]
POLICIES["dynamic_all"] = POLICIES["raw_e"]
