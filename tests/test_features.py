import numpy as np
import pandas as pd
from ml.src.features import add_velocity_features


def test_velocity_is_causal():
    # card 1: times 0, 30, 4000, 4010 (given out of order); card 2: one txn at t=10
    df = pd.DataFrame({
        "TransactionID": [3, 1, 5, 2, 4],
        "TransactionDT": [4000, 0, 10, 30, 4010],
        "TransactionAmt": [10.0, 10.0, 99.0, 10.0, 10.0],
        "card1": [1, 1, 2, 1, 1], "card2": [1.0] * 5, "card3": [1.0] * 5,
        "card5": [1.0] * 5, "addr1": [1.0] * 5,
    })
    r = add_velocity_features(df).set_index("TransactionID")
    assert list(r.loc[[1, 2, 3, 4], "card_n_prev"]) == [0, 1, 2, 3]
    assert list(r.loc[[1, 2, 3, 4], "card_cnt_1h"]) == [0, 1, 0, 1]
    assert list(r.loc[[1, 2, 3, 4], "card_cnt_1m"]) == [0, 1, 0, 1]
    assert r.loc[5, "card_n_prev"] == 0
    assert np.isnan(r.loc[1, "card_time_since_last"])
    assert r.loc[3, "card_time_since_last"] == 3970
