import numpy as np
import pandas as pd
from ml.src.graph import add_graph_features


def test_graph_counts_are_causal_and_exclude_own_card():
    # time order: A@X, B@X, A@X, C@X, B@Y ; input shuffled on purpose
    df = pd.DataFrame({
        "TransactionID": [3, 1, 5, 2, 4],
        "TransactionDT": [3, 1, 5, 2, 4],
        "card1": [1, 1, 2, 2, 3], "card2": [1.0] * 5, "card3": [1.0] * 5,
        "card5": [1.0] * 5, "addr1": [np.nan] * 5, "addr2": [np.nan] * 5,
        "P_emaildomain": [None] * 5, "id_19": [np.nan] * 5, "id_20": [np.nan] * 5,
        "DeviceInfo": ["X", "X", "Y", "X", "X"],
    })
    # card ids by TransactionID: 1->card1=1, 2->2, 3->1, 4->3, 5->2
    r = add_graph_features(df, max_train_count=1000).set_index("TransactionID")
    assert list(r.loc[[1, 2, 3, 4], "graph_DeviceInfo_cards"]) == [0, 1, 1, 2]
    assert list(r.loc[[1, 2, 3, 4], "graph_DeviceInfo_txns"]) == [0, 1, 2, 3]
    assert r.loc[5, "graph_DeviceInfo_cards"] == 0  # first use of device Y
    assert np.isnan(r.loc[1, "graph_id_19_cards"])   # missing key -> NaN