import numpy as np
import pandas as pd
from ml.src.features import add_velocity_features, VELOCITY_FEATURES
from services.scoring_service.online import OnlineVelocity


def test_online_matches_offline():
    rng = np.random.default_rng(1)
    n = 400
    df = pd.DataFrame({
        "TransactionID": np.arange(n),
        "TransactionDT": np.sort(rng.integers(0, 200000, n)),
        "TransactionAmt": rng.lognormal(4, 1, n),
        "card1": rng.integers(0, 6, n), "card2": 1.0, "card3": 1.0, "card5": 1.0,
        "addr1": rng.choice([np.nan, 1.0], n),
    })
    off = add_velocity_features(df)[VELOCITY_FEATURES].to_numpy()
    vel, rows = OnlineVelocity(), []
    for rec in df.to_dict("records"):
        f = vel.features(rec)
        vel.update(rec)
        rows.append([f[k] for k in VELOCITY_FEATURES])
    np.testing.assert_allclose(np.array(rows), off, rtol=1e-6, atol=1e-6, equal_nan=True)