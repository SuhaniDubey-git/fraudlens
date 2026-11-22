import numpy as np
from ml.src.data import load_sorted, make_splits
from ml.src.explain import Explainer

d = make_splits(load_sorted(), "velocity")
ex = Explainer()
Xva, yva = d["val"]
Xte, yte = d["test"]
pv, pt = ex.score(Xva), ex.score(Xte)


def total_cost(thr, p, y, amt, review_cost):
    flag = p >= thr
    missed = amt[(~flag) & (y == 1)].sum()
    return missed + review_cost * flag.sum()


grid = np.linspace(0.005, 0.995, 199)
amt_va, amt_te = Xva["TransactionAmt"].to_numpy(), Xte["TransactionAmt"].to_numpy()
y_va, y_te = yva.to_numpy(), yte.to_numpy()

for rc in (1, 5, 20):
    costs = [total_cost(t, pv, y_va, amt_va, rc) for t in grid]
    thr = float(grid[int(np.argmin(costs))])
    flag = pt >= thr
    tp = int((flag & (y_te == 1)).sum())
    print(f"review_cost=${rc}: threshold={thr:.3f} "
          f"test_cost=${total_cost(thr, pt, y_te, amt_te, rc):,.0f} "
          f"(flag-nothing=${amt_te[y_te == 1].sum():,.0f}) "
          f"recall={tp / max(1, int((y_te == 1).sum())):.3f} "
          f"precision={tp / max(1, int(flag.sum())):.3f} "
          f"alerts_per_1000={1000 * flag.mean():.1f}")
