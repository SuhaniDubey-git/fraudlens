from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve


def recall_at_precision(y, p, target_prec=0.90):
    prec, rec, _ = precision_recall_curve(y, p)
    ok = prec >= target_prec
    return float(rec[ok].max()) if ok.any() else 0.0


def report(prefix, y, p):
    return {
        f"{prefix}_pr_auc": float(average_precision_score(y, p)),
        f"{prefix}_roc_auc": float(roc_auc_score(y, p)),
        f"{prefix}_recall_at_p90": recall_at_precision(y, p),
    }
