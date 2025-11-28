from sklearn.metrics import roc_auc_score, roc_curve

def compute_roc_auc(y_true, y_scores):

    auc = roc_auc_score(y_true, y_scores)
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    return {'AUC': auc, 'FPR': fpr, 'TPR': tpr, 'Thresholds': thresholds}
