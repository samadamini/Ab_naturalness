from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, f1_score, classification_report
import numpy as np

def train_regression_model(model, X_train, y_train):
    model.fit(X_train, y_train)
    return model

def train_classification_model(model, X_train, y_train):
    model.fit(X_train, y_train)
    return model

def evaluate_regression_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    return {'MSE': mse, 'RMSE': rmse, 'R2': r2}

def evaluate_classification_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)
    return {'Accuracy': acc, 'F1_Score': f1, 'Report': report, 'Probabilities': y_prob}
