import optuna
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_selection import RFE


def objective(trial, X_train, y_train_reg):
    # Feature selection: number of features to select
    n_features = trial.suggest_int('n_features', 1, X_train.shape[1])
    #
    rfe_estimator_name = trial.suggest_categorical('rfe_estimator', ['LinearRegression', 'Ridge'])

    # Initialize RFE estimator
    if rfe_estimator_name == 'LinearRegression':
        from sklearn.linear_model import LinearRegression
        rfe_estimator = LinearRegression()
    elif rfe_estimator_name == 'Ridge':
        from sklearn.linear_model import Ridge
        rfe_estimator = Ridge(random_state=42,alpha=10.0)

    # Model selection
    model_name = trial.suggest_categorical('model_name', ['LinearRegression', "Ridge", "Lasso", 'RandomForestRegressor', 'LightGBMRegressor'])

    # Hyperparameter tuning based on model
    if model_name == 'LinearRegression':
        from sklearn.linear_model import LinearRegression
        model = LinearRegression()


    elif model_name == 'Ridge':
        from sklearn.linear_model import Ridge
        alpha = trial.suggest_loguniform('ridge_alpha', 1e-4, 1e2)
        solver = trial.suggest_categorical('ridge_solver', ['auto', 'svd', 'cholesky', 'saga'])
        model = Ridge(
            alpha=alpha,
            solver=solver,
            random_state=42)

    elif model_name == 'Lasso':
        from sklearn.linear_model import Lasso
        alpha = trial.suggest_loguniform('lasso_alpha', 1e-4, 1e2)
        selection = trial.suggest_categorical('lasso_selection', ['cyclic', 'random'])
        model = Lasso(
            alpha=alpha,
            selection=selection,
            random_state=42,
            max_iter=10000)

    elif model_name == 'RandomForestRegressor':
        from sklearn.ensemble import RandomForestRegressor
        n_estimators = trial.suggest_int('n_estimators', 50, 200)
        max_depth = trial.suggest_int('max_depth', 5, 30)
        min_samples_split = trial.suggest_int('min_samples_split', 2, 10)
        model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=42
        )
    elif model_name == 'LightGBMRegressor':
        import lightgbm as lgb
        # num_leaves = trial.suggest_int('num_leaves', 31, 100)
        learning_rate = trial.suggest_loguniform('learning_rate', 1e-4, 1e-1)
        n_estimators = trial.suggest_int('n_estimators', 50, 200)
        model = lgb.LGBMRegressor(
            # num_leaves=num_leaves,
            max_bin=1000,
            force_col_wise=True,
            learning_rate=learning_rate,
            n_estimators=n_estimators,
            random_state=42
        )

    # Pipeline steps
    steps = [('scaler', StandardScaler())]

    # # Feature selection
    # if feature_selection_method == 'SelectKBest':
    #     steps.append(('feature_selection', SelectKBest(f_regression, k=n_features)))
    # elif feature_selection_method == 'RFE':

    steps.append(('feature_selection', RFE(estimator=rfe_estimator, n_features_to_select=n_features)))

    steps.append(('model', model))
    pipeline = Pipeline(steps)

    # Cross-validation
    r2_scores = cross_val_score(pipeline, X_train, y_train_reg, cv=5, scoring='r2', n_jobs=-1) #neg_root_mean_squared_error
    r2 = r2_scores.mean()

    return r2

def reconstruct_best_model(trial, X_train, y_train_reg):
    # Reconstruct the best model based on the trial's parameters
    n_features = trial.params['n_features']

    rfe_estimator_name = trial.params['rfe_estimator']
    if rfe_estimator_name == 'LinearRegression':
        from sklearn.linear_model import LinearRegression
        rfe_estimator = LinearRegression()
    elif rfe_estimator_name == 'Ridge':
        from sklearn.linear_model import Ridge
        rfe_estimator = Ridge(random_state=42)

    # Rebuild the model
    model_name = trial.params['model_name']
    if model_name == 'LinearRegression':
        from sklearn.linear_model import LinearRegression
        model = LinearRegression()

    elif model_name == 'Ridge':
        from sklearn.linear_model import Ridge
        alpha = trial.params.get('ridge_alpha')
        solver = trial.params.get('ridge_solver')
        model = Ridge(
            alpha=alpha,
            solver=solver,
            random_state=42
        )

    elif model_name == 'Lasso':
        from sklearn.linear_model import Lasso
        alpha = trial.params.get('lasso_alpha')
        selection = trial.params.get('lasso_selection')
        model = Lasso(
            alpha=alpha,
            selection=selection,
            random_state=42,
            max_iter=10000
        )

    elif model_name == 'RandomForestRegressor':
        from sklearn.ensemble import RandomForestRegressor
        model = RandomForestRegressor(
            n_estimators=trial.params.get('n_estimators'),
            max_depth=trial.params.get('max_depth'),
            min_samples_split=trial.params.get('min_samples_split'),
            random_state=42
        )
    elif model_name == 'LightGBMRegressor':
        import lightgbm as lgb
        model = lgb.LGBMRegressor(
            # num_leaves=trial.params.get('num_leaves'),
            max_bin=1000,
            force_col_wise=True,
            learning_rate=trial.params.get('learning_rate'),
            n_estimators=trial.params.get('n_estimators'),
            random_state=42
        )

    # Pipeline steps
    steps = [('scaler', StandardScaler())]

    steps.append(('feature_selection', RFE(estimator=rfe_estimator, n_features_to_select=n_features)))

    steps.append(('model', model))
    pipeline = Pipeline(steps)

    # Fit the pipeline on the entire training set
    pipeline.fit(X_train, y_train_reg)

    return pipeline