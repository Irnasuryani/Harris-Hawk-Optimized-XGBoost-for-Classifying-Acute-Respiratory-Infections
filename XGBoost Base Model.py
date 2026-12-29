def train_xgboost_model(X_train, y_train, best_params):
    """
    Melatih XGBoost menggunakan parameter hasil HHO.
    best_params : dict dengan key n_estimators, max_depth, dst.
    """
    # ── Unpack dari dictionary best_params ──────────────────
    n_estimators      = int(best_params["n_estimators"])
    max_depth         = int(best_params["max_depth"])
    learning_rate     = float(best_params["learning_rate"])
    subsample         = float(best_params["subsample"])
    colsample_bytree  = float(best_params["colsample_bytree"])
    min_child_weight  = int(best_params["min_child_weight"])
    gamma             = float(best_params["gamma"])
    reg_alpha         = float(best_params["reg_alpha"])
    reg_lambda        = float(best_params["reg_lambda"])

    # ── Hitung scale_pos_weight ─────────────────────────────
    y_arr  = np.array(y_train)
    n_neg  = (y_arr == 0).sum()
    n_pos  = (y_arr == 1).sum()
    scale_pos_weight = n_neg / n_pos if n_pos > 0 else 1.0

    print(f"    n_estimators     : {n_estimators}")
    print(f"    max_depth        : {max_depth}")
    print(f"    learning_rate    : {learning_rate:.4f}")
    print(f"    subsample        : {subsample:.4f}")
    print(f"    colsample_bytree : {colsample_bytree:.4f}")
    print(f"    min_child_weight : {min_child_weight}")
    print(f"    gamma            : {gamma:.4f}")
    print(f"    reg_alpha        : {reg_alpha:.4f}")
    print(f"    reg_lambda       : {reg_lambda:.4f}")
    print(f"    scale_pos_weight : {scale_pos_weight:.4f}")

    # ── Bangun dan latih model ───────────────────────────────
    model = XGBClassifier(
        objective        = 'binary:logistic',
        n_estimators     = n_estimators,
        max_depth        = max_depth,
        learning_rate    = learning_rate,
        subsample        = subsample,
        colsample_bytree = colsample_bytree,
        min_child_weight = min_child_weight,
        gamma            = gamma,
        reg_alpha        = reg_alpha,
        reg_lambda       = reg_lambda,
        eval_metric      = 'logloss',
        random_state     = set_seed,
        n_jobs           = -1,
    )

    model.fit(X_train, y_train)
    return model
