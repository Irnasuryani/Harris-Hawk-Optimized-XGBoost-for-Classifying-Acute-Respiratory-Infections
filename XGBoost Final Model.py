skf = StratifiedKFold(n_splits=config['n_splits'], shuffle=True, random_state=set_seed)

all_y_true_list = []
all_y_pred_list = []
all_y_prob_list = []
all_feature_raw = {col: [] for col in X.columns}
fold_metrics = []

best_auc = 0
best_model = None

# Loop untuk setiap fold
for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), start=1):
    print(f"\n{'=' * 50}")
    print(f"  FOLD {fold}/{config['n_splits']}")
    print(f"{'=' * 50}")
    # Split data murni (tanpa disaring oleh blacklist)
    X_train_raw = X.iloc[train_idx].copy()
    X_test_raw = X.iloc[test_idx].copy()
    y_train = y.iloc[train_idx].copy()
    y_test = y.iloc[test_idx].copy()
    
    print(f"Train shape: {X_train_raw.shape} | y=0: {(y_train==0).sum()} | y=1: {(y_train==1).sum()}")
    print(f"Test shape : {X_test_raw.shape} | y=0: {(y_test==0).sum()} | y=1: {(y_test==1).sum()}")
    
    # Preprocessing dengan MICE
    print("\n[B] MICE Imputation")
    X_train_proc, X_test_proc = preprocess_fold_mice(
        X_train_raw, X_test_raw, numerical_cols, categorical_cols
    )
    
    # SMOTE-NC
    print("\n[C] SMOTE-NC Balancing")
    X_train_res, y_train_res = smotenc_balancing(
        X_train_proc, y_train, categorical_cols, config
    )

    # HHO Optimization
    print("\n[D] HHO Optimization")
    best_params = optimize_xgb_params_hho(X_train_res, y_train_res)
    print(f"Best AUC   : {best_params.get('auc', 'N/A'):.4f}")
    print(f"Best Params: {best_params}")
    
    # Training final model
    print("\n[E] Training Final Model")
    final_model = train_xgboost_model(X_train_res, y_train_res, best_params)
    
    # Prediction
    print("\n[F] Prediction")
    y_prob = final_model.predict_proba(X_test_proc.values)[:, 1]
    y_prob_train = final_model.predict_proba(X_train_res)[:, 1]
    best_threshold = find_optimal_threshold(y_train_res, y_prob_train)
    y_pred = (y_prob >= best_threshold).astype(int)
    
    # Statistics & Metriks
    metrics = compute_metrics(y_test.values, y_pred, y_prob)
    fold_metrics.append(metrics)
    
    print(f"\n[H] Evaluasi Fold {fold}")
    print(f"{'='*50}")
    print("Metrics:")
    for k, v in metrics.items():
        if k != "confusion_matrix":
            if isinstance(v, float):
                print(f"  {k:<20}: {v:.4f}")
            else:
                print(f"  {k:<20}: {v}")
    
    # Confusion Matrix Print
    cm = metrics['confusion_matrix']
    print(f"\nConfusion Matrix Fold {fold}:")
    print(f"  {'':<10} Predicted")
    print(f"  {'':<10} {'Normal':>8} {'ISPA':>8}")
    print(f"  {'Normal':<10} {cm[0,0]:>8} {cm[0,1]:>8}")
    print(f"  {'ISPA':<10} {cm[1,0]:>8} {cm[1,1]:>8}")
    
    # Save fold results
    all_y_true_list.append(y_test.values)
    all_y_pred_list.append(y_pred)
    all_y_prob_list.append(y_prob)
    for col in X.columns:
        all_feature_raw[col].append(X_test_raw[col].values)
    
    if metrics["auc"] > best_auc:
        best_auc = metrics["auc"]
        best_model = final_model
    
    print(f"\nFold {fold} selesai.")
    print("=" * 50)
  all_y_true_flat = np.concatenate(all_y_true_list)
all_y_pred_flat = np.concatenate(all_y_pred_list)
