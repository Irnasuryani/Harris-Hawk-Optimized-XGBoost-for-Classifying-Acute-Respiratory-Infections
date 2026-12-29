def mice_imputation(X_train, X_test, numerical_cols, categorical_cols):
    """
    Multiple Imputation by Chained Equations (MICE).
    """
    from sklearn.impute import IterativeImputer
    from sklearn.ensemble import RandomForestRegressor
    
    # Copy data
    X_train_imp = X_train.copy()
    X_test_imp = X_test.copy()
    
    # Untuk fitur numerik
    if numerical_cols:
        # Pisahkan fitur numerik
        X_train_num = X_train_imp[numerical_cols].copy()
        X_test_num = X_test_imp[numerical_cols].copy()
        
        # MICE imputation
        imputer = IterativeImputer(
            estimator=RandomForestRegressor(n_estimators=50, random_state=set_seed),
            max_iter=10,
            random_state=set_seed,
            n_nearest_features=5
        )
        
        X_train_num_imp = imputer.fit_transform(X_train_num)
        X_test_num_imp = imputer.transform(X_test_num)
        
        # Update data
        for i, col in enumerate(numerical_cols):
            X_train_imp[col] = X_train_num_imp[:, i]
            X_test_imp[col] = X_test_num_imp[:, i]
    
    # Untuk fitur kategorikal (gunakan mode)
    for col in categorical_cols:
        if col in X_train_imp.columns:
            mode_val = X_train_imp[col].mode()[0] if not X_train_imp[col].mode().empty else 'Unknown'
            X_train_imp[col].fillna(mode_val, inplace=True)
            X_test_imp[col].fillna(mode_val, inplace=True)
    
    return X_train_imp, X_test_imp
  def preprocess_fold_mice(X_train, X_test, numerical_cols, categorical_cols):
    """
    Preprocessing data dengan MICE imputation.
    """
    # Copy data
    X_train_proc = X_train.copy()
    X_test_proc = X_test.copy()
    
    # MICE imputation untuk numerical
    if numerical_cols:
        X_train_proc, X_test_proc = mice_imputation(
            X_train_proc, X_test_proc, numerical_cols, categorical_cols
        )
    
    # Encode categorical
    for col in categorical_cols:
        if col in X_train_proc.columns:
            le = LabelEncoder()
            combined = pd.concat([X_train_proc[col], X_test_proc[col]], axis=0)
            le.fit(combined.astype(str))
            X_train_proc[col] = le.transform(X_train_proc[col].astype(str))
            X_test_proc[col] = le.transform(X_test_proc[col].astype(str))
    
    # Normalisasi numerical
    for col in numerical_cols:
        if col in X_train_proc.columns:
            mean_val = X_train_proc[col].mean()
            std_val = X_train_proc[col].std()
            if std_val > 0:
                X_train_proc[col] = (X_train_proc[col] - mean_val) / std_val
                X_test_proc[col] = (X_test_proc[col] - mean_val) / std_val
    
    return X_train_proc, X_test_proc
