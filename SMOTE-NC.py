def smotenc_balancing(X_train, y_train, categorical_cols, config):
    """
    SMOTE-NC untuk balancing data dengan fitur nominal dan kontinu.
    """
    cat_indices = [X_train.columns.get_loc(col) for col in categorical_cols 
                   if col in X_train.columns]
    
    try:
        smotenc = SMOTENC(
            categorical_features=cat_indices,
            sampling_strategy='auto',
            k_neighbors=config.get('smote_k_neighbors', 5),
            random_state=config.get('random_state', set_seed)
        )
        
        X_res, y_res = smotenc.fit_resample(X_train.values, y_train.values)
        
        print(f"  SMOTE-NC: {X_res.shape} data (y=0: {(y_res==0).sum()}, y=1: {(y_res==1).sum()})")
        
        return X_res, y_res
