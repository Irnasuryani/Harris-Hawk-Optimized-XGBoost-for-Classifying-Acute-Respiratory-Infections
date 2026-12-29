class HHO_Optimizer:
    """
    Harris Hawks Optimization untuk hyperparameter tuning XGBoost.
    """
    def __init__(self, X_train, y_train, 
                 n_iterations=20, 
                 population_size=10,
                 cv_folds=3):
        self.X_train = X_train
        self.y_train = y_train
        self.n_iterations = n_iterations
        self.population_size = population_size
        self.cv_folds = cv_folds
        
        # Parameter bounds untuk XGBoost
        self.bounds = {
            'n_estimators': [50, 300],
            'max_depth': [3, 11],
            'learning_rate': [0.01, 0.3],
            'subsample': [0.6, 1.0],
            'colsample_bytree': [0.6, 1.0],
            'min_child_weight': [1, 9],
            'gamma': [0, 0.5],
            'reg_alpha': [0, 1],
            'reg_lambda': [0.5, 2]
        }
        
        self.best_params = None
        self.best_score = -np.inf
        self.convergence_curve = []
    
    def _decode_params(self, position):
        """Mendekode posisi menjadi parameter XGBoost."""
        params = {}
        i = 0
        for key, (low, high) in self.bounds.items():
            if key in ['n_estimators', 'max_depth', 'min_child_weight']:
                params[key] = int(np.round(position[i] * (high - low) + low))
            else:
                params[key] = position[i] * (high - low) + low
            i += 1
        return params
    
    def _evaluate(self, params):
        """Evaluasi parameter dengan cross-validation."""
        try:
            model = XGBClassifier(
                objective='binary:logistic',
                eval_metric='logloss',
                random_state=set_seed,
                n_jobs=-1,
                **params
            )
            
            scores = cross_val_score(
                model, self.X_train, self.y_train,
                cv=self.cv_folds,
                scoring='roc_auc',
                n_jobs=-1
            )
            return np.mean(scores)
        except:
            return 0.0
    
    def optimize(self):
        """Jalankan algoritma HHO."""
        # Inisialisasi populasi
        dim = len(self.bounds)
        positions = np.random.rand(self.population_size, dim)
        scores = np.array([self._evaluate(self._decode_params(pos)) for pos in positions])
        
        # Temukan yang terbaik
        best_idx = np.argmax(scores)
        best_pos = positions[best_idx].copy()
        best_score = scores[best_idx]
        
        self.best_score = best_score
        self.best_params = self._decode_params(best_pos)
        self.convergence_curve.append(best_score)
        
        print(f"  HHO Iterasi 0: Best Score = {best_score:.4f}")
        
        for t in range(1, self.n_iterations + 1):
            # Update posisi
            for i in range(self.population_size):
                # Escape energy
                E0 = 2 * np.random.rand() - 1
                E = 2 * E0 * (1 - t / self.n_iterations)
                
                if abs(E) >= 1:
                    # Exploration phase
                    if np.random.rand() < 0.5:
                        # Random position
                        rand_idx = np.random.randint(0, self.population_size)
                        new_pos = positions[rand_idx] - np.random.rand() * abs(positions[rand_idx] - 2 * np.random.rand() * positions[i])
                    else:
                        # Position based on best and average
                        avg_pos = np.mean(positions, axis=0)
                        new_pos = (best_pos - np.mean(positions, axis=0)) - np.random.rand() * (np.random.rand() * (best_pos - positions[i]))
                else:
                    # Exploitation phase
                    if abs(E) >= 0.5:
                        # Soft besiege
                        delta = best_pos - positions[i]
                        new_pos = delta - E * abs((1 - np.random.rand()) * delta)
                    else:
                        # Hard besiege with progressive rapid dives
                        avg_pos = np.mean(positions, axis=0)
                        delta = best_pos - avg_pos
                        new_pos = best_pos - E * abs(delta)
                
                # Bound check
                new_pos = np.clip(new_pos, 0, 1)
                
                # Evaluate new position
                new_score = self._evaluate(self._decode_params(new_pos))
                
                # Update if better
                if new_score > scores[i]:
                    positions[i] = new_pos
                    scores[i] = new_score
            
            # Update best
            current_best_idx = np.argmax(scores)
            if scores[current_best_idx] > best_score:
                best_pos = positions[current_best_idx].copy()
                best_score = scores[current_best_idx]
                self.best_score = best_score
                self.best_params = self._decode_params(best_pos)
            
            self.convergence_curve.append(best_score)
            
            if t % 5 == 0 or t == self.n_iterations:
                print(f"  HHO Iterasi {t}: Best Score = {best_score:.4f}")
        
        # Tambahkan AUC ke params
        self.best_params['auc'] = self.best_score
        
        return self.best_params


def optimize_xgb_params_hho(X_train, y_train):
    """
    Optimasi XGBoost menggunakan HHO.
    """
    print("  Menjalankan HHO Optimization...")
    optimizer = HHO_Optimizer(
        X_train, y_train,
        n_iterations=15,
        population_size=10,
        cv_folds=3
    )
    best_params = optimizer.optimize()
    return best_params
