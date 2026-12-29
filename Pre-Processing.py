import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import NearestNeighbors

set_seed = 42
os.environ['PYTHONHASHSEED'] = str(set_seed)
random.seed(set_seed)
np.random.seed(set_seed)

df = pd.read_excel('dataset_bersih.xlsx')
df.head()

df.tail()
df.info()
df.isna().sum()

config = {
    'numerical_cols': ['X1', 'X8', 'X13'],
    'ordinal_cols': ['X3', 'X5', 'X7', 'X19', 'X20'],
    'binary_cols': ['X2', 'X4', 'X6', 'X9', 'X10', 'X11', 'X12', 'X14', 'X15', 'X16', 'X17', 'X18', 'X21', 'X22'],
    'nominal_multi_cols': [],  # Tidak ada kolom nominal multi di dataset ini
    'target_col': 'Y',         # Sesuaikan dengan nama kolom target Anda
    'n_splits': 5,
    'random_state': set_seed,
    'knn_neighbors': 10,
    'smote_k_neighbors': 5
}

X = df.drop(columns=[config['target_col']])
y = df[config['target_col']].copy()

integer_cols = config['numerical_cols'] + config['ordinal_cols'] + config['binary_cols']
for col in integer_cols:
    if col in X.columns:
        X[col] = X[col].round().astype('Int64')

class_counts = y.value_counts().sort_index()
class_pct    = y.value_counts(normalize=True).sort_index() * 100
for cls in class_counts.index:
    print(f"  Kelas {cls}: {class_counts[cls]:,} ({class_pct[cls]:.2f}%)")

categorical_cols = config['ordinal_cols'] + config['binary_cols'] + config['nominal_multi_cols']
numerical_cols = config['numerical_cols']
all_features = X.columns.tolist()
