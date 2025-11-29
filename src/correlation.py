import numpy as np
import pandas as pd

def compute_historical_correlations(df_usd: pd.DataFrame, df_rub: pd.DataFrame, df_fx: pd.DataFrame = None) -> np.ndarray:
    df_usd_clean = df_usd[['rate']].rename(columns={'rate': 'usd_rate'})
    df_rub_clean = df_rub[['rate']].rename(columns={'rate': 'rub_rate'})
    
    if df_fx is not None:
        df_fx_clean = df_fx[['rate']].rename(columns={'rate': 'fx_rate'})
        combined = pd.concat([df_usd_clean, df_rub_clean, df_fx_clean], axis=1)
    else:
        combined = pd.concat([df_usd_clean, df_rub_clean], axis=1)
    
    combined = combined.dropna()
    changes = combined.pct_change().dropna()
    
    corr_matrix = changes.corr()
    
    print(corr_matrix)
    
    return corr_matrix.values

def compute_cholesky_corr(corr_matrix: np.ndarray) -> np.ndarray:
    return np.linalg.cholesky(corr_matrix)

def generate_correlated_normals(N: int, corr_matrix: np.ndarray) -> np.ndarray:
    L = np.linalg.cholesky(corr_matrix)
    d = corr_matrix.shape[0]     # число факторов
    Z = np.random.randn(N, d)    # N шагов, d независимых нормалей
    return Z @ L.T              