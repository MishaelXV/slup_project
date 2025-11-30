import numpy as np
import pandas as pd

def calibrate_gbm(data: pd.Series, dt: float) -> tuple[float, float]:
    returns = np.log(data / data.shift(1)).dropna()
    
    mu = returns.mean() / dt + 0.5 * returns.var() / dt
    sigma = np.sqrt(returns.var() / dt)
    
    return mu, sigma

def simulate_gbm(S0: float, mu: float, sigma: float, dt: float, n_steps: int, Z: np.ndarray) -> np.ndarray:
    S = np.zeros(n_steps + 1)
    S[0] = S0
    
    for t in range(1, n_steps + 1):
        S[t] = S[t-1] * np.exp((mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z[t-1])
    
    return S