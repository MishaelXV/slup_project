import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LinearRegression

def calibrate_cir_ols(data: np.ndarray, dt: float):
    eps = 1e-8
    data = np.asarray(data, dtype=float)
    
    valid_mask = (data >= 0) & (data <= 0.5) 
    data_clean = data[valid_mask]
        
    rs = data_clean[:-1]
    rt = data_clean[1:]

    rs_safe = np.maximum(rs, eps)

    y = (rt - rs) / np.sqrt(rs_safe)
    X = np.column_stack([dt / np.sqrt(rs_safe), dt * np.sqrt(rs_safe)])

    mask = np.isfinite(y) & np.isfinite(X).all(axis=1)
    X_clean = X[mask]
    y_clean = y[mask]

    model = LinearRegression(fit_intercept=False)
    model.fit(X_clean, y_clean)

    beta1, beta2 = model.coef_
    k = -beta2
    theta = beta1 / k if k != 0 else 0.0
    residuals = y_clean - model.predict(X_clean)
    sigma = np.std(residuals, ddof=1)

    print(f"OLS:")
    print(f"  Размер X: {X_clean.shape}")
    print(f"  Коэффициенты: beta1={beta1:.6f}, beta2={beta2:.6f}")
    print(f"  R²: {model.score(X_clean, y_clean):.4f}")
    print(f"  Std residuals: {np.std(residuals):.6f}")
    
    return k, theta, sigma


def calibrate_cir_mle(data: np.ndarray, dt: float):
    eps = 1e-8
    data = np.asarray(data, dtype=float)
    valid_mask = (data >= 0) & (data <= 0.5)
    data_clean = data[valid_mask]
    
    def negative_log_likelihood(params):
        k, theta, sigma = params
        
        if k <= 0 or theta <= 0 or sigma <= 0:
            return 1e10
        
        n = len(data_clean) - 1
        log_likelihood = 0.0
        
        for i in range(n):
            r_t = data_clean[i]
            r_t1 = data_clean[i+1]
            
            mean = theta + (r_t - theta) * np.exp(-k * dt)
            variance = (sigma**2 * r_t / k) * (1 - np.exp(-k * dt))
            
            if variance <= 0:
                return 1e10
            
            log_likelihood += -0.5 * np.log(2 * np.pi * variance) - 0.5 * (r_t1 - mean)**2 / variance
        
        return -log_likelihood
    
    # Начальное приближение через OLS
    k_ols, theta_ols, sigma_ols = calibrate_cir_ols(data_clean, dt)
    initial_guess = [k_ols, theta_ols, sigma_ols]
    
    bounds = [(0.01, 10.0), (0.001, 0.2), (0.001, 1.0)]
    
    result = minimize(negative_log_likelihood, initial_guess,
                     method='L-BFGS-B', bounds=bounds)
    
    if result.success:
        k_opt, theta_opt, sigma_opt = result.x
        print(f"MLE: k={k_opt:.4f}, θ={theta_opt:.4f}, σ={sigma_opt:.4f}")
        return k_opt, theta_opt, sigma_opt
    else:
        print("MLE не сошлась, используется OLS параметры")
        return k_ols, theta_ols, sigma_ols
    

def simulate_cir(k, theta, sigma, r0, T, N, Z):
    # Схема Эйлера-Муроямы
    dt = T / N
    r = np.zeros(N+1)
    r[0] = r0
    for t in range(1, N+1):
        r_prev = r[t-1]
        z = Z[t-1]
        dr = k * (theta - r_prev) * dt + sigma * np.sqrt(max(r_prev, 0.0)) * np.sqrt(dt) * z
        r[t] = max(r_prev + dr, 0.0)
    return r

# def simulate_cir_with_jumps(k, theta, sigma, r0, T, N, lambda_jump, jump_mean, Z, rng=None):
#     if rng is None:
#         rng = np.random.default_rng()

#     dt = T / N
#     r = np.zeros(N+1)
#     r[0] = r0
#     for t in range(1, N+1):
#         r_prev = r[t-1]
#         z = Z[t-1]
#         # Brownian part
#         dr = k * (theta - r_prev) * dt + sigma * np.sqrt(max(r_prev, 0.0)) * np.sqrt(dt) * z

#         # Poisson trial: число джампов в маленьком интервале ~ Poisson(lambda*dt)
#         n_jumps = rng.poisson(lam=lambda_jump * dt)
#         if n_jumps > 0:
#             # если несколько джампов — суммируем (здесь берем экспоненциальное распределение амплитуд)
#             jumps = rng.exponential(scale=jump_mean, size=n_jumps)
#             dr += jumps.sum()

#         r[t] = max(r_prev + dr, 0.0)
#     return r