import pandas as pd
from cir import *
from correlation import generate_correlated_normals
from gbm import simulate_gbm

def total_simulation(
        corr_matrix,
        k_usd, theta_usd, sigma_usd, r0_usd,
        k_rub, theta_rub, sigma_rub, r0_rub,
        S0_fx, mu_fx, sigma_fx, dt,
        N, T=1
        ):

    Z = generate_correlated_normals(N, corr_matrix)

    usd_sim = simulate_cir(k_usd, theta_usd, sigma_usd, r0_usd, T, N, dt, Z[:,0])
    rub_sim = simulate_cir(k_rub, theta_rub, sigma_rub, r0_rub, T, N, dt, Z[:,1])
    fx_sim = simulate_gbm(S0_fx, mu_fx, sigma_fx, dt, N, Z[:, 2])

    simulated_df_usd = pd.DataFrame(usd_sim * 100, index=pd.date_range(start='2021-12-10', periods=N+1))
    simulated_df_rub = pd.DataFrame(rub_sim * 100, index=pd.date_range(start='2021-12-10', periods=N+1))
    df_simulated_fx = pd.DataFrame(fx_sim, index=pd.date_range(start='2021-12-10', periods=N+1))

    return (
        pd.concat(
            [
                simulated_df_rub.rename(columns = {0:'RUB_rate'}),
                simulated_df_usd.rename(columns = {0:'USD_rate'}),
                df_simulated_fx.rename(columns = {0:'USD_RUB_fx'})
            ],
            axis = 1
        )
    )