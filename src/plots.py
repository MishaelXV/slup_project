import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def plot_series_continuation(real, sim, title):
    sim = np.asarray(sim)
    last = real.index.max()

    sim_dates = pd.bdate_range(
        start=last + pd.Timedelta(days=1),
        periods=len(sim)
    )

    plt.figure(figsize=(18,5))
    plt.plot(real.index, real.values, label='История')
    plt.plot(sim_dates, sim, label='Симуляция')
    plt.ylabel('Процентная ставка, %')
    plt.xlabel('Год')
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.show()


def plot_multiple_simulations(real, sim_list, title, alpha=0.1):
    plt.figure(figsize=(18, 5))
    
    # Исторические данные
    plt.plot(real.index, real.values, 'b-', linewidth=2, label='История')
    
    # Симуляции
    last = real.index.max()
    sim_dates = pd.bdate_range(
        start=last + pd.Timedelta(days=1),
        periods=len(sim_list[0])
    )
    
    for i, sim in enumerate(sim_list):
        plt.plot(sim_dates, sim, 'r-', alpha=alpha, linewidth=0.5)
    
    # Средняя симуляция
    mean_sim = np.mean(sim_list, axis=0)
    plt.plot(sim_dates, mean_sim, 'g--', linewidth=2, label='Средняя симуляция')
    
    plt.ylabel('Процентная ставка, %')
    plt.xlabel('Год')
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.show()
