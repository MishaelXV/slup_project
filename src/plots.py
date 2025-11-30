import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def plot_series_continuation(real: pd.Series, sim: np.ndarray, title: str) -> None:
    sim = np.asarray(sim)
    last = real.index.max()

    sim_dates = pd.bdate_range(
        start=last + pd.Timedelta(days=1),
        periods=len(sim)
    )

    plt.figure(figsize=(18,5))
    plt.plot(real.index, real.values, label='История')
    plt.plot(sim_dates, sim, label='Симуляция')
    if title == 'RUB/USD GBM model':
        plt.ylabel('Курс USD/RUB')
    else:
        plt.ylabel('Процентная ставка, %')
    plt.xlabel('Год')
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.show()


def plot_multiple_simulations(real: pd.Series, sim_list: list[np.ndarray], title: str, alpha: float = 0.1) -> None:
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
    
    if title == 'USD/RUB - Множественные симуляции':
        plt.ylabel('Курс USD/RUB')
    else:
        plt.ylabel('Процентная ставка, %')

    plt.xlabel('Год')
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.show()
