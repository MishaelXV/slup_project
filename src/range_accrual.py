from datetime import datetime
from total_simulation import total_simulation
import pandas as pd
import numpy as np


class RangeAccrual():

    def __init__(self, parameters): 
        self.parameters = parameters.copy()
        self.len_param = len(parameters)
    
    
    def get_fair_price(self, h_bound, l_bound, value, end_date, n_simulations=100, start_date='2021-12-10'):

        start_date = datetime.strptime(start_date, '%Y-%m-%d')
        end_date = datetime.strptime(end_date, '%Y-%m-%d')

        N = (end_date - start_date).days

        if len(self.parameters) == self.len_param:
            self.parameters.append(N)
        else:
            self.parameters[-1] = N
        
        # simulations
        df_simulations = pd.DataFrame()
        
        fx_cols = []
        r_cols = []
        
        for i in range(n_simulations):     
            df = total_simulation(*self.parameters)
            
            df_simulations[f"USD_RUB_fx{i+1}"] = df["USD_RUB_fx"]
            df_simulations[f"USD_rate{i+1}"] = df["USD_rate"]
            df_simulations.index = df.index
            
            fx_cols.append(f"USD_RUB_fx{i+1}")
            r_cols.append(f"USD_rate{i+1}")
            
        df_simulations_within_range = df_simulations[
            (df_simulations.index >= start_date) & (df_simulations.index <= end_date)]
        
        # payoff approximation
        
        current_day = start_date
        num_payoff_days = [0 for i in range(n_simulations)]

        discounting_array = 1 + df_simulations_within_range[r_cols].loc[current_day]

        while current_day < end_date:
            simulated_fx = df_simulations_within_range[fx_cols].loc[current_day]
            if not l_bound:
                day_results = (simulated_fx < h_bound).astype(int)
            elif not h_bound:
                day_results = (simulated_fx > l_bound).astype(int)
            else:
                day_results = ((simulated_fx > l_bound) * (simulated_fx < h_bound)).astype(int)
            num_payoff_days += day_results
            current_day += pd.Timedelta(days=1)
        
        payoff_share = num_payoff_days / N
        payoffs = value * payoff_share
        # дисконтируем справедливую стоимость по текущей мгновенной процентной ставке (USD)
        discounted_payoffs = payoffs.values / (discounting_array.values * (N / 365)) 
        
        average_discounted_payoff = np.mean(discounted_payoffs)
        payoff_variance = np.var(discounted_payoffs)
        
        # print(f"PV of payoff average- {average_discounted_payoff}", f"Standard deviation of payoffs - {payoff_variance ** 0.5}", sep='\n')
        return average_discounted_payoff, payoff_variance
