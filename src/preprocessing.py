import pandas as pd
import numpy as np

def load_usd_rates(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df['Date'] = pd.to_datetime(df['Date'])
    df['rate'] = df['13 WEEKS COUPON EQUIVALENT'].astype(float) / 100.0
    df = df[['Date', 'rate']].set_index('Date').sort_index()
    return df


def load_rub_rates(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, sep=';')
    df = df.apply(lambda col: col.str.replace(",", ".", regex=False) if col.dtype == object else col)
    df['Дата'] = df['Дата'].astype(str).str.strip()
    df['Дата'] = pd.to_datetime(df['Дата'], format='%m.%Y', errors='coerce')
    df['rate'] = df['Ключевая_ставка_цб_РФ'].astype(float) / 100.0
    df = df[['Дата', 'rate']].rename(columns={'Дата': 'Date'}).set_index('Date').sort_index()
    return df

def load_exchange_rate(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=['Date'])
    df = df.set_index('Date').sort_index()
    df = df.rename(columns={'Close': 'rate'})
    df[df["rate"] == df["rate"].min()] = df["rate"].mean()
    df = df[['rate']]
    return df
