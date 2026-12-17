"""Create a SYNTHETIC electronics test dataset at data/test_data.csv."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def make_data(n=1500, seed=42):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "voltage_v": rng.normal(5.0, 0.15, n),
        "current_ma": rng.normal(120, 12, n),
        "temperature_c": rng.normal(45, 6, n),
        "response_time_ms": rng.gamma(4, 5, n),
        "noise_db": rng.normal(30, 4, n),
    })
    # Failure risk rises with voltage drift, high temperature, slow response and noise
    risk = (2.5 * np.abs(df.voltage_v - 5.0) / 0.15
            + 0.08 * (df.temperature_c - 45)
            + 0.04 * (df.response_time_ms - 20)
            + 0.05 * (df.noise_db - 30))
    prob_fail = 1 / (1 + np.exp(-(risk - 3.2)))
    df["result"] = np.where(rng.random(n) < prob_fail, "FAIL", "PASS")
    for col in ["temperature_c", "noise_db", "current_ma"]:      # ~3% missing values
        df.loc[rng.random(n) < 0.03, col] = np.nan
    return df.round(3)


if __name__ == "__main__":
    df = make_data()
    (ROOT / "data").mkdir(exist_ok=True)
    df.to_csv(ROOT / "data" / "test_data.csv", index=False)
    print("Saved data/test_data.csv", df.shape, "| FAIL rate:", round((df.result == "FAIL").mean(), 3))
