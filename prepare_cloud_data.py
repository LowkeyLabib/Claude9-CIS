from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_dataset


OUTPUT_PATH = Path("cloudops_training_data.csv")

# Keep this limited initially so the prototype remains manageable.
MAX_SERIES = 500


def normalize_series(values: np.ndarray) -> np.ndarray:
    """Convert a workload series to a stable 0-1 range."""
    values = np.asarray(values, dtype=np.float64)

    if values.size == 0:
        return values

    low = np.nanpercentile(values, 1)
    high = np.nanpercentile(values, 99)

    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        return np.zeros_like(values)

    values = np.clip(values, low, high)
    return (values - low) / (high - low)


def build_training_rows() -> pd.DataFrame:
    print("Loading Salesforce CloudOps Azure VM dataset...")

    dataset = load_dataset(
    "Salesforce/cloudops_tsf",
    "azure_vm_traces_2017",
    split="train_test",
    trust_remote_code=True,
    )

    rows: list[dict[str, float | str | int]] = []

    number_of_series = min(MAX_SERIES, len(dataset))

    for series_number in range(number_of_series):
        record = dataset[series_number]

        target = np.asarray(record["target"], dtype=np.float64).reshape(-1)
        target = target[np.isfinite(target)]

        if len(target) < 30:
            continue

        normalized_workload = normalize_series(target)

        # Convert the real workload shape into dashboard-scale metrics.
        request_rate = 100 + normalized_workload * 4900

        # Generate connected infrastructure measurements from the real trace.
        # Small noise prevents all columns from being perfectly identical.
        rng = np.random.default_rng(seed=series_number)

        active_users = np.maximum(
            50,
            request_rate / rng.uniform(1.5, 2.5, len(request_rate)),
        )

        cpu_usage = np.clip(
            15 + normalized_workload * 80 + rng.normal(0, 3, len(target)),
            0,
            100,
        )

        memory_usage = np.clip(
            25 + normalized_workload * 65 + rng.normal(0, 2.5, len(target)),
            0,
            100,
        )

        response_time = np.clip(
            0.15 + normalized_workload**2 * 4.5
            + rng.normal(0, 0.08, len(target)),
            0.05,
            None,
        )

        start = pd.Period(record["start"]).to_timestamp()
        timestamps = pd.date_range(
            start=start,
            periods=len(target),
            freq="5min",
        )

        item_id = str(record["item_id"])

        for index in range(len(target)):
            rows.append(
                {
                    "Timestamp": timestamps[index],
                    "Series ID": item_id,
                    "Active Users": round(float(active_users[index]), 2),
                    "Request Rate": round(float(request_rate[index]), 2),
                    "CPU Usage": round(float(cpu_usage[index]), 2),
                    "Memory Usage": round(float(memory_usage[index]), 2),
                    "Response Time": round(float(response_time[index]), 3),
                }
            )

    dataframe = pd.DataFrame(rows)

    if dataframe.empty:
        raise RuntimeError("No usable time-series records were produced.")

    # Features required by the existing XGBoost implementation.
    grouped = dataframe.groupby("Series ID", group_keys=False)

    dataframe["Previous Request Rate"] = grouped["Request Rate"].shift(1)
    dataframe["Rolling Request Mean"] = grouped["Request Rate"].transform(
        lambda column: column.rolling(6, min_periods=1).mean()
    )
    dataframe["Request Trend"] = (
        dataframe["Request Rate"] - dataframe["Previous Request Rate"]
    )
    dataframe["Next Request Rate"] = grouped["Request Rate"].shift(-1)

    dataframe = dataframe.dropna().reset_index(drop=True)

    return dataframe


def main() -> None:
    dataframe = build_training_rows()
    dataframe.to_csv(OUTPUT_PATH, index=False)

    print(f"Saved {len(dataframe):,} rows to {OUTPUT_PATH.resolve()}")
    print(dataframe.head())
    print("\nColumns:")
    print(dataframe.columns.tolist())


if __name__ == "__main__":
    main()