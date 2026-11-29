"""Load a bounded chronological sample, or simulate a repeatable ad auction log."""

import numpy as np
import pandas as pd

AVAZU_COLUMNS = ["hour", "click", "banner_pos", "site_category", "app_category",
                 "device_type", "device_conn_type", "C1", "C14", "C17", "C20"]


def synthetic_impressions(rows, seed):
    rng = np.random.default_rng(seed)
    hour = rng.integers(0, 14 * 24, rows)
    platform = rng.choice(["iOS", "Android", "Web"], rows)
    placement = rng.choice(["feed", "search", "sidebar"], rows)
    topic = rng.choice(["sports", "food", "travel", "gaming"], rows)
    campaign = rng.integers(0, 24, rows)
    # The simulation contains interactions and a small shift late in the run.
    campaign_effect = rng.normal(0, 0.35, 24)
    log_odds = (-2.65 + .65 * (placement == "search") + .38 * (topic == "sports")
                - .21 * (platform == "Web") + campaign_effect[campaign]
                + .95 * ((platform == "Android") & (placement == "feed"))
                + .80 * ((hour % 24 >= 18) & (topic == "gaming"))
                - .25 * (hour >= 11 * 24))
    probability = 1 / (1 + np.exp(-log_odds))
    return pd.DataFrame({
        "timestamp": pd.Timestamp("2025-01-01", tz="UTC") + pd.to_timedelta(hour, unit="h"),
        "platform": platform, "placement": placement, "topic": topic,
        "campaign": campaign.astype(str), "click": rng.binomial(1, probability),
    })


def avazu_impressions(path, per_day, seed):
    """Read the official labeled file in chunks and bound memory by daily sample size."""
    rng = np.random.default_rng(seed)
    daily_samples = {}
    reader = pd.read_csv(path, usecols=AVAZU_COLUMNS, dtype={"hour": str},
                         chunksize=200_000)
    for chunk in reader:
        day = chunk["hour"].str[:6]
        chunk = chunk.assign(priority=rng.random(len(chunk)))
        for key, frame in chunk.groupby(day):
            candidates = frame.nsmallest(per_day, "priority")
            if key in daily_samples:
                candidates = pd.concat([daily_samples[key], candidates], ignore_index=True)
            daily_samples[key] = candidates.nsmallest(per_day, "priority").copy()
    if not daily_samples:
        raise ValueError("The input file contains no impressions.")
    sampled = pd.concat(daily_samples.values(), ignore_index=True)
    sampled["timestamp"] = pd.to_datetime(sampled.pop("hour"), format="%y%m%d%H", utc=True)
    return sampled.drop(columns="priority")
