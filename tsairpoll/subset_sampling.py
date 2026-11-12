"""Deterministic, row-preserving subset selection for COCAL experiments.

Input data and timestamps must have the same original row order.
Selection operates before the train/test split. No model is fitted here.
"""

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class SubsetSpec:
    experiment_id: str
    kind: str  # 'all', 'months', 'low', 'high'
    feature: Optional[str] = None
    threshold: Optional[float] = None
    months: Optional[Sequence[int]] = None
    n_samples: Optional[int] = None
    fixed_seed: Optional[int] = None


def prepare_site(data: pd.DataFrame, timestamps: pd.DataFrame) -> pd.DataFrame:
    """Attach timestamps and stable original positions without mutating inputs."""
    if len(data) != len(timestamps):
        raise ValueError('Data and timestamps have different row counts.')
    if 'timestamp' not in timestamps.columns:
        raise ValueError("Timestamp file must contain a 'timestamp' column.")
    if 'source_row_id' in data.columns or 'timestamp' in data.columns:
        raise ValueError('Reserved column already exists in the data.')
    out = data.copy().reset_index(drop=True)
    out.insert(0, 'source_row_id', np.arange(len(out), dtype=int))
    out.insert(1, 'timestamp', pd.to_datetime(
        timestamps['timestamp'].to_numpy(), errors='raise'
    ))
    if out['timestamp'].isna().any():
        raise ValueError('Missing timestamps are not allowed.')
    return out


def selection_mask(frame: pd.DataFrame, spec: SubsetSpec) -> pd.Series:
    """Return a Boolean mask aligned with the original data rows."""
    if spec.kind == 'all':
        return pd.Series(True, index=frame.index)
    if spec.kind == 'months':
        if not spec.months or any(m not in range(1, 13) for m in spec.months):
            raise ValueError('Provide valid month numbers from 1 to 12.')
        return frame['timestamp'].dt.month.isin(spec.months)
    if spec.kind in ('low', 'high'):
        if spec.feature not in frame.columns or spec.threshold is None:
            raise ValueError('A valid feature and numeric threshold are required.')
        values = pd.to_numeric(frame[spec.feature], errors='raise')
        if values.isna().any():
            raise ValueError(f'Missing values in {spec.feature}.')
        return values.le(spec.threshold) if spec.kind == 'low' else values.gt(spec.threshold)
    raise ValueError(f'Unknown subset kind: {spec.kind}')

    
def select_subset(frame: pd.DataFrame, spec: SubsetSpec, seed=None):
    """Select observations before the 70/30 split."""
    if spec.kind == 'random':
        if spec.n_samples is None or not 0 < spec.n_samples <= len(frame):
            raise ValueError('Invalid random subset size.')
        sampling_seed = (
            spec.fixed_seed if spec.fixed_seed is not None else seed
        )
        if sampling_seed is None:
            raise ValueError('Random subset requires a seed.')
        selected = frame.sample(
            n=spec.n_samples,
            random_state=int(sampling_seed),
            replace=False
        ).sort_index().copy()
        excluded = frame.drop(index=selected.index).copy()
    else:
        mask = selection_mask(frame, spec)
        selected = frame.loc[mask].copy()
        excluded = frame.loc[~mask].copy()
    if len(selected) + len(excluded) != len(frame):
        raise AssertionError('Partition does not cover the full dataset.')
    if selected.empty:
        raise ValueError(f'No observations selected for {spec.experiment_id}.')
    return selected, excluded 


def split_selected(selected: pd.DataFrame, seed: int, test_size: float = 0.30):
    """Reproducible split after selection; original row IDs remain available."""
    if len(selected) < 2:
        raise ValueError('At least two selected observations are required.')
    train, test = train_test_split(
        selected, test_size=test_size, random_state=int(seed), shuffle=True
    )
    if set(train.source_row_id) & set(test.source_row_id):
        raise AssertionError('Train/test overlap detected.')
    return train.copy(), test.copy()


EXPERIMENTS = {
    'full': SubsetSpec('full', 'all'),
    # Temporal subsets
    'warm_months': SubsetSpec(
        'warm_months', 'months', months=(5, 6, 7, 8, 9)
    ),

    'cold_months': SubsetSpec(
        'cold_months', 'months', months=(11, 12, 1, 2, 3)
    ),

    # PM10 concentration subsets
    'pm10_low': SubsetSpec(
        'pm10_low', 'low',
        feature='PM10_MEAN', threshold=6.04
    ),

    'pm10_high': SubsetSpec(
        'pm10_high', 'high',
        feature='PM10_MEAN', threshold=10.20
    ),

    # Dew point subsets
    'dew_point_low': SubsetSpec(
        'dew_point_low', 'low',
        feature='dew_point', threshold=9.05
    ),

    'dew_point_high': SubsetSpec(
        'dew_point_high', 'high',
        feature='dew_point', threshold=15.50
    ),
    
    #Random sampling: different sample for each run
    'random_500_variable': SubsetSpec(
        'random_500_variable',
        'random',
        n_samples=500
    ),

    # Random sampling: same sample for all runs
    'random_500_fixed': SubsetSpec(
        'random_500_fixed',
        'random',
        n_samples=500,
        fixed_seed=83811
    )
} 
