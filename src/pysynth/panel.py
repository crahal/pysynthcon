"""Validated balanced panels with explicit treatment timing."""

from dataclasses import dataclass
from numbers import Integral
from typing import Any, Sequence

import numpy as np
import pandas as pd


def _rounded_integer_positions(values):
    """Yield flat indices of integer inputs that would change in binary64."""
    if values.dtype.kind in "iu":
        if values.dtype.itemsize <= 4:
            return
        # Every integer in this closed interval is exactly representable.
        positions = np.flatnonzero((values > 2**53) | (values < -(2**53)))
    elif values.dtype.kind == "O":
        positions = (i for i, value in enumerate(values.flat) if isinstance(value, Integral))
    else:
        return
    for i in positions:
        integer = int(values.flat[i])
        try:
            if integer == float(integer):
                continue
        except OverflowError:
            pass
        yield i


@dataclass(frozen=True)
class Panel:
    """A balanced panel, with time in rows and control units before treated units.

    Prefer :meth:`from_frame` for labelled data. Every treated unit begins
    treatment at ``times[n_pre]``. Missing observations and duplicate labels
    are rejected; imputation and donor eligibility are research decisions.
    """

    y: np.ndarray
    n_control: int
    n_pre: int
    times: pd.Index | None = None
    units: tuple | None = None

    def __post_init__(self):
        raw = np.asanyarray(self.y)
        if np.ma.is_masked(raw) or raw.dtype.kind in "cmM":
            raise ValueError("y must contain observed, real outcomes")
        if raw.dtype.kind == "O" and any(
            isinstance(value, (complex, np.complexfloating, np.datetime64, np.timedelta64))
            for value in raw.flat
        ):
            raise ValueError("y must contain observed, real outcomes")
        original = raw
        if (
            raw.dtype.kind == "f"
            and not isinstance(self.y, np.ndarray)
            and np.any(np.abs(raw) >= 2**53)
        ):
            # Mixed Python rows and pandas columns can promote integers to
            # float while inferring an array dtype. Inspect their source cells.
            original = (
                self.y.to_numpy(dtype=object)
                if isinstance(self.y, pd.DataFrame)
                else np.asarray(self.y, dtype=object)
            )
        if next(_rounded_integer_positions(original), None) is not None:
            raise ValueError(
                "An integer outcome loses precision in float64. Subtract a common integer "
                "baseline using integer arithmetic before constructing the Panel."
            )
        y = np.array(raw, dtype=float, copy=True)
        if y.ndim != 2 or not np.isfinite(y).all():
            raise ValueError("y must be a finite two-dimensional time-by-unit matrix")
        if (
            isinstance(self.n_control, bool)
            or not isinstance(self.n_control, Integral)
            or not 1 <= self.n_control < y.shape[1]
        ):
            raise ValueError("n_control must leave at least one control and one treated unit")
        if not isinstance(self.n_pre, Integral) or not 2 <= self.n_pre < y.shape[0]:
            raise ValueError("n_pre must leave at least two pre-periods and one post-period")
        times = pd.Index(range(y.shape[0])) if self.times is None else pd.Index(self.times)
        if isinstance(self.units, (str, bytes)):
            raise ValueError("units must be a sequence of unit labels, not a single string")
        units = tuple(range(y.shape[1])) if self.units is None else tuple(self.units)
        if len(times) != y.shape[0] or not times.is_unique or times.hasnans:
            raise ValueError("times must be unique, nonmissing, and match the rows of y")
        if not times.is_monotonic_increasing:
            raise ValueError("times must be sorted in increasing order")
        unit_index = pd.Index(units, tupleize_cols=False)
        if len(units) != y.shape[1] or not unit_index.is_unique or unit_index.hasnans:
            raise ValueError("units must be unique, nonmissing, and match the columns of y")
        y.flags.writeable = False
        object.__setattr__(self, "y", y)
        object.__setattr__(self, "times", times.copy(deep=True))
        object.__setattr__(self, "units", units)

    @classmethod
    def from_frame(
        cls,
        frame: pd.DataFrame,
        *,
        unit: str,
        time: str,
        outcome: str,
        treatment_time: Any,
        treated_unit: Any = None,
        treated_units: Sequence | None = None,
        controls: Sequence | None = None,
    ) -> "Panel":
        """Convert long data; ``treatment_time`` is the first affected time.

        Supply exactly one of ``treated_unit`` and ``treated_units``. Explicit
        ``controls`` sets both eligibility and order. Otherwise controls retain
        their first appearance order. Treatment must fall on an observed time.
        """
        if (treated_unit is None) == (treated_units is None):
            raise ValueError("Supply exactly one of treated_unit and treated_units")
        if isinstance(treated_units, (str, bytes)):
            raise ValueError(
                "Use treated_unit for a single string label or pass a list to treated_units"
            )
        if isinstance(controls, (str, bytes)):
            raise ValueError(
                "controls must be a sequence of unit labels; wrap a single label in a list"
            )
        treated = [treated_unit] if treated_units is None else list(treated_units)
        if not treated or len(set(treated)) != len(treated):
            raise ValueError("treated units must be nonempty and unique")
        missing = {unit, time, outcome} - set(frame.columns)
        if missing:
            raise ValueError(f"Missing required columns: {sorted(missing)}")
        if frame[[unit, time]].isna().any().any():
            raise ValueError("Unit and time labels may not be missing")
        donors = (
            [u for u in frame[unit].unique() if u not in treated]
            if controls is None
            else list(controls)
        )
        if not donors or len(set(donors)) != len(donors) or set(donors) & set(treated):
            raise ValueError("Controls must be nonempty, unique, and disjoint from treated units")
        order = donors + treated
        if not set(order) <= set(frame[unit]):
            raise ValueError("A requested unit is absent from the data")
        selected = frame.loc[frame[unit].isin(order), [unit, time, outcome]]
        if selected.duplicated([unit, time]).any():
            raise ValueError("Duplicate unit-time observations")
        wide = selected.pivot(index=time, columns=unit, values=outcome).sort_index()
        if treatment_time not in wide.index:
            raise ValueError("treatment_time must be an observed time (first affected period)")
        return cls(
            wide.reindex(columns=order).to_numpy(),
            len(donors),
            wide.index.get_loc(treatment_time),
            wide.index,
            tuple(order),
        )

    @property
    def control(self) -> np.ndarray:
        """Time-by-donor outcome matrix."""
        return self.y[:, : self.n_control]

    @property
    def treated(self) -> np.ndarray:
        """Equal-weight average outcome of the treated units."""
        values = self.y[:, self.n_control :]
        with np.errstate(over="ignore", invalid="ignore"):
            means = values.mean(axis=1)
        overflow = ~np.isfinite(means)
        if overflow.any():
            rows = values[overflow]
            scale = np.abs(rows).max(axis=1)
            means[overflow] = (rows / scale[:, None]).mean(axis=1) * scale
        return means

    @property
    def n_treated(self) -> int:
        """Number of simultaneously treated units."""
        return self.y.shape[1] - self.n_control

    @property
    def n_post(self) -> int:
        """Number of post-treatment periods."""
        return self.y.shape[0] - self.n_pre

    def to_frame(self) -> pd.DataFrame:
        """Return long data using canonical names ``unit``, ``time``, ``outcome``."""
        return pd.DataFrame(
            {
                "time": self.times.take(np.tile(np.arange(len(self.times)), len(self.units))),
                "unit": pd.Index(self.units, tupleize_cols=False).repeat(len(self.times)),
                "outcome": self.y.T.ravel(),
            }
        )
