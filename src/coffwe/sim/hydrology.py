"""Streams and the reservoir: where the estate's runoff and drainage go.

Two linear reservoirs turn each hour's water surplus into stream flow:

    quick flow:  runoff   -> store Sq, releases kq * Sq per hour  (storm peaks, hours)
    base flow:   drainage -> store Sb, releases kb * Sb per hour  (dry-season trickle, weeks)

Flow (L/s) = specific discharge (mm/h) x catchment area (m2) / 3600. Each stream's
catchment includes the reserve forest above the estate, so it's larger than the blocks.

The Stream 1 check-dam reservoir fills from Stream 1, loses water to irrigation
withdrawals and seepage, and spills when full. Its water level (what the RES-01 gauge
reads) rises with volume less than linearly, like a bowl-shaped pond.
"""

import numpy as np
import pandas as pd

from coffwe.estate_data import BLOCKS

ACRE_M2 = 4046.86
STREAM1_CATCHMENT_HA = 100.0
STREAM2_CATCHMENT_HA = 150.0
QUICK_K_PER_H = 0.15
BASE_K_PER_H = 1 / (30 * 24)  # baseflow recedes over ~a month
DRY_SEASON_BASEFLOW_MM_H = 0.01  # ~4 L/s from Stream 2's catchment in January
RESERVOIR_CAPACITY_M3 = 12_000.0
RESERVOIR_MAX_DEPTH_M = 5.0
RESERVOIR_SEEPAGE_PER_H = 0.0002
RESERVOIR_INITIAL_FRACTION = 0.7  # 1 Jan: still fairly full after the monsoon


class WaterModel:
    """The streams and the reservoir, one hour at a time (state: two stores + volume)."""

    def __init__(self) -> None:
        self.quick = 0.0
        # The run starts in the dry season, but the streams still carry last monsoon's
        # groundwater: start the baseflow store at a typical January trickle.
        self.base = DRY_SEASON_BASEFLOW_MM_H / BASE_K_PER_H
        self.volume = RESERVOIR_INITIAL_FRACTION * RESERVOIR_CAPACITY_M3
        self.area = np.array([float(b.area_acres - b.buffer_acres) * ACRE_M2 for b in BLOCKS])

    def step(self, runoff_mm: float, drainage_mm: float, withdrawal_m3: float) -> dict:
        self.quick += runoff_mm
        q = QUICK_K_PER_H * self.quick
        self.quick -= q
        self.base += drainage_mm
        b = BASE_K_PER_H * self.base
        self.base -= b
        specific = q + b  # mm/h over the catchment
        stream1 = specific * STREAM1_CATCHMENT_HA * 10_000 / 3600
        stream2 = specific * STREAM2_CATCHMENT_HA * 10_000 / 3600
        v = self.volume + stream1 * 3.6 - withdrawal_m3 - RESERVOIR_SEEPAGE_PER_H * self.volume
        spill = shortfall = 0.0
        if v < 0:  # irrigation asked for more than was stored
            shortfall, v = -v, 0.0
        if v > RESERVOIR_CAPACITY_M3:
            spill, v = v - RESERVOIR_CAPACITY_M3, RESERVOIR_CAPACITY_M3
        self.volume = v
        return {
            "stream1_flow_ls": stream1,
            "stream2_flow_ls": stream2,  # what the STR2-01 gauge measures
            "reservoir_volume_m3": v,
            "reservoir_level_m": RESERVOIR_MAX_DEPTH_M * (v / RESERVOIR_CAPACITY_M3) ** 0.6,
            "irrigation_withdrawal_m3": withdrawal_m3,
            "spill_m3": spill,
            "shortfall_m3": shortfall,
        }

    def step_blocks(self, hour: dict[str, np.ndarray]) -> dict:
        """One hour from the soil model's per-block output."""
        return self.step(
            float(np.mean(hour["runoff_mm"])),
            float(np.mean(hour["drainage_mm"])),
            float(np.sum(hour["irrigation_mm"] / 1000 * self.area)),
        )


def water_frame(rows: list[dict], index: pd.Index) -> pd.DataFrame:
    return pd.DataFrame(rows, index=pd.Index(index, name="ts")).round(4)
