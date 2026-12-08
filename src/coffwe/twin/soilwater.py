"""Soil water per block: an ensemble Kalman filter around the simulator's own bucket model.

What the twin can't see: how much water is really in each block's root zone. What it
can see: the estate mast's weather (rain, temperature, humidity, sunshine, pressure) and
one soil-moisture probe per block -- a probe that has its own calibration bias (+-0.02
m3/m3 at install, comparable to a week of drying), drifts, and now and then sticks or
spikes.

The filter keeps N "possible estates" (ensemble members). Every hour:

  predict   each member runs the bucket model (soil.SoilModel -- the simulator's code)
            on the *measured* weather, with its own small errors: rain x lognormal
            (gauge error, rain varying across the estate) and a little unexplained
            water gain or loss (irrigation nobody recorded, model error)
  update    a probe reading z = theta + bias + noise pulls every member toward it, in
            proportion to how far apart the members are (the physics' uncertainty)
            versus the probe's noise -- the Kalman gain, estimated from the ensemble

Each member carries the probe's bias as well as the soil water: the state per block is
(soil water mm, probe bias). The two only separate through the physics -- after heavy
rain a block drains to field capacity, a level the model knows, so a probe that reads
0.03 high *there* is biased. In a long dry spell the bias stays uncertain, and the
twin's +- says so.

Readings flagged by ingestion, or more than GATE sigma from what the ensemble expected
(a spike, a stuck probe), aren't used -- they're counted as rejected (M5 diagnoses
them). Blocks whose probe is silent just predict: their +- widens hour by hour.

The ensemble mean is the twin's estimate and the ensemble spread its uncertainty.
"""

from dataclasses import dataclass, field

import numpy as np

from coffwe.estate_data import BLOCKS
from coffwe.sim.soil import SoilModel

N_MEMBERS = 50
RAIN_LOG_SD = 0.2  # per member and block, every hour
UNEXPLAINED_MM_SD = 0.25  # per hour: unrecorded irrigation, model error
BIAS_PRIOR_SD = 0.02  # m3/m3: the probes' calibration at install (devices.MODELS)
BIAS_DRIFT_SD_PER_H = 0.0003  # faster than the probes' real drift: room for model error
PROBE_NOISE_SD = 0.008  # per reading (0.006) + how well one probe stands for a block
PROBE_RESOLUTION = 0.001
GATE = 4.0  # reject readings this many sigma from the forecast
INFLATION = 1.0  # (process noise keeps the spread alive; inflating the bias blew it up)
STEP_SIGMA, STEP_HOURS = 2.5, 3  # this far off, this many hours running: something happened
NB = len(BLOCKS)


@dataclass
class SoilWaterFilter:
    seed: int = 7
    n: int = N_MEMBERS
    rng: np.random.Generator = field(init=False)
    model: SoilModel = field(init=False)
    bias: np.ndarray = field(init=False)  # (n, NB) m3/m3
    stats: dict = field(default_factory=lambda: {"used": 0, "rejected": 0, "flagged": 0})
    last: dict = field(default_factory=dict)  # this hour's innovations etc. (for M4d)
    streak: dict = field(default_factory=dict)  # block -> recent normalised innovations
    events: list = field(default_factory=list)  # inferred water gains/losses (for M4d)

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)
        self.model = SoilModel(BLOCKS * self.n)  # member m, block b -> index m * NB + b
        m = self.model
        # Prior: anywhere between dry and wet (the twin doesn't know the history yet)
        u = self.rng.uniform(0.15, 0.95, m.soil.shape)
        m.soil = m.s_wp + u * (m.s_fc - m.s_wp)
        self.bias = self.rng.normal(0, BIAS_PRIOR_SD, (self.n, NB))

    # --- views ------------------------------------------------------------------------

    def _grid(self, a: np.ndarray) -> np.ndarray:
        return a.reshape(self.n, NB)

    def theta(self) -> np.ndarray:
        """(n, NB) volumetric soil water, m3/m3, every member."""
        return self._grid(self.model.soil / self.model.depth_mm)

    def estimate(self) -> dict[str, dict]:
        th, m = self.theta(), self.model
        fc = self._grid(m.s_fc)[0] / self._grid(m.depth_mm)[0]
        wp = self._grid(m.s_wp)[0] / self._grid(m.depth_mm)[0]
        avail = (th - wp) / (fc - wp)
        out = {}
        for i, b in enumerate(BLOCKS):
            out[b.code] = {
                "soil_moisture": (float(th[:, i].mean()), float(th[:, i].std())),
                "available_water": (float(avail[:, i].mean()), float(avail[:, i].std())),
                "probe_bias": (float(self.bias[:, i].mean()), float(self.bias[:, i].std())),
            }
        return out

    def reset_bias(self, block: str) -> None:
        """A probe was recalibrated or replaced: its old bias is gone; learn it afresh."""
        i = [b.code for b in BLOCKS].index(block)
        self.bias[:, i] = self.rng.normal(0, BIAS_PRIOR_SD, self.n)

    # --- predict ------------------------------------------------------------------------

    def predict(self, wx: dict) -> None:
        """One hour of the bucket model in every member, from the measured weather."""
        m = self.model
        k = self.n * NB
        rain = wx["rainfall"] * np.exp(self.rng.normal(0, RAIN_LOG_SD, k) - RAIN_LOG_SD**2 / 2)
        # (rain goes in through the per-block 'irrigation' input so each member gets its own)
        m.step(
            rain=0.0,
            air_temp=wx["air_temperature"],
            rh=wx["relative_humidity"],
            solar=wx["solar_radiation"],
            pressure=wx["barometric_pressure"],
            irrigation=rain,
        )
        m.soil = np.clip(m.soil + self.rng.normal(0, UNEXPLAINED_MM_SD, k), 0, m.s_sat)
        self.bias = self.bias + self.rng.normal(0, BIAS_DRIFT_SD_PER_H, self.bias.shape)

    # --- update -------------------------------------------------------------------------

    def update(self, readings: dict[str, list[float]], when=None) -> None:
        """Assimilate this hour's probe readings: {block code: [values]}.

        A probe that stays STEP_SIGMA off for STEP_HOURS running isn't noise: water
        arrived (or left) that the physics wasn't told about -- irrigation, rain the gauge
        missed. The twin moves every member by the gap, logs an inferred event, and
        carries on (reconciliation, M4d, checks the events against orders and records)."""
        m = self.model
        soil = self._grid(m.soil).copy()
        depth = self._grid(m.depth_mm)[0]
        self.last = {}
        for i, b in enumerate(BLOCKS):
            values = readings.get(b.code)
            if not values:
                continue
            z = float(np.mean(values))
            r = PROBE_NOISE_SD**2 / len(values) + PROBE_RESOLUTION**2 / 12
            x = np.stack([soil[:, i], self.bias[:, i]])  # (2, n)
            mean = x.mean(axis=1, keepdims=True)
            x = mean + INFLATION * (x - mean)
            hx = x[0] / depth[i] + x[1]  # what each member expects the probe to read
            innov = z - hx.mean()
            s = hx.var(ddof=1) + r
            run = self.streak.setdefault(b.code, [])
            run.append(innov / np.sqrt(s))
            del run[:-STEP_HOURS]
            if len(run) == STEP_HOURS and (min(run) > STEP_SIGMA or max(run) < -STEP_SIGMA):
                mm = innov * depth[i]  # the water the probe says arrived (or left)
                x[0] = x[0] + mm + self.rng.normal(0, 0.2 * abs(mm), self.n)
                x[0] = np.clip(x[0], 0, self._grid(m.s_sat)[0, i])
                self.events.append(
                    {
                        "at": when,
                        "block": b.code,
                        "mm": round(float(mm), 1),
                        "kind": "water gain" if mm > 0 else "water loss",
                    }
                )
                self.stats["flagged"] += 1
                run.clear()
                hx = x[0] / depth[i] + x[1]
                innov = z - hx.mean()
                s = hx.var(ddof=1) + r
            self.last[b.code] = {
                "z": z,
                "expected": float(hx.mean()),
                "sd": float(np.sqrt(s)),
                "innovation": innov,
            }
            if abs(innov) > GATE * np.sqrt(s):
                self.stats["rejected"] += 1
                self.last[b.code]["rejected"] = True
                continue
            cov = ((x - x.mean(axis=1, keepdims=True)) @ (hx - hx.mean())) / (self.n - 1)
            gain = cov / s  # (2,)
            perturbed = z + self.rng.normal(0, np.sqrt(r), self.n)  # stochastic EnKF
            x = x + np.outer(gain, perturbed - hx)
            soil[:, i] = np.clip(x[0], 0, self._grid(m.s_sat)[0, i])
            self.bias[:, i] = x[1]
            self.stats["used"] += 1
        m.soil = soil.reshape(-1)
