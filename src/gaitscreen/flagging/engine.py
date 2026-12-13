"""Combining absolute, trend and quality checks into one flag list.

Both trigger types can fire independently, and both are reported -- a person can
be slow in absolute terms without changing, or can change sharply while still
within population norms. The second is the case a trend tool exists to catch.

A note on the false-alarm rate: six metrics each tested at roughly 1.5 SD gives a
substantial chance that at least one fires in any given session. That is a
deliberate consequence of biasing toward sensitivity, as the brief asks, since a
missed decline is worse than a false alarm. It does mean the flag list should be
read as "look at this", not "something is wrong", and it is why every flag
carries its own plain-language explanation and raw numbers.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from ..config import Config
from ..quality.view import INDETERMINATE, OBLIQUE, SAGITTAL
from ..types import CORE_METRICS, Flag, QualityReport, SessionMetrics
from . import absolute as absolute_module
from . import baseline as baseline_module
from . import trend as trend_module


@dataclass
class FlagResult:
    flags: list[Flag] = field(default_factory=list)
    baselines: dict[str, baseline_module.Baseline] = field(default_factory=dict)
    deviations: dict[str, trend_module.Deviation] = field(default_factory=dict)
    baseline_notes: list[str] = field(default_factory=list)

    @property
    def high(self) -> list[Flag]:
        return [f for f in self.flags if f.severity == "high"]

    @property
    def by_trigger(self) -> dict[str, list[Flag]]:
        out: dict[str, list[Flag]] = {}
        for flag in self.flags:
            out.setdefault(flag.trigger, []).append(flag)
        return out


def _same_view(history: pd.DataFrame, view_kind: str | None) -> pd.DataFrame:
    """Keep only prior sessions filmed from the same camera angle."""
    if view_kind is None or history.empty or "view_kind" not in history:
        return history
    # Sessions stored before view was recorded have no value here. They were
    # all sagittal: the coronal path did not exist, and a coronal clip analysed
    # by the old code produced sagittal metrics. Treating them as sagittal
    # keeps existing histories intact instead of discarding them.
    recorded = history["view_kind"].fillna(SAGITTAL)
    if view_kind == SAGITTAL:
        return history[recorded.isin([SAGITTAL, OBLIQUE, INDETERMINATE])]
    return history[recorded == view_kind]


def _device_key(device, source):
    if device == "wheelchair":
        return "wheelchair"
    # Rows stored before assistive_device_source existed carry the heuristic
    # value "suspected" with no source. That was never a declared device.
    if device == "suspected" or (device and source != "metadata"):
        return "possible"
    return device or "none"


def _same_device(history: pd.DataFrame, device, source) -> pd.DataFrame:
    """Keep only prior walks with same declared device type."""
    if history.empty:
        return history
    current = _device_key(device, source)
    if "assistive_device" not in history:
        return history if current == "none" else history.iloc[0:0]
    devices = history["assistive_device"].fillna("none")
    sources = (history["assistive_device_source"].fillna("metadata")
               if "assistive_device_source" in history
               else pd.Series(["metadata"] * len(history), index=history.index))
    keys = [_device_key(d if d != "none" else None, src)
            for d, src in zip(devices, sources)]
    return history[pd.Series(keys, index=history.index) == current]


def evaluate(
    metrics: SessionMetrics,
    quality: QualityReport,
    history: pd.DataFrame,
    cfg: Config,
    *,
    view_kind: str | None = None,
    measurement_hash: str | None = None,
    assistive_device: str | None = None,
    assistive_device_source: str | None = None,
) -> FlagResult:
    """Run every flagging rule for one session.

    ``history`` must contain only sessions strictly before the one being
    evaluated, otherwise a session enters its own baseline.

    ``view_kind`` restricts the baseline to sessions filmed from the same
    camera angle. A side-on and a towards-camera recording of the same walk on
    the same day do not produce the same cadence, because they measure it by
    different means, so comparing one against a baseline built from the other
    would show a step change with no change in the person -- the same failure
    mode as mixing algorithm versions, and just as indistinguishable from real
    decline.
    """
    result = FlagResult()
    if assistive_device is None:
        assistive_device = quality.assistive_device
        assistive_device_source = quality.assistive_device_source
    device_key = _device_key(assistive_device, assistive_device_source)
    # Device change is a finding. Compare with latest baseline-eligible
    # declared-device walk before filtering history to current device.
    # Only a baseline-eligible walk starts a new device baseline, so only it
    # reports the change. A short walker walk reporting it, then the next
    # short walker walk reporting it again, would repeat the same event
    # until an eligible walk finally lands.
    if quality.baseline_eligible and device_key not in ("possible", "wheelchair") and not history.empty:
        prior = history
        if "baseline_eligible" in prior:
            prior = prior[prior["baseline_eligible"].fillna(1) != 0]
        if "session_date" in prior and not prior.empty:
            prior = prior.sort_values("session_date")
        prior_keys = []
        if "assistive_device" in prior:
            sources = (prior["assistive_device_source"].fillna("metadata")
                       if "assistive_device_source" in prior
                       else ["metadata"] * len(prior))
            prior_keys = [
                _device_key(d if str(d) != "nan" and d != "none" else None, src)
                for d, src in zip(prior["assistive_device"].fillna("none"), sources)]
            prior_keys = [k for k in prior_keys if k not in ("possible", "wheelchair")]
        elif not prior.empty:
            prior_keys = ["none"]
        if prior_keys and prior_keys[-1] != device_key:
            result.flags.append(Flag(
                code="device_changed", metric="assistive_device",
                severity="moderate", trigger="device",
                message=(f"Device changed: {prior_keys[-1]} to {device_key}. "
                         "A new baseline starts for walks with this device."),
                detail={"from": prior_keys[-1], "to": device_key}))
    possible_already_prompted = False
    if device_key == "possible" and not history.empty and "assistive_device" in history:
        prior = history.sort_values("session_date") if "session_date" in history else history
        sources = (prior["assistive_device_source"].fillna("metadata")
                   if "assistive_device_source" in prior
                   else ["metadata"] * len(prior))
        for device_value, source_value in zip(
                prior["assistive_device"].fillna("none"), sources):
            key = _device_key(
                device_value if device_value != "none" else None, source_value)
            if key == "possible":
                possible_already_prompted = True
            elif source_value == "metadata":
                possible_already_prompted = False
    history = _same_device(history, assistive_device, assistive_device_source)
    history = _same_view(history, view_kind)
    if measurement_hash and not history.empty and "measurement_hash" in history:
        history = history[history["measurement_hash"] == measurement_hash]
    # A short walk is reported but never triggers a flag: 2-3 strides give
    # too noisy a speed for an absolute threshold to mean anything.
    if device_key == "none" and quality.baseline_eligible:
        result.flags.extend(absolute_module.evaluate(metrics, cfg))
    elif device_key == "possible" and not possible_already_prompted:
        result.flags.append(Flag(
            code="device_possible", metric="assistive_device",
            severity="info", trigger="device",
            message=("Possible walking-aid use was detected but not confirmed. "
                     "This walk is kept out of baselines until staff confirm it."),
            detail={"device": assistive_device}))
    elif device_key == "wheelchair":
        result.baseline_notes.append(
            "Wheelchair use is not gait; walk reported but not measured "
            "for baseline.")

    for metric in CORE_METRICS if quality.baseline_eligible else []:
        base = baseline_module.compute(history, metric, cfg)
        result.baselines[metric] = base
        value = metrics.value(metric)

        if not base.available:
            continue
        if value is None:
            continue

        deviation = trend_module.assess(value, base, cfg)
        if deviation is None:
            continue
        result.deviations[metric] = deviation
        if not deviation.triggered:
            continue

        hits = trend_module.count_recent_deviations(history, base, cfg)
        confirmed = (hits + 1) >= int(cfg["flagging.trend.confirm_min_hits"])
        result.flags.append(
            trend_module.to_flag(deviation, base, cfg, confirmed=confirmed)
        )

    if quality.low_confidence:
        if getattr(quality, "low_confidence_reason", None) == "visibility_retry":
            message = (
                "This walk was recovered at a lower landmark-visibility "
                "threshold. The numbers below should be treated as "
                "provisional, and this session is excluded from this "
                "person's baseline."
            )
        else:
            message = (
                f"Recording quality scored {quality.score:.2f}, below the "
                "threshold for reliable measurement. The numbers below should "
                "be treated as provisional, and this session is excluded from "
                "this person's baseline."
            )
        result.flags.append(
            Flag(
                code="low_data_quality",
                metric="quality_score",
                severity="moderate",
                trigger="quality",
                message=message,
                detail={"score": quality.score, **{
                    k: v for k, v in quality.components.items()
                }},
            )
        )

    unavailable_baselines = [
        b.unavailable_reason for b in result.baselines.values()
        if not b.available and b.unavailable_reason
    ]
    if unavailable_baselines:
        result.baseline_notes.append(sorted(set(unavailable_baselines))[0])

    order = {"high": 0, "moderate": 1, "info": 2}
    result.flags.sort(key=lambda f: (order.get(f.severity, 2), f.trigger, f.metric))
    return result
