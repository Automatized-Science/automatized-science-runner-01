"""Deterministic discrete-time TCP bottleneck link simulator.

Models 1 candidate flow competing against 2 standard TCP CUBIC flows over a
shared bottleneck link with configurable bandwidth, base RTT, stochastic packet
loss, and queue management discipline (droptail, fq_codel, pie).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Protocol

PACKET_SIZE_BITS = 12_000.0  # 1500 bytes
DT_SEC = 0.05  # 50 ms simulation tick
HARD_JAIN_MIN = 0.90
HARD_P99_DELAY_MAX_MS = 120.0


class CongestionController(Protocol):
    def on_ack(
        self,
        cwnd: float,
        rtt_ms: float,
        min_rtt_ms: float,
        queue_delay_ms: float,
        delivered_pkts: float,
    ) -> float: ...

    def on_loss(
        self,
        cwnd: float,
        rtt_ms: float,
        min_rtt_ms: float,
        queue_delay_ms: float,
        is_timeout: bool,
    ) -> float: ...


class CubicReferenceController:
    """Reference TCP CUBIC-like congestion controller (used as baseline and competing flows)."""

    def on_ack(
        self,
        cwnd: float,
        rtt_ms: float,
        min_rtt_ms: float,
        queue_delay_ms: float,
        delivered_pkts: float,
    ) -> float:
        # Gentle additive increase scaled by delivered packets, with delay moderation
        inc = max(0.25, delivered_pkts / max(cwnd, 2.0))
        if queue_delay_ms > 45.0:
            inc *= 0.4
        return min(2000.0, max(2.0, cwnd + inc))

    def on_loss(
        self,
        cwnd: float,
        rtt_ms: float,
        min_rtt_ms: float,
        queue_delay_ms: float,
        is_timeout: bool,
    ) -> float:
        factor = 0.5 if is_timeout else 0.7
        return max(2.0, cwnd * factor)


@dataclass
class ScenarioResult:
    name: str
    passed: bool
    candidate_goodput_mbps: float
    jain_fairness: float
    p99_queue_delay_ms: float
    failure_reasons: List[str]
    fairness_timeline: List[Dict[str, float]]
    goodput_timeline: List[Dict[str, float]]


def _jain_index(values: List[float]) -> float:
    total = sum(values)
    sq_sum = sum(v * v for v in values)
    if sq_sum <= 1e-12:
        return 1.0
    return (total * total) / (len(values) * sq_sum)


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(math.ceil((pct / 100.0) * len(ordered))) - 1)
    return ordered[max(0, idx)]


def run_scenario(
    candidate_ctrl: CongestionController,
    params: Dict[str, Any],
    duration_seconds: float = 20.0,
    seed: int = 42,
    name: str = "scenario",
) -> ScenarioResult:
    """Run a deterministic 3-flow simulation (1 candidate + 2 competing CUBIC flows)."""
    rng = random.Random(seed)

    bw_mbps = float(params["bottleneck_bw_mbps"])
    base_rtt_ms = float(params["base_rtt_ms"])
    random_loss = float(params["random_loss_rate"])
    queue_type = str(params["queue_type"])

    link_cap_pkts_per_sec = (bw_mbps * 1_000_000.0) / PACKET_SIZE_BITS
    link_cap_per_tick = link_cap_pkts_per_sec * DT_SEC

    # Queue buffer sizing depends on queue discipline
    bdp_pkts = max(10.0, link_cap_pkts_per_sec * (base_rtt_ms / 1000.0))
    if queue_type == "droptail":
        max_queue_pkts = max(30.0, bdp_pkts * 0.65)
    elif queue_type == "fq_codel":
        max_queue_pkts = max(20.0, bdp_pkts * 0.35)
    else:  # pie
        max_queue_pkts = max(25.0, bdp_pkts * 0.45)

    controllers: List[CongestionController] = [
        candidate_ctrl,
        CubicReferenceController(),
        CubicReferenceController(),
    ]
    cwnds = [10.0, 10.0, 10.0]
    queue_pkts = 0.0

    steps = max(1, int(duration_seconds / DT_SEC))
    warmup_steps = int(steps * 0.2)

    delivered_totals = [0.0, 0.0, 0.0]
    queue_delays_ms: List[float] = []
    fairness_timeline: List[Dict[str, float]] = []
    goodput_timeline: List[Dict[str, float]] = []

    sample_interval = max(1, steps // 10)

    for step in range(1, steps + 1):
        queue_delay_ms = (queue_pkts / max(link_cap_pkts_per_sec, 1e-6)) * 1000.0
        rtt_ms = base_rtt_ms + queue_delay_ms

        # Packets injected during this tick by each flow
        sent = [max(0.1, (cwnds[i] / max(rtt_ms / 1000.0, 0.005)) * DT_SEC) for i in range(3)]
        total_sent = sum(sent)

        # Queue dynamics & congestion loss
        projected_queue = queue_pkts + total_sent - link_cap_per_tick
        congestion_drop_prob = 0.0

        if queue_type == "fq_codel":
            # FQ-CoDel actively targets low queuing delay (~15 ms) and isolates heavy senders
            if queue_delay_ms > 20.0:
                congestion_drop_prob = min(0.35, (queue_delay_ms - 20.0) / 120.0)
            queue_pkts = max(0.0, min(max_queue_pkts, projected_queue))
        elif queue_type == "pie":
            if queue_delay_ms > 25.0:
                congestion_drop_prob = min(0.30, (queue_delay_ms - 25.0) / 150.0)
            queue_pkts = max(0.0, min(max_queue_pkts, projected_queue))
        else:  # droptail
            if projected_queue > max_queue_pkts:
                overflow = projected_queue - max_queue_pkts
                congestion_drop_prob = min(0.6, overflow / max(total_sent, 1.0))
                queue_pkts = max_queue_pkts
            else:
                queue_pkts = max(0.0, projected_queue)

        # Share of bottleneck bandwidth delivered this tick
        served_total = min(total_sent, link_cap_per_tick)
        tick_goodputs_mbps = [0.0, 0.0, 0.0]

        for i in range(3):
            share = sent[i] / max(total_sent, 1e-9)
            flow_cong_drop = congestion_drop_prob
            # FQ-CoDel penalizes flows exceeding fair share more strongly
            if queue_type == "fq_codel" and share > 0.42:
                flow_cong_drop = min(0.5, flow_cong_drop + (share - 0.33) * 0.6)

            eff_loss_prob = min(0.95, 1.0 - (1.0 - random_loss) * (1.0 - flow_cong_drop))
            delivered = served_total * share * (1.0 - eff_loss_prob)
            tick_goodputs_mbps[i] = (delivered * PACKET_SIZE_BITS) / (DT_SEC * 1_000_000.0)

            if step > warmup_steps:
                delivered_totals[i] += delivered

            # Deterministic pseudo-random loss event
            lost = rng.random() < (1.0 - (1.0 - eff_loss_prob) ** max(1.0, sent[i] * 0.25))
            if lost:
                is_timeout = queue_delay_ms > 90.0 and flow_cong_drop > 0.25
                cwnds[i] = float(
                    controllers[i].on_loss(cwnds[i], rtt_ms, base_rtt_ms, queue_delay_ms, is_timeout)
                )
            else:
                cwnds[i] = float(
                    controllers[i].on_ack(cwnds[i], rtt_ms, base_rtt_ms, queue_delay_ms, delivered)
                )

            # Enforce safe numeric bounds
            cwnds[i] = min(2000.0, max(2.0, cwnds[i]))

        if step > warmup_steps:
            queue_delays_ms.append(queue_delay_ms)

        if step % sample_interval == 0 or step == steps:
            t_sec = round(step * DT_SEC, 2)
            fairness_timeline.append({"x": t_sec, "y": round(_jain_index(tick_goodputs_mbps), 4)})
            goodput_timeline.append({"x": t_sec, "y": round(tick_goodputs_mbps[0], 3)})

    measured_sec = max(DT_SEC, (steps - warmup_steps) * DT_SEC)
    mean_goodputs = [(d * PACKET_SIZE_BITS) / (measured_sec * 1_000_000.0) for d in delivered_totals]

    candidate_goodput = round(mean_goodputs[0], 3)
    jain = round(_jain_index(mean_goodputs), 4)
    p99_delay = round(_percentile(queue_delays_ms, 99.0), 3)

    failure_reasons: List[str] = []
    if jain < HARD_JAIN_MIN:
        failure_reasons.append(
            f"Hard constraint 'jain_fairness_min' violated: {jain:.4f} < {HARD_JAIN_MIN:.2f}"
        )
    if p99_delay > HARD_P99_DELAY_MAX_MS:
        failure_reasons.append(
            f"Hard constraint 'p99_queue_delay_max' violated: {p99_delay:.2f} ms > {HARD_P99_DELAY_MAX_MS:.1f} ms"
        )

    return ScenarioResult(
        name=name,
        passed=len(failure_reasons) == 0,
        candidate_goodput_mbps=candidate_goodput,
        jain_fairness=jain,
        p99_queue_delay_ms=p99_delay,
        failure_reasons=failure_reasons,
        fairness_timeline=fairness_timeline,
        goodput_timeline=goodput_timeline,
    )
