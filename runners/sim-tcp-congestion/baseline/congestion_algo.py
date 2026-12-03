"""Baseline TCP CUBIC-like congestion controller."""


class CongestionController:
    def on_ack(
        self,
        cwnd: float,
        rtt_ms: float,
        min_rtt_ms: float,
        queue_delay_ms: float,
        delivered_pkts: float,
    ) -> float:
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
