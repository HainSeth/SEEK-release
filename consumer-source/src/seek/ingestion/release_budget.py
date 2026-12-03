"""Translate representative pilot measurements into phase-specific peak disk and GPU time."""
from __future__ import annotations

import math

MODEL_NAMES = ("SEEK-T", "SEEK-S", "SEEK-M", "SEEK-L")


def measurement(value, name, *, allow_zero=False, integer=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
            or (integer and type(value) is not int) or value < 0 or (value == 0 and not allow_zero)):
        raise ValueError(f"Provide a measured {'nonnegative' if allow_zero else 'positive'} value for {name}")
    return value


def project_budget(data, target_eligible, capacity_tb=50):
    target = measurement(target_eligible, "target_eligible", integer=True)
    capacity = measurement(capacity_tb, "capacity_tb") * 10**12
    pilot = measurement(data["eligible_patients"], "eligible_patients", integer=True)
    phases = {}
    for name, phase in data["storage_phases"].items():
        retained = measurement(phase["retained_pilot_bytes"], f"{name}.retained_pilot_bytes", allow_zero=True)
        fixed = measurement(phase["fixed_bytes"], f"{name}.fixed_bytes", allow_zero=True)
        temporary = 0
        for pool in phase["worker_pools"]:
            count = measurement(pool["workers"], "workers", integer=True)
            peak = measurement(pool["peak_temporary_bytes_per_worker"], "peak_temporary_bytes_per_worker", allow_zero=True)
            temporary += count * peak
        estimate = math.ceil(retained * target / pilot + fixed + temporary)
        phases[name] = {"projected_peak_bytes": estimate, "projected_decimal_TB": estimate / 10**12,
                        "headroom_bytes": math.floor(capacity) - estimate}
    if not phases:
        raise ValueError("Provide at least one storage phase")

    model_estimates = {}
    timings = data.get("model_timings", {})
    if set(timings).difference(MODEL_NAMES):
        raise ValueError("Unknown model in model_timings")
    train_tokens = None
    if timings:
        pilot_train = measurement(data["training_patients"], "training_patients", integer=True)
        if pilot_train > pilot:
            raise ValueError("Training patient count exceeds the eligible pilot population")
        pilot_tokens = measurement(data["packed_training_target_tokens"], "packed_training_target_tokens", integer=True)
        train_tokens = round(pilot_tokens / pilot_train * (target - (target + 5) // 10))
        for model, timing in timings.items():
            rate = measurement(timing["aggregate_target_tokens_per_second"], "aggregate_target_tokens_per_second")
            gpus = measurement(timing["gpu_count"], "gpu_count", integer=True)
            wall_days = train_tokens / rate / 86_400
            model_estimates[model] = {"wall_days_one_pass": wall_days, "gpu_days_one_pass": wall_days * gpus}
    peak_phase = max(phases, key=lambda p: phases[p]["projected_peak_bytes"])
    total_gpu_days = (sum(v["gpu_days_one_pass"] for v in model_estimates.values())
                      if set(model_estimates) == set(MODEL_NAMES) else None)
    return {"target_eligible": target, "capacity_decimal_TB": capacity_tb, "storage_phases": phases,
            "peak_phase": peak_phase, "projected_train_target_tokens": train_tokens, "model_one_pass": model_estimates,
            "missing_model_timings": [model for model in MODEL_NAMES if model not in model_estimates],
            "four_model_gpu_days": total_gpu_days}
