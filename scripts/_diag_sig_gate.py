from quant.data.providers.stockdb_local import read_stockdb_bars
from quant.backtest.strategies.event_driven.tdx_conversion_multi import (
    compute_accum_gate,
    compute_signal_flags,
    signals,
)

c = "002026"
bars = read_stockdb_bars(c, start="20260501", end="20261209")
for b in bars:
    if "vol" in b and "volume" not in b:
        b["volume"] = b["vol"]
flags = compute_signal_flags(bars, {"min_bars": 120})
gate = compute_accum_gate(bars, {"require_accum_gate": 1, "accum_soft_mode": "not_climax"})
print("keys", sorted(bars[-1].keys()))
for name in ("sig8", "sig9", "sig10"):
    for i, f in enumerate(flags[name]):
        if not f:
            continue
        print(name, i, bars[i].get("date"), "gate", gate[i], "vol", bars[i].get("volume"))
r1 = signals(
    bars,
    {
        "execution_lag": 1,
        "enable_sig2": 0,
        "enable_sig6": 1,
        "enable_sig7": 1,
        "enable_sig8": 0,
        "enable_sig9": 1,
        "enable_sig10": 0,
    },
)
print("sum r1", sum(r1), "sum all", sum(signals(bars, {"execution_lag": 1})))
# where sig9 and gate
hits = [i for i, f in enumerate(flags["sig9"]) if f and gate[i]]
print("sig9&gate", hits)
hits2 = [i for i, f in enumerate(flags["sig9"]) if f]
print("sig9 idx", hits2, "gate at", [gate[i] for i in hits2])
