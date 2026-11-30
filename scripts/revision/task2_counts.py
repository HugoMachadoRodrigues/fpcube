"""Task 2 sample accounting per event: eligible positive and negative fields, negatives kept after subsampling to the
number of positives, samples, and samples scored (events too close to the start or end of the record are dropped).

python scripts/revision/task2_counts.py [--release v1.3]
"""
import argparse

import pandas as pd

from fpcube import config

ap = argparse.ArgumentParser()
ap.add_argument("--release", default="v1.3")
a = ap.parse_args()
b = config.RELEASE / a.release / "benchmark"
ev = pd.read_csv(b / "task2_events.csv")
r = pd.read_csv(b / "task2_results.csv")
r = r[(r.experiment == "leave_one_event_out") & (r.model == "lightgbm") & ~r.event_id.str.startswith("pooled_")]
ev = ev.rename(columns={"pos": "positives", "neg": "negatives_eligible"})
ev["negatives_used"] = ev[["positives", "negatives_eligible"]].min(axis=1)
ev["samples"] = ev.positives + ev.negatives_used
ev = ev.merge(r[["event_id", "n"]].rename(columns={"n": "samples_scored"}), on="event_id", how="left")
ev["scored"] = ev.samples_scored.notna()
assert (ev[ev.scored].samples == ev[ev.scored].samples_scored).all()
ev.drop(columns=["name"]).to_csv(config.RELEASE / a.release / "revision" / "task2_event_counts.csv", index=False)
sc = ev[ev.scored]
summ = sc.groupby("kind").agg(events=("event_id", "size"), positives=("positives", "median"),
                              negatives_eligible=("negatives_eligible", "median"),
                              negatives_used=("negatives_used", "median"), samples=("samples", "median"),
                              events_fewer_negatives=("negatives_eligible", lambda x: 0))
summ["events_fewer_negatives"] = sc.groupby("kind").apply(
    lambda g: int((g.negatives_eligible < g.positives).sum()), include_groups=False)
print(summ.to_string())
print("events not scored:", ev[~ev.scored][["event_id", "date"]].to_dict("records"))
