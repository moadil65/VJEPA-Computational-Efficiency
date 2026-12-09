#!/usr/bin/env python3
"""Exploratory paired-error analysis; reserved validation is never read."""
import collections
import csv
import numpy as np

from phase2a_common import BASE,PROBES,digest,pilot_inputs,read,save,verify_original_files
from phase2_analyze import make_contacts


def analyze():
    manifest,audit=pilot_inputs()
    result=read(PROBES/"metrics.json")
    if result.get("evidence_kind")!="measured_mps":raise ValueError("Only measured pilot predictions can be analyzed")
    predictions=read(PROBES/"predictions.json")
    validation_ids={r["video_id"] for r in manifest["videos"] if r["split"]=="validation"}
    if len(predictions)!=120 or {r["video_id"] for r in predictions}!=validation_ids:
        raise ValueError("Failure analysis must contain only the 30 pilot-validation IDs")
    media={r["video_id"]:r for r in audit["videos"]}
    summaries={};review=[]
    for budget in (8,16,32):
        rows=[r for r in predictions if r["budget"]==budget]
        lost=[r for r in rows if r["correct64"] and not r["correct"]]
        gains=[r for r in rows if not r["correct64"] and r["correct"]]
        class_differences=[]
        for c in range(6):
            cases=[r for r in rows if r["label"]==c]
            if len(cases)!=5:raise ValueError("Per-class failure denominator differs from five")
            class_differences.append({"label":c,"template":manifest["protocol"]["classes"][c]["template"],
                "accuracy_loss_pp":100*(sum(r["correct64"] for r in cases)-sum(r["correct"] for r in cases))/5,
                "lost_from_64":sum(r["correct64"] and not r["correct"] for r in cases),
                "gained_over_64":sum(not r["correct64"] and r["correct"] for r in cases)})
        groups={}
        for name,rule in (("shorter_than_64",lambda n:n<64),("at_least_64",lambda n:n>=64)):
            cases=[r for r in rows if rule(r["decoded_frames"])]
            groups[name]={"n":len(cases),"accuracy":sum(r["correct"] for r in cases)/len(cases) if cases else None,
                          "accuracy64":sum(r["correct64"] for r in cases)/len(cases) if cases else None}
        confusion=collections.Counter((r["label"],r["prediction"]) for r in rows if not r["correct"])
        summaries[str(budget)]={"lost_from_64":len(lost),"gained_over_64":len(gains),"per_class":class_differences,
            "length_groups":groups,"confusions":[{"true":a,"predicted":b,"count":n} for (a,b),n in confusion.most_common()]}
        for row in sorted(lost,key=lambda r:int(r["video_id"])):
            data=media[row["video_id"]];indices=data["sampling"][str(budget)]["indices"]
            times=[data["timestamps_s"][i] for i in indices]
            review.append(dict(row,indices=indices,repeated_frames=budget-len(set(indices)),
                max_sample_gap_s=float(max(np.diff(times))) if all(t is not None for t in times) else None,
                causal_event_missed="Unestablished: no action-phase timestamps are available"))
    save(PROBES/"failure_analysis.json",{"evidence_kind":"measured_mps","metrics_sha256":digest(PROBES/"metrics.json"),
        "by_budget":summaries,"review_queue":review,"exploratory":True,"reserved_validation_evaluated":False})
    with (PROBES/"failure_review.csv").open("w",newline="") as stream:
        fields=list(review[0]) if review else ["video_id","budget","label","prediction","prediction64"]
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(review)
    make_contacts(review,media,PROBES)
    verify_original_files()
    print(f"Phase 2A preliminary error analysis complete: {len(review)} paired regression cases",flush=True)


if __name__ == "__main__":
    analyze()
