#!/usr/bin/env python3
"""Train-only probe selection and exploratory evaluation on 30 pilot examples."""
import csv
import statistics
import time

from phase2a_common import (BASE, BUDGETS, EXTRACTION, PROBES, ROOT, canonical_hash,
    code_hashes, digest, freeze, pilot_inputs, read, save, verify_original_files)
import numpy as np
from phase2_probes import fit_probe, predict, wilson
from phase2a_extract import validate_embeddings


def select_regularization(features, labels, folds, config):
    if len(labels)!=60 or set(folds.tolist())!=set(range(5)):
        raise ValueError("CV requires 60 training examples and five folds")
    candidates=[]
    for regularization in config["lambda_grid"]:
        scores=[];correct_counts=[];diagnostics=[]
        for fold in range(5):
            fit=folds!=fold;holdout=folds==fold
            if fit.sum()!=48 or holdout.sum()!=12 or any(sum(holdout & (labels==c))!=2 for c in range(6)):
                raise ValueError("Every fold must hold out two training examples per class")
            head=fit_probe(features[fit],labels[fit],regularization,config)
            correct=int((predict(head,features[holdout])==labels[holdout]).sum())
            correct_counts.append(correct);scores.append(correct/12);diagnostics.append(head["optimizer_info"])
        candidates.append({"lambda":regularization,"fold_accuracy":scores,
            "correct":sum(correct_counts),"total":60,"mean_accuracy":sum(correct_counts)/60,
            "optimizer_info":diagnostics})
    chosen=max(candidates,key=lambda c:(c["correct"],c["lambda"]))
    return chosen["lambda"],candidates


def prediction_metrics(labels, predictions, seed=42):
    if len(labels)!=30 or any(sum(labels==c)!=5 for c in range(6)):
        raise ValueError("Final pilot evaluation requires exactly five examples per class")
    rng=np.random.default_rng(seed)
    resampled=np.concatenate([rng.choice(np.flatnonzero(labels==c),size=(5000,5),replace=True) for c in range(6)],axis=1)
    baseline=predictions[64]==labels
    metrics={};comparisons={}
    for budget in BUDGETS:
        pred=predictions[budget]
        confusion=np.zeros((6,6),dtype=np.int64);np.add.at(confusion,(labels,pred),1)
        correct=int((pred==labels).sum())
        difference=baseline.astype(float)-(pred==labels).astype(float)
        metrics[str(budget)]={"correct":correct,"total":30,"top1_accuracy":correct/30,
            "wilson_95_ci":wilson(correct,30),"per_class_accuracy":(confusion.diagonal()/5).tolist(),
            "confusion_matrix":confusion.tolist()}
        comparisons[str(budget)]={"accuracy_loss_pp":100*float(difference.mean()),
            "paired_stratified_bootstrap_95_ci_pp":(100*np.quantile(difference[resampled].mean(axis=1),[.025,.975])).tolist(),
            "correct64_wrong_budget":int((baseline & (pred!=labels)).sum()),
            "wrong64_correct_budget":int((~baseline & (pred==labels)).sum()),
            "both_wrong":int((~baseline & (pred!=labels)).sum())}
    return metrics,comparisons


def summarize_times(values):
    return {"mean":statistics.mean(values),"median":statistics.median(values),
            "p95":float(np.quantile(values,.95)),"total":sum(values),"n":len(values)}


def draw_figures(result, output, *, title_prefix="Phase 2A"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    output.mkdir(parents=True,exist_ok=True)
    budgets=list(BUDGETS)
    accuracy=np.array([100*result["metrics"][str(b)]["top1_accuracy"] for b in budgets])
    interval=100*np.array([result["metrics"][str(b)]["wilson_95_ci"] for b in budgets])
    plt.rcParams.update({"font.size":11,"figure.dpi":150})
    fig,ax=plt.subplots(figsize=(7,4.5))
    ax.errorbar(budgets,accuracy,yerr=np.maximum(0,np.vstack([accuracy-interval[:,0],interval[:,1]-accuracy])),marker="o",capsize=4)
    ax.axhline(100/6,color="gray",linestyle="--",label="Balanced chance (16.7%)")
    ax.set(xticks=budgets,xlabel="Uniform input frame budget",ylabel="Top-1 accuracy (%)",ylim=(0,100),
           title=f"{title_prefix} · 30 held-out videos · exploratory")
    ax.legend(loc="lower right");ax.grid(alpha=.2);fig.tight_layout()
    fig.savefig(output/"accuracy_by_frames.png");fig.savefig(output/"accuracy_by_frames.svg");plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4.5))
    times=[result["metrics"][str(b)]["encoder_s"]["median"] for b in budgets]
    ax.plot(times,accuracy,marker="o")
    for x,y,b in zip(times,accuracy,budgets):ax.annotate(f"{b} frames",(x,y),xytext=(5,5),textcoords="offset points")
    ax.set(xlabel="Measured median MPS encoder latency (s/video)",ylabel="Top-1 accuracy (%)",ylim=(0,100),title=f"{title_prefix} · accuracy and encoder cost")
    ax.grid(alpha=.2);fig.tight_layout();fig.savefig(output/"accuracy_efficiency.png");plt.close(fig)
    names=["Push L→R","Push R→L","Move up","Move down","Lift/hold","Lift/drop"]
    per_class=100*np.array([result["metrics"][str(b)]["per_class_accuracy"] for b in budgets]).T
    fig,ax=plt.subplots(figsize=(7,4.5));im=ax.imshow(per_class,vmin=0,vmax=100,cmap="Blues",aspect="auto")
    ax.set(xticks=range(4),xticklabels=budgets,yticks=range(6),yticklabels=names,xlabel="Input frames",title=f"{title_prefix} · 5 validation videos/class")
    for i in range(6):
        for j in range(4):ax.text(j,i,f"{per_class[i,j]:.0f}%",ha="center",va="center",color="white" if per_class[i,j]>55 else "black")
    fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(output/"per_class_accuracy.png");plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(10,9))
    for ax,b in zip(axes.flat,budgets):
        cm=np.array(result["metrics"][str(b)]["confusion_matrix"]);ax.imshow(cm,vmin=0,vmax=5,cmap="Blues")
        ax.set(xticks=range(6),yticks=range(6),xlabel="Predicted class ID",ylabel="True class ID",title=f"{b} frames · 30 videos")
        for i in range(6):
            for j in range(6):ax.text(j,i,str(cm[i,j]),ha="center",va="center",color="white" if cm[i,j]>2 else "black")
    fig.suptitle(f"{title_prefix} confusion matrices · counts, maximum 5/class")
    fig.tight_layout();fig.savefig(output/"confusion_matrices.png");plt.close(fig)


def evaluate():
    import torch
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    verify_original_files()
    manifest,audit=pilot_inputs()
    rows,measurements,run=validate_embeddings()
    validation=read(EXTRACTION/"validation.json")
    evaluation_source={"extraction_signature":run["signature"],"protocol_sha256":manifest["protocol_sha256"],
        "features_sha256":validation["feature_sha256"],"evaluation_code_sha256":digest(__file__),
        "shared_probe_code_sha256":digest(ROOT/"scripts/phase2_probes.py"),
        "torch_version":str(torch.__version__),"numpy_version":np.__version__}
    signature=canonical_hash(evaluation_source)
    PROBES.mkdir(parents=True,exist_ok=True)
    freeze(PROBES/"run.json",{"signature":signature,"source":evaluation_source})
    completed=PROBES/"artifact_checks.json"
    if completed.is_file() and all((PROBES/name).is_file() and digest(PROBES/name)==sha for name,sha in read(completed)["files"].items()):
        print("Phase 2A probe/evaluation artifacts already valid; no refitting",flush=True)
        return
    labels=np.array([r["label"] for r in rows],dtype=np.int64)
    train=np.array([r["split"]=="train" for r in rows]);test=~train
    folds=np.array([r["inner_fold"] if r["inner_fold"] is not None else -1 for r in rows])
    if train.sum()!=60 or test.sum()!=30:raise ValueError("Pilot split sizes changed")
    features={b:np.load(EXTRACTION/f"features_{b}.npz",allow_pickle=False)["embeddings"] for b in BUDGETS}
    config=manifest["protocol"]["probe"]
    heads={};training={}
    # All four heads are selected and frozen before producing any final-validation predictions.
    for budget in BUDGETS:
        start=time.perf_counter()
        reg,cv=select_regularization(features[budget][train],labels[train],folds[train],config)
        head=fit_probe(features[budget][train],labels[train],reg,config)
        training[str(budget)]={"selected_lambda":reg,"cv_results":cv,"fit_optimizer":head["optimizer_info"],"training_cv_s":time.perf_counter()-start}
        np.savez(PROBES/f"probe_{budget}.npz",**{k:head[k] for k in ("weights","bias","mean","scale","regularization")})
        heads[budget]=head
        print(f"Phase 2A {budget}f head frozen; training-only lambda={reg}",flush=True)
    save(PROBES/"training.json",{"signature":signature,"training_video_ids":[r["video_id"] for r in rows if r["split"]=="train"],"training":training})
    predictions={b:predict(heads[b],features[b][test]) for b in BUDGETS}
    metrics,comparisons=prediction_metrics(labels[test],predictions)
    prediction_rows=[];validation_rows=[r for r in rows if r["split"]=="validation"]
    for budget in BUDGETS:
        head_times=[]
        for vector in features[budget][test]:
            start=time.perf_counter()
            for _ in range(100):predict(heads[budget],vector)
            head_times.append((time.perf_counter()-start)/100)
        data=measurements[budget]
        peaks={key:max(r["sampled_peak_memory"].get(key,0) for r in data) for key in ("rss_bytes","mps_allocated_bytes","mps_driver_bytes")}
        metrics[str(budget)].update(training[str(budget)],encoder_s=summarize_times([r["encoder_s"] for r in data]),
            measured_video_to_embedding_s=summarize_times([r["embedding_inference_s"] for r in data]),
            measured_cpu_head_batch1_s=summarize_times(head_times),sampled_peak_memory=peaks,
            estimated_video_to_class_mean_s=statistics.mean(r["embedding_inference_s"] for r in data)+statistics.mean(head_times))
        for i,row in enumerate(validation_rows):
            prediction_rows.append({"video_id":row["video_id"],"label":row["label"],"template":row["template"],
                "budget":budget,"prediction":int(predictions[budget][i]),"prediction64":int(predictions[64][i]),
                "correct":bool(predictions[budget][i]==labels[test][i]),"correct64":bool(predictions[64][i]==labels[test][i]),
                "decoded_frames":row["decoded_frames"]})
    result={"evidence_kind":"measured_mps","signature":signature,"extraction_signature":run["signature"],
        "device":"mps","n_validation":30,"validation_per_class":5,
        "validation_video_ids":[r["video_id"] for r in validation_rows],"metrics":metrics,"comparisons_to_64":comparisons,
        "reserved_validation_evaluated":False,"exploratory":True}
    save(PROBES/"metrics.json",result);save(PROBES/"predictions.json",prediction_rows)
    with (PROBES/"predictions.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(prediction_rows[0]));writer.writeheader();writer.writerows(prediction_rows)
    draw_figures(result,PROBES)
    artifacts=["metrics.json","predictions.json","predictions.csv","training.json",
        "accuracy_by_frames.png","accuracy_by_frames.svg","accuracy_efficiency.png","per_class_accuracy.png","confusion_matrices.png"]+[f"probe_{b}.npz" for b in BUDGETS]
    save(completed,{"signature":signature,"files":{name:digest(PROBES/name) for name in artifacts}})
    verify_original_files()


if __name__ == "__main__":
    evaluate()
