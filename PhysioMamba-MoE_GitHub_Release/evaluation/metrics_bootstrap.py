"""Subject-equal metabolic rate metrics, strict same-window pairing and subject bootstrap."""
import hashlib
import math
import numpy as np
import pandas as pd
from config import KCAL_MIN_TO_WATTS as W

def _mean(v):
    a = np.asarray(v,dtype=float)
    return float(np.nanmean(a)) if np.isfinite(a).any() else float("nan")

def _median(v):
    a=np.asarray(v,dtype=float)
    return float(np.nanmedian(a)) if np.isfinite(a).any() else float("nan")

def _worst(v):
    a=np.sort(np.asarray(v,dtype=float))
    return float(a[-int(math.ceil(len(a)/4)):].mean())

def _nonoverlap(times):
    """Earliest available successive disjoint measured trailing 60s blocks; no imputation across gaps."""
    t = np.asarray(times, dtype=float)
    pos=0; out=[]
    while pos<len(t):
        out.append(pos)
        pos=int(np.searchsorted(t,t[pos]+60,side="left"))
    return out

def score_predictions(df_meta, pred_kcal_min, target_col="rate_kcal_min"):
    if target_col != "rate_kcal_min":
        raise ValueError("Energy metrics require rate_kcal_min. Use score_vo2 for oxygen-only targets.")
    pred=np.asarray(pred_kcal_min, dtype=np.float64)
    if pred.shape!=(len(df_meta),): raise ValueError("One scalar prediction required per row")
    keep=["dataset","uid","visit","end_s",target_col]+[c for c in ["weight_kg","session_id"] if c in df_meta]
    w=df_meta[keep].copy();w["pred"]=pred
    if w[target_col].isna().all(): return pd.DataFrame(),{}
    w=w.loc[w[target_col].notna()].copy()
    if not np.isfinite(w[[target_col,"end_s","pred"]].to_numpy()).all(): raise ValueError("Missing/nonfinite model prediction or label on scoreable window")
    if (w[target_col]<=0).any(): raise ValueError("Nonpositive gross energy target")
    if "weight_kg" not in w: w["weight_kg"]=np.nan
    if "session_id" not in w: w["session_id"]=w["visit"]
    keys=["dataset","uid","visit","session_id"]
    if w[keys].isna().any().any(): raise ValueError("Missing score identity")
    if w.duplicated(keys+["end_s"]).any(): raise ValueError("Duplicate person/session/time; ensemble seeds before scoring")
    w=w.sort_values(keys+["end_s"]).reset_index(drop=True)
    w["err"]=w.pred-w[target_col];w["ab"]=w.err.abs();w["sq"]=w.err.pow(2)
    w["ab_wkg"]=w.ab*W/w.weight_kg.where(w.weight_kg>0)
    # Keyed lag lookup works for overlapping 5s outputs and original 60s minute exports.
    lag=w[keys+["end_s","err"]].rename(columns={"err":"err_prev"});lag["end_s"]+=60
    w=w.merge(lag,on=keys+["end_s"],how="left",validate="one_to_one",sort=False)
    w["d_ab"]=(w.err-w.err_prev).abs()
    session_rows=[]
    for key,g in w.groupby(keys,sort=False):
        m=g.iloc[_nonoverlap(g.end_s)]
        obs=len(m)
        e=float(m[target_col].sum()); ep=float(m.pred.sum())
        session_rows.append((*key,abs(ep-e)/e*100.,obs,float((g.end_s.max()-g.end_s.min()+60)/60)))
    sess=pd.DataFrame(session_rows,columns=keys+["session_mape","energy_minutes","potential_minutes"])
    visits=sess.groupby(["dataset","uid"]).agg(cum_energy_ape_pct=("session_mape","mean"),n_sessions=("session_mape","size"),energy_minutes=("energy_minutes","sum"),observed_span_minutes=("potential_minutes","sum"))
    groups=w.groupby(["dataset","uid"],sort=True)
    person=groups.agg(n_windows=("err","size"),mae_kcal=("ab","mean"),rmse_kcal=("sq","mean"),bias_kcal=("err","mean"),
                      change_mae_kcal=("d_ab","mean"),n_change_pairs=("d_ab","count"),mae_W_kg=("ab_wkg","mean")).join(visits)
    person["rmse_kcal"]=np.sqrt(person.rmse_kcal)
    corr=[];digests=[]
    for _,g in groups:
        v=g[["pred",target_col]]
        corr.append(float(v.corr().iloc[0,1]) if len(g)>=4 and (v.std()>1.e-7).all() else np.nan)
        # Include actual reference values with visit and endpoints to catch mispaired protocol subsets.
        k=pd.util.hash_pandas_object(g[["visit","session_id","end_s",target_col]],index=False).to_numpy(dtype="<u8")
        digests.append(hashlib.sha256(k.tobytes()).hexdigest())
    person["within_person_r"]=corr;person["window_sha256"]=digests
    person=person.reset_index()
    for k in ["mae","rmse","bias","change_mae"]:person[k+"_W"]=person[k+"_kcal"]*W
    def aggregate(g):
        r={"n_subjects":len(g),"n_windows":int(g.n_windows.sum()),"n_change_pairs":int(g.n_change_pairs.sum()),
           "n_sessions":int(g.n_sessions.sum()),"mae_kcal":_mean(g.mae_kcal),"rmse_kcal":_mean(g.rmse_kcal),
           "median_rmse_kcal":_median(g.rmse_kcal),"bias_kcal":_mean(g.bias_kcal),
           "change_mae_kcal":_mean(g.change_mae_kcal),"worst_q25_mae_kcal":_worst(g.mae_kcal),
           "cum_ape_pct":_mean(g.cum_energy_ape_pct),"median_person_r":_median(g.within_person_r)}
        for k,v in list(r.items()):
            if k.endswith("_kcal"): r[k[:-5]+"_W"]=v*W
        return r
    by={ds:aggregate(g) for ds,g in person.groupby("dataset")}
    allp=aggregate(person)
    s={"by_dataset":by,"n_subjects_total":len(person),"n_windows_total":len(w),"n_sessions_total":int(person.n_sessions.sum()),
       "worst_study_mae_kcal":max(v["mae_kcal"] for v in by.values()),
       "energy_estimand":"Per-visit absolute percent error on observed disjoint 60 s blocks, averaged within person; gaps and partial visits are not extrapolated."}
    for key in ("mae_kcal","mae_W","change_mae_kcal","change_mae_W","bias_kcal","bias_W","rmse_kcal","rmse_W","worst_q25_mae_kcal","worst_q25_mae_W","cum_ape_pct"):
        s["person_equal_"+key]=allp[key]
        s["study_macro_"+key]=_mean([v[key] for v in by.values()])
    s["worst_study_mae_W"]=s["worst_study_mae_kcal"]*W
    return person,s

def score_vo2(df_meta,pred_l_min):
    pred=np.asarray(pred_l_min,dtype=float)
    if pred.shape!=(len(df_meta),):raise ValueError("One VO2 prediction per row")
    g=df_meta.copy();g["pred"]=pred;g=g[g.vo2_l_min.notna()].copy()
    if g.empty:return pd.DataFrame(),{}
    if g.duplicated(["dataset","uid","visit","end_s"]).any(): raise ValueError("Duplicate VO2 endpoint")
    if not np.isfinite(g[["vo2_l_min","pred"]].to_numpy()).all():raise ValueError("Nonfinite VO2")
    g["ab"]=(g.pred-g.vo2_l_min).abs()
    g["ab_mass"]=g.ab*1000/g.weight_kg.where(g.weight_kg>0)
    p=g.groupby(["dataset","uid"]).agg(n_windows=("ab","size"),mae_l_min=("ab","mean"),mae_ml_kg_min=("ab_mass","mean")).reset_index()
    return p,{"n_subjects":len(p),"n_windows":len(g),"mae_l_min":_mean(p.mae_l_min),"mae_ml_kg_min":_mean(p.mae_ml_kg_min),"n_subjects_with_weight":int(p.mae_ml_kg_min.notna().sum())}

def _draws(d,rng,n_boot):
    n=len(d);out=np.empty(n_boot)
    for start in range(0,n_boot,256):
        size=min(256,n_boot-start)
        out[start:start+size]=d[rng.integers(0,n,size=(size,n))].mean(axis=1)
    return out

def _stats(d,b):
    lo,hi=np.quantile(b,[.025,.975])
    return float(np.mean(d)),float(lo),float(hi)

def paired_subject_bootstrap(person_new,person_ref,metric="mae_kcal",n_boot=10000,seed=20260516):
    """New minus reference. Require equal participant sets and matched endpoints where fingerprints exist."""
    if n_boot<1:raise ValueError("n_boot must be positive")
    kk=["dataset","uid"]
    extra=["window_sha256"] if "window_sha256" in person_new and "window_sha256" in person_ref else []
    m=person_new[kk+[metric]+extra].merge(person_ref[kk+[metric]+extra],on=kk,how="outer",suffixes=("_new","_ref"),indicator=True,validate="one_to_one")
    if not m._merge.eq("both").all():raise ValueError("Paired participant sets differ; establish common windows explicitly")
    if extra and not m.window_sha256_new.eq(m.window_sha256_ref).all(): raise ValueError("Different score windows in a paired comparison")
    m["d"]=m[metric+"_new"]-m[metric+"_ref"]
    if not m[metric+"_new"].isna().eq(m[metric+"_ref"].isna()).all(): raise ValueError("Unmatched missing paired outcome")
    m=m[m.d.notna()].sort_values(kk)
    if not np.isfinite(m.d.to_numpy()).all():raise ValueError("Nonfinite paired outcome")
    rng=np.random.default_rng(seed)
    by={}; draws=[]
    for ds,g in m.groupby("dataset"):
        d=g.d.to_numpy();b=_draws(d,rng,n_boot);diff,lo,hi=_stats(d,b)
        by[ds]={"n_subjects":len(d),"diff":diff,"ci95_lo":lo,"ci95_hi":hi,"improved_subjects":int((d<0).sum())}
        draws.append(b)
    if m.empty:
        vals=[float("nan")]*6
    else:
        macro=np.mean(draws,axis=0)
        vals=[*_stats([x["diff"] for x in by.values()],macro),*_stats(m.d,_draws(m.d.to_numpy(),rng,n_boot))]
    out=dict(zip(["macro_diff","macro_ci95_lo","macro_ci95_hi","person_diff","person_ci95_lo","person_ci95_hi"],vals))
    out.update(n_boot=n_boot,seed=seed,n_subjects=len(m),by_dataset=by,metric=metric)
    return out

def subject_bootstrap(person,metric="mae_kcal",n_boot=10000,seed=20260516):
    """Absolute subject-mean metric CI for individual studies, study-macro and person-equal weight."""
    ref=person.copy();ref[metric]=ref[metric].where(ref[metric].isna(),0.)
    value=paired_subject_bootstrap(person,ref,metric,n_boot,seed)
    return {"n_boot":n_boot,"metric":metric,"n_subjects":value["n_subjects"],
            "person":value["person_diff"],"person_ci95_lo":value["person_ci95_lo"],"person_ci95_hi":value["person_ci95_hi"],
            "macro":value["macro_diff"],"macro_ci95_lo":value["macro_ci95_lo"],"macro_ci95_hi":value["macro_ci95_hi"],
            "by_dataset":{k:{"mean":v["diff"],"ci95_lo":v["ci95_lo"],"ci95_hi":v["ci95_hi"],"n_subjects":v["n_subjects"]} for k,v in value["by_dataset"].items()}}
