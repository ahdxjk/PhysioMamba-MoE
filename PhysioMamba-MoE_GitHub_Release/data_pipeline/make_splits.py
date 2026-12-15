"""Deterministic person-level protocols. Every returned array indexes the saved window table."""
import hashlib
import json
import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import CACHE_DIR, DATA_INDEX, SPLIT_DIR, SPLIT_SEED

DEVELOPMENT = ("malaga","catse3","gotov","but","bacek","habitslab","ingraham","agh","weee","lowmet6h")
LODO = ("malaga","catse3","gotov","but","bacek","habitslab","ingraham","agh")
LOAO_COHORTS = ("catse3","gotov","ingraham")
FAMILIES = ("walking","running","cycling","housework")

def file_digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for piece in iter(lambda: f.read(1 << 20), b""):
            h.update(piece)
    return h.hexdigest()

def read_windows():
    return pd.read_csv(CACHE_DIR / "unified_windows.csv.gz", dtype={c:str for c in ["dataset","uid","subject","visit","split_tag"]}, low_memory=False)

def stable_seed(label):
    return SPLIT_SEED + int.from_bytes(hashlib.sha256(label.encode()).digest()[:4], "little")

def stratified_group_kfold(df, n_splits=5, seed=SPLIT_SEED):
    """Round-robin assignment within cohort ordered by sex and random tie break; no target labels used."""
    rng = np.random.default_rng(seed)
    stats = df.groupby(["dataset", "uid"], sort=True).male.first().fillna(-1).reset_index()
    out = {}
    for _, g in stats.groupby("dataset", sort=True):
        p = g.assign(jitter=rng.random(len(g))).sort_values(["male","jitter"])
        rotate = int(rng.integers(n_splits))
        out.update({u: int((i+rotate)%n_splits) for i,u in enumerate(p.uid)})
    return out

def train_mask(df):
    return df.dataset.isin(DEVELOPMENT) & df.train_pool_ok.eq(1) & (~df.dataset.eq("malaga") | df.split_tag.eq("dev677")) & (~df.dataset.eq("catse3") | df.split_tag.eq("train")) & (~df.dataset.eq("lowmet6h") | df.split_tag.eq("resting_pre"))

def allowed_ssl_mask(pids, fit_uids, supervised_uids, allow_ssl_only=True, holdout_but=False):
    """Restrict supervised BUT people to actual inner fitting people. Disable all BUT on BUT LODO and activity holdouts."""
    norm = lambda v: str(v).removeprefix("but/").zfill(3)
    pids = np.asarray([norm(v) for v in pids])
    if holdout_but:
        return np.zeros(len(pids), dtype=bool)
    tr = {norm(v) for v in fit_uids if str(v).startswith("but/")}
    known = {norm(v) for v in supervised_uids if str(v).startswith("but/")}
    return np.isin(pids,list(tr)) | (bool(allow_ssl_only) & ~np.isin(pids,list(known)))

def canonical_family(x):
    x = str(x).lower()
    if "transition" in x:
        return "transition"
    if any(k in x for k in ["walk","backward","incline","stairs","stair"]): return "walking"
    if any(k in x for k in ["run","jog"]): return "running"
    if any(k in x for k in ["cycl","bik"]): return "cycling"
    if x in ("housework","standing","sedentary","resting"): return x
    return "unknown"

def _visit_order(v):
    parts=re.findall(r"\d+", str(v))
    return tuple(int(n) for n in parts) if parts else ()

def loao_sources(df, family):
    # A source session is eligible only with a known protocol. Mixed GOTOV bouts can
    # include unlabelled transitions and the 72-tick receptive field can cross a bout boundary.
    pairs = df[["dataset","session_id","visit","activity_family"]].drop_duplicates().copy()
    pairs["family"] = pairs.activity_family.map(canonical_family)
    good=set()
    for (ds,sid,visit),g in pairs.groupby(["dataset","session_id","visit"], sort=False):
        if ds not in LOAO_COHORTS or ds == "gotov": continue
        visit_family = canonical_family(visit)
        observed = set(g.family)
        if family == visit_family or family in observed or "unknown" in observed: continue
        if visit_family == "unknown" or not observed - {"transition"}: continue
        good.add(int(sid))
    return sorted(good)

def make_manifest(df, historical_folds=None):
    if not set(df.dataset).issubset(DEVELOPMENT): raise ValueError("Non-development dataset in split input")
    if not df.uid.eq(df.dataset + "/" + df.subject.astype(str)).all(): raise ValueError("Inconsistent uid")
    eligible = df.loc[train_mask(df)]
    manifest = {"schema_version":2,"split_seed":SPLIT_SEED,"development_allowlist":list(DEVELOPMENT),
                "ssl_policy":"Known CPET people only in actual model fit; SSL-only people allowed outside BUT LODO and LOAO."}
    ind={}
    for ds,g in df.groupby("dataset", sort=True):
        sub = eligible[eligible.dataset.eq(ds)]
        if ds == "catse3":
            a=sorted(sub.uid.unique()); b=sorted(g.loc[g.split_tag.eq("test"),"uid"].unique())
            if set(a) & set(b): raise ValueError("CATSE official overlap")
            ind[ds]={"protocol":"official_49_20","train_uids":a,"test_uids":b,
                     "dev49_5fold":stratified_group_kfold(sub,5,stable_seed(ds))}
        else:
            people = sorted((g if ds=="lowmet6h" else sub).uid.unique())
            if len(people)<18:
                fmap = {u:i for i,u in enumerate(people)}
            else: fmap=stratified_group_kfold(sub,5,stable_seed(ds))
            if ds == "malaga" and historical_folds is not None:
                miss=set(people)-set(historical_folds)
                if miss: raise ValueError(f"Missing Malaga historical assignment: {sorted(miss)[:3]}")
                fmap={u:int(historical_folds[u]) for u in people}
            ind[ds]={"protocol":"loso" if len(people)<18 else "5fold_group","uid_to_fold":fmap}
    manifest["task1_indomain"]=ind
    joint=stratified_group_kfold(eligible,5,stable_seed("joint"))
    if historical_folds:
        joint.update({u:int(f) for u,f in historical_folds.items() if u in joint})
    manifest["task1_joint_multicenter_5fold"]={"uid_to_fold":joint,"catse3_official_test20":ind.get("catse3",{}).get("test_uids",[])}
    lodo={}
    for ds in LODO:
        g=df[df.dataset.eq(ds)]
        if g.empty: continue
        if ds=="malaga": g=g[g.split_tag.eq("dev677")]
        lodo[ds]={"train_uids":sorted(eligible.loc[~eligible.dataset.eq(ds),"uid"].unique()),
                  "test_uids":sorted(g.uid.unique())}
    manifest["task2_lodo"]=lodo
    loao={}
    sub=df[df.dataset.isin(LOAO_COHORTS)]
    fam_series=sub.activity_family.map(canonical_family)
    for fam in FAMILIES:
        cand=sub[fam_series.eq(fam) & sub.rate_kcal_min.notna()]
        fmap=stratified_group_kfold(cand,5,stable_seed(fam)) if len(cand) else {}
        loao[fam]={"held_out_family":fam,"cohorts":list(LOAO_COHORTS),"test_uid_to_fold":fmap,
                   "eligible_source_sessions":loao_sources(sub,fam)}
    manifest["task2_loao"]=loao
    few={}
    for ds,t in lodo.items():
        g=df[df.uid.isin(t["test_uids"])]
        fmap=stratified_group_kfold(g,5,stable_seed("fewshot/"+ds))
        eligible_uids=set(eligible[eligible.dataset.eq(ds)].uid)
        draws={}
        for f in sorted(set(fmap.values())):
            a=sorted(u for u in fmap if fmap[u]==f)
            b=sorted(eligible_uids - set(a))
            rng=np.random.default_rng(stable_seed(f"donors/{ds}/{f}"))
            draws[str(f)]={"test_uids":a,"donor_draws_8":[rng.choice(b,min(8,len(b)),replace=False).tolist() for _ in range(10)]}
        few[ds]=draws
    manifest["task3_fewshot"]=few
    mal=df[df.dataset.eq("malaga")].groupby("uid").visit.unique()
    cross={}
    for uid, visits in mal.items():
        vs=sorted(map(str,visits),key=_visit_order)
        if len(vs)<2: continue
        if len(set(map(_visit_order,vs)))!=len(vs): raise ValueError(f"Cannot establish visit order for {uid}")
        cross[uid]={"calib_visit":vs[0],"eval_visits":vs[1:],
                    "joint_test_fold":joint.get(uid),"calibration_labels":False}
    manifest["task3_cross_visit_malaga"]=cross
    manifest["malaga_internal_holdout"]=sorted(df.loc[df.dataset.eq("malaga") & ~df.split_tag.eq("dev677"),"uid"].unique())
    return manifest

def iter_outer_folds(df, manifest, include_loao=True):
    ids=df.window_id.to_numpy(dtype=np.int64)
    if not np.array_equal(ids,np.arange(len(df))): raise ValueError("window_id must equal row position")
    # All selection is by both person AND row eligibility (a lowmet person may have two roles).
    train=np.asarray(train_mask(df))
    rate=np.isfinite(df.rate_kcal_min.to_numpy())
    vo2=np.isfinite(df.vo2_l_min.to_numpy())
    uid_codes,uids=pd.factorize(df.uid,sort=True)
    ds=df.dataset.astype(str)
    def membership(people):
        return np.asarray(uids.isin(people))[uid_codes]
    def out(task, dataset, fold, tr, te, target="rate_kcal_min"):
        a,b=ids[tr],ids[te]
        return {"task":task,"dataset":dataset,"fold":str(fold),"name":f"{task}_{dataset}_{fold}",
                "train_ids":a,"test_ids":b,"target_col":target}
    for dataset,item in manifest["task1_indomain"].items():
        target="vo2_l_min" if dataset=="weee" else "rate_kcal_min"
        ok=vo2 if dataset=="weee" else rate
        if item["protocol"]=="official_49_20":
            yield out("indomain",dataset,"official",train & membership(item["train_uids"]) & ok,membership(item["test_uids"]) & ok,target)
        else:
            fmap=item["uid_to_fold"]
            assigned=np.array([fmap.get(u,-1) for u in uids])[uid_codes]
            for f in sorted(set(fmap.values())):
                yield out("indomain",dataset,f,train & ok & (assigned>=0) & (assigned!=f),
                          ok & (assigned==f),target)
    fmap=manifest["task1_joint_multicenter_5fold"]["uid_to_fold"]
    assigned=np.array([fmap.get(u,-1) for u in uids])[uid_codes]
    for f in sorted(set(fmap.values())):
        yield out("joint","pooled",f,train & (assigned>=0) & (assigned!=f) & (rate|vo2),train & (assigned==f) & rate & ~ds.eq("lowmet6h").to_numpy())
    for dataset,item in manifest["task2_lodo"].items():
        yield out("lodo",dataset,"heldout",train & membership(item["train_uids"]) & (rate|vo2),membership(item["test_uids"]) & rate)
    if include_loao:
        family=df.activity_family.astype(str).map({x:canonical_family(x) for x in df.activity_family.unique()}).to_numpy()
        for fam,item in manifest["task2_loao"].items():
            fmap=item["test_uid_to_fold"]
            assigned=np.array([fmap.get(u,-1) for u in uids])[uid_codes]
            source=df.session_id.isin(item["eligible_source_sessions"]).to_numpy()
            for f in sorted(set(fmap.values())):
                yield out("loao",fam,f,train & source & (assigned!=f) & rate,(assigned==f) & (family==fam) & rate)
iter_folds=iter_outer_folds

def build_all_splits():
    df=read_windows()
    # Use the local study index which carries the original person_split, avoiding hidden machine state.
    source=DATA_INDEX / "malaga_splits.csv"
    historic=pd.read_csv(source,dtype={"ID":str})[["ID","person_split"]].drop_duplicates()
    historic=historic[historic.person_split.str.fullmatch(r"dev_fold_[1-5]",na=False)]
    if historic.ID.duplicated().any(): raise ValueError("Conflicting historical folds")
    hist=dict(zip("malaga/"+historic.ID,historic.person_split.str[-1].astype(int)-1))
    m=make_manifest(df,hist)
    m["window_sha256"]=file_digest(CACHE_DIR/"unified_windows.csv.gz")
    m["historical_split_sha256"]=file_digest(source)
    path=SPLIT_DIR/"master_splits.json"; tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(m,ensure_ascii=False,sort_keys=True,indent=1),encoding="utf-8");tmp.replace(path)
    print(f"Saved {path}; {len(df):,} endpoints, {df.uid.nunique()} people")
    return m

if __name__ == "__main__": build_all_splits()

