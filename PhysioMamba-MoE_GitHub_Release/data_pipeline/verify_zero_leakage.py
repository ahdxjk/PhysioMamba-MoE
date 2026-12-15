"""Independent evidence audit of development arrays and all executable outer partitions.
No vault path or payload is opened. Restricted physical/coverage claims are recorded explicitly.
"""
import json
import sys
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from config import CACHE_DIR,DATA_INDEX,DATA_SPORT,SPLIT_DIR,RESULT_DIR
from data_pipeline.make_splits import iter_outer_folds,allowed_ssl_mask,file_digest,read_windows

EXPECTED={"malaga":846,"catse3":69,"gotov":30,"but":38,"bacek":21,"habitslab":24,"ingraham":10,"agh":14,"weee":14,"lowmet6h":9}
def check(cond,msg):
    if not bool(cond): raise AssertionError(msg)

def validate_ssl():
    p=CACHE_DIR/"but_ssl_daily.npz"
    with np.load(p,allow_pickle=False) as z:
        needed={"pid","date","measurement","start_s","imu_spec","imu_wave","hr_hist","target_dhr"}
        check(needed<=set(z.files),"SSL must identify people, dates, source measurement and segment start")
        pid=z["pid"].astype(str);dates=z["date"].astype(str);mid=z["measurement"].astype(str);start=z["start_s"]
        n=len(pid)
        for k in needed:
            check(len(z[k])==n,"SSL unequal first dimensions: "+k)
            if z[k].dtype.kind in "fiu":check(np.isfinite(z[k]).all(),"Nonfinite SSL "+k)
        check(z["imu_spec"].shape==(n,24,24) and z["imu_wave"].shape==(n,24,50,4) and z["hr_hist"].shape==(n,24,8) and z["target_dhr"].shape==(n,3),"SSL tensor dimensions")
    base=DATA_SPORT/"BUT_CGM"; forbidden=set()
    for path in base.glob("*/*_CPET_metadata.csv"):
        v=pd.read_csv(path,sep=";").set_index("Field").loc["Start Time","Value"]
        forbidden.add((path.parent.name[:3],pd.Timestamp(v).date().isoformat()))
    # Source day must be paired on disk and must not match any CPET day for this person.
    keys=pd.DataFrame({"pid":pid,"date":dates,"measurement":mid,"start_s":start})
    check(not keys.duplicated().any(),"Duplicated SSL segment")
    for (p,d,m),g in keys.groupby(["pid","date","measurement"]):
        check(m[:3]==p and (p,d) not in forbidden,"CPET-day / misidentified SSL: "+m+" "+d)
        check(0<=g.start_s.min() and g.start_s.max()+180<=86400,"SSL segment crosses midnight")
        check((np.diff(np.sort(g.start_s))>=180).all(),"Overlapping SSL segments")
        prefix=base/m/(m+"_"+d)
        for pattern in ["_HR.csv","_ACC.h5"]:
            check(any(Path(str(prefix)+pattern+ext).is_file() for ext in ("",".gz")),"Missing source "+str(prefix)+pattern)
    return pid,{"subjects":len(set(pid)),"segments":n,"distinct_days":len(keys[["pid","date"]].drop_duplicates()),"sha256":file_digest(CACHE_DIR/"but_ssl_daily.npz")}

def validate_store(df):
    check(set(df.dataset)==set(EXPECTED),"Not all ten development cohorts represented")
    check(df.uid.eq(df.dataset+"/"+df.subject).all(),"UID / subject mismatch")
    check(np.array_equal(df.window_id,np.arange(len(df))),"Window ID/order mismatch")
    check(not df.duplicated(["session_id","end_s"]).any(),"Duplicate session window")
    check(not df.duplicated(["uid","visit","end_s"]).any(),"Ambiguous UID+visit+time")
    check(df.groupby("session_id").uid.nunique().eq(1).all() and df.groupby("session_id").visit.nunique().eq(1).all(),"Session spans people/visits")
    check(df.select_dtypes("number").replace([np.inf,-np.inf],np.nan).notna().equals(df.select_dtypes("number").notna()),"Infinity in window table")
    check((df.end_s%5==0).all() and (df.tick_pos>=11).all(),"5-second endpoint / 60-second history violated")
    check((df.vo2_l_min>0).all(),"Missing or nonpositive VO2")
    dual=~df.dataset.eq("weee");aux=df.dataset.eq("lowmet6h")
    check((df.loc[dual,"vco2_l_min"]>0).all(),"Invalid dual-gas label")
    check(df.loc[~dual,["vco2_l_min","rate_kcal_min","power_W"]].isna().all().all(),"WEEE contains fabricated dual-gas/power")
    q=df[dual]
    np.testing.assert_allclose(q.rate_kcal_min,3.941*q.vo2_l_min+1.106*q.vco2_l_min,rtol=5e-6,atol=1e-5)
    np.testing.assert_allclose(q.power_W,q.rate_kcal_min*(4184./60),rtol=5e-6,atol=1e-5)
    check(df.loc[~aux,"coverage_s"].between(48.-1e-6,60.+1e-6).all(),"Invalid dual/VO2 coverage")
    check(df.loc[aux,"coverage_s"].isna().all(),"Reported lowmet minutes have no breath coverage")
    check(df.loc[aux,"target_resolution"].str.contains("minute").all(),"Lowmet resolution unlabelled")
    check(df.groupby("dataset").vo2_l_min.median().between(.05,8).all(),"Oxygen unit scale")
    check(df.vo2_l_min.max()<15 and q.vco2_l_min.max()<18,"Implausible gas unit scale")
    check(df.weight_kg.dropna().between(15,400).all() and df.height_cm.dropna().between(65,250).all(),"Anthropometry units")
    check(df.male.dropna().isin([0,1]).all(),"Sex coding")
    p=CACHE_DIR/"unified_dev_store.npz"
    inv={}
    with np.load(p,allow_pickle=False) as z:
        card=z["cardio"];auxdat=z["aux"];ix=z["site_idx"];sp=z["imu_spec"];wv=z["imu_wave"]
        offsets=z["sess_offsets"];lens=z["sess_lengths"];demos=z["sess_demos"]
        check(card.shape==(len(ix),14) and auxdat.shape==(len(ix),6) and ix.shape[1:]==(4,),"Invalid tick shapes")
        check(sp.shape==(len(wv),24) and wv.shape[1:]==(50,4) and demos.shape==(len(lens),7),"IMU or demo dimensions")
        for n,arr in [("cardio",card),("aux",auxdat),("imu_spec",sp),("imu_wave",wv),("sess_demos",demos)]:
            for block in range(0,len(arr),10000):check(np.isfinite(arr[block:block+10000]).all(),"Nonfinite "+n)
        check(np.array_equal(offsets,np.insert(np.cumsum(lens),0,0)[:-1]) and sum(lens)==len(ix),"Session offsets")
        check((ix>=-1).all() and np.array_equal(np.sort(ix[ix>=0]),np.arange(len(sp))),"Sparse site indices reused or missing")
        check(np.isin(sp[:,22:24],[0,1]).all(),"IMU masks")
        si=df.session_id.to_numpy();ti=df.tick_pos.to_numpy()
        check(((si>=0)&(si<len(lens))).all(),"Invalid session id")
        check((ti<lens[si]).all() and np.array_equal(offsets[si]+ti,df.global_tick_end),"Tensor window index mismatch")
        # Every label in a session must obey the same origin and 5s tick clock.
        check((df.end_s-5*df.tick_pos).groupby(df.session_id).nunique().eq(1).all(),"Metadata/tick clock inconsistent")
        # All caches report observed coverage on precisely the 12 ticks consumed by the model.
        for j,col in enumerate(["hr_cov_60s","ppg_cov_60s","chest_cov_60s","thigh_cov_60s","wrist_cov_60s","ankle_cov_60s"]):
            arr=(card[:,(1,13)[j]] if j<2 else ix[:,j-2]>=0)
            prefix=np.r_[0,np.cumsum(arr,dtype=np.float64)]
            end=df.global_tick_end.to_numpy()+1
            np.testing.assert_allclose((prefix[end]-prefix[end-12])/12,df[col],atol=5.1e-4,rtol=0,err_msg=col)
        for ds,g in df.groupby("dataset"):
            ids=np.unique(g.session_id); selected=np.concatenate([ix[offsets[i]:offsets[i]+lens[i]].reshape(-1) for i in ids]);selected=selected[selected>=0]
            def quant(v):
                return [float(x) for x in np.quantile(v,[.05,.5,.95])] if len(v) else None
            qsp=sp[selected];gyr=qsp[:,23]>0 if len(qsp) else np.zeros(0,dtype=bool)
            a=np.expm1(qsp[:,0].astype(np.float64))/8 if len(qsp) else []
            omega=np.expm1(qsp[gyr,15].astype(np.float64))/1.5 if gyr.any() else []
            # The feature transform allows recovery of ENMO in g and gyro RMS in rad/s;
            # original absolute axes/gravity cannot be reconstructed from the compact representation.
            if len(a):check(np.quantile(a,.95)<6,ds+": ACC scaling")
            if len(omega):check(np.quantile(omega,.95)<40,ds+": gyro scaling")
            inv[ds]={"subjects":g.uid.nunique(),"expected_raw_subjects":EXPECTED[ds],"windows":len(g),
                     "visits":g.session_id.nunique(),"valid_gas_coverage_s_p05_p50_p95":quant(g.coverage_s.dropna()),
                     "rate_kcal_min_p05_p50_p95":quant(g.rate_kcal_min.dropna()),
                     "rate_W_p05_p50_p95":quant(g.power_W.dropna()),"mean_enmo_g_p05_p50_p95":quant(a),
                     "gyro_rms_rad_s_p05_p50_p95":quant(omega),
                     "split_subject_counts":g.groupby("split_tag").uid.nunique().to_dict(),
                     "resolution":list(g.target_resolution.unique()),
                     "median_rate_kcal_min_by_activity":{k:float(v) for k,v in g.groupby("activity_family").rate_kcal_min.median().dropna().items()},
                     "subjects_with_modality_75pct":{c.split("_")[0]:g.loc[g[c]>=.75,"uid"].nunique() for c in g if c.endswith("_cov_60s")}}
    return inv

def validate_splits(df,m,ssl_pids):
    check(m["window_sha256"]==file_digest(CACHE_DIR/"unified_windows.csv.gz"),"Manifest references different window data")
    names=df.uid.to_numpy();known=set(df.uid); ssl_uids=np.array(["but/"+p for p in ssl_pids])
    off=df.dataset.eq("catse3") & df.split_tag.eq("test")
    malhold=df.dataset.eq("malaga") & ~df.split_tag.eq("dev677")
    forbid=set(df.loc[off|malhold,"uid"]); post=df.dataset.eq("lowmet6h") & df.split_tag.eq("perturbation_post")
    check(~df.loc[off|malhold|post,"train_pool_ok"].eq(1).any(),"Training flag on prohibited observation")
    hpath=DATA_INDEX / "malaga_splits.csv"
    ref=pd.read_csv(hpath,dtype={"ID":str})[["ID","person_split"]].drop_duplicates()
    test=set(df.loc[malhold,"uid"]); dev=set(df.loc[df.dataset.eq("malaga") & ~malhold,"uid"])
    historical={"malaga/"+str(r.ID):int(r.person_split[-1])-1 for r in ref.itertuples() if str(r.person_split).startswith("dev_fold_")}
    check(len(test)==169 and len(dev)==677 and set(historical)==dev,"Malaga historical membership")
    check(historical==m["task1_indomain"]["malaga"]["uid_to_fold"],"Malaga fold values")
    check(set(m["malaga_internal_holdout"])==test,"Malaga hold-out manifest incorrect")
    with zipfile.ZipFile(DATA_SPORT/"CATSE3/zenodo.zip") as z:
        raw=pd.read_csv(z.open("zenodo_repo/data/log_master.csv"),dtype={"id":str})
    cat=m["task1_indomain"]["catse3"]
    for group,size in (("train",49),("test",20)):
        expect={"catse3/"+x for x in raw.loc[raw.set.eq(group),"id"]}
        check(len(expect)==size and set(cat[group+"_uids"])==expect,"CATSE official split membership "+group)
    check(set(cat["dev49_5fold"])==set(cat["train_uids"]),"CATSE inner folds")
    results=[]
    for fold in iter_outer_folds(df,m):
        tr=fold["train_ids"];te=fold["test_ids"]; tid=set(names[tr]);eid=set(names[te]);task=fold["task"];target=fold["dataset"]
        check(len(tr)>0 and len(te)>0,"Empty split "+fold["name"])
        check(not (tid&eid or tid&forbid),"Person crosses outer partition")
        check(df.train_pool_ok.to_numpy()[tr].min()==1 and not post.to_numpy()[tr].any(),"Prohibited training phase")
        if task=="lodo":check(target not in set(df.dataset.to_numpy()[tr]) and set(df.dataset.to_numpy()[te])=={target},"LODO cohort mismatch")
        if task=="joint":check(df.train_pool_ok.to_numpy()[te].min()==1 and "lowmet6h" not in set(df.dataset.to_numpy()[te]),"Joint includes reserved/aux test")
        if task=="loao":
            # Check visits/contexts against the raw protocol labels, independently of the cached source session list.
            ids=df.session_id.to_numpy()
            g=df.loc[df.session_id.isin(set(ids[tr])),["dataset","visit","activity_family"]].drop_duplicates()
            pats={"walking":r"walk|incline|stair|backward","cycling":r"cycl|bik","running":r"run|jog","housework":r"housework|dish|vacuum|sweep|clean|fold"}
            check(not g.dataset.eq("gotov").any(),"GOTOV mixed activity source without complete tick-level labels")
            check(not (g.visit.str.contains(pats[target],case=False,regex=True)|g.activity_family.str.contains(pats[target],case=False,regex=True)).any(),"LOAO history includes held-out activity")
        trssl=allowed_ssl_mask(ssl_pids,tid,known,holdout_but=(task=="loao" or (task=="lodo" and target=="but")))
        check(not(set(ssl_uids[trssl])&eid),"Test subject in pretraining")
        results.append({"task":task,"name":fold["name"],"n_train_subjects":len(tid),"n_test_subjects":len(eid),"n_train_windows":len(tr),"n_test_windows":len(te),"n_eligible_ssl_segments_before_inner_split":int(trssl.sum())})
    for ds,folds in m["task3_fewshot"].items():
        lodo=m["task2_lodo"][ds]; unseen=set(lodo["test_uids"]); source=set(lodo["train_uids"]); seen=set()
        for number,f in folds.items():
            ev=set(f["test_uids"]);check(not seen&ev and not source&ev,"Calibration test overlap");seen|=ev
            check(len(f["donor_draws_8"])==10,"Incorrect number of donor draws")
            for draw in f["donor_draws_8"]:
                donors=set(draw);check(len(draw)==8 and len(donors)==8 and donors<=unseen and not (donors&ev or donors&forbid or donors&source),"Invalid nested donors")
        check(seen==unseen,"Target calibration evaluation coverage mismatch")
    for u,v in m["task3_cross_visit_malaga"].items():
        visits=set(df.loc[df.uid.eq(u),"visit"])
        check(set(v["eval_visits"])|{v["calib_visit"]}==visits and v["calib_visit"] not in v["eval_visits"] and not v["calibration_labels"],"Cross-visit split")
        order=lambda x:int(x.rsplit("_",1)[-1])
        check(all(order(x)>order(v["calib_visit"]) for x in v["eval_visits"]),"Future visit used in calibration")
        if u in dev:check(v["joint_test_fold"]==m["task1_joint_multicenter_5fold"]["uid_to_fold"][u],"Cross-visit source contains evaluation person")
        else:check(u in test,"Unknown cross-visit person")
    return results

def main():
    df=read_windows();m=json.loads((SPLIT_DIR/"master_splits.json").read_text(encoding="utf-8"))
    pids,ssl=validate_ssl();inv=validate_store(df);folds=validate_splits(df,m,pids)
    result={"passed":True,"vault":"Not opened. Membership independently restricted to the ten allowlisted development studies. No vault identity or performance claim before freeze.","inventory":inv,"ssl":ssl,"folds":folds,"n_folds":len(folds),"window_sha256":m["window_sha256"],"store_sha256":file_digest(CACHE_DIR/"unified_dev_store.npz"),"manifest_sha256":file_digest(SPLIT_DIR/"master_splits.json")}
    dst=RESULT_DIR/"audit";dst.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(folds).to_csv(dst/"folds.csv",index=False)
    p=dst/"zero_leakage.json";temp=p.with_suffix(".tmp");temp.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8");temp.replace(p)
    print(f"PASS: {len(df)} windows, {df.uid.nunique()} people, {len(folds)} outer partitions; {len(pids)} SSL segments.")
def verify_artifacts():
    """Validate that the passed audit matches the exact artifact bytes used by this process."""
    from functools import lru_cache
    paths=[RESULT_DIR/"audit/zero_leakage.json", CACHE_DIR/"unified_windows.csv.gz", CACHE_DIR/"unified_dev_store.npz",
           SPLIT_DIR/"master_splits.json", CACHE_DIR/"but_ssl_daily.npz"]
    if not paths[0].is_file(): main()
    stamp=tuple((str(p),p.stat().st_mtime_ns,p.stat().st_size) for p in paths)
    if stamp!=getattr(verify_artifacts,"_verified",None):
        r=json.loads(paths[0].read_text(encoding="utf-8"))
        check(r.get("passed") is True,"Development audit did not pass")
        for p,h in zip(paths[1:],[r["window_sha256"],r["store_sha256"],r["manifest_sha256"],r["ssl"]["sha256"]]):
            check(file_digest(p)==h,"Artifact changed since audit: "+p.name)
        verify_artifacts._verified=stamp
    return True
if __name__=="__main__":main()

