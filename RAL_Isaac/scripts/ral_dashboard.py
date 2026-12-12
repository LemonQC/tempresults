#!/usr/bin/env python3
"""Local, dependency-free RAL experiment dashboard. Read only; no simulator imports."""
import argparse, collections, json, math, mimetypes, re, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit, parse_qs

CACHE={}
COMMIT_CACHE={}
def commit_metrics(p):
    # Read each completed round once, cache only small scalar fields.
    key=str(p);st=p.stat();stamp=(st.st_mtime_ns,st.st_size)
    old=COMMIT_CACHE.get(key)
    if old and old[0]==stamp:return old[1]
    d=read(p) or {};small={k:d.get(k) for k in ('random_requested','stable_random','wall_seconds')}
    COMMIT_CACHE[key]=(stamp,small);return small

def read(p):
    try:
        st=p.stat();key=str(p)
        stamp=(st.st_mtime_ns,st.st_size)
        old=CACHE.get(key)
        if old and old[0]==stamp:return old[1]
        x=json.loads(p.read_text())
        # Do not cache huge commit state/candidate arrays.
        if st.st_size<2_000_000:CACHE[key]=(stamp,x)
        return x
    except (OSError,ValueError):return None
def finite(v):
    return v if isinstance(v,(int,float)) and math.isfinite(v) else None
def n(d,k):
    v=finite(d.get(k));return int(v) if v is not None else 0
def rate(a,b):return 100*a/b if b else None
def cat(oid):
    try:
        k=int(oid.rsplit("_",1)[1])
        if oid.startswith("gomp_seen_"):return "YCB" if k<11 else "GraspFactory" if k<50 else "DGN"
        if oid.startswith("gomp_unseen_"):return "DGN" if k<5 else "GraspFactory"
    except (ValueError,IndexError):pass
    return "Other"

def runs(root):
    out=[]
    for p in sorted(root.iterdir(),key=lambda q:q.name) if root.is_dir() else []:
        if not p.is_dir() or p.is_symlink():continue
        files=[p/"campaign_summary.json",p/"campaign_config.json",p/"campaign_plan.json",p/"online_progress.json"]
        if not any(x.is_file() for x in files):continue
        if not ((p/"batches").is_dir() or any(p.glob("visit_*")) or any(p.glob("group_*")) or "ppo" in p.name or "interaction" in p.name or "spatial" in p.name):continue
        m=max((x.stat().st_mtime for x in files if x.is_file()),default=0)
        summary=read(files[0]) or {};config=read(files[1]) or read(files[2]) or {}
        protocol=summary.get("protocol",config.get("protocol",""))
        if "grasp_reliability" in p.name or "matched_v4_v5" in protocol:continue
        out.append(dict(name=p.name,mtime=m,protocol=protocol))
    return sorted(out,key=lambda q:q["mtime"],reverse=True)

def epstats(e):
    out=collections.Counter();objects=collections.defaultdict(collections.Counter)
    if not e:return out,objects
    ids=e.get("object_ids",[])
    def get(k,i,default=False):
        a=e.get(k,[])
        return a[i] if i<len(a) else default
    for i,oid in enumerate(ids):
        if not get("ready",i):continue
        direct=bool(get("direct_baseline_success",i));success=bool(get("ppo_success",i))
        dk=bool(get("direct_baseline_known",i));tk=bool(get("terminal_known",i))
        strict=dk and tk and not get("unknown",i)
        actions=int(get("interaction_count",i,0));inter=actions>0
        eligible=bool(get("eligible",i));lost=bool(get("lost",i))
        metrics=dict(matched=1,direct_success=int(direct),policy_success=int(success),interaction_episodes=int(inter),interaction_success=int(inter and success),actions=actions,strict_pair=int(strict),strict_direct=int(strict and direct),strict_policy=int(strict and success),strict_rescue=int(strict and inter and not direct and success),strict_regression=int(strict and direct and not success),terminal_unknown=int(not tk),control_failure=int(get("control_failure",i)),lost=int(lost),eligible=int(eligible),reward_sum=(10*int(success)-int(lost)-.01*actions) if eligible else 0)
        out.update(metrics);objects[oid].update(metrics)
    return out,objects

def build(root):
    summary=read(root/"campaign_summary.json") or {}
    config=read(root/"campaign_config.json") or read(root/"campaign_plan.json") or read(root/"collection_config.json") or {}
    visits=sorted(p for p in root.glob("visit_*") if p.is_dir() and re.fullmatch(r"visit_\d+",p.name))
    if summary.get("protocol")=="ral_spatial_state_campaign_v1":
        current=None
        if visits:
            v=visits[-1];current=dict(visit=v.name,committed=len(list((v/"rounds").glob("round_*.json"))),planned=(read(v/"visit_meta.json") or {}).get("rounds"),live=read(v/"live_progress.json") or {})
        return dict(name=root.name,spatial=True,status=summary.get("status"),protocol=summary.get("protocol"),spatial_summary=summary,current=current,last_committed=(root/"campaign_summary.json").stat().st_mtime,totals={},history=[],config=config)
    if (root/"batches").is_dir():visits=[root]+visits
    history=[];global_objects={};totals={};triple=collections.Counter();archive_objects={}
    last=0;commits=0;pending=0;current=None
    visits_info=[]
    for visit in visits:
        meta=read(visit/"visit_meta.json") or {}
        result=read(visit/"visit_result.json") or read(visit/"summary.json") or {}
        done={int(p.stem.split("_")[-1]):p for p in (visit/"rounds").glob("round_*.json") if re.fullmatch(r"round_\d+",p.stem)}
        visits_info.append(dict(name=visit.name,completed=len(done),planned=meta.get("rounds"),status=result.get("status","NO_FINAL_REPORT"),returncode=result.get("returncode"),objects=len(meta.get("objects",[])),stop_reason=result.get("worker_stop_reason") or result.get("stop_reason")))
        commits+=len(done)
        local={}
        for batch in sorted((visit/"batches").glob("r*")):
            match=re.fullmatch(r"r(\d+)_(ppo|random_interaction)",batch.name)
            if not match:continue
            r=int(match[1]);kind="PPO" if match[2]=="ppo" else "Random"
            pp=batch/"ppo_update.json"
            if not pp.is_file():continue
            if r not in done:
                pending+=1;continue # only durable committed rounds
            d=read(pp);e=read(batch/"episode_outcomes.json")
            if not d or not e:continue
            if kind=="PPO" and not d.get("training",True):continue
            if kind=="Random" and d.get("training",False):continue
            m,objects=epstats(e)
            if not e.get("object_ids"):
                # Old pre-V6 runs have no object identifiers; retain logged totals.
                m.update(matched=n(d,"valid_rollouts"),direct_success=n(d,"direct_baseline_success"),policy_success=n(d,"physical_success"),interaction_success=n(d,"interaction_success"),interaction_episodes=n(d,"interaction_trials"),actions=n(d,"interaction_attempts"),strict_pair=n(d,"paired_known"),strict_direct=n(d,"paired_direct_success"),strict_policy=n(d,"paired_ppo_success"),strict_rescue=n(d,"rescued"),strict_regression=n(d,"regressed"),control_failure=n(d,"control_failures"),lost=n(d,"object_lost"))
            a=read(batch/"interaction_archive_summary.json") or {}
            commit=commit_metrics(done[r])
            st=pp.stat().st_mtime;last=max(last,st)
            row=dict(visit=visit.name,round=r+1,method=kind,time=st,initial_requested=n(commit,"random_requested"),stable_initial=n(commit,"stable_random"),wall_seconds=finite(commit.get("wall_seconds")),updates=n(d,"updates") if kind=="PPO" else 0,ppo_samples=n(d,"ppo_samples") if kind=="PPO" else 0,cumulative_ppo_samples=n(d,"cumulative_ppo_samples") if kind=="PPO" else 0,loss=finite(d.get("loss")) if kind=="PPO" else None,**dict(m))
            for k in ("transitions","valid_transitions","meaningful_motion","valid_terminal_labeled","valid_strict_paired","bytes"):row[k]=n(a,k)
            history.append(row);local.setdefault(r,{})[kind]=e
            t=totals.setdefault(kind,collections.Counter());t.update(m)
            for k in ("initial_requested","stable_initial","transitions","valid_transitions","meaningful_motion","valid_terminal_labeled","valid_strict_paired","bytes"):t[k]+=row[k]
            t["rounds"]+=1;t["ppo_samples"]+=row["ppo_samples"]
            t["updates"]=max(t["updates"],row["updates"])
            t["cumulative_ppo_samples"]=max(t["cumulative_ppo_samples"],row["cumulative_ppo_samples"])
            for oid,c in objects.items():global_objects.setdefault(kind,{}).setdefault(oid,collections.Counter()).update(c)
        for pair in local.values():
            if not ("PPO" in pair and "Random" in pair):continue
            e,f=pair["PPO"],pair["Random"]
            if e.get("initial_state_ids")!=f.get("initial_state_ids") or e.get("env_ids")!=f.get("env_ids"):continue
            for i,(x,y) in enumerate(zip(e["ready"],f["ready"])):
                if not x or not y:continue
                if e["direct_baseline_success"][i]!=f["direct_baseline_success"][i]:continue
                triple["matched"]+=1
                triple["direct_success"]+=int(e["direct_baseline_success"][i]);triple["random_success"]+=int(f["ppo_success"][i]);triple["ppo_success"]+=int(e["ppo_success"][i])
        progress=read(visit/"online_progress.json") or {}
        live=read(visit/"live_progress.json") or {}
        if progress or done or live or meta:
            current=dict(visit=visit.name,committed=len(done),planned=meta.get("rounds"),latest=progress.get("latest"),live=live)
    history.sort(key=lambda x:(x["visit"],x["round"],x["method"]))
    for i,h in enumerate(history):h["sequence"]=i+1
    # Prefer supervisor's actual per-object archive counts; episode logs do not
    # carry per-object valid point cloud counts.
    if summary.get("by_object") and "interaction_archives" in summary:
        archive_objects=summary["by_object"]
    return dict(name=root.name,protocol=summary.get("protocol",config.get("protocol","")),status=summary.get("status","NO_CAMPAIGN_SUMMARY"),summary_updated=(root/"campaign_summary.json").stat().st_mtime if (root/"campaign_summary.json").is_file() else None,last_committed=last or None,elapsed_s=summary.get("elapsed_this_launch_s",summary.get("elapsed_seconds")),free_gib=summary.get("free_gib"),committed_rounds=commits,pending_reports=pending,current=current,config=config,history=history,totals={k:dict(v) for k,v in totals.items()},objects={k:{oid:dict(c) for oid,c in v.items()} for k,v in global_objects.items()},archive_objects=archive_objects,triple=dict(triple),visits=visits_info,source="Committed local episode logs; no unseen/frozen test claim.")
def self_test():
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/"demo";v=p/"visit_00000";b=v/"batches"/"r0000000_random_interaction";b.mkdir(parents=True);(v/"rounds").mkdir()
        def w(f,x):f.write_text(json.dumps(x))
        w(v/"rounds"/"round_0000000.json",dict(random_requested=2,stable_random=2))
        w(b/"ppo_update.json",dict(training=False,round=0))
        w(b/"episode_outcomes.json",dict(object_ids=["gomp_seen_005","gomp_seen_007"],ready=[True,True],direct_baseline_success=[False,True],ppo_success=[True,False],direct_baseline_known=[True,True],terminal_known=[True,True],interaction_count=[1,2],eligible=[True,True],unknown=[False,False],lost=[False,False]))
        w(b/"interaction_archive_summary.json",dict(transitions=3,valid_transitions=3))
        x=build(p);t=x["totals"]["Random"]
        assert x["committed_rounds"]==1 and t["strict_rescue"]==1 and t["strict_regression"]==1
        assert t["policy_success"]==1 and t["valid_transitions"]==3 and abs(t["reward_sum"]-9.97)<1e-8
        print("RAL_DASHBOARD_SELF_TEST_PASS")
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,default=Path("datasets"));p.add_argument("--host",default="127.0.0.1",help="Bind address; use 0.0.0.0 only on trusted networks");p.add_argument("--port",type=int,default=8765);p.add_argument("--self-test",action="store_true");a=p.parse_args()
    if a.self_test:self_test();return
    root=a.root.resolve();html=Path(__file__).with_name("ral_dashboard.html")
    if not html.is_file():raise FileNotFoundError(html)
    class Handler(BaseHTTPRequestHandler):
        def send(self,body,typ="application/json; charset=utf-8",status=200):
            if not isinstance(body,bytes):body=json.dumps(body,allow_nan=False,ensure_ascii=False).encode()
            self.send_response(status);self.send_header("Content-Type",typ);self.send_header("Content-Length",str(len(body)));self.send_header("Cache-Control","no-store");self.end_headers();self.wfile.write(body)
        def do_GET(self):
            u=urlsplit(self.path)
            try:
                if u.path=="/":self.send(html.read_bytes(),"text/html; charset=utf-8");return
                if u.path=="/api/runs":self.send(runs(root));return
                if u.path=="/api/run":
                    name=parse_qs(u.query).get("name",[""])[0]
                    if not name or Path(name).name!=name or name in (".",".."):self.send({"error":"Invalid run"},status=400);return
                    p=(root/name).resolve()
                    if p.parent!=root or not p.is_dir():self.send({"error":"Unknown run"},status=404);return
                    self.send(build(p));return
                self.send({"error":"Not found"},status=404)
            except (BrokenPipeError,ConnectionResetError):pass
            except Exception as exc:self.send({"error":str(exc)},status=500)
        def log_message(self,*args):pass
    print("RAL dashboard listening: http://"+a.host+":"+str(a.port),flush=True)
    if a.host!="127.0.0.1":print("Warning: dashboard has no authentication; restrict access to trusted networks.",flush=True)
    ThreadingHTTPServer((a.host,a.port),Handler).serve_forever()
if __name__=="__main__":main()
