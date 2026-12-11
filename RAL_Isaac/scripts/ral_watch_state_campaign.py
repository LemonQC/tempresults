#!/usr/bin/env python3
"""Monitor a running campaign without restarting it or importing Isaac."""
import argparse,json,time,sys
from pathlib import Path
from collections import Counter

def read(p):
    try:return json.loads(p.read_text())
    except (OSError,ValueError):return {}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--rounds",type=int)
    p.add_argument("--interval",type=float,default=2.)
    a=p.parse_args()
    root=a.dataset
    cached={}
    try:
        while True:
            cfg=read(root/"campaign_config.json")
            summary=read(root/"campaign_summary.json")
            groups=cfg.get("groups",[])
            replicas=cfg.get("replicas",1)
            rounds=a.rounds or summary.get("requested_rounds_per_group")
            if not groups or not rounds:
                print("Waiting for campaign configuration...",flush=True)
                time.sleep(a.interval);continue
            total=sum(len(g)*replicas*rounds for g in groups)
            drops=0;stable=0;labels=Counter();details=[];active=[];errors=[]
            for i,g in enumerate(groups):
                d=root/f"group_{i:02d}"
                files=sorted((d/"rounds").glob("round_*.json"))
                c=Counter()
                for f in files:
                    if f not in cached:
                        obj=read(f)
                        if "states" not in obj:continue
                        cached[f]=(obj.get("random_requested",len(g)*replicas),Counter(s.get("label","UNKNOWN") for s in obj["states"]))
                    count,lc=cached[f];drops+=count;c.update(lc)
                labels.update(c);stable+=sum(c.values())
                state="DONE" if len(files)>=rounds else "WAIT"
                if (d/"fatal.json").exists():
                    state="ERROR";errors.append(d.name)
                elif (d/"run.log").exists() and state!="DONE":
                    state="RUN"
                    live=read(d/"live_progress.json")
                    active.append((d.name,live))
                details.append(f"{d.name}: {len(files)}/{rounds} rounds | {state} | A={c['POSITIVE']} D={c['HARD_BOUNDED']} U={sum(c.values())-c['POSITIVE']-c['HARD_BOUNDED']}")
            pct=min(100.,100*drops/max(total,1));fill=int(pct/100*40)
            pos=labels["POSITIVE"];hard=labels["HARD_BOUNDED"];unknown=stable-pos-hard
            if sys.stdout.isatty():print("\033[2J\033[H",end="")
            print(f"RAL collection  {time.strftime('%H:%M:%S')}\n")
            print(f"[{'#'*fill}{'-'*(40-fill)}] {pct:6.2f}%  {drops}/{total} committed drops")
            print(f"Stable={stable} | Positive(A)={pos} | Hard(D)={hard} | Unknown={unknown} | Label yield={(pos+hard)/max(stable,1):.1%}\n")
            for line in details:print(line)
            for name,live in active:
                print(f"\n{name} live: round={live.get('round','?')} stage={live.get('stage','starting')} candidate={live.get('candidate','-')}/{live.get('max_candidates','-')} attempts={live.get('candidate_attempts','-')}")
                if isinstance(live.get("wall_time"),(int,float)):print(f"Last live update: {max(0,time.time()-live['wall_time']):.0f}s ago")
            if errors:print("Fatal file present:",", ".join(errors),"Inspect group run.log.")
            print("\nCtrl+C closes this monitor only.",flush=True)
            if all(line.split(" | ")[1]=="DONE" for line in details):break
            time.sleep(a.interval)
    except KeyboardInterrupt:pass
if __name__=="__main__":main()
