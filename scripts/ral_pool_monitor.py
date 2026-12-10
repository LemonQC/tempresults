#!/usr/bin/env python3
"""Read-only browser dashboard for ral_expanded_pool.py. No GPU imports.

Serve on loopback by default; use SSH port forwarding for remote access.
Read only the selected run's atomic NPZ and JSON files and optional log tail.
"""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import time
import numpy as np

HTML=r"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RAL · 扩展任务池监控</title>
<style>
*{box-sizing:border-box}body{background:#f2f5f9;color:#17283b;font:14px system-ui,sans-serif;margin:0;padding:24px}main{max-width:1150px;margin:auto}h1{font-size:24px;margin:0 0 6px}h2{font-size:17px;margin:0 0 12px}.muted{color:#66758b;font-size:13px}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin:18px 0}.card,section{background:white;border:1px solid #dbe3ec;border-radius:10px;padding:16px}.value{font-size:28px;font-weight:650;margin:7px 0;font-variant-numeric:tabular-nums}.bar{height:12px;background:#e8eef5;border-radius:6px;overflow:hidden;margin:9px 0 14px}.bar div{background:#2679bc;height:100%;transition:width .3s}section{margin-bottom:12px}.row{display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:12px}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{padding:7px 2px;border-bottom:1px solid #e8eef5;text-align:right}td:first-child,th:first-child{text-align:left}pre{background:#142333;color:#d7e7f6;white-space:pre-wrap;overflow-wrap:anywhere;max-height:380px;overflow:auto;padding:12px;border-radius:6px;margin:0;font-size:12px}svg{width:100%;height:auto}.ok{color:#087b5d}.warn{color:#a45a14}
</style><main>
<div class="row"><div><h1>RAL · 大规模任务池监控</h1><div class="muted" id="run"></div></div><div><strong id="status">连接中</strong><div class="muted" id="stamp"></div></div></div>
<div class="cards" id="cards"></div>
<section><h2>总任务池进度</h2><div id="total"></div></section>
<div class="grid"><section><h2>全局随机任务池</h2><div id="random"></div></section><section><h2>逆向扰动任务池</h2><div id="reverse"></div></section></div>
<section><h2>每批累计有效状态</h2><div id="chart" class="muted">等待日志数据</div></section>
<section><h2>最近关键日志</h2><pre id="log">等待日志</pre></section>
<p class="muted">每3秒刷新。有效数量来自已提交的原子检查点，并非生成尝试数。没有新检查点不代表程序停止；静置、IK和碰撞筛选期间进度可能暂时不变。两类池分别去重。</p>
</main><script>
const el=id=>document.getElementById(id);
const fmt=v=>Number.isFinite(v)?v.toLocaleString('en-US'):'—';
function bar(n,t){let p=t?Math.min(n/t*100,100):0;return '<div class="row"><b>'+fmt(n)+' / '+fmt(t)+'</b><b>'+p.toFixed(1)+'%</b></div><div class="bar"><div style="width:'+p+'%"></div></div>'}
function card(label,v,sub){return '<div class="card"><div class="muted">'+label+'</div><div class="value">'+fmt(v)+'</div><div class="muted">'+sub+'</div></div>'}
function pool(m){return bar(m.accepted,m.target)+'<table>'+[['生成批次',m.batches],['累计生成',m.raw],['静置通过',m.settled],['宽邻域之外',m.outside_proxy],['近物体初始化通过',m.near],['最终保留',m.accepted]].map(r=>'<tr><td>'+r[0]+'</td><td>'+fmt(r[1])+'</td></tr>').join('')+'</table>'}
function draw(rows,targets){
 if(!rows.length){el('chart').textContent='等待首个生成批次完成';return;}
 let w=900,h=200,left=55,right=20,top=12,bottom=30,max=Math.max(1,...rows.map(r=>r.batches||0));
 let yMax=Math.max(1,targets.random||0,targets.reverse||0,...rows.map(r=>r.accepted||0));
 let x=v=>left+(w-left-right)*v/max,y=v=>top+(h-top-bottom)*(1-v/yMax);
 let parts=['<svg viewBox="0 0 '+w+' '+h+'" role="img" aria-label="任务池增长曲线">'];
 for(let i=0;i<=4;i++){let v=yMax*i/4;parts.push('<path d="M'+left+' '+y(v)+' H'+(w-right)+'" stroke="#e3eaf2"/><text x="'+(left-7)+'" y="'+(y(v)+4)+'" text-anchor="end" fill="#66758b" font-size="11">'+Math.round(v)+'</text>')}
 for(let i=0;i<=4;i++){let v=max*i/4;parts.push('<text x="'+x(v)+'" y="'+(h-10)+'" text-anchor="middle" fill="#66758b" font-size="11">'+Math.round(v)+'</text>')}
 for(let [mode,color] of [['random','#2679bc'],['reverse','#0a8a6e']]){let r=rows.filter(x=>x.mode===mode);if(!r.length)continue;parts.push('<polyline fill="none" stroke="'+color+'" stroke-width="2.5" points="'+r.map(v=>x(v.batches)+','+y(v.accepted)).join(' ')+'"/>');for(let v of r)parts.push('<circle cx="'+x(v.batches)+'" cy="'+y(v.accepted)+'" r="2.5" fill="'+color+'"/>')}
 parts.push('</svg><div class="muted">横轴：各自生成批次　<span style="color:#2679bc">● 随机</span>　<span style="color:#0a8a6e">● 逆向</span></div>');el('chart').innerHTML=parts.join('');
}
let busy=false;
async function refresh(){if(busy)return;busy=true;try{
 let r=await fetch('/api/status',{cache:'no-store'});if(!r.ok)throw Error('HTTP '+r.status);let d=await r.json();
 el('run').textContent=d.run;el('status').textContent=d.status;el('status').className=d.status==='READY'?'ok':'';
 el('stamp').textContent='刷新：'+new Date().toLocaleTimeString()+(d.age_s==null?'':' · 检查点 '+Math.round(d.age_s)+' 秒前');
 el('cards').innerHTML=card('GPU稳定去重成功经验',d.refs,'原始成功：'+fmt(d.reference_source))+card('独立评估状态',d.eval,'候选：'+fmt(d.test_source))+card('有效训练任务',d.random.accepted+d.reverse.accepted,'两类池分别去重')+card('准备并行环境',d.envs,'非 PPO 训练');
 el('total').innerHTML=bar(d.random.accepted+d.reverse.accepted,d.random.target+d.reverse.target);
 for(let m of ['random','reverse'])el(m).innerHTML=pool(d[m]);
 draw(d.history,{random:d.random.target,reverse:d.reverse.target});el('log').textContent=d.log||d.warning||'等待日志';
 }catch(e){el('status').textContent='读取失败：'+e.message;el('status').className='warn'}finally{busy=false}}
refresh();setInterval(refresh,3000);
</script></html>"""


def load_status(run,log):
    cfg={}
    p=run/"config.json"
    if p.exists():cfg=json.loads(p.read_text())
    exp=cfg.get("expanded_pool",{})
    settings=cfg.get("settings",{})
    out=dict(run=str(run),status="等待初始化或首个检查点",envs=settings.get("envs"),
             refs=None,eval=None,reference_source=None,test_source=None,age_s=None,
             history=[],log="",warning="")
    for m in ("random","reverse"):
        out[m]=dict(accepted=0,target=exp.get(m+"_target",0))
    p=run/"pool_progress.npz"
    if p.exists():
        try:
            with np.load(p,allow_pickle=False) as f:
                s=json.loads(str(f["counters"].item()))
                out.update(refs=len(f["refs"]),eval=len(f["eval"]),reference_source=s.get("reference_source"),
                           test_source=s.get("test_source"),status="任务池构建中（最近检查点）")
                for m in ("random","reverse"):
                    out[m].update(s[m],accepted=len(f[m]))
            out["age_s"]=max(0,time.time()-p.stat().st_mtime)
        except (OSError,ValueError,KeyError) as exc:
            out["warning"]="检查点暂时不可读："+str(exc)
    p=run/"pool_report.json"
    if p.exists():
        report=json.loads(p.read_text())
        out["status"]=report.get("status",out["status"])
        out["refs"]=report.get("reference_count",out["refs"])
        out["eval"]=report.get("test",{}).get("accepted",out["eval"])
        for m in ("random","reverse"):out[m].update(report.get("pools",{}).get(m,{}))
    if log and log.exists():
        with log.open("rb") as f:
            f.seek(max(0,log.stat().st_size-512*1024))
            lines=f.read().decode("utf-8",errors="replace").splitlines()
        key=[]
        for line in lines:
            if "RAL_EXPANDED_POOL" in line or "Error" in line or "Traceback" in line:
                key.append(line)
            marker="RAL_EXPANDED_POOL_PROGRESS "
            if marker in line:
                try:
                    v=json.loads(line.split(marker,1)[1])
                    if v.get("mode") in ("random","reverse"):out["history"].append(v)
                except ValueError:pass
        out["log"]="\n".join(key[-15:] or lines[-10:])
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",required=True,type=Path)
    p.add_argument("--log",type=Path)
    p.add_argument("--host",default="127.0.0.1")
    p.add_argument("--port",type=int,default=8769)
    a=p.parse_args()
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path=="/":
                data=HTML.encode();kind="text/html; charset=utf-8"
            elif self.path=="/api/status":
                try:data=json.dumps(load_status(a.run,a.log),ensure_ascii=False,allow_nan=False).encode()
                except Exception as e:
                    self.send_error(503,str(e));return
                kind="application/json; charset=utf-8"
            else:self.send_error(404);return
            self.send_response(200);self.send_header("Content-Type",kind)
            self.send_header("Cache-Control","no-store");self.send_header("Content-Length",str(len(data)))
            self.end_headers();self.wfile.write(data)
        def log_message(self,*args):pass
    server=ThreadingHTTPServer((a.host,a.port),Handler)
    print(f"RAL_POOL_MONITOR http://{a.host}:{a.port} run={a.run}",flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()

if __name__=="__main__":main()
