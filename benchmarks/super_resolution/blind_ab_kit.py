"""Standalone blind image-quality test (Python 3 standard library only).

Created: 2026-12-11
Purpose: shipped inside the zip made by `blind_ab.py export-kit` so an external
         rater can vote on Windows/macOS/Linux without the project. It contains
         no answers: only images named by trial number. At the end it writes a
         JSON of the votes, which `blind_ab.py ingest` scores against KEY.json.
Retention: PERMANENT (template copied into every exported kit)

Run:  python blind_test.py      (Windows: double-click START.bat)
"""

from datetime import datetime
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import platform
import re
import socket
import sys
import threading
import time
import webbrowser

HERE = Path(__file__).resolve().parent
KIT = json.loads((HERE / "kit.json").read_text(encoding="utf-8"))
IMAGES = HERE / "images"
PROGRESS = HERE / f"progress-{KIT['run']}.json"
CHOICES = ("left", "same", "right")
IMAGE = re.compile(r"^t\d{3}-[ab]\.png$")
LOCK = threading.Lock()


def load():
    if PROGRESS.exists():
        return json.loads(PROGRESS.read_text(encoding="utf-8"))
    return dict(rater=None, display=None, votes=[])


def store(data):
    tmp = PROGRESS.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, PROGRESS)


def current(data):
    """Votes after undos, keyed by trial."""
    votes = {}
    for v in data["votes"]:
        if v.get("undo"):
            votes.pop(v["trial"], None)
        else:
            votes[v["trial"]] = v
    return votes


def state(data):
    done = current(data)
    pending = [t for t in range(1, KIT["total"] + 1) if t not in done]
    return dict(total=KIT["total"], done=len(done), next=pending[0] if pending else None,
                rater=data.get("rater"), result=result_name(data) if not pending else None)


def slug(text):
    return re.sub(r"[^A-Za-z0-9_-]+", "-", text or "rater").strip("-")[:40] or "rater"


def result_name(data):
    return f"blind-test-result-{KIT['run']}-{slug(data.get('rater'))}.json"


def write_result(data):
    votes = current(data)
    result = dict(
        schema="isharescreen_blind_ab_votes_v1",
        run=KIT["run"], key_sha256=KIT["key_sha256"], total=KIT["total"],
        rater=data.get("rater"), display=data.get("display"),
        completed=datetime.now().astimezone().isoformat(timespec="seconds"),
        system=dict(os=platform.platform(), python=sys.version.split()[0]),
        votes=[dict(trial=t, choice=votes[t]["choice"], ms=votes[t].get("ms"), at=votes[t]["at"])
               for t in sorted(votes)],
        log=data["votes"],
    )
    path = HERE / result_name(data)
    path.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    return path


PAGE = r"""<!doctype html><html><meta charset="utf-8"><title>Blind image test</title>
<style>
 body{margin:0;background:#5f6368;color:#f1f3f4;font:14px system-ui,sans-serif}
 header{display:flex;gap:16px;align-items:center;padding:10px 16px;background:#3c4043;flex-wrap:wrap}
 #pair{display:flex;gap:12px;justify-content:center;padding:14px;visibility:hidden}
 figure{margin:0;text-align:center} figcaption{padding:4px;font-weight:600}
 img{display:block;image-rendering:pixelated;outline:1px solid #202124}
 #buttons{display:flex;gap:12px;justify-content:center;padding:6px}
 button{font:15px system-ui;padding:10px 22px;border-radius:6px;border:0;cursor:pointer}
 .vote{background:#e8eaed} .vote:hover{background:#fff} #undo{background:#9aa0a6}
 #start,#done{max-width:720px;margin:40px auto;background:#3c4043;padding:24px;border-radius:8px;line-height:1.6}
 input{font:15px system-ui;padding:8px;width:260px} .muted{color:#bdc1c6}
</style>
<div id="start" hidden>
 <h2>Blind image-quality test / 画质盲测</h2>
 <p>Each screen shows the same region processed two different ways. Pick the side that looks
 <b>better quality</b> (sharper, cleaner, closer to what the text/image should look like), or "same" if you
 cannot tell. Some pairs are identical on purpose. There are no right answers; please don't zoom the browser.</p>
 <p>每题左右是同一区域的两种处理结果。选择画质更好（更清楚、更干净、更接近原本样子）的一边；看不出就选“一样”。部分题目两边完全相同。请不要缩放浏览器。</p>
 <p>Keys / 按键: <b>←</b> left better / 左边好 · <b>↓</b> same / 一样 · <b>→</b> right better / 右边好 · <b>Backspace</b> undo / 撤销</p>
 <p>Your name / 名字: <input id="name"> <button id="go">Start / 开始</button></p>
 <p class="muted">Progress is saved; you can close the window and run the script again to continue.</p>
</div>
<header id="bar" hidden><b>Blind test</b><span id="progress"></span>
 <span class="muted">← left better · ↓ same · → right better · Backspace undo</span></header>
<div id="pair"><figure><figcaption>Left / 左</figcaption><img id="a"></figure>
<figure><figcaption>Right / 右</figcaption><img id="b"></figure></div>
<div id="buttons" hidden>
 <button class="vote" data-c="left">← Left better</button>
 <button class="vote" data-c="same">↓ Same</button>
 <button class="vote" data-c="right">Right better →</button>
 <button id="undo">Undo</button></div>
<div id="done" hidden><h2>Done — thank you! / 完成，谢谢！</h2>
 <p>Your result was saved next to the script as / 结果已保存在脚本所在文件夹：<br><b id="file"></b></p>
 <p>Please send that JSON file back. / 请把这个 JSON 文件发回。 <a id="dl" href="/api/result" download style="color:#8ab4f8">Download a copy / 下载</a></p>
 <p><button id="back">Undo last vote / 撤销最后一票</button></p></div>
<script>
let state=null, shown=0, busy=false;
const $=id=>document.getElementById(id);
const post=(u,b)=>fetch(u,{method:'POST',body:JSON.stringify(b||{})}).then(r=>r.json());
function fit(img){img.style.width=(img.naturalWidth/devicePixelRatio)+'px';}
async function load(){
  state=await (await fetch('/api/state')).json();
  if(!state.rater){ $('start').hidden=false; return; }
  $('start').hidden=true; $('progress').textContent=`${state.done} / ${state.total}`;
  if(state.next===null){ $('bar').hidden=$('buttons').hidden=true; $('pair').style.display='none';
    $('done').hidden=false; $('file').textContent=state.result; $('dl').download=state.result; busy=false; return; }
  $('done').hidden=true; $('bar').hidden=$('buttons').hidden=false; $('pair').style.display='flex';
  $('pair').style.visibility='hidden';
  const n=String(state.next).padStart(3,'0'), a=$('a'), b=$('b');
  await Promise.all([[a,'a'],[b,'b']].map(([img,s])=>new Promise(r=>{img.onload=()=>{fit(img);r()};img.src=`/img/t${n}-${s}.png`;})));
  $('pair').style.visibility='visible'; shown=performance.now(); busy=false;
}
async function vote(c){ if(busy||!state||!state.rater||state.next===null) return; busy=true;
  await post('/api/vote',{trial:state.next,choice:c,ms:Math.round(performance.now()-shown)}); load(); }
async function undo(){ if(busy) return; busy=true; await post('/api/undo'); load(); }
$('go').onclick=async()=>{ const name=$('name').value.trim(); if(!name) return $('name').focus();
  await post('/api/rater',{name,display:{dpr:devicePixelRatio,screen:[screen.width,screen.height],
    window:[innerWidth,innerHeight],agent:navigator.userAgent}}); load(); };
document.querySelectorAll('.vote').forEach(b=>b.onclick=()=>vote(b.dataset.c));
$('undo').onclick=undo; $('back').onclick=undo;
addEventListener('keydown',e=>{ if(!state||!state.rater) return;
  const c={ArrowLeft:'left',ArrowDown:'same',ArrowRight:'right'}[e.key];
  if(c){e.preventDefault();vote(c);} else if(e.key==='Backspace'){e.preventDefault();undo();}});
load();
</script></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, body, kind="application/json", status=200, extra=None):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            return self._send(PAGE, "text/html; charset=utf-8")
        with LOCK:
            data = load()
        if self.path == "/api/state":
            return self._send(state(data))
        if self.path == "/api/result":
            path = HERE / result_name(data)
            if state(data)["next"] is None and path.exists():
                return self._send(path.read_bytes(), "application/json",
                                  extra={"Content-Disposition": f'attachment; filename="{path.name}"'})
            return self._send({"error": "not finished"}, status=403)
        name = self.path.removeprefix("/img/")
        if self.path.startswith("/img/") and IMAGE.match(name) and (IMAGES / name).exists():
            return self._send((IMAGES / name).read_bytes(), "image/png")
        self._send({"error": "not found"}, status=404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        with LOCK:
            data = load()
            if self.path == "/api/rater":
                data["rater"] = str(body.get("name", "")).strip()[:80] or None
                data["display"] = body.get("display")
            elif self.path == "/api/vote":
                if body.get("choice") not in CHOICES or body.get("trial") != state(data)["next"]:
                    return self._send({"error": "vote for the current trial with left/same/right"}, status=400)
                data["votes"].append(dict(trial=body["trial"], choice=body["choice"],
                                          ms=body.get("ms"), at=time.time()))
            elif self.path == "/api/undo":
                done = current(data)
                if done:
                    last = max(done.values(), key=lambda v: v["at"])
                    data["votes"].append(dict(trial=last["trial"], undo=True, at=time.time()))
            else:
                return self._send({"error": "not found"}, status=404)
            store(data)
            now = state(data)
            if now["next"] is None:
                path = write_result(data)
                print(f"Finished. Result saved to: {path}", flush=True)
        self._send(now)


def free_port(preferred=8765):
    for port in (preferred, 0):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
                return s.getsockname()[1]
            except OSError:
                continue


def main():
    try:  # Windows consoles may not encode every path character
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    port = free_port()
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{port}/"
    print(f"Blind test running at {url}  (keep this window open; close it when finished)", flush=True)
    threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
