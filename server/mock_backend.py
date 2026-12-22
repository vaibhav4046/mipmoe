"""TEST FIXTURE ONLY — a deterministic fake OpenAI backend.

This is NOT a language model. It exists so the guardrail proxy, SSE passthrough,
Playwright verification, and ReSkill loop can be exercised end-to-end on a
machine with no GPU, no llama-server, and no multi-GB weights.

Start with:  python -m uvicorn scripts.mock_backend:app --port 8081
"""
from __future__ import annotations

import json
import os
import time

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

app = FastAPI(title="MipMoE Mock Backend (test fixture)", version="1.0.0")
MODEL_ID = os.environ.get("MIPMOE_ACTIVE_MODEL", "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ2_XXS")
THINK_S = float(os.environ.get("MIPMOE_MOCK_THINK_S", "0.02"))

APPLE_HTML = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Apple — Think Different</title>
<style>
*{box-sizing:border-box}body{margin:0;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;color:#1d1d1f;background:#fff}
nav{position:sticky;top:0;z-index:9;display:flex;gap:26px;align-items:center;padding:14px 5vw;background:rgba(255,255,255,.78);backdrop-filter:blur(18px);border-bottom:1px solid #e5e5e7}
nav b{font-size:19px;letter-spacing:-.4px}nav a{color:#1d1d1f;text-decoration:none;font-size:13px}
.hero{text-align:center;padding:90px 5vw;background:linear-gradient(180deg,#fafafa,#fff)}
.hero h1{font-size:clamp(34px,6vw,72px);letter-spacing:-3px;margin:0 0 14px}
.hero p{font-size:20px;color:#6e6e73;max-width:620px;margin:0 auto 26px}
.cta{display:inline-block;margin:0 8px;padding:12px 22px;border-radius:999px;background:#0071e3;color:#fff;text-decoration:none;font-weight:600}
.cta.alt{background:#e8e8ed;color:#1d1d1f}
.grid{display:grid;grid-template-columns:repeat(2,1fr);gap:18px;padding:0 5vw 70px}
.card{border-radius:22px;padding:38px;min-height:240px;background:#f5f5f7}
.card:nth-child(2){background:linear-gradient(145deg,#1d293d,#3a5a80);color:#fff}
.card h2{font-size:30px;margin:0 0 10px;letter-spacing:-1px}.card p{color:inherit;opacity:.75;max-width:38ch}
footer{border-top:1px solid #e5e5e7;padding:36px 5vw;color:#6e6e73;font-size:12px}
footer div{columns:4;column-gap:30px;max-width:1100px}
#modal{position:fixed;inset:0;display:flex;align-items:center;justify-content:center;background:rgba(0,0,0,.55);z-index:20}
#modal[hidden]{display:none}
#modal .panel{background:#fff;border-radius:18px;padding:30px;max-width:420px;text-align:center}
#modal button{cursor:pointer;border:0;border-radius:99px;padding:10px 20px;background:#0071e3;color:#fff;font-size:14px}
@media(max-width:600px){nav{gap:10px;padding:10px 4vw;overflow-x:auto;white-space:nowrap}.grid{grid-template-columns:1fr;padding:0 4vw 40px}footer div{columns:1}.hero{padding:60px 5vw}}
</style></head><body>
<nav><b>&#63743;</b><a href="#store">Store</a><a href="#mac">Mac</a><a href="#ipad">iPad</a><a href="#watch">Watch</a><a href="#air">AirPods</a><a href="#support">Support</a></nav>
<section class="hero"><h1>Hello, Apple Intelligence.</h1>
<p>Write, summarize and create with intelligence built right into the things you do every day. Thoughtfully designed. Remarkably capable.</p>
<a class="cta" href="#store">Buy</a><a class="cta alt" href="#mac">Learn more</a></section>
<section class="grid" id="store">
<div class="card"><h2>iPhone</h2><p>A camera that sees more. A chip that does more. A battery that lasts all day. The newest iPhone is built for the way you actually live.</p></div>
<div class="card" id="mac"><h2>MacBook Pro</h2><p>The most advanced Mac laptops for people who demand extraordinary performance, beautiful displays and all-day battery life.</p></div>
<div class="card" id="ipad"><h2>iPad Air</h2><p>Light, fast and incredibly versatile. With the Apple Pencil and a magical keyboard it becomes whatever you need it to be.</p></div>
<div class="card" id="watch"><h2>Apple Watch</h2><p>A powerful health companion on your wrist. Track workouts, sleep and heart health with precision and style.</p></div>
</section>
<section id="air" style="text-align:center;padding:40px 5vw"><h2>AirPods Max</h2><p>High-fidelity audio. Active noise cancellation. A listening experience that puts you in the center of the music.</p></section>
<div id="modal" hidden><div class="panel"><h2>Preview</h2><p>Product preview opened from the primary call to action.</p><button id="modal-close">Close</button></div></div>
<footer id="support"><div><p>Apple, the Apple logo and iPhone are trademarks of Apple Inc.</p><p>Privacy policy · Terms of Use · Sales and Support · Contact Apple</p><p>Copyright 2026 Apple Inc. All rights reserved.</p><p>This page is an independent engineering demonstration, not affiliated with Apple.</p></div></footer>
<script>
document.querySelectorAll('.cta').forEach(function(button){
  button.addEventListener('click', function(event){
    event.preventDefault();
    var modal = document.getElementById('modal');
    modal.querySelector('h2').textContent = button.textContent.trim() + ' preview';
    modal.hidden = false;
  });
});
document.getElementById('modal-close').addEventListener('click', function(){
  document.getElementById('modal').hidden = true;
});
</script>
</body></html>"""

PERPLEXITY_HTML = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Perplexity — Search</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#0f1115;color:#e8e9ed;font-family:ui-sans-serif,system-ui,sans-serif}
aside{position:fixed;left:0;top:0;bottom:0;width:244px;background:#15171d;border-right:1px solid #262932;padding:18px;transition:transform .25s}
aside.hidden{transform:translateX(-100%)}aside b{font-size:18px}aside ul{list-style:none;padding:0;color:#a9adba;font-size:13px}aside li{padding:9px 4px}
main{margin-left:244px;padding:26px;transition:margin .25s}main.wide{margin-left:0}
button{cursor:pointer;background:#20808d;color:#fff;border:0;border-radius:8px;padding:8px 14px}
#toggle{background:#262932;margin-bottom:18px}
 composer{display:block;max-width:760px;margin:14vh auto 0;text-align:center}
composer h1{font-size:32px;color:#d7dbe6}
.box{display:flex;flex-wrap:wrap;gap:8px;background:#1c1f27;border:1px solid #303542;border-radius:14px;padding:10px}
input{flex:1;min-width:0;width:100%;background:transparent;border:0;color:#fff;font-size:16px;outline:none;padding:8px}
.chip{font-size:12px;color:#9aa0b0;border:1px solid #343947;border-radius:99px;padding:6px 10px}
#answer{max-width:760px;margin:26px auto;line-height:1.75}.src{color:#6cc7d6;text-decoration:none}
.card{border:1px solid #2c313d;border-radius:12px;padding:12px;margin:10px 0;font-size:13px;color:#b7bdcc}
@media(max-width:600px){aside{width:200px}main{margin-left:0;padding:16px}composer{margin-top:36px}}
</style></head><body>
<aside id="side"><header style="font-size:18px">&#9670; Perplexity</header><button id="toggle">Collapse sidebar</button>
<ul><li>&#43; New Thread</li><li>Today at Home</li><li>What is an MoE model?</li><li>Memory bandwidth basics</li><li>Fast local inference</li><li>Settings</li></ul></aside>
<main id="main"><section><composer><h1>What do you want to know?</h1>
<div class="box"><input id="q" placeholder="Ask anything..." /><span class="chip">Focus</span><span class="chip">Attach</span><button id="go">Ask</button></div>
<p style="color:#7d8390;font-size:12px">Answers include sources you can inspect. Press Ask to see a simulated streaming response.</p></composer></section>
<div id="answer"></div></main>
<script>
const q=document.getElementById('q'),go=document.getElementById('go'),answer=document.getElementById('answer');
go.addEventListener('click',()=>{const text=q.value.trim()||'How does sparse MoE inference work?';
answer.innerHTML='<h2>'+text+'</h2><p id="stream"></p><div class="card">[1] arXiv:2504.05897 — HybriMoE: hybrid CPU-GPU scheduling and cache management.</div><div class="card">[2] llama.cpp — MoE cache and hybrid offload documentation.</div>';
const out='Sparse mixture-of-experts models activate only a small subset of parameters per token. Systems such as HybriMoE show that hybrid CPU-GPU scheduling with score-based expert caching improves decode throughput substantially. <a class="src" href="#">[1]</a> The practical limit on small machines is memory bandwidth, not arithmetic throughput. <a class="src" href="#">[2]</a>';
let i=0;const t=setInterval(()=>{document.getElementById('stream').innerHTML=out.slice(0,i+=4);if(i>=out.length)clearInterval(t);},16);});
document.getElementById('toggle').onclick=()=>{document.getElementById('side').classList.toggle('hidden');document.getElementById('main').classList.toggle('wide');};
</script></body></html>"""

ZOMBIE_HTML = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Dead Sector — 3D Zombie FPS</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#07090c;color:#dfe7f2;font-family:ui-monospace,monospace;overflow:hidden}
canvas{display:block;width:100vw;height:100vh;background:#0b1016}
#hud{position:fixed;inset:0;pointer-events:none;padding:18px;font-size:14px}
#hud .row{display:flex;gap:22px}.box{background:rgba(8,12,18,.7);border:1px solid #2b3a4d;padding:8px 12px;border-radius:8px}
#overlay{position:fixed;inset:0;display:flex;align-items:center;justify-content:center;background:rgba(4,6,9,.85)}
#panel{text-align:center;border:1px solid #2b3a4d;background:#101620;padding:30px 42px;border-radius:14px}
#panel h1{margin:0 0 8px;letter-spacing:4px}button{cursor:pointer;padding:12px 26px;background:#c8463d;color:#fff;border:0;border-radius:8px;font-weight:700}
</style></head><body>
<canvas id="game" width="1024" height="640"></canvas>
<header id="hud"><div class="row"><section class="box">Health: <span id="health">100</span></section><section class="box">Wave: <span id="wave">1</span></section><section class="box">Score: <span id="score">0</span></section><section class="box">Ammo: <span id="ammo">30</span></section><button id="restart" style="position:fixed;right:18px;top:18px;pointer-events:auto">Restart</button></div></header>
<div id="overlay"><div id="panel"><h1>DEAD SECTOR</h1><p>WASD to move · mouse click to fire · R to reload</p><button id="start">Start / Restart</button></div></div>
<script>
(function(){
const c=document.getElementById('game'),ctx=c.getContext('2d');
const ui={health:document.getElementById('health'),wave:document.getElementById('wave'),score:document.getElementById('score'),ammo:document.getElementById('ammo')};
let running=false,health=100,wave=1,score=0,ammo=30,px=c.width/2,py=c.height/2;
const keys={},zombies=[];
window.addEventListener('keydown',e=>{keys[e.key.toLowerCase()]=true;if(e.key.toLowerCase()==='r')ammo=30;});
window.addEventListener('keyup',e=>{keys[e.key.toLowerCase()]=false;});
c.addEventListener('mousedown',()=>{if(!running||ammo<=0)return;ammo--;zombies.forEach(z=>{if(Math.hypot(z.x-px,z.y-py)<70){z.x=-200;score+=10;}});});
document.getElementById('start').onclick=()=>{running=true;health=100;wave=1;score=0;ammo=30;zombies.length=0;
for(let i=0;i<6;i++)zombies.push({x:60+i*150,y:120+(i%3)*140});document.getElementById('overlay').style.display='none';};
document.getElementById('restart').onclick=()=>document.getElementById('start').click();
function frame(){
ctx.fillStyle='#0b1016';ctx.fillRect(0,0,c.width,c.height);
ctx.strokeStyle='#1d2a38';ctx.lineWidth=1;for(let x=0;x<c.width;x+=64){ctx.beginPath();ctx.moveTo(x,0);ctx.lineTo(x,c.height);ctx.stroke();}
for(let y=0;y<c.height;y+=64){ctx.beginPath();ctx.moveTo(0,y);ctx.lineTo(c.width,y);ctx.stroke();}
if(running){
if(keys['w'])py-=3;if(keys['s'])py+=3;if(keys['a'])px-=3;if(keys['d'])px+=3;
px=Math.max(20,Math.min(c.width-20,px));py=Math.max(20,Math.min(c.height-20,py));
zombies.forEach(z=>{const d=Math.hypot(z.x-px,z.y-py);if(d>1){z.x+=(px-z.x)/d*0.7;z.y+=(py-z.y)/d*0.7;}
ctx.fillStyle='#6fbf73';ctx.fillRect(z.x-14,z.y-20,28,40);ctx.fillStyle='#c8463d';ctx.fillRect(z.x-10,z.y-14,6,6);ctx.fillRect(z.x+4,z.y-14,6,6);
if(d<18){health-=0.2;if(health<=0){running=false;document.getElementById('overlay').style.display='flex';}}});
if(zombies.every(z=>z.x<0)){wave++;zombies.length=0;for(let i=0;i<6+wave;i++)zombies.push({x:40+i*130,y:100+(i%3)*150});}
ctx.fillStyle='#d8e4f2';ctx.beginPath();ctx.arc(px,py,10,0,Math.PI*2);ctx.fill();}
ui.health.textContent=Math.max(0,Math.round(health));ui.wave.textContent=wave;ui.score.textContent=score;ui.ammo.textContent=ammo;
requestAnimationFrame(frame);}
frame();
})();
</script></body></html>"""

FIXTURES = (
    ("apple", APPLE_HTML),
    ("perplexity", PERPLEXITY_HTML),
    ("zombie", ZOMBIE_HTML),
)


def _pick_html(messages: list[dict]) -> str:
    # Only the latest USER message selects the fixture. The ReSkill system
    # prompt mentions all three apps, so scanning every message would always
    # match the zombie keywords first.
    user_messages = [m for m in messages if m.get("role") == "user"]
    # The FIRST user message is the original task prompt. Retry feedback is a
    # later user message and must not change which fixture is returned.
    blob = str(user_messages[0].get("content", "")).lower() if user_messages else ""
    if "zombie" in blob or "shooter" in blob or "three.js" in blob or "call of duty" in blob:
        return ZOMBIE_HTML
    if "perplexity" in blob:
        return PERPLEXITY_HTML
    return APPLE_HTML


def _attempt_number(messages: list[dict]) -> int:
    """Number of user turns. 1 = first generation, 2+ = retry feedback supplied."""
    return max(1, sum(1 for m in messages if m.get("role") == "user"))


def _inject_defect(html: str) -> str:
    """Deterministic attempt-1 defect: a console.error the browser gate catches.

    The document still starts with <!DOCTYPE html> (so proxy passthrough tests
    remain valid) but is intentionally NOT a clean build. Attempt 2, fed the
    Chromium error traceback, returns the pristine fixture.
    """
    marker = "MOCK_INJECTED_FAILURE: attempt 1 defective build"
    return html.replace(
        "</body>",
        f'<script>console.error("{marker}");</script>\n</body>',
    )


def _result(content: str, tool_calls: list[dict] | None = None) -> dict:
    message: dict = {"role": "assistant", "content": content}
    finish_reason = "stop"
    if tool_calls:
        message["tool_calls"] = tool_calls
        finish_reason = "tool_calls"
    return {
        "id": f"mock-{int(time.time())}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": MODEL_ID,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": 256,
            "completion_tokens": max(1, len(content) // 4),
            "total_tokens": 256 + max(1, len(content) // 4),
        },
    }


def _mock_tool_calls(messages: list[dict], tools: list[dict]) -> list[dict] | None:
    """Deterministic tool call so tool_use translation can be exercised."""
    if not tools:
        return None
    if messages and messages[-1].get("role") == "tool":
        return None  # tool result arrived: answer with text instead
    function = tools[0].get("function", tools[0])
    return [
        {
            "id": "call_mock_1",
            "type": "function",
            "function": {
                "name": function.get("name", "mock_tool"),
                "arguments": json.dumps({"query": "mock"}),
            },
        }
    ]


@app.get("/health")
async def health() -> JSONResponse:
    """Lets the gateway identify this fixture without guessing from model metadata."""
    return JSONResponse(
        {
            "status": "ok",
            "backend_mode": "mock_test_backend",
            "mock": True,
            "model": MODEL_ID,
        }
    )


@app.get("/v1/models")
async def models() -> JSONResponse:
    return JSONResponse(
        {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "owned_by": "mipmoe-mock"}]}
    )


@app.post("/v1/chat/completions", response_model=None)
async def completions(request: Request):
    body = await request.json()
    messages = body.get("messages", [])
    html = _pick_html(messages)
    if _attempt_number(messages) == 1:
        html = _inject_defect(html)
    tool_calls = _mock_tool_calls(messages, body.get("tools") or [])
    if tool_calls:
        html = f"Calling {tool_calls[0]['function']['name']}."
    if THINK_S:
        time.sleep(THINK_S)

    if body.get("stream"):
        async def sse():
            for start in range(0, len(html), 120):
                chunk = {
                    "id": "mock-stream",
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": MODEL_ID,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": html[start : start + 120]},
                            "finish_reason": None,
                        }
                    ],
                }
                yield "data: " + json.dumps(chunk) + "\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(sse(), media_type="text/event-stream")

    return JSONResponse(_result(html, tool_calls))
