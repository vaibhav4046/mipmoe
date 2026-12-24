"""The Chat page drives the agent. A stand-in model plays the engine; TestClient plays the browser."""
import asyncio
import json
import re
import shutil
import subprocess
import sys
import threading
import time
from urllib.parse import quote

import pytest
from fastapi.testclient import TestClient

import apex_harness.server.app as api
from apex_harness import auth, cli
from apex_harness.server import agent_api, ui_pages

PY = f'"{sys.executable}"'
URL = "/ui/api/agent"
PAGE = {"sec-fetch-site": "same-origin"}
HOSTILE = "<img src=x onerror=alert(1)><script>alert(2)</script>"
LEARN = agent_api._learn_left_chats


def reply(text="", **call):
    message = {"role": "assistant", "content": text}
    if call:
        message["tool_calls"] = [{"id": "c1", "type": "function", "function": {"name": call["name"], "arguments": json.dumps(call["args"])}}]
    return {"choices": [{"message": message}]}


class Model:
    def __init__(self, *steps):
        self.steps, self.seen, self.bodies = list(steps), [], []

    async def __call__(self, payload):
        self.seen.append([dict(m) for m in payload["messages"]])
        self.bodies.append({k: v for k, v in payload.items() if k != "messages"})
        step = self.steps.pop(0)
        step = step() if callable(step) else step
        return await step if asyncio.iscoroutine(step) else step


class Web:
    def __init__(self, client, folder, monkeypatch):
        self.client, self.folder, self.monkeypatch = client, folder, monkeypatch

    def model(self, *steps):
        model = Model(*steps)
        self.monkeypatch.setattr(agent_api, "model_for", lambda port: (model, None))
        return model

    def post(self, action, **body):
        return self.client.post(f"{URL}/{action}", json=body, headers=PAGE)

    def state(self):
        return self.client.get(URL).json()

    def until(self, check, seconds=15.0):
        end = time.monotonic() + seconds
        while True:
            state = self.state()
            if check(state):
                return state
            assert time.monotonic() < end, f"timed out: {state}"
            time.sleep(0.02)

    def done(self):
        return self.until(lambda s: s["state"] == "idle")

    def asked(self):
        return self.until(lambda s: s["pending"])["pending"]


@pytest.fixture
def web(tmp_path, monkeypatch):
    folder = tmp_path / "work"
    folder.mkdir()
    for name, value in (("APEX_WORKSPACE", folder), ("APEX_HOME", tmp_path), ("APEX_WORK_DIR", tmp_path / "state"),
                        ("HOME", tmp_path), ("USERPROFILE", tmp_path)):
        monkeypatch.setenv(name, str(value))
    monkeypatch.delenv("APEX_AUTH", raising=False)         # the agent works from the page only with the key check on
    auth._failures["token"].clear()
    monkeypatch.setattr(agent_api, "_chat", agent_api.Chat())
    # Learning is one more model request after "new" and "open". The memory tests below turn it on again.
    monkeypatch.setattr(agent_api, "_learn_left_chats", lambda port, current: None)
    monkeypatch.setattr(agent_api, "_learn_later", lambda port: None)      # no timer may outlive a test
    web = Web(TestClient(api.app, base_url="http://127.0.0.1", headers={"authorization": f"Bearer {auth.token()}"}), folder, monkeypatch)
    yield web
    monkeypatch.setenv("APEX_AUTH", "off")
    web.post("stop")
    web.done()


def texts(state, kind):
    return [e.get("text") for e in state["events"] if e["type"] == kind]


def tools(state):
    return [e for e in state["events"] if e["type"] == "tool"]


def writes(name="out.txt", content="hello"):
    return reply(name="write_file", args={"path": name, "content": content})


# -- a run --------------------------------------------------------------------------------------------------------------


def test_a_run_shows_text_calls_results_and_the_task_list(web):
    (web.folder / "a.txt").write_text("forty two", "utf-8")
    web.model(reply(name="todo_write", args={"todos": [{"content": "read a.txt", "status": "in_progress"}]}),
              reply("I read it.", name="read_file", args={"path": "a.txt"}), reply("It says forty two."))
    assert web.post("send", text="what is in a.txt").status_code == 200
    state = web.done()
    assert texts(state, "user") == ["what is in a.txt"]
    assert texts(state, "assistant") == ["", "I read it.", "It says forty two."]
    assert [t["label"] for t in tools(state)] == ["todo_write", "read_file a.txt"]
    assert "forty two" in tools(state)[1]["output"] and not tools(state)[1]["error"]
    assert state["todos"] == [{"content": "read a.txt", "status": "in_progress"}]
    assert web.client.get(f"{URL}?chat={state['chat']}&after={state['next']}").json()["events"] == []


def test_a_message_sent_while_the_agent_works_reaches_it(web):
    (web.folder / "a.txt").write_text("hello", "utf-8")
    gate = threading.Event()
    model = web.model(lambda: (gate.wait(10), reply(name="read_file", args={"path": "a.txt"}))[1], reply("one word"))
    web.post("send", text="read a.txt")
    web.until(lambda s: model.seen)
    assert web.post("send", text="and count the words").status_code == 200
    assert web.post("new").status_code == 409
    gate.set()
    state = web.done()
    assert texts(state, "user") == ["read a.txt", "and count the words"]
    assert [m["content"] for m in model.seen[1] if m["role"] == "user"] == ["read a.txt", "and count the words"]


def test_the_next_goal_continues_the_conversation_and_new_chat_forgets_it(web):
    model = web.model(reply("first"), reply("second"), reply("third"))
    web.post("send", text="one")
    old = web.done()["chat"]
    web.post("send", text="two")
    web.done()
    assert [m["content"] for m in model.seen[1] if m["role"] != "system"] == ["one", "first", "two"]
    assert web.post("new").status_code == 200
    assert web.state()["chat"] != old and web.state()["events"] == []
    web.post("send", text="three")
    web.done()
    assert [m["content"] for m in model.seen[2] if m["role"] != "system"] == ["three"]


# -- approval ----------------------------------------------------------------------------------------------------------


def test_approve_runs_the_change_and_only_for_the_question_that_was_shown(web):
    content = "\n".join(f"line {i}" for i in range(60)) + "\nlast\u202eline"
    web.model(writes(content=content), reply("written"))
    web.post("send", text="write it")
    pending = web.asked()
    assert pending["tool"] == "write_file" and "+ line 59" in pending["text"]      # all of it, not only the first lines
    assert "last\\u202eline" in pending["text"]                                  # a hidden character is shown
    assert web.post("answer", id="something else", approve=True).status_code == 409
    assert not (web.folder / "out.txt").exists()
    assert web.post("answer", id=pending["id"], approve=True).status_code == 200
    state = web.done()
    assert (web.folder / "out.txt").read_text("utf-8") == content
    assert "Approved: write_file" in texts(state, "note") and state["pending"] is None
    assert web.post("answer", id=pending["id"], approve=True).status_code == 409


@pytest.mark.parametrize("answer", [False, "true", 1, None])
def test_only_true_approves(web, answer):
    web.model(writes(), reply("refused"))
    web.post("send", text="write it")
    web.post("answer", id=web.asked()["id"], approve=answer)
    state = web.done()
    assert not (web.folder / "out.txt").exists()
    assert tools(state)[0]["error"] and tools(state)[0]["output"].startswith("REFUSED")


def test_no_answer_is_a_refusal(web, monkeypatch):
    monkeypatch.setattr(agent_api, "APPROVAL_WAIT_S", 0.3)
    web.model(writes(), reply("refused"))
    web.post("send", text="write it")
    state = web.done()
    assert not (web.folder / "out.txt").exists() and state["pending"] is None
    assert "Refused: write_file (no answer)" in texts(state, "note") and tools(state)[0]["output"].startswith("REFUSED")


# -- stop --------------------------------------------------------------------------------------------------------------


def test_stop_ends_a_run_that_waits_for_the_model(web):
    model = web.model(lambda: asyncio.sleep(60))
    web.post("send", text="think")
    web.until(lambda s: model.seen)
    assert web.post("stop").status_code == 200
    state = web.done()
    assert texts(state, "note")[-1] == "Stopped."


def test_stop_during_a_question_refuses_it_and_runs_no_later_tool(web):
    web.folder.joinpath("a.txt").write_text("x", "utf-8")
    first = writes()
    first["choices"][0]["message"]["tool_calls"].append(
        {"id": "c2", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "a.txt"}'}})
    web.model(first, lambda: asyncio.sleep(60))
    web.post("send", text="write it")
    web.asked()
    web.post("stop")
    state = web.done()
    assert not (web.folder / "out.txt").exists() and state["pending"] is None
    assert all(t["error"] for t in tools(state))


def test_stop_ends_the_background_commands(web):
    command = f'{PY} -c "import time; time.sleep(3); open(\'late\',\'w\')"'
    model = web.model(reply(name="bash", args={"command": command, "background": True}), reply("I wait"))
    web.post("send", text="start it")
    pending = web.asked()
    assert pending["text"] == f"$ {command}\n(runs in the background)"
    web.post("answer", id=pending["id"], approve=True)
    web.until(lambda s: len(model.seen) == 2 and "I wait" in texts(s, "assistant"))
    assert web.state()["state"] == "running"
    web.post("stop")
    web.done()
    time.sleep(3.5)
    assert not (web.folder / "late").exists()


def test_a_background_command_that_ends_wakes_the_agent(web):
    command = f'{PY} -c "print(6*7)"'
    web.model(reply(name="bash", args={"command": command, "background": True}), reply("I wait"), reply("it is 42"))
    web.post("send", text="compute")
    web.post("answer", id=web.asked()["id"], approve=True)
    state = web.done()
    assert texts(state, "assistant")[-1] == "it is 42" and any("job1 finished" in t for t in texts(state, "note"))


# -- the security boundary ----------------------------------------------------------------------------------------------


def test_every_agent_route_needs_the_key(web, monkeypatch):
    del web.client.headers["authorization"]
    model = web.model()
    routes = [(method, route.path.replace("{action}", action)) for route in agent_api.router.routes for method in route.methods
              for action in (("send", "answer", "stop", "new", "open") if "{action}" in route.path else ("",))]
    assert len(routes) == 18
    for method, path in routes:
        assert web.client.request(method, path, json={"text": "x"}, headers=PAGE).status_code == 401, path
    assert web.client.get(URL, headers={"authorization": "Bearer apex-wrong"}).status_code == 401
    assert model.seen == [] and agent_api._chat.events == [] and not (web.folder / "attachments").exists()
    key = {"authorization": f"Bearer {auth.token()}"}
    assert web.client.get(URL, headers=key).status_code == 200
    # a key is not enough to change something: the request must come from the page
    assert web.client.post(f"{URL}/send", json={"text": "x"}, headers=key).status_code == 403
    assert web.client.post(f"{URL}/new", headers={**key, **PAGE, "x-apex-agent-id": "bot"}).status_code == 403
    web.client.headers.update(key)


def test_the_page_cannot_choose_the_folder(web, tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    web.model(writes(), reply("ok"))
    web.post("send", text="write it", workspace=str(other), folder=str(other))
    web.post("answer", id=web.asked()["id"], approve=True)
    web.done()
    assert (web.folder / "out.txt").exists() and not (other / "out.txt").exists()
    assert str(other) not in web.client.get("/ui/chat").text


def test_without_a_folder_the_page_is_a_plain_chat_and_no_agent_starts(web, monkeypatch, tmp_path):
    for value in ("", str(tmp_path / "missing")):
        monkeypatch.setenv("APEX_WORKSPACE", value)
        assert web.post("send", text="hi").status_code == 409
        markup = web.client.get("/ui/chat").text
        assert 'data-endpoint="/v1/chat/completions"' in markup and "data-agent" not in markup and "--workspace" in markup


def test_the_page_with_a_folder_escapes_its_name(web, monkeypatch, tmp_path):
    folder = tmp_path / "a&b 'c'"
    folder.mkdir()
    monkeypatch.setenv("APEX_WORKSPACE", str(folder))
    markup = web.client.get("/ui/chat").text
    assert f'data-agent="{URL}"' in markup and "a&amp;b &#x27;c&#x27;" in markup and "a&b" not in markup
    for hook in ("chat-log", "chat-form", "chat-input", "chat-send", "chat-stop", "chat-new", "chat-status", "chat-approve", "chat-tasks",
                 "chat-saved", "chat-attach", "chat-file", "chat-files"):
        assert f'id="{hook}"' in markup, hook


# Just enough of a document for the page script. Markup written as HTML throws.
FAKE_PAGE = """
const fs=require('fs'),vm=require('vm');
class N{constructor(tag){this.tag=tag;this.kids=[];this.own='';}
 append(...k){for(const c of k){const n=typeof c==='string'?text(c):c;this.kids.push(...(n.tag==='#frag'?n.kids:[n]));}}
 replaceChildren(...k){this.kids=[];this.append(...k);} setAttribute(){} addEventListener(){}
 get children(){return this.kids.filter((k)=>k.tag!=='#text');}
 set textContent(v){this.own=String(v);this.kids=[];} get textContent(){return this.own+this.kids.map((k)=>k.textContent).join('');}
 set innerHTML(v){throw new Error('innerHTML');} set outerHTML(v){throw new Error('outerHTML');} insertAdjacentHTML(){throw new Error('html');}}
const text=(v)=>{const n=new N('#text');n.own=String(v);return n;};
globalThis.document={addEventListener(){},getElementById(){return null},createElement:(t)=>new N(t),createElementNS:(_,t)=>new N(t),
 createTextNode:text,createDocumentFragment:()=>new N('#frag')};
for(const f of DATA.files)vm.runInThisContext(fs.readFileSync(f,'utf8'),f);
const nodes=vm.runInThisContext(`[...DATA.events.map(agentStep),
 approvalBox({id:'1',tool:DATA.bad,reason:DATA.bad,text:DATA.bad},()=>{}),cloudBox({id:'2',reason:DATA.bad,text:DATA.bad},()=>{}),...agentTasks([{content:DATA.bad,status:DATA.bad}])]`);
const tags=new Set();let seen='';
const walk=(n)=>{tags.add(n.tag);seen+=n.own;n.kids.forEach(walk);};nodes.forEach(walk);
process.stdout.write(JSON.stringify({tags:[...tags],count:seen.split(DATA.bad).length-1}));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_text_from_the_model_and_from_files_stays_text():
    files = [str(ui_pages.STATIC_DIR / name) for name in ("control.js", "markdown.js", "chat.js")]
    events = [{"type": "user", "text": HOSTILE}, {"type": "assistant", "text": f"{HOSTILE} **{HOSTILE}**", "tools": [HOSTILE]},
              {"type": "tool", "label": HOSTILE, "input": HOSTILE, "output": HOSTILE, "error": True}, {"type": "note", "text": HOSTILE}]
    data = {"files": files, "bad": HOSTILE, "events": events}
    program = f"globalThis.DATA={json.dumps(data)};" + FAKE_PAGE
    done = subprocess.run([shutil.which("node"), "-"], input=program, capture_output=True, text=True, encoding="utf-8", timeout=30, check=False)
    assert done.returncode == 0, done.stderr
    result = json.loads(done.stdout)
    assert set(result["tags"]) <= {"#text", "article", "h2", "div", "p", "strong", "code", "details", "summary", "pre", "button", "textarea", "svg", "use", "li", "span"}
    assert result["count"] >= 12


# -- past chats ---------------------------------------------------------------------------------------------------------


def test_a_past_chat_is_listed_opens_again_and_goes_on(web):
    model = web.model(reply("first answer"), reply("second"), reply("third"))
    web.post("send", text="the first   question")
    old = web.done()["chat"]
    web.post("new")
    web.post("send", text="another one")
    web.done()
    listed = web.client.get(f"{URL}/chats").json()["chats"]
    assert [c["title"] for c in listed] == ["another one", "the first question"] and listed[1]["id"] == old
    assert web.post("open", id=old).status_code == 200
    state = web.state()
    assert state["chat"] == old and texts(state, "assistant") == ["first answer"]
    web.post("send", text="and more")
    web.done()
    assert [m["content"] for m in model.seen[2] if m["role"] != "system"] == ["the first   question", "first answer", "and more"]


def test_only_a_saved_chat_of_this_folder_opens(web, tmp_path):
    web.model(reply("ok"))
    web.post("send", text="hello")
    old = web.done()["chat"]
    (tmp_path / ".apex" / "secret.json").write_text(json.dumps({"folder": str(web.folder), "events": []}), "utf-8")
    for ident in ("../secret", "..\\secret", "0" * 12, "", None):
        assert web.post("open", id=ident).status_code == 404, ident
    other = tmp_path / "other"
    other.mkdir()
    web.monkeypatch.setenv("APEX_WORKSPACE", str(other))
    assert web.client.get(f"{URL}/chats").json()["chats"] == [] and web.post("open", id=old).status_code == 404
    assert web.client.post(f"{URL}/open", json={"id": old}).status_code == 403          # not from the page


def test_a_running_chat_cannot_be_left(web):
    model = web.model(lambda: asyncio.sleep(60))
    web.post("send", text="think")
    web.until(lambda s: model.seen)
    assert web.post("open", id=web.state()["chat"]).status_code == 200      # it is open already
    assert web.post("open", id="0123456789ab").status_code == 409
    web.post("stop")
    web.done()


# -- attached files -----------------------------------------------------------------------------------------------------


def attach(web, name, data=b"text", **headers):
    return web.client.post(f"{URL}/attach", content=data, headers={**PAGE, "x-file-name": quote(name), **headers})


def test_an_attached_file_lands_in_the_folder_and_nothing_is_written_over(web):
    assert attach(web, "Lease 2026 (final).pdf", b"one").json()["path"] == "attachments/Lease 2026 (final).pdf"
    assert attach(web, "Lease 2026 (final).pdf", b"two").json()["path"] == "attachments/Lease 2026 (final) (2).pdf"
    assert [p.read_bytes() for p in sorted((web.folder / "attachments").iterdir(), key=lambda p: len(p.name))] == [b"one", b"two"]
    assert attach(web, "Vertrag_Müller.docx").json()["path"] == "attachments/Vertrag_Müller.docx"


@pytest.mark.parametrize("name", [
    "../../evil.txt", "..\\..\\evil.txt", "/etc/passwd", "C:\\Windows\\win.ini", "..", ".", "", ".env", ".git", "CON", "nul.txt", "com1.pdf",
    "a:stream", "x" * 300 + ".pdf", "tab\tand\nline.txt", "trailing. . ", "\u202egpj.exe", "%2e%2e%2fevil",
])
def test_no_file_name_leaves_the_folder_or_is_hidden(web, tmp_path, name):
    saved = attach(web, name).json()["path"]
    target = (web.folder / saved).resolve()
    assert target.parent == (web.folder / "attachments").resolve() and target.read_bytes() == b"text"
    assert not target.name.startswith(".") and target.name == target.name.rstrip(" .") and len(target.name) <= 100
    assert not agent_api._DEVICE_NAME.fullmatch(target.name) and re.fullmatch(r"[\w .()-]+", target.name)
    assert not (tmp_path / "evil.txt").exists()


def test_an_attachment_has_a_size_limit_and_needs_the_page_and_the_key(web, monkeypatch):
    monkeypatch.setattr(agent_api, "MAX_ATTACH_BYTES", 8)
    assert attach(web, "a.txt", b"123456789").status_code == 413 and not (web.folder / "attachments").exists()
    assert attach(web, "a.txt", iter([b"12345", b"6789"])).status_code == 413          # also without a length header
    assert attach(web, "a.txt", b"12345678").status_code == 200
    assert web.client.post(f"{URL}/attach", content=b"x").status_code == 403
    assert attach(web, "a.txt", **{"x-apex-agent-id": "bot"}).status_code == 403
    monkeypatch.setenv("APEX_AUTH", "off")
    assert attach(web, "b.txt").status_code == 403
    assert sorted(p.name for p in (web.folder / "attachments").iterdir()) == ["a.txt"]


def test_an_attachment_folder_that_leads_out_is_refused(web, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    link = web.folder / "attachments"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError:     # Windows without the right to make links: a junction needs no right
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(outside)], capture_output=True, check=True)
    assert attach(web, "a.txt").status_code == 409 and list(outside.iterdir()) == []


# A document that is enough for the whole Chat page, and a server made of canned replies. No browser is here.
FAKE_APP = """
const fs=require('fs'),vm=require('vm');
class N{constructor(tag){this.tag=tag;this.kids=[];this.own='';this.on={};this.attrs={};this.dataset={};this.value='';this.marks=new Set();
  this.classList={add:(c)=>this.marks.add(c),remove:(c)=>this.marks.delete(c),toggle:(c,y)=>y?this.marks.add(c):this.marks.delete(c)};}
 append(...k){for(const c of k){const n=typeof c==='string'?text(c):c;for(const x of n.tag==='#frag'?n.kids:[n]){x.up=this;this.kids.push(x);}}}
 replaceChildren(...k){this.kids=[];this.append(...k);} replaceWith(n){n.up=this.up;this.up.kids[this.up.kids.indexOf(this)]=n;}
 remove(){this.up.kids=this.up.kids.filter((k)=>k!==this);} get children(){return this.kids.filter((k)=>k.tag!=='#text');}
 get lastElementChild(){return this.children[this.children.length-1];}
 setAttribute(k,v){this.attrs[k]=v;} addEventListener(k,f){this.on[k]=f;} focus(){} click(){} dispatchEvent(){return true;}
 querySelector(){return this.list||(this.list=new N('ol'));}
 set textContent(v){this.own=String(v);this.kids=[];} get textContent(){return this.own+this.kids.map((k)=>k.textContent).join('');}
 set innerHTML(v){throw new Error('innerHTML');} set outerHTML(v){throw new Error('outerHTML');} insertAdjacentHTML(){throw new Error('html');}}
const text=(v)=>{const n=new N('#text');n.own=String(v);return n;};
const ids={},at=(id)=>ids[id]||(ids[id]=new N('div'));
globalThis.document={addEventListener(){},getElementById:at,createElement:(t)=>new N(t),createElementNS:(_,t)=>new N(t),
 createTextNode:text,createDocumentFragment:()=>new N('#frag'),documentElement:{scrollHeight:0}};
const winOn={};
globalThis.window={matchMedia:()=>({matches:false}),addEventListener:(k,f)=>{winOn[k]=f;},scrollTo(){},scrollY:0,innerHeight:800};
const calls=[];
globalThis.fetch=async(url,init)=>{calls.push({url,method:init.method,headers:init.headers,body:init.body});
  const data=url.endsWith('/chats')?{chats:[{id:'aaaaaaaaaaaa',title:DATA.bad}]}:url.endsWith('/attach')?{ok:true,path:'attachments/'+DATA.bad}
    :init.method==='GET'?{chat:'c1',state:'idle',events:[],next:0,partial:'```py\\nx = 1\\n```',pending:null,todos:[]}:{ok:true};
  return {ok:true,status:200,json:async()=>data};};
for(const f of DATA.files)vm.runInThisContext(fs.readFileSync(f,'utf8'),f);
const tick=()=>new Promise((done)=>setTimeout(done,20));
const all=(n,found=[])=>{found.push(n);n.kids.forEach((k)=>all(k,found));return found;};
(async()=>{
 const root=at('chat');root.dataset.agent='/ui/api/agent';
 initAgent(root);await tick();
 let stopped=false;
 winOn.drop({dataTransfer:{types:['Files'],files:[{name:'M ü.pdf'}]},preventDefault(){stopped=true;}});await tick();
 const chips=at('chat-files').textContent;
 at('chat-input').value='read it';at('chat-form').on.submit({preventDefault(){}});await tick();
 const listed=all(at('chat-saved').list);listed.find((n)=>n.tag==='button').on.click();await tick();
 const seen=[...all(at('chat-log')),...listed,...all(at('chat-files'))];
 process.stdout.write(JSON.stringify({calls,chips,stopped,left:at('chat-files').textContent,value:at('chat-input').value,
   tags:[...new Set(seen.map((n)=>n.tag))],copy:all(at('chat-log')).some((n)=>n.tag==='button'&&n.textContent==='Copy code'),
   title:listed.map((n)=>n.own).join('')}));
 process.exit(0);
})().catch((e)=>{console.error(e);process.exit(1);});
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_the_page_attaches_a_dropped_file_sends_its_path_and_opens_a_past_chat():
    files = [str(ui_pages.STATIC_DIR / name) for name in ("control.js", "markdown.js", "chat.js")]
    program = f"globalThis.DATA={json.dumps({'files': files, 'bad': HOSTILE})};" + FAKE_APP
    done = subprocess.run([shutil.which("node"), "-"], input=program, capture_output=True, text=True, encoding="utf-8", timeout=30, check=False)
    assert done.returncode == 0, done.stderr
    seen = json.loads(done.stdout)
    posts = {c["url"].rsplit("/", 1)[1]: c for c in seen["calls"] if c["method"] == "POST"}
    assert seen["stopped"] and posts["attach"]["headers"]["X-File-Name"] == "M%20%C3%BC.pdf"
    assert json.loads(posts["send"]["body"]) == {"text": f"read it\n\nAttached files: attachments/{HOSTILE}"}
    assert seen["chips"] == "attachments/" + HOSTILE and seen["left"] == "" and seen["value"] == ""
    assert json.loads(posts["open"]["body"]) == {"id": "aaaaaaaaaaaa"} and HOSTILE in seen["title"] and seen["copy"]
    assert not {"img", "script"} & set(seen["tags"])


# -- the command --------------------------------------------------------------------------------------------------------


def test_apex_ui_takes_the_folder_on_the_command_line(monkeypatch, tmp_path, capsys):
    served = []
    monkeypatch.setenv("APEX_WORKSPACE", "")
    monkeypatch.setattr(cli, "run_servers", lambda *a: served.append(a) or 0)
    args = cli.build_parser().parse_args(["ui", "--no-browser", "--workspace", str(tmp_path)])
    assert args.func(args) == 0 and ui_pages.workspace() == tmp_path.resolve() and served
    args = cli.build_parser().parse_args(["ui", "--no-browser", "--workspace", str(tmp_path / "missing")])
    assert args.func(args) == 2 and len(served) == 1 and "not a folder" in capsys.readouterr().err


# -- long-term memory ---------------------------------------------------------------------------------------------------


def _left(web):
    """New chat, then wait until the left chat is read for memory."""
    web.monkeypatch.setattr(agent_api, "_learn_left_chats", LEARN)
    assert web.post("new").status_code == 200
    agent_api._learner.join(15)


def test_a_left_chat_is_remembered_in_the_next_one_and_the_routes_change_it(web):
    note = json.dumps([{"kind": "fact", "text": "The mascot is an otter.", "topic": "mascot"}])
    web.model(reply("ok"), reply(note))
    web.post("send", text="our mascot is an otter")
    web.done()
    _left(web)
    model = web.model(reply("an otter"))
    web.post("send", text="what is the mascot?")
    state = web.done()
    assert "The mascot is an otter." in model.seen[0][1]["content"] and texts(state, "user") == ["what is the mascot?"]
    listed = web.client.get("/ui/api/memory?q=mascot").json()
    ident = listed["entries"][0]["id"]
    assert listed["on"] and listed["entries"][0]["source"] == "user"

    def memory(action, **body):
        return web.client.post(f"/ui/api/memory/{action}", json=body, headers=PAGE)

    assert memory("correct", id=ident, text="password: hunter22").status_code == 400
    assert memory("correct", id=ident, text="The mascot is a heron.").status_code == 200
    assert web.client.get("/ui/api/memory").json()["entries"][0]["text"] == "The mascot is a heron."
    assert memory("off").status_code == 200 and web.client.get("/ui/api/memory").json()["on"] is False
    assert memory("on").status_code == 200 and memory("forget", id=ident).status_code == 200
    assert web.client.get("/ui/api/memory").json()["entries"] == [] and memory("forget", id=ident).status_code == 404


def test_a_chat_held_while_memory_was_off_is_never_learned(web):
    web.client.post("/ui/api/memory/off", json={}, headers=PAGE)
    web.model(reply("ok"))
    web.post("send", text="our mascot is an otter")
    web.done()
    web.client.post("/ui/api/memory/on", json={}, headers=PAGE)
    model = web.model(reply("[]"))
    _left(web)
    assert model.seen == []


def test_the_memory_routes_refuse_without_the_key(web):
    stranger = TestClient(api.app, base_url="http://127.0.0.1")
    assert stranger.get("/ui/api/memory?q=x").status_code == 401
    for action in ("forget", "correct", "off", "on"):
        assert stranger.post(f"/ui/api/memory/{action}", json={}, headers=PAGE).status_code == 401, action
        assert web.client.post(f"/ui/api/memory/{action}", json={}).status_code == 403, action    # not from our page


def test_a_check_command_waits_for_approval_and_then_judges_the_work(web):
    command = f'{PY} -c "import pathlib,sys; sys.exit(not pathlib.Path(\'ok.txt\').exists())"'
    web.model(reply("done"), reply(name="write_file", args={"path": "ok.txt", "content": "x"}), reply("now done"))
    web.post("send", text="make ok.txt", check=command)
    asked = web.asked()
    assert asked["tool"] == "bash" and "ok.txt" in asked["text"] and "your check" in asked["reason"]
    web.post("answer", id=asked["id"], approve=True)
    write = web.asked()
    assert write["tool"] == "write_file"
    web.post("answer", id=write["id"], approve=True)
    state = web.done()
    assert [e["text"] for e in state["events"] if e["type"] == "assistant"][-1] == "now done"
    assert (web.folder / "ok.txt").exists()


def test_a_refused_check_command_does_not_run(web):
    command = f'{PY} -c "open(\'ran.txt\', \'w\')"'
    web.model(reply("done"))
    web.post("send", text="go", check=command)
    web.post("answer", id=web.asked()["id"], approve=False)
    state = web.done()
    assert not (web.folder / "ran.txt").exists()
    assert any("check will not run" in e.get("text", "") for e in state["events"])


def test_quick_turns_thinking_off_for_that_message_only(web):
    model = web.model(reply("first"), reply("second"))
    web.post("send", text="one", quick=True)
    web.done()
    web.post("send", text="two")
    web.done()
    quick, normal = model.bodies
    assert quick["chat_template_kwargs"] == {"enable_thinking": False} and quick["thinking_budget_tokens"] == 0
    assert "chat_template_kwargs" not in normal and "thinking_budget_tokens" not in normal


def test_a_follow_up_sent_during_a_quick_run_gets_thinking_again(web):
    def first():
        web.post("send", text="and now think")
        return reply("first")

    model = web.model(first, reply("second"))
    web.post("send", text="one", quick=True)
    web.until(lambda s: len(model.bodies) == 2 and s["state"] == "idle")
    assert "chat_template_kwargs" in model.bodies[0] and "chat_template_kwargs" not in model.bodies[1]


def test_chat_without_a_folder_does_not_search_old_attachments(web, monkeypatch):
    monkeypatch.setattr(agent_api, "workspace", lambda: None)
    model = web.model(reply("hi"))
    web.post("send", text="hello", kind="chat")
    web.done()
    names = [t["function"]["name"] for t in model.bodies[0]["tools"]]
    assert "search_files" not in names and "read_file" in names


def test_a_git_check_asks_when_the_repository_settings_start_programs(web, monkeypatch):
    monkeypatch.setattr("apex_harness.agent.tools.git_runs_programs", lambda _folder: True)
    web.model(reply("done"))
    web.post("send", text="one", kind="code", check="git status")
    state = web.until(lambda s: s["pending"] or s["state"] == "idle")
    assert state["pending"] and "git status" in json.dumps(state["pending"])


def test_without_a_model_the_page_says_so_in_plain_words(web):
    def down():
        from apex_harness.agent.client import ChatError

        raise ChatError('http://127.0.0.1:8088/v1: HTTP 503: {"error": {"message": "backend refused"}}')

    web.model(down)
    web.post("send", text="hello", kind="chat")
    note = texts(web.done(), "note")[-1]
    assert "choose a model" in str(note) and "{" not in str(note) and "503" not in str(note)


def test_reading_the_hardware_does_not_stop_the_server(monkeypatch):
    from apex_harness.server import app

    async def backend(_request=None):
        return {}

    monkeypatch.setattr(app, "_backend_status", backend)
    monkeypatch.setattr(app, "_hardware_profile", lambda: (time.sleep(0.5), (None, None))[1])

    async def ticks() -> int:
        task, count = asyncio.ensure_future(app.telemetry_payload()), 0
        while not task.done():
            await asyncio.sleep(0.02)
            count += 1
        return count

    assert asyncio.run(ticks()) > 5


def test_a_chat_that_cannot_be_sealed_does_not_stay_busy(web, monkeypatch):
    real = agent_api.sealed.store

    def store(path, data):
        if path.parent.name == "web_chats":
            raise agent_api.sealed.SealError("no key")
        real(path, data)

    monkeypatch.setattr(agent_api.sealed, "store", store)
    web.model(reply("hi"))
    assert web.post("send", text="hello", kind="chat").status_code == 200
    assert any("not saved" in str(note) for note in texts(web.done(), "note"))
