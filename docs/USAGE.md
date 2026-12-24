# Use Apex

Install and start Apex first. The [main README](../README.md) shows how.

## The app

`apex start` opens the app for one folder. `apex ui --workspace <folder>` also works. Without a folder, only Chat works.

- **Chat** talks. It reads files that you attach and changes nothing. **Code** works in the open folder.
- The mode in the message box says what Code may do without a question:

| Mode | Passes without a question |
|---|---|
| Ask | reading |
| Accept edits | reading and edits in the folder |
| Plan | reading only; then it shows a plan |
| Auto | edits in the folder, tests, builds and local Git |
| YOLO | everything on this computer, deletes too; for one chat, after a second click |

- In every mode, known commands that push, publish or use the network ask first, and so do web pages, sending, buying and
  file edits outside the folder. This is a guardrail, not a sandbox: a program that the agent writes and runs can do all of
  that. Use YOLO in a folder that you can restore.
- A question waits 5 minutes for Approve or Refuse. No answer is a refusal.
- You can send a message while the agent works. Stop ends the run and the background commands.
- **Swarm** sends the next message to several agents. They work on a copy. You see every change before you put it in your folder.
- **Browser** and **Web** are switches for one chat. The agent uses an empty browser profile of its own, never yours.
- Attach a file with the button, drop it on the page, or paste it. It goes into `attachments`. The limit is 25 MB.
- Keys: `?` shows them.
- The rules in your `~/.apex/settings.json` apply. An `allow` rule there runs without a question.

### Memory, instructions and the library

- **Memory** keeps facts and decisions from the chats that you leave. You can correct or forget each one, or switch it off.
- **Instructions** go into every new chat.
- **Library** has skills and MCP connectors. A skill is advice for the model and gives no permission. A connector runs a program:
  you see its whole command and what it sends before you add it.

### Your phone

Open Phone in the app. **On my Wi-Fi** works at home. Your phone warns about the certificate, because your computer made it:
compare the fingerprint first. In the Windows firewall question, allow private networks only. **From anywhere** uses your own
Tailscale network on both devices. Remove a lost phone at once: a paired phone that is not locked can approve commands.

## PDF and Office files

The agent reads and searches PDF, `.docx`, `.xlsx` and `.pptx` files, up to 50 MB each. PDF text has page numbers. Excel
text has sheet names and saved values. PowerPoint text has slide numbers. Word text has no page numbers. Apex does not
read scanned pages, or `.doc`, `.xls` and `.ppt` files. Save those in a newer format.

## Private mode

Set `APEX_OFFLINE=1`, or put `"offline": true` in `~/.apex/setup.json`. Then Apex connects to this computer only.

- Each connection and name lookup of the Apex process to another address fails with a message.
- The web tools, the cloud question, the browser, MCP servers and model downloads are off.
- Apex refuses the usual network commands, such as `curl`, `pip install` and `git push`.

Limit: Apex checks its own process. It does not watch other programs. A script that you approve can still connect.
`Start-Apex.cmd` and the install scripts run before this check. To prove silence for the whole computer, use a firewall.

## A question for a cloud model

For a hard problem, the agent in the web chat can write one question for a stronger cloud model.

1. A check refuses keys, email addresses, file paths, file names and text copied from your files.
2. You read the exact question.
3. You copy it into any cloud chat, and you paste the answer back.
4. The local agent applies the answer to your files.

Apex sends nothing and holds no account. The check cannot find a person's name or a rephrased secret. Your reading is the
real guard. The terminal agent has no cloud question.

## The agent in a terminal

In your project folder, `apex agent` starts the agent. `apex agent -p "..."` runs one task without questions. A line that
you type while it works reaches it as a message.

The agent has read, search, edit, shell and web tools, plan mode, permission rules, sub-agents, hooks, slash commands,
sessions, rewind and a headless JSON mode. It asks before it sends a web request.
[HARNESS_GAP_AUDIT.md](HARNESS_GAP_AUDIT.md) lists what is there and what is missing.

A small window fills up after a few file reads. The agent limits each tool result and removes the oldest results first,
with a note that says how to get them back.

A shell command runs without a question only if it is a known read command with plain relative paths, or if you allowed it.
This is a guardrail, not a sandbox. If you allow a test runner, you allow the code that the agent writes.

## Commands

| Command | What it does |
|---|---|
| `apex start` | sets up what is missing and opens the chat page |
| `apex setup` | gets the model, tests it and connects your coding tools |
| `apex agent` | the agent in a terminal |
| `apex agent --browser` | the agent with a browser, on the pages that you allow |
| `apex team "goal"` | a planner and workers on private copies of a project |
| `apex research "question"` | a report that keeps a claim only if its quote is in the cited source |
| `apex swarm` | several prompts at once |
| `apex connect <app>` | points a coding tool at the local model; `apex restore <app>` puts its settings back |
| `apex pager` | indexes a repository and selects the parts that a request needs |
| `apex pool` | lists models by size and says what fits a computer |
| `apex governance` | deny rules and approvals |

### A team for larger jobs

```sh
apex team "Add a CSV export to the report command, with tests" --folder . --check "python -m pytest -q"
```

1. The planner reads a copy of the project and divides the job into parts that never share a file.
2. Each worker edits its own copy. Your check command runs on the merged result.
3. The planner reviews the change and can order fixes twice.
4. You see the diff. Your project changes only when you accept it, and only if you did not edit the same files meanwhile.

A team has not been shown to be better than one agent on this laptop.

## Sign-in

The web pages and the API need a key, also on your own computer. So a web page or another user cannot use your model.
`apex start` opens the browser with a one-use link. `apex connect` gives the key to a tool. If you connected a tool with an
older version, connect it again. `apex auth show` prints the key, and `APEX_AUTH=off` turns sign-in off.

While Apex is not running, another user of the same computer could open the same port and receive the key from a connected
tool. `apex auth rotate` makes a new key.

Servers bind to `127.0.0.1`. Apex does not read the credentials of other applications.

## Safety rules

- Deny rules run first. Nothing overrides them.
- To send mail, submit a job application, push or delete, Apex waits for you.
- `apex connect` makes a timestamped backup before each write. `apex restore` returns the file byte for byte.
- `apex agent --browser` opens only local pages until you allow an origin. It treats page text as data. It refuses
  password and payment fields.
- In the app, Web and Browser are switches in the message box. Both are off in a new chat. The browser is Edge, Chrome or
  Chromium with an empty profile. It opens public sites, never devices in your network. To sign in, press "I do it".
- Choose the search source in Settings: the browser with DuckDuckGo, your SearXNG server, or your Brave or Tavily key.

## Serve presets

Add `--run` to start the engine. Without it, `serve` only prints the engine command.

| Command | For |
|---|---|
| `apex serve --mode fast` | everyday work: Cascade-3 30B, 32K window, about twice as fast as `resident-full` |
| `apex serve --mode resident-full` | careful work: Qwen4 35B, 32K window |
| `apex serve --mode resident-128k` | long documents and large files: Qwen4 35B, 128K window |
| `apex serve --mode raw-1m` | one stream, 1M window, KV in host RAM |
| `apex serve --mode fast-coding` | four agents at 32K each; needs [PolyStrata](https://github.com/simplexai-labs/PolyStrata) |
| `apex serve --mode resident-edit` | fast edits of existing files on the pruned REAP128 model |
| `apex serve --mode resident-write` | new code on the pruned REAP128 model, with the DFlash2 drafter |
| `apex serve --profile 4gb-vram` | 4 GB cards; designed for, not yet measured |

The REAP128 model breaks tool calls. Do not use it for the agent.

## Files for the REAP128 modes

`resident-edit` and `resident-write` need a REAP128 GGUF that you make with `scripts/gguf_reap_slice.py`. It is not
published. `resident-write` also needs the drafter (790 MB download, 223 MB after conversion). The converter takes the
tokenizer from a folder that holds the `config.json` and tokenizer files of `Qwen/Qwen4-35B-A3B`.

```sh
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir tools/models/dflash2_hf
python tools/llama_src/convert_hf_to_gguf.py tools/models/dflash2_hf --target-model-dir <qwen4-tokenizer-folder> --outtype bf16 --outfile tools/models/dflash2_hf/DFlash2-bf16.gguf
cmake --build tools/llama_src/build --target llama-quantize
tools/llama_src/build/bin/llama-quantize tools/models/dflash2_hf/DFlash2-bf16.gguf tools/models/dflash2_hf/DFlash2-Q4_0.gguf Q4_0
```
