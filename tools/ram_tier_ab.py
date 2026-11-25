#!/usr/bin/env python3
"""A/B the resident RAM copy's size against decode speed, cache hit rate and the SSD expert tier - end to end.

    ram_tier_ab.py study  [--budgets keep,24,16] [--detached]  # the whole A/B/C, restarts included
    ram_tier_ab.py pass   LABEL [--fold N] [--reads ...] [--dry-run]   # one pass on the engine as it runs now
    ram_tier_ab.py prep   [--budget-gib 30]                     # just snapshot the profile and print the plan
    ram_tier_ab.py report [--a LABEL] [--b LABEL]               # the table and the deltas from the saved passes

The question: does keeping the cold experts on the SSD rather than in RAM cost decode speed? Growing the RAM copy to
find out needs ~4.5 GiB that the config cannot free (the file cache's 4 GiB floor returns only when the SSD tier is
empty), and the delta would be a few hundred experts - under this box's run-to-run spread. So the study shrinks the
copy instead: `"resident-budget-gib": N` cuts it from ~41.7 to ~30 GiB and roughly triples the SSD tier, for free.

`study` drives every pass by itself: it writes a derived config per arm (your basalt_config.json is never modified),
stops the server with SIGTERM (its own Ctrl+C path, engine included by the lifeline), restarts it on the derived
config, waits for the load, runs the workload, restores the learned profile, and goes on. The schedule is A B B A
*within each* block of this repository's docs, so a config always meets the text its rival met: giving each config
its own blocks instead confounds the config with the prose, and drafter acceptance follows the prose. When it ends -
success, failure or Ctrl+C - it puts the original config back and brings the server up on it.

What is held constant: greedy decoding, the instruction, the read sizes and their order, the profile each pass
starts from, and the engine's own per-request figures (/metrics) as the measurement. What is checked: the SSD tier
actually changed between the two configs, the engine restarted between passes, the profile on disk is the snapshot,
and nothing else used the server during a pass.

    tail -f ~/basalt-ram-ab/RUN.log                             # follow a detached study
"""
from __future__ import annotations

import argparse, contextlib, hashlib, http.client, json, os, re, signal, statistics, subprocess, sys, threading, time, urllib.parse
from argparse import Namespace
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from serve.config import engine_words                      # the config key -> engine flag mapping, so the printed edit is valid
from serve_soak import count_tokens, served_model          # noqa: E402  (the /v1/messages/count_tokens helper)

TASK = "\n\nSummarise the technical content of the text above in detail, naming every setting and what it changes."
ADAPT = re.compile(r"adaptive swaps: (\d+) into the VRAM tier this request, (\d+) deferred")
DEFER = re.compile(r"(\d+) deferred \(no free RAM place\)")

GiB = 1073741824.0
DEFAULT_OUT = os.environ.get("BASALT_RAM_AB_OUT", str(Path.home() / "basalt-ram-ab"))
RUN = None                                            # the log file of a study, set by say()

global_pid_holder = {}                                # the pid of the server this study started, for the exit path


def say(*a):
    line = " ".join(str(x) for x in a)
    print(f"{time.strftime('%H:%M:%S')} {line}", flush=True)
    if RUN is not None:
        RUN.write(f"{time.strftime('%F %T')} {line}\n")
        RUN.flush()


# ---------------------------------------------------------------- the server's own figures over HTTP

def get(base, path, timeout=60):
    return post(base, path, None, timeout)


def post(base, path, body, timeout=1800):
    u = urllib.parse.urlparse(base)
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=timeout)
    try:
        c.request("POST" if body is not None else "GET", path,
                  json.dumps(body) if body is not None else None,
                  {"Content-Type": "application/json", "x-api-key": "k", "anthropic-version": "2023-06-01"})
        r = c.getresponse()
        data = r.read().decode()
    except OSError as e:
        raise ConnectionError(f"{path}: {e}") from e
    finally:
        c.close()
    if r.status != 200:
        raise SystemExit(f"ram_tier_ab: {path} answered {r.status}: {data[:200]}")
    return json.loads(data)


def alive(base) -> bool:
    try:
        get(base, "/metrics", timeout=10)
        return True
    except Exception:
        return False


def require_file(p: Path, what: str) -> Path:
    if not p.is_file():
        raise SystemExit(f"ram_tier_ab: {what} {p} does not exist")
    return p


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest() if path.is_file() else "absent"


def sizing(m) -> dict:
    e = m.get("engine") or {}
    sp = e.get("spill") or {}
    return dict(ram_mib=e.get("ram_experts_mib"), spill_experts=sp.get("experts"),
                spill_gib=round((sp.get("bytes") or 0) / GiB, 2), slots=e.get("expert_slots"),
                vram_free_mib=e.get("vram_free_mib"), version=e.get("version"), commit=e.get("commit"),
                since=(m.get("totals") or {}).get("since"))


def restore(src: Path, dst: Path) -> bool:
    """Put `dst` back to the bytes of the snapshot `src` (nothing when there is no snapshot, or when they agree)."""
    if src.is_file() and md5(dst) != md5(src):
        dst.write_bytes(src.read_bytes())
        return True
    return False


# ---------------------------------------------------------------- the running server: find, stop, start

def is_server(words):
    """A `python -m serve.server ...` (or a direct run of serve/server.py) command line - and not a shell that
    merely mentions it: a `bash -c '... pgrep -f serve.server ...'` wrapper is not the server."""
    if len(words) < 3 or not Path(words[0]).name.lower().startswith("python"):
        return False
    if words[1:3] == ["-m", "serve.server"]:
        return True
    return words[1].replace("\\", "/").endswith("serve/server.py")


def our_tree():
    """This process and its ancestors, so a study never mistakes the shell that launched it for the server."""
    pids, pid = set(), os.getpid()
    while pid and pid not in pids:
        pids.add(pid)
        try:
            pid = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            break
    return pids


def pid_alive(pid) -> bool:
    """Whether a pid is a live process. A zombie - exited, waiting to be reaped - is dead, and this is the trap:
    os.kill(pid, 0) answers to a zombie forever, so a stop that watches the pid rather than its own child escalates
    through SIGTERM, SIGINT and SIGKILL and still "sees" the process."""
    if not pid:
        return False
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError, ValueError):
        pass                                  # no /proc (or it vanished between the two lines): fall back to the signal
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def absolutise(value, base: Path):
    """A config's relative paths resolve against the folder the config sits in, so a derived copy elsewhere has to
    name them absolutely (this is what broke the first study: the model was looked for beside the derived file)."""
    if isinstance(value, str) and value and not value.startswith("-") and not Path(value).is_absolute():
        if (base / value).exists() or ("/" in value and " " not in value):
            return str((base / value).resolve())
    return value


def absolutise_tree(node, base: Path):
    if isinstance(node, dict):
        return {k: absolutise_tree(v, base) for k, v in node.items()}
    if isinstance(node, list):
        return [absolutise_tree(v, base) for v in node]
    return absolutise(node, base)


def missing_paths(raw, base: Path):
    """Path-shaped config values that resolve to nothing beside `base` - checked before any server is stopped."""
    out = []
    for key, value in ((k, v) for k, v in [("model", m.get("model")) for m in raw.get("models", [])]):
        if isinstance(value, str) and not Path(value).is_absolute() and not (base / value).is_file():
            out.append(f"models.{key}: {base / value}")
    return out


def find_server(config=None):
    """The pid of the running `serve.server`, by walking /proc. With `config`, only one started with that file."""
    mine = our_tree()
    for d in sorted(p for p in Path("/proc").iterdir() if p.name.isdigit()):
        pid = int(d.name)
        if pid in mine:
            continue
        try:
            words = [w.decode(errors="replace") for w in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0") if w]
        except OSError:
            continue
        if not is_server(words) or any("ram_tier_ab" in w for w in words):
            continue
        if config is not None and not any(str(config) in w for w in words):
            continue
        return pid
    return None


def server_launch(pid: int):
    """(argv, cwd) a server process was started with, so the study can start the same one again."""
    argv = [w.decode(errors="replace") for w in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0") if w]
    return argv, os.readlink(f"/proc/{pid}/cwd")


def swap_config(argv, config: Path):
    out = list(argv)
    if "--config" in out:
        out[out.index("--config") + 1] = str(config)
    elif any(a.startswith("--config=") for a in out):
        out = [f"--config={config}" if a.startswith("--config=") else a for a in out]
    else:
        out += ["--config", str(config)]
    return out


def stop_server(pid, base, timeout=240, proc=None):
    """SIGTERM: the server's own Ctrl+C path, which QUITs the engine (the engine cannot outlive it - PDEATHSIG).
    A second SIGTERM is ignored by the server on purpose, so escalation goes SIGINT, then SIGKILL. A child this
    process started is watched through its Popen, so it is reaped rather than left a zombie that never dies."""
    if pid is None and proc is None:
        return True
    def live():
        return proc.poll() is None if proc is not None else pid_alive(pid)   # poll() is None while it runs
    for sig, wait in ((signal.SIGTERM, timeout), (signal.SIGINT, 60), (signal.SIGKILL, 30)):
        if not live():
            break
        try:
            os.kill(pid if pid is not None else proc.pid, sig)
            say(f"sent {signal.Signals(sig).name} to the server (pid {pid if pid is not None else proc.pid})")
        except OSError:
            break
        end = time.time() + wait
        while time.time() < end:
            if not live():
                break
            time.sleep(1)
        else:
            say(f"pid {pid} still there after {signal.Signals(sig).name} after {wait}s; escalating")
            continue
        if proc is not None:
            with contextlib.suppress(Exception):
                proc.wait(timeout=15)
        say(f"the server (pid {pid}) is gone")
        return True
    if live():
        return False
    if proc is not None:
        with contextlib.suppress(Exception):
            proc.wait(timeout=15)
    say(f"the server (pid {pid}) was already gone")
    return True


def start_server(argv, cwd, log: Path):
    log.parent.mkdir(parents=True, exist_ok=True)
    fh = open(log, "a")
    p = subprocess.Popen(argv, cwd=str(cwd), stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         start_new_session=True)
    global_pid_holder["pid"], global_pid_holder["proc"] = p.pid, p      # keep the handle: it is what can reap it
    say(f"started the server (pid {p.pid}) -> {log.name}")
    return p.pid


def wait_ready(base, expect_mib, timeout=1800, settle=25, pid=None, log=None):
    """Wait for the load: the engine block answers with a RAM copy size, it stops changing, and the server is idle.
    A server that died (a bad config, a missing model) is reported at once, with the tail of its own log."""
    end, seen, stable = time.time() + timeout, None, 0
    while time.time() < end:
        if pid is not None and not pid_alive(pid):
            tail = ""
            if log is not None and Path(log).is_file():
                tail = "\n  " + "\n  ".join(Path(log).read_text(errors="replace").splitlines()[-4:])
                if "resident-budget-gib" in tail and "too high" in tail:
                    tail += ("\n  that arm's budget is above what the free RAM allows: make it `keep` (the engine "
                             "plans the copy itself) or lower it")
            raise SystemExit(f"ram_tier_ab: the server (pid {pid}) exited while loading{tail}")
        try:
            m = get(base, "/metrics", timeout=15)
            s = sizing(m)
            if s["ram_mib"]:
                stable = stable + 1 if s["ram_mib"] == seen else 0
                seen = s["ram_mib"]
                if stable >= 2 and (m.get("live") or {}).get("state") == "idle":
                    time.sleep(settle)
                    m = get(base, "/metrics", timeout=15)
                    s = sizing(m)
                    say(f"ready: copy {s['ram_mib']} MiB, SSD {s['spill_experts']} experts, cache {s['slots']} slots")
                    if expect_mib and abs(s["ram_mib"] - expect_mib) > 0.05 * expect_mib:
                        say(f"WARNING copy is {s['ram_mib']} MiB, not the {expect_mib} MiB asked for: "
                            "the config did not apply as intended")
                    return s
        except Exception:
            pass
        time.sleep(5)
    raise SystemExit(f"ram_tier_ab: the server did not report a loaded model within {timeout}s")


# ---------------------------------------------------------------- the workload and one pass

def corpus_text() -> str:
    """This repository's docs as one deterministic block: textually varied technical prose, the same bytes every pass."""
    out = []
    for p in sorted((ROOT / "docs").rglob("*.md")):
        if p.stat().st_size >= 2000:
            out.append(f"# {p.name}\n{p.read_text(errors='replace')}")
    return "\n\n".join(out)


def chars_per_token(base, out: Path) -> float:
    """The engine's own token count for a known text, cached: it sizes each request's prompt to the asked-for tokens."""
    f = out / "ratio.json"
    if f.is_file():
        return json.loads(f.read_text())["chars_per_token"]
    text = corpus_text()[:20000]
    n = count_tokens(base, text) or 0
    if not n:
        raise SystemExit("ram_tier_ab: /v1/messages/count_tokens gave nothing; cannot size the prompts")
    f.write_text(json.dumps({"chars_per_token": len(text) / n}))
    return len(text) / n


class Watch:
    """Samples /metrics and drains /api/logs while the pass runs: the swap lines age out of the engine's ring."""

    def __init__(self, base, log_after):
        self.base, self.stop, self.lines, self.slots = base, threading.Event(), [], []
        self.after = log_after
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self.stop.is_set():
            try:
                m = get(self.base, "/metrics", timeout=20)
                e = m.get("engine") or {}
                self.slots.append([e.get("expert_slots"), e.get("vram_free_mib"),
                                   ((m.get("hardware") or {}).get("ram_parts") or {}).get("page_cache", 0) / GiB])
                j = get(self.base, f"/api/logs?after={self.after}", timeout=20)
                for ln in j["lines"]:
                    self.after = max(self.after, ln["id"])
                    if "deferred" in ln["msg"] or "adaptive swaps" in ln["msg"] or "expert profile" in ln["msg"]:
                        self.lines.append(ln["msg"])
            except Exception:
                pass
            self.stop.wait(5)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *a):
        self.stop.set()
        self.thread.join(timeout=10)


def warm_ids_after(rows, before, sent_at, max_tokens, window=60.0):
    """The warm-up's own request ids among the rows newer than `before`.

    Not "the first new row": another user's request can land between the snapshot and the poll, and taking its id
    left the warm-up itself inside the measured set (r_0018 was an intruder, r_0019 the warm-up). Shape and start
    time say which row is ours - no other request in a pass is this short, and it started when we sent it."""
    ids = set()
    for r in rows:
        if r["id"] in before or (r.get("output_tokens") or 0) > max_tokens:
            continue
        if sent_at and abs((r.get("time") or 0) - sent_at) > window:
            continue
        ids.add(r["id"])
    return ids


def wait_for_ids(base, before, sent_at, max_tokens, timeout=8.0):
    """The warm-up's ids, polled: a row reaches /metrics only once the server has recorded it, which can lag the
    response we are still being handed."""
    end = time.time() + timeout
    while True:
        ids = warm_ids_after(get(base, "/metrics")["requests"], before, sent_at, max_tokens)
        if ids or time.time() >= end:
            return ids
        time.sleep(0.25)


def fold_slice(text, fold, fold_count):
    """This fold's block of the corpus. The block is a share of the whole corpus by `fold_count`, so asking for two
    folds gives two halves with room to spare - a pass of 28k tokens needs ~110k chars and a quarter only just had
    it, which would have been found out after a restart, not before one."""
    block = len(text) // max(1, fold_count)
    return text[fold * block:(fold + 1) * block]


def fold_need(reads, cpt):
    """Characters a pass of these read sizes needs of prompt text."""
    return int(sum(reads) * cpt) + len(reads) * 80


def measured(rows, before, warm):
    """What the engine lists now, less what it listed before the pass and less the warm-up's own ids. The list order
    is never assumed."""
    drop = set(before) | set(warm)
    return [r for r in rows if r["id"] not in drop]


def do_pass(base, label, fold, reads, gens, out: Path, config: Path, force=False, dry=False, server_pid=None,
            fold_count=4):
    """One pass: the warm-up read, the measured reads, the harvest, the profile put back. Returns the pass file."""
    prof = config_profile(config)
    snap = out / "baseline.prof"
    note = []
    m = get(base, "/metrics")
    s = sizing(m)
    live = m.get("live") or {}
    if ((live.get("state") != "idle" or live.get("queued") or (live.get("slots") or {}).get("active"))
            and not force and not dry):
        raise SystemExit(f"ram_tier_ab: the server is working (state={live.get('state')}); wait for it or pass --force")
    if not snap.is_file():
        note.append("no baseline.prof: run `prep` first (nothing is restored between passes)")
    elif md5(prof) != md5(snap):
        note.append(f"profile on disk is not the snapshot ({md5(prof)[:8]} vs {md5(snap)[:8]}): this restart loaded "
                    "a profile an earlier pass learned")
    # whether the engine restarted is the server's pid, not totals.since: that round-trips through the totals file,
    # so it repeats across restarts and cried wolf on passes that had in fact restarted cleanly
    pid_now = server_pid or find_server()
    prior = [json.loads(p.read_text()) for p in out.glob("pass-*.json")]
    if pid_now is not None and pid_now in {p.get("server_pid") for p in prior} - {None}:
        note.append(f"server pid {pid_now} was already measured in an earlier pass: its tier placement and usage "
                    "counts carried over")
    say(f"pass {label} fold {fold}: copy {s['ram_mib']} MiB, SSD {s['spill_experts']} experts, cache {s['slots']} slots")
    for n in note:
        say(f"  WARNING {n}")

    cpt = chars_per_token(base, out)
    fold_text = fold_slice(corpus_text(), fold, fold_count)
    need = fold_need(reads, cpt)
    if need > len(fold_text):
        raise SystemExit(f"ram_tier_ab: this fold needs {need} chars of prompt and the corpus gives a fold only "
                         f"{len(fold_text)}; lower --reads")
    body_of = lambda a, g: {"model": served_model(base), "messages": [{"role": "user", "content": a}],
                            "max_tokens": g, "temperature": 0, "reasoning_effort": "none"}
    prompts = [(fold_text[i * int(tok * cpt):(i * int(tok * cpt)) + int(tok * cpt)] + TASK, tok, gen)
               for i, (tok, gen) in enumerate(zip(reads, gens))]
    if dry:
        for _, tok, gen in prompts:
            say(f"  read {tok} tokens, generate {gen}")
        return None

    # one short read first: it warms the graphs and the tier, and is then dropped by its own shape and start time -
    # neither the list order (newest-first, so slicing the front kept it) nor "the first new id" is safe to trust
    seen = {r["id"] for r in get(base, "/metrics")["requests"]}
    t_warm = time.time()
    post(base, "/v1/chat/completions", body_of(fold_text[-6000:] + TASK, 8))
    warm = wait_for_ids(base, seen, t_warm, 8)
    if not warm:
        note.append("the warm-up produced no request row of its shape: see the short-request note below")
    last = get(base, "/api/logs?after=0", timeout=20)["last"]        # the warm-up's swap lines are not counted either
    t0 = time.time()
    sent = []
    with Watch(base, last) as w:
        for i, (tok, gen) in enumerate(zip([-1] + [t for _, t, _ in prompts], [8] + gens)):
            st = time.time()
            post(base, "/v1/chat/completions", body_of(fold_text[-6000:] + TASK if tok < 0 else prompts[i - 1][0], gen))
            sent.append(dict(read_tokens=tok, max_tokens=gen, wall_s=round(time.time() - st, 1)))
            say(f"  {'warm-up' if tok < 0 else f'read {tok}'}: {time.time() - st:.1f} s wall")
    mine = measured(get(base, "/metrics")["requests"], seen, warm)
    if len(mine) > len(reads):
        note.append(f"{len(mine) - len(reads)} further request(s) ran during the pass: something else used the server")
    elif len(mine) < len(reads):
        note.append(f"only {len(mine)} of {len(reads)} measured requests are in the engine's list")
    short = [r for r in mine if (r.get("output_tokens") or 0) <= 16]
    if short:
        # a measured reply never comes back this short (the generations are 300-500 tokens and finish at length), so
        # anything left here is a warm-up that went unrecognised or a truncated reply: neither belongs in a median
        note.append(f"{len(short)} request(s) of <=16 tokens dropped from the medians "
                    f"({', '.join(r['id'] for r in short)})")
        mine = [r for r in mine if (r.get("output_tokens") or 0) > 16]
    swaps = deferred = 0
    for msg in w.lines:
        g = ADAPT.search(msg)
        if g:
            swaps, deferred = swaps + int(g.group(1)), deferred + int(g.group(2))
            continue
        g = DEFER.search(msg)
        if g:
            deferred += int(g.group(1))
    name = out / f"pass-{label}-{fold}-{int(t0)}.json"
    name.write_text(json.dumps(dict(label=label, fold=fold, base=base, t0=t0, sizing=s, notes=note, rows=mine,
                                    sent=sent, swaps=swaps, deferred=deferred, log_lines=w.lines, slots=w.slots,
                                    profile_md5=md5(prof), server_pid=pid_now, warm_ids=sorted(warm)), indent=1))
    restore(snap, prof)
    dec = [r["decode_tok_s"] for r in mine if (r.get("output_tokens") or 0) >= 100 and r.get("decode_tok_s")]
    hit = [r["hit_rate"] for r in mine if r.get("hit_rate") is not None]
    ssd = [r["ssd_share"] for r in mine if r.get("ssd_share") is not None]
    say(f"pass {label} fold {fold} done: decode median {statistics.median(dec) if dec else 0:.1f} t/s, "
        f"hit {100*statistics.mean(hit) if hit else 0:.1f}%, ssd {100*statistics.mean(ssd) if ssd else 0:.2f}%, "
        f"deferred {deferred} -> {name.name}")
    return name


def config_profile(config: Path) -> Path:
    eng = json.loads(require_file(config, "the config").read_text()).get("engine", {})
    p = eng.get("expert-profile-save")
    if not p:
        raise SystemExit(f"ram_tier_ab: {config} sets no engine.expert-profile-save; nothing to snapshot")
    return Path(p) if Path(p).is_absolute() else config.parent / p


# ---------------------------------------------------------------- the commands

def cmd_prep(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg, prof = Path(a.config), config_profile(Path(a.config))
    (out / "baseline.prof").write_bytes(prof.read_bytes()) if prof.is_file() else say(f"WARNING {prof} is missing")
    s = sizing(get(a.base, "/metrics"))
    say(f"engine {s['version']} {s['commit']}: copy {s['ram_mib']} MiB, SSD {s['spill_experts']} experts "
        f"({s['spill_gib']} GiB), cache {s['slots']} slots, VRAM free {s['vram_free_mib']} MiB")
    say(f"profile {prof} -> {out/'baseline.prof'} ({md5(prof)[:12]})")
    say(f"run B is this key in the engine block: \"resident-budget-gib\": {a.budget_gib} "
        f"(engine words: {' '.join(engine_words('resident-budget-gib', a.budget_gib))})")
    if s["spill_experts"] and s["ram_mib"]:
        per = (s["spill_gib"] * GiB) / s["spill_experts"]
        left = (s["ram_mib"] * 1048576 + s["spill_gib"] * GiB - a.budget_gib * GiB) / per
        say(f"run B should then read a copy near {a.budget_gib * 1024} MiB and the SSD tier near "
            f"{int(round(left, -1))} experts (now {s['spill_experts']})")
    say("study runs the whole thing itself; `pass` measures the engine exactly as it is running now.")
    return 0


def cmd_pass(a):
    fold = a.fold if a.fold is not None else len(list(Path(a.out).glob("pass-*.json"))) % 4
    p = do_pass(a.base, a.label, fold, [int(x) for x in a.reads.split(",")], [int(x) for x in a.gens.split(",")],
                Path(a.out), Path(a.config), a.force, a.dry_run, server_pid=find_server())
    return 0 if p or a.dry_run else 1


POST_PLAN_HOST_MIB = 2048          # kPostPlanHostBytes: what the engine allocates after the copy is sized
FILE_CACHE_FLOOR_MIB = 4096        # kMinFileCacheBytes, the floor the file cache keeps while experts stay on SSD
DEFAULT_RESERVE_MIB = 2048         # kDefaultRamReserveBytes


def mem_available_mib():
    """MemAvailable from /proc/meminfo, in MiB (0 when the OS gives no reading, as the engine treats it)."""
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    except OSError:
        pass
    return 0


def config_reserve_mib(cfg_raw, default=DEFAULT_RESERVE_MIB):
    """The config's `ram-reserve-mib` (the guard the copy is sized beside), the default when unset."""
    v = (cfg_raw.get("engine") or {}).get("ram-reserve-mib", default)
    return int(v) if isinstance(v, (int, float)) and v > 0 else default


def ram_room_mib(avail_mib, reserve_mib, pinned=True, file_cache_mib=FILE_CACHE_FLOOR_MIB):
    """The largest `resident-budget-gib` the loader accepts now, as it computes it: the reserve, the late host
    allowance and the file cache's floor come off, and a pinned copy pays the driver's page tracking on what is
    left (ram_tier_room). It errors out on a budget above this rather than planning smaller, so a study offering one
    stops the server for nothing - check it before stopping anything.

    It is an estimate: free RAM moves between here and the load, and the loader's headroom also carries the driver's
    tracking of the buffers already registered."""
    headroom = reserve_mib + POST_PLAN_HOST_MIB + file_cache_mib
    above = max(avail_mib - headroom, 0)
    return above - (above // 37 if pinned else 0)


def proc_rss_mib(pid):
    """A process's own RAM in MiB - anonymous plus shared, not the file-backed mappings: the page cache is already
    inside MemAvailable, so counting it again would invent memory. 0 for no such process."""
    tot = 0
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith(("RssAnon:", "RssShmem:")):
                tot += int(line.split()[1]) // 1024
    except (OSError, ValueError):
        return 0
    return tot


def budget_ceiling_mib(s, cfg_raw, server_pid=None):
    """The largest `resident-budget-gib` the next start will accept, and how that was read.

    The best reading is the running engine: with no budget in the config and experts left on the SSD, its copy is
    bounded by the room, so the copy it achieved *is* the ceiling - free RAM read here would be the free RAM of a
    machine still holding that copy, and adding the process back from /proc double-counts what the page cache
    already counts. Failing that, free RAM plus what the stop hands back, less a GiB for the drift between here and
    the load."""
    eng = cfg_raw.get("engine") or {}
    copy = int(s.get("ram_mib") or 0)
    if not eng.get("resident-budget-gib") and copy > 0 and int(s.get("spill_experts") or 0) > 0:
        return max(copy - 512, 0), "the running copy is room-bound, so that copy is the ceiling"
    held = released_by_stop_mib(server_pid)
    return max(ram_room_mib(mem_available_mib() + held, config_reserve_mib(cfg_raw)) - 1024, 0), \
        f"estimated from free RAM plus the {held / 1024:.1f} GiB a stop hands back"


def released_by_stop_mib(server_pid=None):
    """The RAM a stop hands back: the engine process - its page-locked copy sits inside its anonymous RAM - plus the
    Python server."""
    tot = proc_rss_mib(server_pid) if server_pid else 0
    for p in Path("/proc").iterdir():
        if not p.name.isdigit() or (server_pid is not None and p.name == str(server_pid)):
            continue
        try:
            if p.joinpath("comm").read_text().strip() != "basalt":
                continue
        except OSError:
            continue
        tot += proc_rss_mib(int(p.name))
    return tot


def precheck_arms(base, cfg_raw, arms, server_pid=None):
    """Refuse an arm whose RAM budget the loader would refuse, while the server still runs.

    A budget above the room is a fatal start error rather than a smaller plan, so an arm that asks for too much
    would otherwise be found out after the server had been stopped for it."""
    room_mib, whence = budget_ceiling_mib(sizing(get(base, "/metrics", timeout=15)), cfg_raw, server_pid)
    over = [f"{lab}={gib} GiB" for lab, gib in arms if gib is not None and gib * 1024 > room_mib]
    if over:
        raise SystemExit("ram_tier_ab: " + ", ".join(over) + " - the loader refuses a budget above the "
                         f"~{room_mib / 1024:.1f} GiB it will accept ({whence}). Make that arm `keep` (the engine "
                         "plans the copy itself) or lower it: nothing was stopped.")
    return room_mib, whence


def arms_of(spec, keep_word="keep"):
    """The arms of the study as (label, resident-budget-gib or None): `keep,24,16` is the config as it stands, then
    24 GiB, then 16. `as-is` and `own` read as `keep`; a label is None when the word was not a number."""
    out = []
    for i, word in enumerate([w.strip() for w in str(spec).split(",") if w.strip()]):
        if word in (keep_word, "as-is", "own", "as_is"):
            gib = None
        else:
            try:
                gib = int(word)
            except ValueError:
                return []
        out.append((chr(ord("A") + i), gib))
    return out


def schedule(labels, folds):
    """Each arm twice per fold, in mirrored order (two arms: A B B A, three: A B C C B A), inside each fold - so an
    arm always meets the text its rivals met. Folding across configs (A on folds 0,3, B on 1,2) confounded the
    config with the prose, and drafter acceptance follows the prose."""
    order = list(labels) + list(labels)[::-1]
    return [(lab, fold) for fold in range(folds) for lab in order]


def cmd_study(a):
    global RUN
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.detached and "RAM_TIER_AB_DETACHED" not in os.environ:
        os.environ["RAM_TIER_AB_DETACHED"] = "1"
        log = open(out / "RUN.log", "a")
        # the child's own log is RUN.log, so its stdout must not point there too (every line appeared twice)
        p = subprocess.Popen([sys.executable, __file__, *[x for x in sys.argv[1:] if x != "--detached"]],
                             stdout=subprocess.DEVNULL, stderr=open(out / "RUN.err", "a"),
                             stdin=subprocess.DEVNULL, start_new_session=True)
        print(f"study running detached as pid {p.pid}\n  tail -f {out/'RUN.log'}")
        return 0
    RUN = open(out / "RUN.log", "a")
    say("=" * 78)
    spec = a.budgets or f"keep,{a.budget_gib}"
    arms = arms_of(spec)
    if not arms:
        raise SystemExit(f"ram_tier_ab: --budgets '{spec}' is not a list of GiB numbers or `keep` (try keep,24,16)")
    desc = ", ".join(l + ("=as-is" if g is None else f"={g} GiB") for l, g in arms)
    say(f"study start: arms {desc}, out {out}")

    cfg = require_file(Path(a.config).resolve(), "the config")
    pid = find_server(cfg)
    if pid is None:
        raise SystemExit(f"ram_tier_ab: no serve.server is running with {cfg}; start it first (the study reads its "
                         "command line and its cwd to restart the same server)")
    argv, cwd = server_launch(pid)
    say(f"server pid {pid}, cwd {cwd}, {len(argv)} argv words; its config {cfg} is never modified")
    prof = config_profile(cfg)
    snap = out / "baseline.prof"
    snap.write_bytes(prof.read_bytes()) if prof.is_file() else say(f"WARNING {prof} is missing: no profile snapshot")
    say(f"profile snapshot {md5(snap)[:12]}")

    # a pass whose prompts do not fit its fold would only be found out after a stop and a restart: check it now,
    # with a chars/token deliberately worse than the measured one, while the server is still untouched
    reads = [int(x) for x in a.reads.split(",")]
    room = len(corpus_text()) // a.folds
    if fold_need(reads, 5.0) > room:
        raise SystemExit(f"ram_tier_ab: reads {','.join(str(x) for x in reads)} need ~{fold_need(reads, 5.0)} chars "
                         f"and each of the {a.folds} folds has {room}; lower --reads or --folds")

    base_dir = cfg.parent
    cfg_raw = json.loads(cfg.read_text())
    bad = missing_paths(cfg_raw, base_dir)
    if bad:
        raise SystemExit("ram_tier_ab: the config names files that do not exist, so a server on it could not load: "
                         + "; ".join(bad))
    room_mib, whence = precheck_arms(a.base, cfg_raw, arms, pid)
    say(f"budgets up to ~{room_mib / 1024:.1f} GiB are accepted ({whence})")
    derived, expect_of = {}, {}
    for label, gib in arms:
        raw = json.loads(json.dumps(cfg_raw))
        if gib is not None:
            raw.setdefault("engine", {})["resident-budget-gib"] = gib
            expect_of[label] = gib * 1024
        # the copy sits in another folder: its relative paths (the model, the profile) have to go absolute
        p = out / f"config-{label}.json"
        p.write_text(json.dumps(absolutise_tree(raw, base_dir), indent=1))
        derived[label] = p
        say(f"{p.name}: budget {'as-is' if gib is None else str(gib) + ' GiB'}, model "
            f"{[m.get('model') for m in json.loads(p.read_text()).get('models', [])]}")

    if a.dry_run:
        steps_now = schedule([lab for lab, _ in arms], a.folds)[:a.steps]
        say(f"schedule would be: {', '.join(f'{l}(fold {f})' for l, f in steps_now)} ({len(steps_now)} passes)")
        say("--dry-run: every check ran and the derived configs are written; the server was not touched")
        return 0

    (out / "launch.json").write_text(json.dumps(dict(argv=argv, cwd=str(cwd), config=str(cfg))))
    say("if this study is ever killed mid-run: python3 tools/ram_tier_ab.py restore  (brings the server back as it was)")

    steps = schedule([lab for lab, _ in arms], a.folds)[:a.steps]
    say(f"schedule: {', '.join(f'{l}(fold {f})' for l, f in steps)}  ({len(steps)} passes; each arm meets each "
        "fold's own text, mirrored A..Z..A so no arm is always first)")
    say("the server is stopped and started for every pass and answers nothing in between: nothing of yours should")
    say("be pointed at it while this runs (it is your own engine, and the model answering a chat session dies too)")
    for i in range(a.countdown, 0, -1):
        time.sleep(1)
        say(f"  starting in {i}s - Ctrl+C now to leave the engine as it is")

    done = []
    def finish(why):
        """Always runs, on success, failure and Ctrl+C: the profile and the user's own config go back, the server
        comes up on them, and the table is printed whether or not the passes finished."""
        say(f"finishing ({why}): restoring the profile and the server's own config")
        restore(snap, prof)
        pid_now = global_pid_holder.get("pid") or find_server()
        left_running = False
        if pid_now is not None:
            stop_server(pid_now, a.base, proc=global_pid_holder.get("proc"))
        elif alive(a.base):
            say("WARNING a server answers but this study did not start it and /proc shows no such process: "
                "leaving it alone rather than starting a second one on the same port")
            left_running = True
        back = None
        if not left_running:
            back = start_server(argv, cwd, out / "server-restore.log")
        try:
            wait_ready(a.base, None, timeout=a.load_timeout, pid=back, log=out / "server-restore.log")
            say(f"the server is back on {cfg.name}")
        except SystemExit:
            say("WARNING the server did not come back by itself; check " + str(out / "server-restore.log"))
        with contextlib.suppress(Exception):
            cmd_report(Namespace(out=str(out), a="", b=""))
        say(f"study end: {len(done)} of {len(steps)} passes saved in {out}")

    def on_term(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, on_term)
    try:
        for label, fold in steps:
            expect = expect_of.get(label)
            if not stop_server(global_pid_holder.get("pid") or find_server(), a.base, proc=global_pid_holder.get("proc")):
                say(f"WARNING the server would not stop; skipping {label}(fold {fold})")
                continue
            restore(snap, prof)
            log = out / f"server-{label}{fold}.log"
            pid2 = start_server(swap_config(argv, derived[label]), cwd, log)
            global_pid_holder["pid"] = pid2
            wait_ready(a.base, expect, timeout=a.load_timeout, pid=pid2, log=log)
            do_pass(a.base, label, fold, reads, [int(x) for x in a.gens.split(",")], out, cfg, server_pid=pid2,
                    fold_count=a.folds)
            done.append((label, fold))
        finish("all passes done")
    except KeyboardInterrupt:
        finish("interrupted")
    except SystemExit as e:
        finish(f"failed: {e}")
        return 1
    except BaseException as e:                        # anything unforeseen still leaves the engine running
        finish(f"crashed: {e!r}")
        raise
    return 0


def cmd_restore(a):
    """Undo a killed or interrupted study: the profile back, the server up on the command line it was found with."""
    global RUN
    out = Path(a.out)
    RUN = open(out / "RUN.log", "a") if out.is_dir() else None
    rec = out / "launch.json"
    if not rec.is_file():
        say(f"nothing recorded in {out} (no study was started from here): start your server as you normally do")
        return 1
    was, cfg = json.loads(rec.read_text()), Path(a.config)
    prof = config_profile(cfg)
    snap = out / "baseline.prof"
    say(f"restoring: profile {md5(snap)[:12]}, server {' '.join(was['argv'][:3])} ... --config {Path(was['config']).name}")
    restore(snap, prof)
    pid = find_server()
    if pid is not None or alive(a.base):
        stop_server(pid, a.base, proc=global_pid_holder.get("proc"))
    pid3 = start_server(swap_config(was["argv"], Path(was["config"])), was["cwd"], out / "server-restore.log")
    wait_ready(a.base, None, timeout=a.load_timeout, pid=pid3, log=out / "server-restore.log")
    say("the server is back on its own config")
    return 0


def cmd_report(a):
    out = Path(a.out)
    files = sorted(out.glob("pass-*.json"), key=lambda p: json.loads(p.read_text())["t0"])
    if not files:
        raise SystemExit(f"ram_tier_ab: no passes in {out}")
    passes = [json.loads(f.read_text()) for f in files]
    labels = sorted({p["label"] for p in passes}, key=lambda l: [x["label"] for x in passes].index(l))
    # the labels default to A and B when they are there: taking them in file order once made the header "A=B  B=A"
    A = a.a or ("A" if "A" in labels else (labels[0] if labels else "A"))
    B = a.b or ("B" if "B" in labels and "B" != A else (labels[1] if len(labels) > 1 else "B"))

    def decode(rows):
        return [r["decode_tok_s"] for r in rows if r.get("decode_tok_s") and (r.get("output_tokens") or 0) >= 100]

    print(f"{'pass':<14}{'fold':>4}{'RAM MiB':>10}{'SSD exp':>9}{'slots':>7}{'decode':>8}{'hit%':>7}{'ssd%':>7}{'defer%':>8}")
    for p in passes:
        rows = p["rows"]
        dec, hit = decode(rows), [100 * x for x in (r["hit_rate"] for r in rows if r.get("hit_rate") is not None)]
        ssd = [100 * x for x in (r["ssd_share"] for r in rows if r.get("ssd_share") is not None)]
        tot = p["swaps"] + p["deferred"]
        print(f"{p['label']:<14}{p['fold']:>4}{str(p['sizing']['ram_mib']):>10}{str(p['sizing']['spill_experts']):>9}"
              f"{str(p['sizing']['slots']):>7}{statistics.median(dec) if dec else 0:>8.1f}"
              f"{statistics.mean(hit) if hit else 0:>7.1f}{statistics.mean(ssd) if ssd else 0:>7.2f}"
              f"{(100*p['deferred']/tot) if tot else 0:>8.2f}")
        for n in p.get("notes", []):
            print(f"    note: {n}")
    folds = sorted({p["fold"] for p in passes})
    paired = [f for f in folds if len({p["label"] for p in passes if p["fold"] == f}) > 1]
    if paired:
        print("\nper fold - the same text under every arm, which is the paired comparison")
        print(f"{'fold':>5}{'arm':>5}{'RAM MiB':>10}{'SSD exp':>9}{'decode':>8}{'hit%':>7}{'ssd%':>7}{'defer%':>8}{'n':>4}")
        for f in paired:
            for lab in [l for l in labels if any(p["label"] == l and p["fold"] == f for p in passes)]:
                ps = [p for p in passes if p["fold"] == f and p["label"] == lab]
                d = [v for p in ps for v in decode(p["rows"])]

                def mm(key):
                    v = [x for p in ps for x in (r[key] for r in p["rows"] if r.get(key) is not None)]
                    return 100 * statistics.mean(v) if v else 0
                def dd(p):
                    t = p["swaps"] + p["deferred"]
                    return 100 * p["deferred"] / t if t else 0
                print(f"{f:>5}{lab:>5}{str(sorted({p['sizing']['ram_mib'] for p in ps})[0]):>10}"
                      f"{str(sorted({p['sizing']['spill_experts'] for p in ps})[0]):>9}"
                      f"{statistics.median(d) if d else 0:>8.1f}{mm('hit_rate'):>7.1f}{mm('ssd_share'):>7.2f}"
                      f"{statistics.mean([dd(p) for p in ps]):>8.2f}{len(d):>4}")

    if len(labels) < 2:
        print(f"\nonly one config measured ({labels[0] if labels else '?'}); run the other before comparing")
        return 0

    def med(label, fn):
        v = [fn(p) for p in passes if p["label"] == label]
        return [x for x in v if x is not None]

    def dec_med(p):
        d = decode(p["rows"])
        return statistics.median(d) if d else None

    def hit_mean(p):
        h = [r["hit_rate"] for r in p["rows"] if r.get("hit_rate") is not None]
        return statistics.mean(h) if h else None

    def ssd_mean(p):
        s = [r["ssd_share"] for r in p["rows"] if r.get("ssd_share") is not None]
        return statistics.mean(s) if s else None

    def pre(p):
        r = [(x["prompt_tokens"] - (x.get("reused") or 0)) / (x["prompt_ms"] / 1000)
             for x in p["rows"] if x.get("prompt_ms") and x.get("prompt_tokens") and
             x["prompt_tokens"] - (x.get("reused") or 0) >= 1000]
        return statistics.median(r) if r else None

    for other in [l for l in labels if l != A]:
        print(f"\n{'':<22}{'A=' + A:>12}{'B=' + other:>12}{'delta':>12}"
              f"   (hit and ssd deltas are percentage points)")
        for name, fn, fmt, dfmt in (("decode t/s (median)", dec_med, "{:.1f}", "{:+.1f}"),
                                    ("cache hit", hit_mean, "{:.1%}", "{:+.1%}"),
                                    ("ssd share", ssd_mean, "{:.2%}", "{:+.2%}"),
                                    ("prefill t/s", pre, "{:.0f}", "{:+.0f}")):
            x, y = med(A, fn), med(other, fn)
            if not x or not y:
                print(f"{name:<22}{'-':>12}{'-':>12}{'-':>12}")
                continue
            xa, yb = statistics.median(x), statistics.median(y)
            print(f"{name:<22}{fmt.format(xa):>12}{fmt.format(yb):>12}{dfmt.format(yb - xa):>12}")
        ra = {p["sizing"]["ram_mib"] for p in passes if p["label"] == A}
        rb = {p["sizing"]["ram_mib"] for p in passes if p["label"] == other}
        if ra & rb:
            print(f"\nWARNING: {A} and {other} ran with the same RAM copy size - the config change did not take "
                  "effect, that comparison says nothing")
    n = min(len(med(l, dec_med)) for l in labels)
    print(f"\nn={n} pass(es) per arm: run-to-run spread on this box is a few t/s, so read a decode delta under "
          f"~2 t/s as nothing, and prefer 4 passes per arm before quoting a number.")
    return 0


GLOBAL_FLAGS = {"--base", "--out", "--config"}                     # read by the top-level parser
SUB_FLAGS = {"--budget-gib", "--budgets", "--steps", "--folds", "--countdown", "--load-timeout", "--reads", "--gens",
             "--fold", "--a", "--b"}
SWITCHES = {"--force", "--dry-run", "--adopt"}   # value-less: they take no following word


def reorder(argv):
    """Options work wherever they are typed. argparse binds a value flag to the parser that declared it, so
    `... --budget-gib 16 study` failed as `invalid choice: '16'` - a confusing way to lose a run. Globals go in
    front, the subcommand and its positionals next, and the subcommand's own options last."""
    head, tail, pos = [], [], []
    i = 0
    while i < len(argv):
        a = argv[i]
        name = a.split("=", 1)[0]
        if name in GLOBAL_FLAGS or name in SUB_FLAGS:
            into = head if name in GLOBAL_FLAGS else tail
            if "=" in a or i + 1 >= len(argv):
                into.append(a)
            else:
                into += [a, argv[i + 1]]
                i += 1
        elif name in SWITCHES:
            tail.append(a)
        else:
            pos.append(a)
        i += 1
    return head + pos + tail


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="http://127.0.0.1:8080")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--config", default=str(ROOT / "basalt_config.json"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("--budget-gib", type=int, default=30)
    p.set_defaults(fn=cmd_prep)
    p = sub.add_parser("pass")
    p.add_argument("label")
    p.add_argument("--fold", type=int, choices=range(4), default=None)
    p.add_argument("--reads", default="16000,8000,2000,2000")
    p.add_argument("--gens", default="300,400,500,500")
    p.add_argument("--force", action="store_true")
    p.add_argument("--adopt", action="store_true", help="take the profile on disk now as the baseline to restore to")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=cmd_pass)
    ap.add_argument("--detached", action="store_true",
                    help="with study: keep running if the terminal, the chat or this model goes away")
    p = sub.add_parser("study")
    p.add_argument("--budget-gib", type=int, default=30)
    p.add_argument("--budgets", default="",
                   help="arms as a comma list of resident-budget-gib, with `keep` for the config as it stands "
                        "(default keep,<budget-gib>): keep,24,16 measures the config, 24 GiB and 16 GiB as A, B, C. "
                        "A number above what the free RAM allows is refused by the loader, so the top arm is best "
                        "written `keep`")
    p.add_argument("--reads", default="16000,8000,2000,2000")
    p.add_argument("--gens", default="300,400,500,500")
    p.add_argument("--folds", type=int, choices=range(1, 5), default=2, metavar="1-4",
                   help="prompt folds to pair the arms over: each fold runs every arm twice, mirrored")
    p.add_argument("--steps", type=int, choices=range(1, 17), default=None, metavar="N",
                   help="run only the first N passes of the schedule (default: all of it)")
    p.add_argument("--countdown", type=int, default=25)
    p.add_argument("--load-timeout", type=int, default=1800)
    p.add_argument("--dry-run", action="store_true",
                   help="run every check (config, paths, fold room, RAM budgets) and write the derived configs, "
                        "then stop without touching the server")
    p.set_defaults(fn=cmd_study)
    p = sub.add_parser("restore", help="bring the server back after a study was killed or interrupted")
    p.add_argument("--load-timeout", type=int, default=1800)
    p.set_defaults(fn=cmd_restore)
    p = sub.add_parser("report")
    p.add_argument("--a", default="")
    p.add_argument("--b", default="")
    p.set_defaults(fn=cmd_report)
    argv = sys.argv[1:]
    a = ap.parse_args(reorder([x for x in argv if x != "--detached"]))   # every option is accepted wherever it is put
    a.detached = "--detached" in argv
    if getattr(a, "adopt", False) and a.cmd == "pass":
        out, prof = Path(a.out), config_profile(Path(a.config))
        out.mkdir(parents=True, exist_ok=True)
        (out / "baseline.prof").write_bytes(prof.read_bytes())
        print(f"baseline adopted: {md5(prof)[:12]}")
    return a.fn(a) or 0


if __name__ == "__main__":
    sys.exit(main())
