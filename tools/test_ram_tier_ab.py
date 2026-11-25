"""The RAM-copy A/B harness's own logic: the engine lines it parses, the profile restore, the report's figures.

    python3 -m unittest tools.test_ram_tier_ab

Nothing here talks to a server: the pass files are written by the test, and the report reads them.
"""
import contextlib, io, json, os, subprocess, sys, tempfile, time, unittest
from argparse import Namespace
from pathlib import Path
from unittest import mock



from tools.ram_tier_ab import (ADAPT, DEFER, absolutise_tree, arms_of, budget_ceiling_mib, cmd_report,
                                config_reserve_mib, find_server, fold_need, fold_slice,
                                is_server, md5, measured, missing_paths, our_tree, reorder, schedule, pid_alive,
                                precheck_arms, ram_room_mib, proc_rss_mib, released_by_stop_mib, require_file, restore,
                                sizing,
                                stop_server, swap_config, wait_for_ids, warm_ids_after, wait_ready)


def line(swapped, deferred):
    """The per-request line the engine writes (qfn_finish.cpp's "adaptive swaps: ...")."""
    return f"basalt serve: adaptive swaps: {swapped} into the VRAM tier this request, {deferred} deferred " \
           f"(no free RAM place)"


class Lines(unittest.TestCase):
    def test_the_per_request_line_gives_both_counters(self):
        g = ADAPT.search(line(162, 4))
        self.assertEqual((g.group(1), g.group(2)), ("162", "4"))

    def test_the_batch_line_gives_only_the_deferrals(self):
        msg = "basalt batch adapt: 12 rounds, 384 swaps queued (32.0 per round), 17 deferred (no free RAM place), " \
              "0.812 ms/window of host time, peer swaps total 0"
        self.assertIsNone(ADAPT.search(msg))
        self.assertEqual(DEFER.search(msg).group(1), "17")


class Sizing(unittest.TestCase):
    def test_the_copy_and_the_ssd_tier_come_from_the_engine_block(self):
        m = dict(engine=dict(ram_experts_mib=42654, spill=dict(experts=2700, bytes=6750131200), expert_slots=3220,
                             vram_free_mib=697, version="0.5.7", commit="c22d8d282f"),
                 totals=dict(since=1795508868))
        s = sizing(m)
        self.assertEqual((s["ram_mib"], s["spill_experts"]), (42654, 2700))
        self.assertAlmostEqual(s["spill_gib"], 6.29, places=2)


class DerivedConfig(unittest.TestCase):
    """A config's paths are relative to the file, so the study's copies in another folder must name them absolutely."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.base = Path(self.dir.name)
        (self.base / "models").mkdir()
        (self.base / "models" / "m.basalt").write_text("x")
        (self.base / "data" / "profiles").mkdir(parents=True)
        (self.base / "data" / "profiles" / "p.prof").write_text("x")
        self.raw = {"models": [{"model": "models/m.basalt", "kv": "int8", "vision": "dynamic",
                                "max-context": 262144, "gpu": "0"}],
                    "engine": {"expert-profile-save": "data/profiles/p.prof", "pcie-frac": "0.40"},
                    "server": {"host": "0.0.0.0", "port": 8080}}

    def tearDown(self):
        self.dir.cleanup()

    def test_the_model_and_the_profile_go_absolute_and_nothing_else_moves(self):
        got = absolutise_tree(self.raw, self.base)
        self.assertEqual(got["models"][0]["model"], str(self.base / "models" / "m.basalt"))
        self.assertTrue(Path(got["models"][0]["model"]).is_file())
        self.assertEqual(got["engine"]["expert-profile-save"], str(self.base / "data" / "profiles" / "p.prof"))
        for keep in (self.raw["server"]["host"], self.raw["engine"]["pcie-frac"], self.raw["models"][0]["kv"],
                     self.raw["models"][0]["vision"], self.raw["models"][0]["gpu"]):
            self.assertIn(keep, json.dumps(got), f"{keep} must stay as it was")

    def test_a_model_that_does_not_exist_refuses_before_anything_is_stopped(self):
        self.assertEqual(missing_paths(self.raw, self.base), [])
        self.raw["models"][0]["model"] = "models/gone.basalt"
        self.assertIn("models/gone.basalt", missing_paths(self.raw, self.base)[0])

    def test_a_server_that_dies_while_loading_is_reported_at_once(self):
        child = subprocess.Popen([sys.executable, "-c", "pass"])
        child.wait()
        log = self.base / "server.log"
        log.write_text("[server] start\n[server] error: file not found: x/models/m.basalt\n")
        with self.assertRaises(SystemExit) as e:
            wait_ready("http://127.0.0.1:9", None, timeout=20, settle=0, pid=child.pid, log=log)
        self.assertIn("file not found", str(e.exception))


class WhichRows(unittest.TestCase):
    """The engine lists requests newest-first; a pass must drop the warm-up by identity, not by position."""

    def setUp(self):
        self.newest_first = [dict(id=f"r_000{i}", decode_tok_s=d, output_tokens=o)
                             for i, d, o in ((5, 65.0, 500), (4, 67.0, 400), (3, 68.0, 300), (2, 500.0, 200),
                                             (1, 30.2, 8))]

    def test_the_warm_up_and_the_requests_before_the_pass_are_out_whatever_the_order(self):
        keep = {r["id"] for r in measured(self.newest_first, before={"r_0000"}, warm={"r_0001", "r_0002"})}
        self.assertEqual(keep, {"r_0005", "r_0004", "r_0003"})
        self.assertEqual(keep, {r["id"] for r in measured(list(reversed(self.newest_first)), before={"r_0000"},
                                                          warm={"r_0001", "r_0002"})})

    def test_the_warm_up_is_what_must_not_reach_the_medians(self):
        rows = measured(self.newest_first, before=set(), warm={"r_0001", "r_0002"})
        self.assertGreater(min(r["decode_tok_s"] for r in rows), 60.0)   # 30.2 t/s of an 8-token request is not decode


class Stopping(unittest.TestCase):
    """The study stops what it started. Watching a bare pid instead of the child it owns watches a zombie that
    no signal can remove, which is what burned 40 minutes of a run and then skipped run B."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.dir.cleanup()

    def waited_for_zombie(self, child):
        for _ in range(200):
            try:
                if Path(f"/proc/{child.pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z":
                    return True
            except (OSError, IndexError, ValueError):
                return False
            time.sleep(0.01)
        return False

    def test_a_zombie_is_dead_even_though_the_signal_test_says_otherwise(self):
        child = subprocess.Popen([sys.executable, "-c", "pass"])      # left unreaped on purpose
        self.assertTrue(self.waited_for_zombie(child), "the child did not become a zombie")
        os.kill(child.pid, 0)                                          # the old liveness test: "still alive"
        self.assertFalse(pid_alive(child.pid))
        child.wait()

    def test_stopping_a_zombie_answers_at_once_instead_of_escalating_through_every_signal(self):
        child = subprocess.Popen([sys.executable, "-c", "pass"])
        self.assertTrue(self.waited_for_zombie(child))
        t = time.time()
        with contextlib.redirect_stdout(io.StringIO()):
            ok = stop_server(child.pid, "http://127.0.0.1:9")
        child.wait()
        self.assertTrue(ok)
        self.assertLess(time.time() - t, 5.0, "a dead server must not cost a SIGTERM/SIGINT/SIGKILL round")

    def test_a_child_this_process_started_is_signalled_and_reaped(self):
        p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                             stdout=subprocess.DEVNULL)
        with contextlib.redirect_stdout(io.StringIO()):
            ok = stop_server(p.pid, "http://127.0.0.1:9", timeout=60, proc=p)
        self.assertTrue(ok)
        self.assertIsNotNone(p.returncode, "the child was left unreaped")


class WhichProcess(unittest.TestCase):
    """A study stops what find_server returns, so a loose match is a stopped shell or a killed session."""

    def test_the_server_command_line_is_recognised(self):
        self.assertTrue(is_server(["/home/m/basalt/.venv/bin/python", "-m", "serve.server",
                                   "--engine-bin", "/home/m/basalt/bin/basalt", "--config", "/home/m/cfg.json"]))
        self.assertTrue(is_server(["/usr/bin/python3", "/home/m/basalt/serve/server.py", "--config", "x"]))

    def test_a_shell_mentioning_the_server_is_not_the_server(self):
        self.assertFalse(is_server(["/bin/bash", "-c",
                                    'cd ~/basalt && python3 tools/ram_tier_ab.py study; pgrep -af "serve.server"']))
        self.assertFalse(is_server(["/usr/bin/python3", "tools/ram_tier_ab.py", "study", "--budget-gib", "30"]))
        self.assertFalse(is_server(["/bin/sh"]))

    def test_a_study_never_returns_its_own_process(self):
        self.assertTrue(os.getpid() in our_tree())
        got = find_server()
        self.assertTrue(got is None or got not in our_tree(), f"find_server returned this test's own tree: {got}")


class Order(unittest.TestCase):
    """`--budget-gib 16 study` must not fail as `invalid choice: '16'`."""

    def test_options_move_to_the_parser_that_declares_them(self):
        self.assertEqual(reorder(["--budget-gib", "16", "study", "--steps", "2"]),
                         ["study", "--budget-gib", "16", "--steps", "2"])
        self.assertEqual(reorder(["--out", "/x", "report", "--a", "A", "--b", "B"]),
                         ["--out", "/x", "report", "--a", "A", "--b", "B"])
        self.assertEqual(reorder(["pass", "A", "--dry-run", "--reads", "2000,2000"]),
                         ["pass", "A", "--dry-run", "--reads", "2000,2000"])   # all three belong to `pass`
        self.assertEqual(reorder(["--reads", "2000,2000", "--dry-run", "pass", "A"]),
                         ["pass", "A", "--reads", "2000,2000", "--dry-run"])
        self.assertEqual(reorder(["--config=/x.json", "study"]), ["--config=/x.json", "study"])

    def test_switches_do_not_swallow_the_word_after_them(self):
        self.assertEqual(reorder(["pass", "A", "--adopt", "--force"]), ["pass", "A", "--adopt", "--force"])
        self.assertEqual(reorder(["--adopt", "pass", "A"]), ["pass", "A", "--adopt"])

    def test_positionals_stay_with_their_subcommand(self):
        self.assertEqual(reorder(["pass", "A", "--fold", "2"]), ["pass", "A", "--fold", "2"])


class Paired(unittest.TestCase):
    """A config must meet the text its rival met. A B B A across folds 0..3 gave each config its own prose, and
    drafter acceptance follows the prose - which is why that run could not separate SSD share from acceptance."""

    def test_each_fold_holds_both_configs(self):
        self.assertEqual(schedule(["A", "B"], 2), [("A", 0), ("B", 0), ("B", 0), ("A", 0),
                                                   ("A", 1), ("B", 1), ("B", 1), ("A", 1)])
        for fold in (0, 1):
            self.assertEqual(sorted(l for l, f in schedule(["A", "B"], 2) if f == fold), ["A", "A", "B", "B"])

    def test_the_order_alternates_within_a_fold(self):
        self.assertEqual([lab for lab, f in schedule(["A", "B"], 1)], list("ABBA"))

    def test_three_arms_are_mirrored_so_no_arm_is_always_first(self):
        s = schedule(["A", "B", "C"], 1)
        self.assertEqual([lab for lab, f in s], list("ABCCBA"))
        self.assertEqual(sorted(lab for lab, f in s), ["A", "A", "B", "B", "C", "C"])
        self.assertEqual([lab for lab, f in schedule(["A", "B", "C"], 2)], list("ABCCBA") * 2)


class Arms(unittest.TestCase):
    """`--budgets keep,24,16` is the 44/24/16 GiB sweep: three arms of the same config, one label each."""

    def test_keep_means_the_config_as_it_stands(self):
        self.assertEqual(arms_of("keep,24,16"), [("A", None), ("B", 24), ("C", 16)])
        self.assertEqual(arms_of("as-is,16"), [("A", None), ("B", 16)])
        self.assertEqual(arms_of("44,24,16"), [("A", 44), ("B", 24), ("C", 16)])
        self.assertEqual(arms_of("keep, 24"), [("A", None), ("B", 24)])

    def test_a_word_that_is_not_a_number_is_refused(self):
        self.assertEqual(arms_of("keep,wide"), [])


class WarmUpRow(unittest.TestCase):
    """The warm-up must leave the measured set, and it is identified by its shape and its start time. Taking "the
    first new id" lost the run of 25 November: an intruder's row (r_0018) arrived first and the warm-up (r_0019)
    stayed in the medians."""

    OLD = [{"id": "old", "output_tokens": 500, "time": 1000.0}]

    def test_an_intruder_row_does_not_take_the_warm_ups_place(self):
        rows = self.OLD + [{"id": "r_0018", "output_tokens": 120, "time": 2000.2},   # someone else's request
                           {"id": "r_0019", "output_tokens": 8, "time": 2000.4}]     # the warm-up
        self.assertEqual(warm_ids_after(rows, {"old"}, 2000.0, 8), {"r_0019"})

    def test_a_long_row_from_the_right_moment_is_not_the_warm_up(self):
        rows = self.OLD + [{"id": "r_0018", "output_tokens": 400, "time": 2000.1}]
        self.assertEqual(warm_ids_after(rows, {"old"}, 2000.0, 8), set())

    def test_a_short_row_from_another_time_is_not_the_warm_up(self):
        rows = self.OLD + [{"id": "r_0009", "output_tokens": 8, "time": 900.0}]
        self.assertEqual(warm_ids_after(rows, {"old"}, 2000.0, 8, window=60.0), set())

    def test_it_polls_until_the_row_lands(self):
        calls = {"n": 0}

        def fake_get(base, path, timeout=10):
            calls["n"] += 1
            return {"requests": self.OLD + ([{"id": "warm", "output_tokens": 8, "time": 2000.4}]
                                            if calls["n"] > 3 else [])}

        with mock.patch("tools.ram_tier_ab.get", fake_get):
            ids = wait_for_ids("http://x", {"old"}, 2000.0, 8, timeout=5)
        self.assertEqual(ids, {"warm"})
        self.assertGreater(calls["n"], 1)
        rows = self.OLD + [{"id": "warm", "output_tokens": 8, "time": 2000.4}]
        self.assertEqual([r["id"] for r in measured(rows, set(), ids)], ["old"])      # the warm-up is the one out
        self.assertIn("warm", [r["id"] for r in measured(rows, set(), set())])        # and it was in to begin with

    def test_a_row_that_never_lands_does_not_hang_the_pass(self):
        with mock.patch("tools.ram_tier_ab.get", lambda base, path, timeout=10: {"requests": self.OLD}):
            self.assertEqual(wait_for_ids("http://x", {"old"}, 2000.0, 8, timeout=0.6), set())


class ReportTable(unittest.TestCase):
    """The report has to show the paired comparison, not only the fold-blind one."""

    def _write(self, out, label, fold, dec):
        rows = [dict(decode_tok_s=dec, output_tokens=300, hit_rate=0.6, ssd_share=0.02 if label == "A" else 0.14,
                     prompt_tokens=16000, reused=0, prompt_ms=10000) for _ in range(2)]
        (out / f"pass-{label}-{fold}-1.json").write_text(json.dumps(dict(
            label=label, fold=fold, t0=fold, sizing=dict(ram_mib=40000 if label == "A" else 16000,
            spill_experts=2000, slots=3800), notes=[], rows=rows, swaps=1000, deferred=10)))

    def test_per_fold_table_is_printed(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            self._write(out, "A", 0, 66.0)
            self._write(out, "B", 0, 63.0)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                cmd_report(Namespace(out=str(out), a="", b=""))
            text = buf.getvalue()
        self.assertIn("per fold", text)
        self.assertIn("-3.0", text)
        self.assertIn("12.00", text)   # 2.00% vs 14.00% ssd share, in percentage points

    def test_three_arms_get_a_row_each_and_a_block_each(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            self._write(out, "A", 0, 66.0)
            self._write(out, "B", 0, 63.0)
            self._write(out, "C", 0, 61.0)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                cmd_report(Namespace(out=str(out), a="", b=""))
            text = buf.getvalue()
        self.assertEqual(text.count("decode t/s (median)"), 2)   # B vs A and C vs A
        self.assertIn("B=C", text)
        self.assertIn("-5.0", text)                              # C's delta against A


class Precheck(unittest.TestCase):
    """A budget the loader would refuse has to be refused before a server is stopped. This is also the path that
    died of an undefined name on 25 November, five lines in - so it has to be run, not just read."""

    LIVE = {"engine": {"ram_experts_mib": 43380, "spill": {"experts": 2395}, "expert_slots": 3796}, "totals": {}}

    def test_an_arm_above_the_room_is_refused_with_the_reason(self):
        with mock.patch("tools.ram_tier_ab.get", lambda base, path, timeout=10: self.LIVE):
            with self.assertRaises(SystemExit) as cm:
                precheck_arms("http://x", {}, [("A", None), ("B", 44)], 1234)
        self.assertIn("B=44 GiB", str(cm.exception))
        self.assertIn("keep", str(cm.exception))

    def test_arms_within_the_room_pass_and_the_ceiling_comes_back(self):
        with mock.patch("tools.ram_tier_ab.get", lambda base, path, timeout=10: self.LIVE):
            mib, whence = precheck_arms("http://x", {}, [("A", None), ("B", 24), ("C", 16)], 1234)
        self.assertEqual(mib, 43380 - 512)
        self.assertIn("room-bound", whence)


class Ceiling(unittest.TestCase):
    """The loader refuses a budget above what the free RAM allows - it errors out rather than planning smaller - so
    the study has to know the ceiling before it stops a server for an arm that can never load."""

    def test_a_room_bound_live_copy_is_the_ceiling(self):
        # 43380 MiB achieved with no budget in the config and experts left on SSD: the next start gets that same room
        mib, whence = budget_ceiling_mib({"ram_mib": 43380, "spill_experts": 2395}, {})
        self.assertEqual(mib, 43380 - 512)
        self.assertIn("room-bound", whence)

    def test_a_config_that_already_sets_a_budget_is_not_read_that_way(self):
        mib, whence = budget_ceiling_mib({"ram_mib": 24576, "spill_experts": 2395},
                                        {"engine": {"resident-budget-gib": 24}})
        self.assertIn("estimated", whence)
        self.assertGreaterEqual(mib, 0)

    def test_a_copy_that_holds_every_expert_is_not_a_ceiling(self):
        _, whence = budget_ceiling_mib({"ram_mib": 43380, "spill_experts": 0}, {})
        self.assertIn("estimated", whence)

    def test_it_reproduces_the_loaders_number(self):
        # the run of 25 November: "--resident-budget-gib 44.0 too high: 51.5 GiB free, 8.0 GiB reserve, file cache and
        # the driver's page tracking; max 42.3"
        self.assertAlmostEqual(ram_room_mib(int(51.5 * 1024), 2048) / 1024, 42.3, delta=0.15)

    def test_an_unpinned_copy_pays_no_page_tracking(self):
        self.assertEqual(ram_room_mib(20_000, 2048, pinned=False), 20_000 - 2048 - 2048 - 4096)

    def test_a_small_or_missing_reading_gives_no_room_rather_than_a_negative_one(self):
        self.assertEqual(ram_room_mib(0, 2048), 0)
        self.assertEqual(ram_room_mib(4000, 2048), 0)

    @unittest.skipUnless(Path("/proc/self/status").is_file(), "needs /proc")
    def test_a_processes_rss_is_read_and_a_missing_one_is_zero(self):
        self.assertGreater(proc_rss_mib(os.getpid()), 0)
        self.assertEqual(proc_rss_mib(2 ** 22), 0)
        self.assertGreaterEqual(released_by_stop_mib(os.getpid()), 0)   # must not trip over its own process

    def test_the_reserve_comes_from_the_config(self):
        self.assertEqual(config_reserve_mib({"engine": {"ram-reserve-mib": 4096}}), 4096)
        self.assertEqual(config_reserve_mib({}), 2048)
        self.assertEqual(config_reserve_mib({"engine": {"ram-reserve-mib": 0}}), 2048)


class FoldRoom(unittest.TestCase):
    """A pass that cannot fit its prompts into its fold must be refused before the server is stopped, and a fold
    has to be a share of the corpus: 28k tokens need ~110k chars and a quarter only just had them."""

    TEXT = "".join(f"{i:05d}" for i in range(80_000))     # 400k of distinct text: a run of one letter would make
                                                          # every fold the same string and hide a slicing bug

    def test_two_folds_are_two_halves(self):
        self.assertEqual(len(self.TEXT), 400_000)
        self.assertEqual(len(fold_slice(self.TEXT, 0, 2)), 200_000)
        self.assertEqual(fold_slice(self.TEXT, 0, 2) + fold_slice(self.TEXT, 1, 2), self.TEXT)
        self.assertNotEqual(fold_slice(self.TEXT, 0, 2), fold_slice(self.TEXT, 1, 2))
        self.assertEqual(len(fold_slice(self.TEXT, 3, 4)), 100_000)

    def test_the_default_reads_fit_two_folds_and_not_four(self):
        reads = [16000, 8000, 2000, 2000]
        self.assertLess(fold_need(reads, 5.0), len(fold_slice(self.TEXT, 0, 2)))
        self.assertGreater(fold_need(reads, 5.0), len(fold_slice(self.TEXT, 0, 4)))


class Guard(unittest.TestCase):
    def test_a_missing_config_is_a_message_and_not_a_traceback(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(SystemExit) as e:
                require_file(Path(d) / "nope.json", "the config")
            self.assertIn("does not exist", str(e.exception))


class Launch(unittest.TestCase):
    def test_the_config_file_is_replaced_whatever_shape_the_command_line_has(self):
        base = ["/venv/bin/python", "-m", "serve.server", "--engine-bin", "/home/m/bin/basalt"]
        self.assertEqual(swap_config(base + ["--config", "/home/m/cfg.json"], "/out/cfg-B.json")[-2:],
                         ["--config", "/out/cfg-B.json"])
        self.assertIn("--config=/out/cfg-B.json", swap_config(base + ["--config=/home/m/cfg.json"], "/out/cfg-B.json"))
        self.assertEqual(swap_config(base, "/out/cfg-B.json")[-2:], ["--config", "/out/cfg-B.json"])
        self.assertEqual(base, ["/venv/bin/python", "-m", "serve.server", "--engine-bin", "/home/m/bin/basalt"])

    def test_the_sizing_survives_the_window_when_the_engine_has_not_answered_yet(self):
        s = sizing(dict(engine={}, totals={}))                    # the server is up, the model still loading
        self.assertIsNone(s["ram_mib"])
        self.assertIsNone(s["spill_experts"])


class Restore(unittest.TestCase):
    def test_a_rewritten_profile_goes_back_to_the_snapshot_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            snap, live = Path(d) / "baseline.prof", Path(d) / "learned.prof"
            snap.write_bytes(b"snapshot")
            live.write_bytes(b"snapshot")
            self.assertFalse(restore(snap, live))            # untouched when they already agree
            live.write_bytes(b"learned by a pass")
            self.assertTrue(restore(snap, live))
            self.assertEqual((md5(live), md5(snap)), (md5(snap), md5(snap)))

    def test_no_snapshot_restores_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            live = Path(d) / "learned.prof"
            live.write_bytes(b"keep me")
            self.assertFalse(restore(Path(d) / "baseline.prof", live))
            self.assertEqual(live.read_bytes(), b"keep me")


def a_pass(out, label, fold, ram, spill, decode, hit, ssd, since, t0):
    rows = [dict(id=f"r{i}", decode_tok_s=decode + i / 10, hit_rate=hit, ssd_share=ssd, prompt_tokens=16000,
                 reused=0, prompt_ms=10000.0, output_tokens=400) for i in range(4)]
    (out / f"pass-{label}-{fold}-{t0}.json").write_text(json.dumps(
        dict(label=label, fold=fold, base="", t0=t0, notes=[], rows=rows, sent=[], sent_reads=[],
             swaps=9000, deferred=100, log_lines=[], slots=[],
             sizing=dict(ram_mib=ram, spill_experts=spill, spill_gib=6.3, slots=3220, vram_free_mib=697,
                         version="0.5.7", commit="c22d8d282f", since=since))))


def report(out, a="", b=""):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        from tools.ram_tier_ab import cmd_report
        cmd_report(Namespace(out=str(out), a=a, b=b))
    return buf.getvalue()


class Report(unittest.TestCase):
    def test_the_decode_delta_is_tokens_per_second_and_the_hit_delta_is_percentage_points(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            a_pass(out, "A", 0, 42654, 2700, 52.0, .58, .030, 1, 1)
            a_pass(out, "B", 1, 30720, 7300, 46.0, .50, .090, 2, 2)
            text = report(out)
            row = next(l for l in text.splitlines() if l.startswith("decode t/s"))
            self.assertRegex(row, r"\s\d+\.\d\s+\d+\.\d\s+-6\.0$", f"delta must be t/s, not a percent: {row}")
            self.assertIn("cache hit", text)
            self.assertNotIn("WARNING", text)

    def test_two_labels_that_ran_the_same_copy_are_flagged_as_no_comparison(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            a_pass(out, "A", 0, 42654, 2700, 52.0, .58, .030, 1, 1)
            a_pass(out, "B", 1, 42654, 2700, 46.0, .50, .090, 2, 2)
            self.assertIn("did not take effect", report(out))

    def test_the_notes_a_pass_recorded_reach_the_table(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            a_pass(out, "A", 0, 42654, 2700, 52.0, .58, .030, 1, 1)
            p = next(out.glob("pass-A-*.json"))
            raw = json.loads(p.read_text())
            raw["notes"] = ["the profile on disk is not the snapshot"]
            p.write_text(json.dumps(raw))
            self.assertIn("not the snapshot", report(out))

    def test_one_label_measured_says_so_instead_of_comparing(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            a_pass(out, "A", 0, 42654, 2700, 52.0, .58, .030, 1, 1)
            self.assertIn("only one config", report(out))


class Corpus(unittest.TestCase):
    def test_the_default_workload_fits_every_fold_of_the_docs_corpus(self):
        from tools.ram_tier_ab import corpus_text
        text = corpus_text()
        self.assertGreater(len(text), 100_000)
        # the default reads and their 80-char instructions, with a margin over the ratio the loader measures
        self.assertLess(sum((16000, 8000, 2000, 2000)) * 3.8 + 4 * 80, len(text) // 4)


if __name__ == "__main__":
    unittest.main()
