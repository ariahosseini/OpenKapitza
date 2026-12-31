"""The MD job loop: submit, poll, diagnose, auto-resubmit, auto-ingest.

A fake `lmp` plays each way a run can end (it reads a `mode` file in the job
folder); fake `sbatch` / `sacct` stand in for SLURM. The successful run copies
the real Si/Al plumbing output in tests/data/md_runs/, so ingestion is real.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import tempfile
import time
import unittest
from pathlib import Path

from openkapitza.agent.jobs import JobBook, JobError, _get_walltime, diagnose
from openkapitza.agent.session import Session
from openkapitza.compute.runner import JobState

FIX = Path(__file__).resolve().parent / "data" / "md_runs" / "sial_plumbing"

FAKE_LMP = r"""#!/bin/bash
mode=$(cat mode 2>/dev/null || echo ok)
if [ "$mode" = "kill-once" ]; then
  if [ ! -f .killed ]; then touch .killed; echo "starting" > log.lammps; kill -9 $$; fi
  mode=ok
fi
case "$mode" in
  ok)    cp "$FIX"/log.lammps "$FIX"/temperature_profile.dat "$FIX"/reservoir_energy.dat . ;;
  input) printf 'LAMMPS\nERROR: Potential file is missing an entry for: Si Si Si (src/MANYBODY/pair_tersoff.cpp:458)\n' > log.lammps; exit 1 ;;
  lost)  printf 'Step Temp\n100 300\nERROR: Lost atoms: original 4920 current 4911 (src/thermo.cpp:494)\n' > log.lammps; exit 1 ;;
  nan)   printf 'Step Temp E_pair\n100 300 -4.6\n200 nan nan\n' > log.lammps; exit 1 ;;
  empty) printf 'OPENKAPITZA_DONE area_m2 1e-17\n' > log.lammps; printf '# Chunk-averaged data\n# Timestep\n' > temperature_profile.dat ;;
  cut)   printf 'Step Temp\n100 300\n' > log.lammps ;;
esac
"""

FAKE_SBATCH = """#!/bin/bash
n=$(cat "$FAKE_SLURM/count" 2>/dev/null || echo 100); n=$((n+1)); echo $n > "$FAKE_SLURM/count"
echo "$1" >> "$FAKE_SLURM/submitted"
echo "Submitted batch job $n"
"""
FAKE_SACCT = """#!/bin/bash
cat "$FAKE_SLURM/state"
"""


def _exe(path: Path, text: str) -> Path:
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


class JobLoopBase(unittest.TestCase):
    JOBS = ("sial_pp", "bad_input", "lost", "nan", "empty", "cut", "flaky")

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)
        self.root = self.tmp / "jobs"
        jobs = []
        for name in self.JOBS:
            wd = self.root / name
            wd.mkdir(parents=True)
            shutil.copy(FIX / "nemd.in", wd / "nemd.in")
            shutil.copy(FIX / "spec.json", wd / "spec.json")
            (wd / "submit.sbatch").write_text("#!/bin/bash\n#SBATCH --job-name=x\n"
                                              "#SBATCH --time=02:00:00\nsrun lmp -in nemd.in\n")
            jobs.append({"name": name, "node_hours": 1.5})
        modes = {"bad_input": "input", "lost": "lost", "nan": "nan", "empty": "empty",
                 "cut": "cut", "flaky": "kill-once"}
        for name, mode in modes.items():
            (self.root / name / "mode").write_text(mode)
        (self.root / "manifest.json").write_text(json.dumps({"jobs": jobs}))
        self.lmp = str(_exe(self.tmp / "fake_lmp", FAKE_LMP))
        self._env = dict(os.environ)
        os.environ["FIX"] = str(FIX)
        # the self-advancing queue is tested on its own (TestSelfAdvancingQueue);
        # elsewhere a background poll would race the temporary folder's cleanup
        os.environ["OPENKAPITZA_NO_QUEUE_CHAIN"] = "1"

    def tearDown(self):
        from openkapitza.compute import runner
        for proc in runner._LAUNCHED:          # reap test jobs (ResourceWarning otherwise)
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=10)
        runner._LAUNCHED.clear()
        os.environ.clear()
        os.environ.update(self._env)
        self._td.cleanup()

    def settle(self, book_or_session, timeout=20.0):
        """Poll until nothing is live (fake jobs take well under a second)."""
        t0, events = time.time(), []
        while time.time() - t0 < timeout:
            book = JobBook.open(self.root)
            events += book.refresh()
            if not any(e.status in ("submitted", "running", "queued")
                       for e in book.entries.values()):
                return book, events
            time.sleep(0.1)
        self.fail("jobs did not stop")


class TestLocalLoop(JobLoopBase):
    def test_every_outcome_is_classified(self):
        book = JobBook.open(self.root)
        book.config["local_slots"] = len(self.JOBS)          # all at once (fake jobs are tiny)
        evs = book.submit(["all"], backend="local", lmp=self.lmp)
        self.assertEqual(sum(e.what == "started" for e in evs), len(self.JOBS))
        book, events = self.settle(book)
        st = {n: e.status for n, e in book.entries.items()}
        kind = {n: (e.diagnosis or {}).get("kind") for n, e in book.entries.items()}
        self.assertEqual(st["sial_pp"], "completed")
        self.assertEqual(kind["sial_pp"], "ok")
        self.assertEqual((st["bad_input"], kind["bad_input"]), ("failed", "input"))
        self.assertEqual((st["lost"], kind["lost"]), ("failed", "physics"))
        self.assertEqual((st["nan"], kind["nan"]), ("failed", "physics"))
        self.assertEqual((st["empty"], kind["empty"]), ("failed", "output"))
        self.assertEqual((st["cut"], kind["cut"]), ("failed", "output"))
        # killed once: infrastructure, resubmitted automatically, then finished
        self.assertEqual(st["flaky"], "completed")
        self.assertEqual(book.entries["flaky"].attempts, 2)
        self.assertTrue(any(e.name == "flaky" and e.what == "resubmitted" for e in events))
        self.assertTrue((self.root / "flaky" / "log.lammps.attempt1").is_file())
        # nothing that the input or the physics broke was retried
        for n in ("bad_input", "lost", "nan", "empty", "cut"):
            self.assertEqual(book.entries[n].attempts, 1, n)

    def test_resubmit_all_restarts_only_what_died(self):
        book = JobBook.open(self.root)
        book.config["local_slots"] = 2
        book.submit(["sial_pp", "bad_input"], backend="local", lmp=self.lmp)
        book, _ = self.settle(book)
        evs = {e.name: e.what for e in book.submit(["all"], backend="local", lmp=self.lmp,
                                                     resubmit=True)}
        self.assertEqual(evs["sial_pp"], "skipped")          # finished: only by name
        self.assertNotEqual(evs["bad_input"], "skipped")     # died: restarted
        book, _ = self.settle(book)

    def test_job_running_when_the_machine_restarted_is_resumed(self):
        book = JobBook.open(self.root)
        book.submit(["sial_pp"], backend="local", lmp=self.lmp)
        book, _ = self.settle(book)
        # pretend it was still running when the machine stopped
        e = book.entries["sial_pp"]
        (self.root / "sial_pp" / "job.done").unlink()
        e.status = "running"
        e.handle["meta"] = {"boot_id": "an-earlier-boot"}
        e.handle["native_id"] = str(os.getpid())          # pid reused by another process
        book.save()
        evs = JobBook.open(self.root).refresh()
        ev = next(x for x in evs if x.name == "sial_pp")
        self.assertEqual(ev.what, "resubmitted", ev.message)
        self.assertIn("machine restarted", ev.message)
        self.settle(JobBook.open(self.root))

    def test_input_error_cites_the_knowledge_base(self):
        book = JobBook.open(self.root)
        book.submit(["bad_input"], backend="local", lmp=self.lmp)
        book, _ = self.settle(book)
        d = book.entries["bad_input"].diagnosis
        self.assertIn("missing an entry for: Si Si Si", d["evidence"])
        self.assertTrue(any("knowledge-base.md" in c for c in d["citations"]), d["citations"])
        self.assertFalse(d["auto_resubmit"])

    def test_physics_failure_proposes_but_does_not_apply(self):
        book = JobBook.open(self.root)
        book.submit(["lost"], backend="local", lmp=self.lmp)
        book, _ = self.settle(book)
        d = book.entries["lost"].diagnosis
        self.assertTrue(any("timestep" in f for f in d["fixes"]))
        self.assertEqual((self.root / "lost" / "nemd.in").read_text(),
                         (FIX / "nemd.in").read_text())       # deck untouched

    def test_book_persists_and_skips_running_or_finished(self):
        book = JobBook.open(self.root)
        book.submit(["sial_pp"], backend="local", lmp=self.lmp)
        self.settle(book)
        again = JobBook.open(self.root)
        self.assertEqual(again.entries["sial_pp"].status, "completed")
        self.assertEqual(again.submit(["sial_pp"])[0].what, "skipped")
        self.assertEqual(again.config["lmp"], self.lmp)

    def test_prepared_run_sh_is_not_overwritten(self):
        (self.root / "sial_pp" / "run.sh").write_text("#!/bin/bash\n# prepared\n")
        book = JobBook.open(self.root)
        book.submit(["sial_pp"], backend="local", lmp=self.lmp)
        self.settle(book)
        self.assertEqual((self.root / "sial_pp" / "run.sh").read_text(), "#!/bin/bash\n# prepared\n")

    def test_a_job_with_more_ranks_takes_more_slots(self):
        book = JobBook.open(self.root)
        book.config["launcher"] = "mpirun -np 4"
        book.entries["sial_pp"].ranks = 8
        self.assertEqual(book._units(book.entries["sial_pp"]), 2)
        self.assertEqual(book._units(book.entries["lost"]), 1)
        book.config["launcher"] = ""
        self.assertEqual(book._units(book.entries["sial_pp"]), 1)    # no -np: one slot

    def test_ranks_reach_the_launch_command(self):
        rec = _exe(self.tmp / "mpirun", "#!/bin/bash\necho \"$@\" > launched.txt\n")
        book = JobBook.open(self.root)
        book.entries["sial_pp"].ranks = 8
        book.submit(["sial_pp"], backend="local", lmp=self.lmp, launcher=f"{rec} -np 4",
                    slots=4)
        t0 = time.time()
        while not (self.root / "sial_pp" / "launched.txt").is_file() and time.time() - t0 < 10:
            time.sleep(0.1)
        self.assertIn("-np 8", (self.root / "sial_pp" / "launched.txt").read_text())

    def test_local_jobs_run_one_after_another(self):
        slow = _exe(self.tmp / "slowish_lmp",
                    "#!/bin/bash\nsleep 0.6\ncp \"$FIX\"/log.lammps \"$FIX\"/temperature_profile.dat "
                    "\"$FIX\"/reservoir_energy.dat .\n")
        book = JobBook.open(self.root)
        evs = book.submit(["sial_pp", "lost", "nan"], backend="local", lmp=str(slow))
        self.assertEqual([e.what for e in evs], ["started", "queued", "queued"])
        self.assertEqual(book._local_busy(), 1)
        peak, t0 = 1, time.time()
        while time.time() - t0 < 20:
            book = JobBook.open(self.root)
            book.refresh()
            peak = max(peak, book._local_busy())
            if all(book.entries[n].status == "completed" for n in ("sial_pp", "lost", "nan")):
                break
            time.sleep(0.1)
        self.assertEqual(peak, 1)                                    # never two at once
        for n in ("sial_pp", "lost", "nan"):
            self.assertEqual(book.entries[n].status, "completed", n)
        order = sorted(("sial_pp", "lost", "nan"), key=lambda n: book.entries[n].handle["submitted_at"])
        self.assertEqual(order, ["sial_pp", "lost", "nan"])          # in the order queued

    def test_queued_job_can_be_cancelled(self):
        slow = _exe(self.tmp / "slow2_lmp", "#!/bin/bash\nsleep 30\n")
        book = JobBook.open(self.root)
        book.submit(["sial_pp", "lost"], backend="local", lmp=str(slow))
        self.assertEqual(book.entries["lost"].status, "queued")
        ev = book.cancel(["lost"])
        self.assertIn("removed from the local queue", ev[0].message)
        book.cancel(["sial_pp"])
        self.assertEqual(book.refresh(), [])                         # nothing left to start

    def test_selection_and_errors(self):
        book = JobBook.open(self.root)
        with self.assertRaises(JobError):
            book.select(["nope"])
        with self.assertRaises(JobError):
            book.submit(["sial_pp"], backend="local", lmp="/no/such/lmp")
        with self.assertRaises(JobError):
            JobBook.open(self.tmp)                  # no manifest

    def test_cancel(self):
        (self.root / "sial_pp" / "mode").write_text("ok")
        slow = _exe(self.tmp / "slow_lmp", "#!/bin/bash\nsleep 30\n")
        book = JobBook.open(self.root)
        book.submit(["sial_pp"], backend="local", lmp=str(slow))
        ev = book.cancel(["sial_pp"])
        self.assertEqual(ev[0].what, "cancelled")
        self.assertEqual(JobBook.open(self.root).entries["sial_pp"].status, "cancelled")


class TestSessionLoop(JobLoopBase):
    def test_session_submits_watches_and_ingests(self):
        s = Session(lmp=self.lmp)
        out = s.handle(f"jobs {self.root}")
        self.assertIn("No jobs submitted yet", out)
        out = s.handle("submit sial_pp bad_input local")
        self.assertIn("Submitted 1 job(s)", out)
        self.assertIn("1 queued to run one after another", out)
        out = s.handle("watch 0.1")
        self.assertIn("sial_pp: finished", out)
        self.assertIn("Measured:", out)                       # ingested automatically
        self.assertIn("bad_input: failed", out)
        self.assertIn("see: docs/knowledge-base.md", out)
        self.assertEqual(len(s.md), 1)
        self.assertEqual(JobBook.open(self.root).entries["sial_pp"].status, "ingested")

    def test_slots_runs_local_jobs_side_by_side(self):
        s = Session(lmp=self.lmp)
        s.handle(f"jobs {self.root}")
        out = s.handle("submit sial_pp nan cut local slots=2")
        self.assertIn("Submitted 2 job(s)", out)
        self.assertIn("1 queued", out)
        self.assertEqual(JobBook.open(self.root).config["local_slots"], 2)
        s.handle("watch 0.1")
        s.handle("submit lost local np=4")
        self.assertEqual(JobBook.open(self.root).config["launcher"],
                         "mpirun -np 4 --bind-to none")
        s.handle("watch 0.1")
        self.assertIn("slots= takes", s.handle("submit lost local slots=0"))
        # a line pasted twice, or a typo, is answered, not a traceback
        out = s.handle("submit lost local np=4 nice=10submit lost local np=4 nice=10")
        self.assertIn("nice= takes a whole number", out)
        self.assertIn("Nothing was submitted", out)
        self.assertIn("np= takes", s.handle("submit lost local np=four"))

    def test_queue_runs_in_the_order_given(self):
        """Not in the manifest's order (27 Dec: the 64 nm run jumped the queue)."""
        s = Session(lmp=self.lmp)
        s.handle(f"jobs {self.root}")
        book = JobBook.open(self.root)
        first, *rest = list(book.entries)
        order = [first, *reversed(rest)]
        s.handle(f"submit {' '.join(order)} local slots=1")
        book = JobBook.open(self.root)
        queued = [e for e in book.entries.values() if e.status == "queued"]
        queued.sort(key=lambda e: e.queued_at)
        self.assertEqual([e.name for e in queued], order[1:])
        started = []
        book._launch = lambda e, *a, **k: (setattr(e, "status", "completed"),
                                           started.append(e.name))[1]
        book._local_busy = lambda: 0
        book._start_queued()
        self.assertEqual(started, order[1:])
        s.handle("watch 0.1")

    def test_session_errors_are_friendly(self):
        s = Session()
        self.assertIn("prepare jobs", s.handle("jobs"))
        s.handle(f"jobs {self.root}")
        self.assertIn("which jobs", s.handle("submit"))
        self.assertIn("no prepared job named", s.handle("submit nope local"))
        self.assertIn("plan names no MD jobs", s.handle("submit plan"))

    def test_pasted_unicode_spaces_are_plain_spaces(self):
        s = Session(lmp=self.lmp)
        for txt in (f"jobs\u00a0{self.root}", f"\u200bjobs {self.root}", f"\ufeffjobs\u202f{self.root}"):
            self.assertIn("No jobs submitted yet", s.handle(txt), repr(txt))

    def test_pasted_prompt_marker_is_ignored(self):
        s = Session(lmp=self.lmp)
        self.assertIn("No jobs submitted yet", s.handle(f"> jobs {self.root}"))
        self.assertIn("Inputs so far", s.handle(">> show"))

    def test_tilde_paths_are_expanded(self):
        import os
        home = os.environ.get("HOME")
        os.environ["HOME"] = str(self.tmp)
        try:
            s = Session(lmp=self.lmp)
            self.assertIn("No jobs submitted yet", s.handle("jobs ~/jobs"))
            self.assertEqual(s.jobs_root, str(self.root.resolve()))
            s.handle("save ~/s.json")
            self.assertTrue((self.tmp / "s.json").is_file())
        finally:
            os.environ["HOME"] = home

    def test_save_load_keeps_job_folder(self):
        s = Session(lmp=self.lmp)
        s.handle(f"jobs {self.root}")
        p = self.tmp / "s.json"
        s.handle(f"save {p}")
        t = Session()
        t.handle(f"load {p}")
        self.assertEqual(t.jobs_root, str(self.root.resolve()))
        self.assertEqual(t.lmp, self.lmp)


class TestSlurmLoop(JobLoopBase):
    def setUp(self):
        super().setUp()
        self.slurm = self.tmp / "slurm"
        self.slurm.mkdir()
        bindir = self.tmp / "bin"
        bindir.mkdir()
        _exe(bindir / "sbatch", FAKE_SBATCH)
        _exe(bindir / "sacct", FAKE_SACCT)
        os.environ["PATH"] = f"{bindir}:{os.environ['PATH']}"
        os.environ["FAKE_SLURM"] = str(self.slurm)

    def state(self, s: str) -> None:
        (self.slurm / "state").write_text(s + "\n")

    def test_timeout_resubmits_with_longer_walltime_then_ingests(self):
        book = JobBook.open(self.root)
        ev = book.submit(["sial_pp"], backend="slurm")
        self.assertIn("id 101", ev[0].message)
        self.state("RUNNING")
        self.assertEqual(book.refresh(), [])
        self.assertEqual(book.entries["sial_pp"].status, "running")
        self.state("TIMEOUT")
        ev = book.refresh()
        self.assertEqual(ev[0].what, "resubmitted")
        self.assertIn("3.0 h", ev[0].message)
        self.assertAlmostEqual(_get_walltime(self.root / "sial_pp" / "submit.sbatch"), 3.0)
        # second attempt completes with real output
        for f in ("log.lammps", "temperature_profile.dat", "reservoir_energy.dat"):
            shutil.copy(FIX / f, self.root / "sial_pp" / f)
        self.state("COMPLETED")
        ev = book.refresh()
        self.assertEqual((ev[0].what, book.entries["sial_pp"].attempts), ("finished", 2))

    def test_gives_up_after_max_attempts(self):
        book = JobBook.open(self.root)
        book.submit(["sial_pp"], backend="slurm")
        self.state("NODE_FAIL")
        for _ in range(2):
            self.assertEqual(book.refresh()[0].what, "resubmitted")
        ev = book.refresh()
        self.assertEqual(ev[0].what, "failed")
        self.assertIn("after 3 attempts", ev[0].message)
        self.assertEqual(book.entries["sial_pp"].status, "gave_up")

    def test_failed_slurm_job_with_error_is_not_retried(self):
        book = JobBook.open(self.root)
        book.submit(["bad_input"], backend="slurm")
        (self.root / "bad_input" / "log.lammps").write_text(
            "ERROR: Unrecognized pair style 'meam' (src/force.cpp:279)\n")
        self.state("FAILED")
        ev = book.refresh()
        self.assertEqual((ev[0].what, ev[0].diagnosis.kind), ("failed", "input"))
        self.assertEqual(book.entries["bad_input"].attempts, 1)

    def test_slurm_missing_is_a_clear_error(self):
        os.environ["PATH"] = "/usr/bin:/bin"
        with self.assertRaises(JobError) as cm:
            JobBook.open(self.root).submit(["sial_pp"], backend="slurm")
        self.assertIn("SLURM is not available", str(cm.exception))


class TestDiagnose(unittest.TestCase):
    def test_completed_without_marker_is_output_failure(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "log.lammps").write_text("Step Temp\n")
            self.assertEqual(diagnose(Path(d), JobState.COMPLETED).kind, "output")

    def test_emd_job_has_its_own_end_marker_and_output(self):
        """An EMD deck ends with OPENKAPITZA_EMD_DONE and writes emd_temperatures.dat
        (sige_emd on the M3 Pro was wrongly called a failure before this)."""
        import json
        with tempfile.TemporaryDirectory() as d:
            wd = Path(d)
            spec = json.loads((FIX / "spec.json").read_text())
            spec["kind"] = "emd"
            (wd / "spec.json").write_text(json.dumps(spec))
            (wd / "log.lammps").write_text('print "OPENKAPITZA_EMD_DONE"\nOPENKAPITZA_EMD_DONE\n')
            self.assertEqual(diagnose(wd, JobState.COMPLETED).kind, "output")   # no series yet
            (wd / "emd_temperatures.dat").write_text("# t Ta Tb\n0 300 300\n")
            self.assertEqual(diagnose(wd, JobState.COMPLETED).kind, "ok")

    def test_fixture_is_ok(self):
        self.assertEqual(diagnose(FIX, JobState.COMPLETED).kind, "ok")


if __name__ == "__main__":
    unittest.main()


class TestKeepAwake(unittest.TestCase):
    """A local job holds macOS sleep off while it runs (caffeinate), and the
    line is harmless where caffeinate does not exist."""

    def test_wrapper_keeps_the_mac_awake_and_still_reports(self):
        from openkapitza.compute.runner import KEEP_AWAKE, JobSpec, LocalRunner
        with tempfile.TemporaryDirectory() as d:
            wd = Path(d)
            bindir = wd / "bin"
            bindir.mkdir()
            # a stand-in caffeinate that records how it was called
            _exe(bindir / "caffeinate", f"#!/bin/bash\necho \"$@\" > {wd}/caff.txt\n")
            env = {"PATH": f"{bindir}:{os.environ['PATH']}"}
            LocalRunner().submit(JobSpec(name="t", command="echo hi; exit 3", workdir=wd,
                                         env=env))
            for _ in range(100):
                if (wd / "job.done").exists() and (wd / "caff.txt").exists():
                    break
                time.sleep(0.05)
            self.assertIn(KEEP_AWAKE, (wd / "job_wrapper.sh").read_text())
            self.assertEqual((wd / "job.done").read_text().strip(), "3")
            self.assertTrue((wd / "caff.txt").read_text().startswith("-ims -w "))


class TestSelfAdvancingQueue(JobLoopBase):
    """KB 39: a finishing local job starts the next queued one itself."""

    def setUp(self):
        super().setUp()
        os.environ.pop("OPENKAPITZA_NO_QUEUE_CHAIN", None)

    def tearDown(self):
        # let the jobs' own background polls finish before the folder goes
        import fcntl
        time.sleep(1.0)
        lock = self.root / ".jobs.lock"
        if lock.exists():
            with open(lock) as fh:
                fcntl.flock(fh, fcntl.LOCK_EX)
                fcntl.flock(fh, fcntl.LOCK_UN)
        time.sleep(0.5)
        super().tearDown()

    def test_queue_moves_without_polling_and_events_are_kept(self):
        book = JobBook.open(self.root)
        book.submit(["sial_pp", "bad_input"], backend="local", lmp=self.lmp)
        self.assertEqual(book.entries["bad_input"].status, "queued")
        # nobody polls: wait for the second job's own wrapper to finish
        done = self.root / "bad_input" / "job.done"
        t0 = time.time()
        while not done.exists() and time.time() - t0 < 30:
            time.sleep(0.2)
        self.assertTrue(done.exists(), "the queued job was never started")
        # the agent's next poll reports what happened while it was away
        t0 = time.time()
        events = []
        while time.time() - t0 < 30:
            events += JobBook.open(self.root).refresh()
            if {"finished", "failed"} <= {ev.what for ev in events}:
                break
            time.sleep(0.2)
        whats = {(ev.name, ev.what) for ev in events}
        self.assertIn(("sial_pp", "finished"), whats)
        self.assertIn(("bad_input", "failed"), whats)
        # and only once
        self.assertEqual(JobBook.open(self.root).refresh(), [])
        self.assertTrue((self.root / "queue.log").is_file())

    def test_wrapper_runs_the_refresh_after_writing_job_done(self):
        book = JobBook.open(self.root)
        book.submit(["sial_pp"], backend="local", lmp=self.lmp)
        w = (self.root / "sial_pp" / "job_wrapper.sh").read_text()
        trap = next(ln for ln in w.splitlines() if ln.startswith("trap "))
        self.assertLess(trap.index("job.done"), trap.index("openkapitza.agent.jobs refresh"))


class TestRestartedMachine(unittest.TestCase):
    """A pid recorded before the machine restarted is not trusted (KB 42)."""

    def test_pid_from_another_boot_counts_as_dead(self):
        from openkapitza.compute import runner
        with tempfile.TemporaryDirectory() as d:
            h = runner.JobHandle(job_id="local-x", backend="local", name="x", workdir=d,
                                 submitted_at=0.0, native_id=str(os.getpid()),
                                 meta={"boot_id": "an-earlier-boot"})
            self.assertEqual(runner.LocalRunner().poll(h), runner.JobState.FAILED)
            h.meta = {"boot_id": runner._boot_id()}
            self.assertEqual(runner.LocalRunner().poll(h), runner.JobState.RUNNING)
            h.meta = {}                                    # handles from before this change
            self.assertEqual(runner.LocalRunner().poll(h), runner.JobState.RUNNING)
