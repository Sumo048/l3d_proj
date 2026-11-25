import json, os, sys, tempfile, threading, time, unittest
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from l3d import manifest as M


def U(i, deps=(), **res):
    res.setdefault("arch", "any")  # scheduling tests must pass on Delta (x86_64) and DeltaAI (aarch64)
    return {"id": i, "cmd": "true", "deps": list(deps), "res": res}


class T(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.p = os.path.join(self.d, "units.jsonl")
        os.environ["L3D_MANIFEST"] = self.p
        self.free = {"gpus": 0, "cpus": 4, "mem_gb": 16}

    def test_add_idempotent(self):
        self.assertEqual(M.add_units([U("a"), U("b")]), (2, 0))
        self.assertEqual(M.add_units([U("a"), U("c")]), (1, 1))

    def test_deps_and_fit(self):
        M.add_units([U("a", cpus=3), U("b", ["a"], cpus=1), U("c", cpus=3), U("g", gpus=1)])
        got = M.claim("w1", self.free)
        self.assertEqual([u["id"] for u in got], ["a"])  # c doesn't fit after a; b not ready; g is gpu
        M.finish("a", "w1", 0)
        got = M.claim("w1", self.free)
        self.assertEqual(sorted(u["id"] for u in got), ["b", "c"])

    def test_walltime(self):
        M.add_units([U("a", est_min=30)])
        self.assertEqual(M.claim("w", self.free, walltime_left_min=34), [])
        self.assertEqual(len(M.claim("w", self.free, walltime_left_min=36)), 1)

    def test_gpu_routing(self):
        M.add_units([U("g", gpus=1), U("r", render=True), U("c")])
        gf = {"gpus": 4, "cpus": 8, "mem_gb": 64}
        self.assertEqual(sorted(u["id"] for u in M.claim("w", gf, gpu_worker=True)), ["g", "r"])
        self.assertEqual([u["id"] for u in M.claim("w", gf, gpu_worker=False)], ["c"])

    def test_retry_then_fail(self):
        M.add_units([dict(U("a"), max_attempts=2)])
        for want in ("pending", "failed"):
            M.claim("w", self.free); M.finish("a", "w", 1)
            self.assertEqual(M.load()[0]["state"], want)
        self.assertEqual(M.claim("w", self.free), [])
        self.assertEqual(M.retry_failed(), 1)
        self.assertEqual(len(M.claim("w", self.free)), 1)

    def test_stale_recovery_and_foreign_finish(self):
        M.add_units([U("a")])
        M.claim("w1", self.free, now=1000.0)
        got = M.claim("w2", self.free, now=1000.0 + M.STALE_SEC + 1)
        self.assertEqual(len(got), 1)
        self.assertFalse(M.finish("a", "w1", 0))  # lost ownership
        self.assertEqual(M.load()[0]["attempts"], 0)

    def test_release_and_reset(self):
        M.add_units([U("a")])
        M.claim("w", self.free); M.release({"a"}, "w")
        u = M.load()[0]
        self.assertEqual((u["state"], u["attempts"]), ("pending", 0))
        M.claim("w", self.free); M.finish("a", "w", 1); M.reset("a")
        self.assertEqual(M.load()[0]["attempts"], 0)

    def test_summary(self):
        M.add_units([U("a"), U("b", ["a"]), U("c", ["zzz"])])
        s = M.summary()
        self.assertEqual((s["ready"], s["soon"], s["blocked"]), (1, 1, 1))

    def _hammer(self):
        M.add_units([U("u%d" % i) for i in range(40)])
        claimed, lk = [], threading.Lock()

        def w(n):
            while True:
                g = M.claim("w%d" % n, {"gpus": 0, "cpus": 1, "mem_gb": 4}, max_units=1)
                if not g:
                    return
                with lk:
                    claimed.append(g[0]["id"])
        ts = [threading.Thread(target=w, args=(i,)) for i in range(6)]
        [t.start() for t in ts]; [t.join() for t in ts]
        self.assertEqual(sorted(claimed), sorted("u%d" % i for i in range(40)))

    def test_concurrent_claims_flock(self):
        self._hammer()

    def test_concurrent_claims_excl(self):
        os.environ["L3D_LOCK"] = "excl"
        try:
            self._hammer()
        finally:
            del os.environ["L3D_LOCK"]



class Arch(unittest.TestCase):
    def test_arch_routing(self):
        u = lambda a=None: {"res": {} if a is None else {"arch": a}}
        self.assertTrue(M.arch_ok(u(), "x86_64")); self.assertFalse(M.arch_ok(u(), "aarch64"))
        self.assertTrue(M.arch_ok(u("aarch64"), "aarch64")); self.assertFalse(M.arch_ok(u("aarch64"), "x86_64"))
        self.assertTrue(M.arch_ok(u("any"), "aarch64")); self.assertTrue(M.arch_ok(u("any"), "x86_64"))

if __name__ == "__main__":
    unittest.main()
