"""CPU-only synthetic and training-input checks; no training run or development scoring."""
import copy
import json
import unittest
import numpy as np
import torch
from mechanism import C, D, R, HERE, ARMS, KEYS, MechanismHOKR, HOKRHier, cases, active_parameters
from analyze import average_seeds, validated


STATS = {"mean": [0.] * 10, "std": [1.] * 10}
LATENT = {"mean": [0.] * 24, "std": [1.] * 24}


def model(mode="full", seed=19):
    torch.manual_seed(seed)
    return MechanismHOKR(mode, STATS, LATENT)


def inputs(n=2, h=16, w=16):
    gen = torch.Generator().manual_seed(73)
    rnd = lambda c: torch.randn(n, c, h, w, generator=gen) * .1
    return [rnd(10), rnd(2), rnd(1), rnd(1) > 0, rnd(1), rnd(24),
            rnd(9), rnd(1), rnd(1)]


class Checks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_exact_initialization_all_seeds(self):
        for seed in C.SEEDS:
            torch.manual_seed(seed)
            ref = HOKRHier("cams_hidden", STATS, LATENT).state_dict()
            for arm in ("full",) + ARMS:
                state = model(arm, seed).state_dict()
                self.assertEqual(set(ref), set(state))
                self.assertTrue(all(torch.equal(ref[k], state[k]) for k in ref))

    def test_full_replay_nonzero_head(self):
        m = model()
        torch.nn.init.normal_(m.head.weight, std=.01)
        ref = HOKRHier("cams_hidden", STATS, LATENT)
        ref.load_state_dict(m.state_dict())
        x = inputs()
        self.assertTrue(torch.equal(m(*x), ref(*x)))

    def test_m1_only_score_changed(self):
        a, b = model(), model("no_reliability")
        x = inputs()
        pa, sa, la = a.analyse(x[6], x[7], x[4], x[3])
        pb, sb, lb = b.analyse(x[6], x[7], x[4], x[3])
        self.assertTrue(torch.equal(pa, pb) and torch.equal(la, lb))
        self.assertGreater(float(sa.detach().max()), 0)
        self.assertEqual(float(sb.abs().max()), 0)

    def test_m2_bypasses_solver(self):
        m, x = model("prior_only"), inputs()
        m.kernel.forward = lambda *args: self.fail("solver kernel must not execute")
        p, s, _ = m.analyse(x[6], x[7], x[4], x[3])
        self.assertTrue(torch.equal(p, x[7]))
        self.assertEqual(float(s.abs().max()), 0)
        self.assertLess(active_parameters(m), sum(p.numel() for p in m.parameters()))

    def test_zero_head_and_observation_copy(self):
        x = inputs()
        for arm in ("full",) + ARMS:
            m = model(arm)
            self.assertTrue(torch.equal(m(*x), torch.where(x[3], x[4], x[2])))
            torch.nn.init.normal_(m.head.weight, std=.01)
            self.assertTrue(torch.equal(m(*x)[x[3]], x[4][x[3]]))

    def test_hidden_values_do_not_enter_analysis(self):
        x = inputs()
        y = [z.clone() for z in x]
        y[4][~y[3]] += 10
        for arm in ("full",) + ARMS:
            m = model(arm)
            torch.nn.init.normal_(m.head.weight, std=.01)
            self.assertTrue(torch.allclose(m(*x), m(*y), atol=1e-6, rtol=1e-6))

    def test_batch_independence_and_singleton(self):
        x = inputs()
        for arm in ("full",) + ARMS:
            m = model(arm)
            torch.nn.init.normal_(m.head.weight, std=.01)
            together = m(*x)
            apart = torch.cat([m(*(z[i:i+1] for z in x)) for i in range(2)])
            self.assertTrue(torch.allclose(together, apart, atol=1e-6, rtol=1e-6))

    def test_empty_visible_finite(self):
        x = inputs()
        x[3].fill_(False)
        for arm in ("full",) + ARMS:
            m = model(arm)
            torch.nn.init.normal_(m.head.weight, std=.01)
            self.assertTrue(torch.isfinite(m(*x)).all())

    def test_backprop(self):
        for arm in ARMS:
            m, x = model(arm), inputs()
            torch.nn.init.normal_(m.head.weight, std=.01)
            (m(*x)[~x[3]] - .2).abs().mean().backward()
            self.assertIsNotNone(m.head.weight.grad)
            for p in m.parameters():
                if p.grad is not None:
                    self.assertTrue(torch.isfinite(p.grad).all())
            self.assertEqual(m.kernel[0].weight.grad is None, arm == "prior_only")

    def test_real_training_inputs_three_seeds(self):
        for seed in C.SEEDS:
            manifest, ds = cases(seed, "train")
            # Training input only; never loads a development prediction/score.
            case = ds[0]
            m = MechanismHOKR("no_reliability", manifest["statistics"], manifest["latent_statistics"])
            x = [case[k].unsqueeze(0) for k in KEYS]
            with torch.no_grad():
                self.assertTrue(torch.isfinite(m(*x)).all())

    def test_report_pairing_and_missing_cell_rejection(self):
        # Read identity metadata only, use synthetic errors. Arbitrary calendar
        # dates can be protected, so do not disable the real guard in tests.
        metadata = json.loads((C.seed_cache(0) / "manifest.json").read_text())
        groups = {}
        for r in metadata["records"]:
            if r["split"] == "dev":
                groups.setdefault((r["region"], r["date"][5:7]), r)
        rows = [{"region": r["region"], "date": r["date"], "donor": r["donor"],
                 "mae": .1, "n_hidden": 50} for r in groups.values()]
        avg = average_seeds([copy.deepcopy(rows) for _ in range(3)])
        self.assertAlmostEqual(D.macro(avg), .1)
        with self.assertRaises(RuntimeError):
            validated(rows[:-1])
        with self.assertRaises(RuntimeError):
            validated(rows + rows[:1])
        with self.assertRaises(RuntimeError):
            average_seeds([rows, rows])
        b = copy.deepcopy(rows)
        b[0]["n_hidden"] = 49
        with self.assertRaises(RuntimeError):
            average_seeds([rows, rows, b])
        # Exercise the exact report machinery on synthetic errors, not scores.
        control = copy.deepcopy(avg)
        for i, row in enumerate(control):
            row["mae"] += .001 + .0001 * (i % 3)
        daily, point = R.daily_contributions(avg, control)
        self.assertAlmostEqual(daily.mean(), D.macro(control) - D.macro(avg))
        entries = [R.block_bootstrap(daily, point, block, 4000) for block in (7, 28)]
        for entry in R.holm(entries):
            self.assertTrue(np.isfinite(entry["point_absolute_improvement"]))
            self.assertLessEqual(entry["ci95"][0], entry["ci95"][1])
            self.assertGreaterEqual(entry["holm_adjusted_p"], entry["p_two_sided"])


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Checks)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    C.write(HERE / "SELFTEST.json", {"tests": result.testsRun,
                                   "failures": len(result.failures), "errors": len(result.errors),
                                   "passed": result.wasSuccessful(), "device": "cpu",
                                   "formal_training": False, "development_scoring": False})
    raise SystemExit(0 if result.wasSuccessful() else 1)
