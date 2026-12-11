import sys
from pathlib import Path
import unittest

PPL_DIR = Path(__file__).resolve().parents[1] / "experiments" / "ppl_ablation"
if str(PPL_DIR) not in sys.path:
    sys.path.insert(0, str(PPL_DIR))

from cover.ood_ppl import OODPerplexityGate  # noqa: E402
from run_sim_ppl_ablation import make_gate_and_policy  # noqa: E402


class OODPPLBudgetTest(unittest.TestCase):
    def test_constant_rate_unified_pool_caps_queries_and_keeps_history(self):
        for horizon in (65, 75, 85, 100):
            gate, is_capped, hist_cap = make_gate_and_policy("ood_ppl_fused_dyn_budget", horizon, 20, 4.0, 1.65)
            self.assertFalse(is_capped)
            self.assertEqual(hist_cap, 20)
            self.assertTrue(gate.use_ood)
            self.assertTrue(gate.use_relevance_gate)
            self.assertTrue(gate.fuse_head)
            self.assertTrue(gate.dynamic_tau)
            self.assertAlmostEqual(gate.target_rate, 20.0 / float(horizon))

            queries = live_q = hist_q = 0
            q_eps = []
            for ep in range(1, horizon + 1):
                eff_margin = 0.25 if ep <= 12 else 0.45
                want = eff_margin < gate.theta
                can_live = queries < 20
                can_hist = queries < hist_cap
                if can_live and want:
                    queries += 1
                    live_q += 1
                    q_eps.append(ep)
                    dq = True
                elif (ep - 1) % 8 == 0 and ep > 1 and can_hist and not want:
                    queries += 1
                    hist_q += 1
                    q_eps.append(ep)
                    dq = True
                else:
                    dq = False
                gate.observe_step(dq)

            self.assertLessEqual(queries, 20)
            self.assertGreaterEqual(hist_q, 1)
            self.assertGreater(live_q, 0)
            self.assertGreaterEqual(q_eps[-1], int(0.75 * horizon))


if __name__ == "__main__":
    unittest.main()
