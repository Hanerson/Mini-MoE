"""Role B checks: MoE forward/backward contract, routing math and CV metrics.

All tensors are small synthetic CPU tensors; gradients are inspected after a
single backward pass and no parameter is ever updated.
"""
import csv
import importlib.util
import math
import statistics
import tempfile
import unittest
from pathlib import Path

import torch

from analyze_routing import (COUNT_COLS, SUMMARY_FIELDS, analyze, busiest_expert,
                             collect, expert_shares, load_validation_rows, routing_cv,
                             write_summary)
from moe import MoE

DIM = 16
HIDDEN = 32
EXPERTS = 4


class MoEForward(unittest.TestCase):
    def test_interface_and_count_conservation(self):
        torch.manual_seed(0)
        x = torch.randn(3, 5, DIM)
        for k in (1, 2):
            moe = MoE(dim=DIM, hidden=HIDDEN, num_experts=EXPERTS, top_k=k)
            out, aux, counts = moe(x)
            self.assertEqual(out.shape, x.shape)
            self.assertEqual(aux.shape, ())
            self.assertTrue(aux.requires_grad)
            self.assertEqual(counts.shape, (EXPERTS,))
            self.assertEqual(counts.dtype, torch.long)
            self.assertEqual(counts.device, x.device)
            self.assertEqual(int(counts.sum()), 3 * 5 * k)  # B*S*K
            self.assertTrue(torch.isfinite(out).all())
            self.assertTrue(torch.isfinite(aux))

    def test_rejects_bad_configuration(self):
        for bad_k in (0, 3):
            with self.assertRaises(ValueError):
                MoE(dim=DIM, hidden=HIDDEN, num_experts=EXPERTS, top_k=bad_k)
        moe = MoE(dim=DIM, hidden=HIDDEN, num_experts=EXPERTS, top_k=1)
        with self.assertRaises(ValueError):
            moe(torch.randn(2, 3, DIM + 1))

    @torch.no_grad()
    def test_grouped_matches_token_reference(self):
        """Grouped expert execution equals the per-token reference definition."""
        for k in (1, 2):
            torch.manual_seed(k)
            moe = MoE(DIM, HIDDEN, EXPERTS, k).double()
            x = torch.randn(3, 5, DIM, dtype=torch.float64) + 0.3  # asymmetric input
            flat = x.reshape(-1, DIM)
            probs = moe.router(flat).softmax(dim=-1)
            idx = probs.topk(k, dim=-1).indices

            ref = torch.zeros_like(flat)
            for t in range(flat.size(0)):
                for slot in range(k):
                    e = int(idx[t, slot])
                    # Raw softmax probability, never renormalised over the top-K.
                    ref[t] += probs[t, e] * moe.experts[e](flat[t:t + 1])[0]

            out, aux, counts = moe(x)
            torch.testing.assert_close(out.reshape(-1, DIM), ref, atol=1e-10, rtol=1e-10)

            expected_counts = torch.bincount(idx.reshape(-1), minlength=EXPERTS)
            self.assertTrue(torch.equal(counts, expected_counts))
            f = expected_counts.double() / (flat.size(0) * k)
            expected_aux = EXPERTS * (f * probs.mean(dim=0)).sum()
            torch.testing.assert_close(aux, expected_aux, atol=1e-10, rtol=1e-10)

    def test_top1_weights_are_raw_probabilities(self):
        torch.manual_seed(0)
        moe = MoE(DIM, HIDDEN, EXPERTS, 1)
        with torch.no_grad():
            moe.router.weight.zero_()  # uniform logits -> p = 1/4 for every expert
        x = torch.randn(2, 4, DIM)
        out, aux, counts = moe(x)
        chosen = int(counts.argmax())  # all tokens pick the same index on the tie
        self.assertEqual(int(counts[chosen]), 2 * 4)
        with torch.no_grad():
            expected = 0.25 * moe.experts[chosen](x.reshape(-1, DIM))
            torch.testing.assert_close(out.reshape(-1, DIM), expected)  # weight is p, not 1
        # f = [1,0,0,0], P = 1/4 for all experts -> L_bal = 4 * (1/4) = 1
        self.assertAlmostEqual(aux.item(), 1.0, places=6)

    def test_empty_experts_do_not_fail(self):
        torch.manual_seed(0)
        for k in (1, 2):
            moe = MoE(DIM, HIDDEN, EXPERTS, k)
            with torch.no_grad():
                moe.router.weight.zero_()
                moe.router.weight[1].fill_(1.0)
            x = torch.ones(2, 3, DIM)  # expert 1 always wins, the other three stay empty
            out, aux, counts = moe(x)
            self.assertEqual(int(counts[1]), 2 * 3)
            self.assertEqual(int(counts.sum()), 2 * 3 * k)
            if k == 1:
                self.assertEqual(counts.tolist(), [0, 6, 0, 0])
            self.assertTrue(torch.isfinite(out).all())
            self.assertTrue(torch.isfinite(aux))
            out.sum().backward()
            self.assertTrue(torch.isfinite(moe.router.weight.grad).all())
            for name, param in moe.experts.named_parameters():
                if param.grad is not None:
                    self.assertTrue(torch.isfinite(param.grad).all(), name)


class MoEGradients(unittest.TestCase):
    def test_top1_router_gradient_without_aux(self):
        """With alpha = 0 the router still learns from the raw softmax weights."""
        torch.manual_seed(42)
        moe = MoE(DIM, HIDDEN, EXPERTS, 1)
        offset = torch.linspace(-1.0, 2.0, 4 * 6).reshape(4, 6, 1)
        x = torch.randn(4, 6, DIM) + offset  # asymmetric random input
        out, _, _ = moe(x)
        loss = out.pow(2).mean()  # main loss only, auxiliary term switched off
        loss.backward()

        grad = moe.router.weight.grad
        self.assertIsNotNone(grad)
        self.assertTrue(torch.isfinite(grad).all())
        row_norms = grad.norm(dim=1)
        self.assertTrue((row_norms > 0).all(), row_norms)  # every expert's row learns
        expert_has_grad = any(p.grad is not None and p.grad.abs().sum() > 0
                              for p in moe.experts.parameters())
        self.assertTrue(expert_has_grad)

    def test_aux_gradient_flows_through_probs_only(self):
        """d L_bal / d logits uses P_i (softmax probs) and treats f_i as constant."""
        for k in (1, 2):
            torch.manual_seed(7)
            moe = MoE(DIM, HIDDEN, EXPERTS, k)
            x = torch.randn(3, 5, DIM)
            _, aux, counts = moe(x)
            aux.backward()

            flat = x.reshape(-1, DIM)
            with torch.no_grad():
                probs = moe.router(flat).softmax(dim=-1)
                f = counts.to(probs.dtype) / (flat.size(0) * k)
                # aux = (E/T) * sum_t sum_i f_i p[t,i]
                # d aux / d logit[t,j] = (E/T) * p[t,j] * (f_j - sum_i f_i p[t,i])
                c = (probs * f).sum(dim=-1, keepdim=True)
                dlogits = (EXPERTS / flat.size(0)) * probs * (f - c)
                expected_grad = dlogits.T @ flat
            torch.testing.assert_close(moe.router.weight.grad, expected_grad,
                                       atol=1e-6, rtol=1e-5)
            for name, param in moe.experts.named_parameters():
                self.assertIsNone(param.grad, name)  # aux does not depend on experts

    def test_aux_is_not_scaled_by_alpha(self):
        torch.manual_seed(3)
        moe = MoE(DIM, HIDDEN, EXPERTS, 1)
        x = torch.randn(2, 4, DIM)
        _, aux, counts = moe(x)
        with torch.no_grad():
            flat = x.reshape(-1, DIM)
            probs = moe.router(flat).softmax(dim=-1)
            f = counts.to(probs.dtype) / flat.size(0)
            expected = EXPERTS * (f * probs.mean(dim=0)).sum()
        torch.testing.assert_close(aux, expected)


class RoutingMetrics(unittest.TestCase):
    def test_cv_uniform_four_experts_is_zero(self):
        self.assertEqual(routing_cv([[10, 10, 10, 10]] * 4), 0.0)

    def test_cv_single_expert_is_sqrt3(self):
        self.assertAlmostEqual(routing_cv([[4, 0, 0, 0]] * 4), math.sqrt(3), places=12)
        self.assertAlmostEqual(routing_cv([7, 0, 0, 0]), math.sqrt(3), places=12)

    def test_cv_is_averaged_over_layers_not_pooled(self):
        exclusive = [[80, 0, 0, 0], [0, 80, 0, 0], [0, 0, 80, 0], [0, 0, 0, 80]]
        self.assertAlmostEqual(routing_cv(exclusive), math.sqrt(3), places=12)
        # Pooling layers 0 and 1 would give [80, 80, 0, 0] with CV = 1, not sqrt(3).
        self.assertAlmostEqual(routing_cv([[80, 80, 0, 0]]), 1.0, places=12)

        mixed = [[100, 0, 0, 0], [25, 25, 25, 25], [10, 12, 14, 16], [1, 3, 1, 3]]
        reference = statistics.fmean(
            statistics.pstdev(row) / statistics.fmean(row) for row in mixed)
        self.assertAlmostEqual(routing_cv(mixed), reference, places=12)

    def test_shares_and_busiest(self):
        counts = [[40, 30, 20, 10], [10, 10, 10, 10], [0, 0, 0, 8], [25, 25, 25, 25]]
        shares = expert_shares(counts)
        for row in shares:
            self.assertAlmostEqual(sum(row), 1.0, places=12)
        for got, want in zip(shares[0], [0.4, 0.3, 0.2, 0.1]):
            self.assertAlmostEqual(got, want, places=12)
        self.assertEqual(shares[2], [0.0, 0.0, 0.0, 1.0])
        self.assertEqual(busiest_expert(counts), (2, 3, 1.0))
        self.assertAlmostEqual(busiest_expert([[90, 60, 30, 20]] * 4)[2], 0.45)


def _row(step, split, counts=None):
    row = {"step": step, "split": split, "ce": "1.0", "aux": "0.0", "ppl": "2.7",
           "tokens_per_s": "", "peak_mb": ""}
    if counts is not None:
        for l in range(4):
            for e in range(4):
                row[f"count_l{l}_e{e}"] = counts[l][e]
    return row


def _write_metrics(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["step", "split", "ce", "aux", "ppl", "tokens_per_s", "peak_mb"] + COUNT_COLS
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in columns})


class RoutingAnalysis(unittest.TestCase):
    def _make_runs(self, root):
        uniform = [[25, 25, 25, 25] for _ in range(4)]
        e1_early = [[50, 50, 0, 0], [25, 25, 25, 25], [25, 25, 25, 25], [25, 25, 25, 25]]
        e1_final = [[100, 0, 0, 0]] + uniform[1:]
        # E0 is Dense: routing count fields stay blank and must be ignored.
        _write_metrics(root / "E0" / "seed42" / "metrics.csv",
                       [_row(200, "train"), _row(200, "validation")])
        # E1 rows are intentionally unsorted; training rows must not be used.
        _write_metrics(root / "E1" / "seed42" / "metrics.csv",
                       [_row(400, "validation", e1_final),
                        _row(200, "train", [[1, 2, 3, 4]] * 4),
                        _row(200, "validation", e1_early)])
        _write_metrics(root / "E2" / "seed42" / "metrics.csv",
                       [_row(400, "validation", uniform), _row(200, "validation", uniform)])
        _write_metrics(root / "E3" / "seed42" / "metrics.csv",
                       [_row(400, "validation", [[80, 80, 40, 40]] * 4)])

    def test_collect_uses_validation_counts_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_runs(root)
            summary, heatmaps, curves = collect(root)
            keys = {(s["experiment"], s["seed"]) for s in summary}
            self.assertEqual(keys, {("E1", "seed42"), ("E2", "seed42"), ("E3", "seed42")})
            self.assertEqual(set(heatmaps), keys)

            steps, cvs = curves[("E1", "seed42")]
            self.assertEqual(steps, [200, 400])
            self.assertAlmostEqual(cvs[0], 0.25, places=12)            # layer0 CV=1, rest 0
            self.assertAlmostEqual(cvs[1], math.sqrt(3) / 4, places=12)

            e1 = next(s for s in summary if s["experiment"] == "E1")
            self.assertEqual((e1["step"], e1["busiest_layer"], e1["busiest_expert"]), (400, 0, 0))
            self.assertAlmostEqual(e1["busiest_share"], 1.0, places=12)
            self.assertAlmostEqual(e1["share_l1_e0"], 0.25, places=12)
            self.assertAlmostEqual(e1["cv_mean"], math.sqrt(3) / 4, places=12)
            self.assertEqual(heatmaps[("E1", "seed42")][0], [1.0, 0.0, 0.0, 0.0])

            e3 = next(s for s in summary if s["experiment"] == "E3")
            expected_e3 = statistics.pstdev([80, 80, 40, 40]) / statistics.fmean([80, 80, 40, 40])
            self.assertAlmostEqual(e3["cv_mean"], expected_e3, places=12)
            self.assertAlmostEqual(e3["share_l0_e0"], 1 / 3, places=12)

            e2 = next(s for s in summary if s["experiment"] == "E2")
            self.assertEqual(e2["cv_mean"], 0.0)
            self.assertEqual(e2["busiest_share"], 0.25)

    def test_write_summary_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_runs(root / "runs")
            summary, _, _ = collect(root / "runs")
            path = root / "figures" / "routing_summary.csv"
            write_summary(summary, path)
            with open(path, newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 3)
            self.assertEqual(list(rows[0]), SUMMARY_FIELDS)
            e1 = next(r for r in rows if r["experiment"] == "E1")
            self.assertAlmostEqual(float(e1["cv_mean"]), math.sqrt(3) / 4, places=6)
            self.assertEqual(e1["busiest_layer"], "0")

    def test_incomplete_counts_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "metrics.csv"
            row = _row(200, "validation", [[25, 25, 25, 25]] * 4)
            row["count_l3_e3"] = ""
            _write_metrics(path, [row])
            with self.assertRaises(ValueError):
                load_validation_rows(path)

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "matplotlib not installed")
    def test_analyze_writes_figures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_runs(root / "runs")
            analyze(root / "runs", root / "figures")
            for name in ("routing_heatmap.png", "routing_cv.png", "routing_summary.csv"):
                path = root / "figures" / name
                self.assertTrue(path.is_file(), name)
                self.assertGreater(path.stat().st_size, 0, name)


if __name__ == "__main__":
    unittest.main()
