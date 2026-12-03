import copy
import unittest
from unittest.mock import patch

try:
    import torch
except ImportError as error:
    raise unittest.SkipTest("Torch is required for fast adapter tests") from error

from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from three_pass.moe import (LoRAMoELayer, adapter_state_dict, collect_routing, inject_moe,
                      load_adapter_state_dict, plan_rank_match, routing_aux_loss, routing_counts)
from three_pass.moe_fast import FastLoRAMoELayer, inject_fast_moe


class TinyProjections(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = nn.ModuleDict({"q_proj": nn.Linear(8, 8), "down_proj": nn.Linear(8, 6)})
        self.head = nn.Linear(6, 2)

    def forward(self, value):
        return self.head(self.block["down_proj"](self.block["q_proj"](value)))


class FastLoRAMoETests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(314)

    def pair(self, *, dtype=torch.float32, device="cpu", dropout=0.0):
        base = nn.Linear(8, 12, dtype=dtype, device=device)
        ref = LoRAMoELayer(base, rank=2, num_experts=8, top_k=2, alpha=3.0, dropout=dropout)
        with torch.no_grad():
            ref.expert_b.normal_(std=0.2)
        fast = FastLoRAMoELayer(copy.deepcopy(base), rank=2, num_experts=8, top_k=2, alpha=3.0,
                               dropout=dropout)
        fast.load_state_dict(ref.state_dict())
        return ref, fast

    def test_matches_reference_with_dropout_routing_and_backward(self):
        ref, fast = self.pair(dropout=0.2)
        hidden = torch.randn(2, 5, 8)
        padded = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]])
        reference, candidate = (hidden.clone().requires_grad_() for _ in range(2))
        routes_for_each = []
        outputs = []
        for layer, value in ((ref, reference), (fast, candidate)):
            # The dropout mask belongs to the input token, not to each expert.
            torch.manual_seed(21)
            with collect_routing() as routes:
                result = layer(value)
            outputs.append(result)
            routes_for_each.append(routes)
            (result.square().mean() + 0.05 * routing_aux_loss(routes, padded)).backward()
            self.assertIsNone(layer.base.weight.grad)
        torch.testing.assert_close(*outputs, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(reference.grad, candidate.grad, atol=1e-6, rtol=1e-5)
        old_routes, new_routes = routes_for_each
        self.assertEqual(len(old_routes), 1)
        self.assertEqual(len(new_routes), 1)
        self.assertTrue(torch.equal(old_routes[0].expert_ids, new_routes[0].expert_ids))
        self.assertTrue(torch.equal(routing_counts(old_routes, padded)["projection"],
                                    routing_counts(new_routes, padded)["projection"]))
        for name in ("expert_a", "expert_b", "router.weight"):
            torch.testing.assert_close(ref.get_parameter(name).grad, fast.get_parameter(name).grad,
                                       atol=1e-6, rtol=1e-5)

    def test_only_two_compact_residual_projections_and_no_host_count_transfer(self):
        _, fast = self.pair()
        hidden = torch.randn(2, 7, fast.in_features)
        sizes = []
        original_linear = F.linear

        def counted_linear(input_, weight, *args, **kwargs):
            sizes.append((input_.shape, weight.shape))
            return original_linear(input_, weight, *args, **kwargs)

        def no_transfer(*args, **kwargs):
            raise AssertionError("The fast routing path must not copy selection counts to the host")

        with patch.object(F, "linear", side_effect=counted_linear), \
                patch.object(torch.Tensor, "tolist", new=no_transfer), \
                patch.object(torch.Tensor, "item", new=no_transfer):
            self.assertEqual(fast(hidden).shape, (2, 7, fast.out_features))
        self.assertEqual(len(sizes), 4)  # base, router, compact A, compact B
        compact = fast.num_experts * fast.rank
        self.assertEqual(sizes[-2], (torch.Size([14, fast.in_features]), torch.Size([compact, fast.in_features])))
        self.assertEqual(sizes[-1], (torch.Size([14, compact]), torch.Size([fast.out_features, compact])))

    def test_half_precision_and_checkpoint_backward(self):
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                ref, fast = self.pair(dtype=dtype)
                hidden = torch.randn(2, 4, 8).to(dtype)
                with collect_routing() as routes:
                    out = checkpoint(fast, hidden, use_reentrant=False)
                self.assertEqual(len(routes), 1)
                self.assertEqual(out.dtype, dtype)
                torch.testing.assert_close(out, ref(hidden), atol=0.025, rtol=0.025)
                (out.float().square().mean() + routing_aux_loss(routes)).backward()
                for name in ("expert_a", "expert_b", "router.weight"):
                    parameter = fast.get_parameter(name)
                    self.assertEqual(parameter.dtype, torch.float32)
                    self.assertTrue(torch.isfinite(parameter.grad).all())
                    self.assertGreater(parameter.grad.abs().sum().item(), 0)

    def test_inactive_overflowing_half_precision_latent_cannot_contaminate_output(self):
        ref, fast = self.pair(dtype=torch.float16)
        with torch.no_grad():
            ref.router.weight.zero_()
            ref.router.weight[0].fill_(0.05)
            ref.router.weight[1].fill_(0.04)
            ref.expert_a[-1].fill_(65000)
            fast.load_state_dict(ref.state_dict())
            hidden = torch.full((2, 4, 8), 2.5, dtype=torch.float16)
            self.assertTrue(torch.isinf(F.linear(hidden, ref.expert_a[-1].half())).all())
            out = fast(hidden)
            self.assertTrue(torch.isfinite(out).all())
            torch.testing.assert_close(out, ref(hidden), atol=0.01, rtol=0.01)

    def test_parameter_layout_rank_plan_and_strict_reload(self):
        ref = TinyProjections().eval()
        candidate = copy.deepcopy(ref)
        options = {"target_modules": ("q_proj", "down_proj")}
        ranks = plan_rank_match(ref, **options)["ranks"]
        expected = inject_moe(ref, rank=ranks, **options)
        observed = inject_fast_moe(candidate, rank=ranks, **options)
        self.assertEqual(expected, observed)
        self.assertIsInstance(candidate.block["q_proj"], FastLoRAMoELayer)
        self.assertFalse(candidate.block["q_proj"].training)
        self.assertFalse(candidate.head.weight.requires_grad)
        for layer in ref.block.values():
            with torch.no_grad():
                layer.expert_b.normal_()
        state = adapter_state_dict(ref)
        self.assertEqual(set(state), set(adapter_state_dict(candidate)))
        load_adapter_state_dict(candidate, state)
        features = torch.randn(3, 4, 8)
        torch.testing.assert_close(ref(features), candidate(features), atol=1e-6, rtol=1e-4)
        for key, value in adapter_state_dict(candidate).items():
            self.assertTrue(torch.equal(state[key], value))
        with self.assertRaisesRegex(ValueError, "Invalid adapter tensor"):
            load_adapter_state_dict(candidate, {**state, "block.q_proj.expert_a": torch.zeros(1)})
        with self.assertRaisesRegex(ValueError, "module names"):
            inject_fast_moe(TinyProjections(), rank={"wrong": 1}, **options)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA device not available")
    def test_cuda_amp_stays_finite_and_matches_original(self):
        ref, fast = self.pair(dtype=torch.float16, device="cuda")
        features = torch.randn(3, 16, 8, device="cuda", dtype=torch.float16)
        with torch.autocast("cuda", dtype=torch.float16), collect_routing() as routes:
            actual, expected = fast(features), ref(features)
            loss = actual.float().square().mean() + 0.01 * routing_aux_loss(routes[:1])
        torch.testing.assert_close(actual, expected, atol=0.015, rtol=0.015)
        loss.backward()
        self.assertTrue(all(torch.isfinite(param.grad).all()
                            for param in fast.parameters() if param.requires_grad))


if __name__ == "__main__":
    unittest.main()
