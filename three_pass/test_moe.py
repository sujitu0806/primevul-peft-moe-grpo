import copy
import unittest

try:
    import torch
except ImportError as error:
    raise unittest.SkipTest("Torch is required for sparse adapter tests") from error

from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from three_pass.moe import (
    LoRAMoELayer,
    RoutingRecord,
    adapter_state_dict,
    collect_routing,
    inject_moe,
    load_adapter_state_dict,
    plan_rank_match,
    routing_aux_loss,
    routing_counts,
)


class TinyProjections(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.ModuleDict({"q_proj": nn.Linear(8, 8), "up_proj": nn.Linear(8, 24)})
        self.second = nn.ModuleDict({"q_proj": nn.Linear(8, 8), "up_proj": nn.Linear(8, 24)})

    def forward(self, value):
        projected = self.first["q_proj"](value) + self.second["q_proj"](value)
        return self.first["up_proj"](projected) + self.second["up_proj"](value)


class TestLoRAMoE(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)

    def test_sparse_forward_matches_reference(self):
        layer = LoRAMoELayer(nn.Linear(5, 7), rank=3, num_experts=4, top_k=2, dropout=0)
        inputs = torch.randn(2, 4, 5)
        torch.testing.assert_close(layer(inputs), layer.base(inputs))
        with torch.no_grad():
            layer.expert_b.normal_()
        with collect_routing() as observed:
            result = layer(inputs)
        self.assertEqual(len(observed), 1)
        logits, experts = layer.router(inputs).topk(2, dim=-1)
        weights = logits.softmax(-1)
        expected = layer.base(inputs).detach().clone()
        for batch in range(inputs.shape[0]):
            for position in range(inputs.shape[1]):
                for slot in range(weights.shape[-1]):
                    expert = int(experts[batch, position, slot])
                    hidden = F.linear(inputs[batch, position], layer.expert_a[expert])
                    expected[batch, position] += layer.scale * weights[batch, position, slot] * F.linear(
                        hidden, layer.expert_b[expert]
                    )
        torch.testing.assert_close(result, expected)
        self.assertTrue(torch.equal(observed[0].expert_ids, experts.flatten(0, 1)))

    def test_balance_and_dispatch_exclude_padding(self):
        logits = torch.tensor([[9.0, -9.0], [-9.0, 9.0]], requires_grad=True)
        chosen = torch.tensor([[0], [1]])
        records = [RoutingRecord("test", logits, chosen)]
        torch.testing.assert_close(routing_aux_loss(records), torch.ones(()))
        mask = torch.tensor([[1, 0]])
        loss = routing_aux_loss(records, mask)
        torch.testing.assert_close(loss, 2.0 * logits[0].softmax(-1)[0])
        self.assertEqual(routing_counts(records, mask)["test"].tolist(), [1, 0])
        self.assertEqual(routing_counts(records, torch.zeros_like(mask))["test"].tolist(), [0, 0])
        loss.backward()
        self.assertEqual(logits.grad[1].tolist(), [0.0, 0.0])
        with self.assertRaisesRegex(ValueError, "mask does not match"):
            routing_aux_loss(records, torch.ones(5))

    def test_non_reentrant_checkpoint_gradients_match_normal_forward(self):
        plain = LoRAMoELayer(nn.Linear(5, 7), rank=2, num_experts=4, top_k=2, dropout=0)
        with torch.no_grad():
            plain.expert_b.normal_()
        checked = copy.deepcopy(plain)
        hidden = torch.randn(2, 4, 5)
        mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1]])
        all_records = []
        for layer, use_checkpoint in ((plain, False), (checked, True)):
            with collect_routing() as records:
                result = checkpoint(layer, hidden, use_reentrant=False) if use_checkpoint else layer(hidden)
            all_records.append(records)
            loss = result.square().mean() + 0.03 * routing_aux_loss(records, mask)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
        for records in all_records:
            self.assertEqual(len(records), 1)
        for param in ("expert_a", "expert_b", "router.weight"):
            expected = plain.get_parameter(param).grad
            actual = checked.get_parameter(param).grad
            self.assertIsNotNone(actual)
            self.assertGreater(actual.abs().sum().item(), 0)
            torch.testing.assert_close(actual, expected)
        self.assertIsNone(plain.base.weight.grad)
        self.assertIsNone(checked.base.weight.grad)

    def test_rank_matching_and_reload_does_not_write_base(self):
        model = TinyProjections()
        initial = copy.deepcopy(model)
        targets = ("q_proj", "up_proj")
        plan = plan_rank_match(model, reference_rank=16, num_experts=8, target_modules=targets)
        self.assertEqual(set(plan["ranks"].values()), {1, 2})
        self.assertEqual(plan["moe_trainable"], plan["reference_trainable"])
        meta = inject_moe(model, rank=plan["ranks"], target_modules=targets, dropout=0)
        self.assertEqual(meta["moe_trainable"], plan["moe_trainable"])
        self.assertEqual(meta["router_parameters"], plan["router_parameters"])
        self.assertEqual(meta["num_projections"], 4)
        self.assertTrue(torch.equal(initial.first["q_proj"].weight, model.first["q_proj"].base.weight))
        for name, parameter in model.named_parameters():
            self.assertEqual(parameter.requires_grad, name.endswith(("expert_a", "expert_b", "router.weight")))
        with torch.no_grad():
            model.first["q_proj"].expert_b.normal_()
        features = torch.randn(3, 4, 8)
        expected = model(features)
        state = adapter_state_dict(model)
        self.assertEqual(len(state), 12)
        self.assertTrue(all(".base." not in key for key in state))
        inject_moe(initial, rank=plan["ranks"], target_modules=targets, dropout=0)
        broken = {**state, "second.up_proj.expert_b": torch.zeros(1)}
        before = adapter_state_dict(initial)
        with self.assertRaisesRegex(ValueError, "Invalid adapter tensor"):
            load_adapter_state_dict(initial, broken)
        for key, tensor in adapter_state_dict(initial).items():
            torch.testing.assert_close(tensor, before[key])
        load_adapter_state_dict(initial, state)
        torch.testing.assert_close(initial(features), expected)

    def test_float_adapter_with_bfloat_base(self):
        layer = LoRAMoELayer(nn.Linear(8, 8, dtype=torch.bfloat16), dropout=0)
        features = torch.randn(2, 3, 8).bfloat16()
        with collect_routing() as records:
            output = layer(features)
        self.assertEqual(output.dtype, torch.bfloat16)
        self.assertEqual(layer.expert_a.dtype, torch.float32)
        self.assertEqual(layer.router.weight.dtype, torch.float32)
        (output.float().square().mean() + routing_aux_loss(records)).backward()
        self.assertEqual(layer.router.weight.grad.dtype, torch.float32)

    def test_local_tiny_qwen_trains_with_gradient_checkpointing(self):
        try:
            from transformers import Qwen2Config, Qwen2ForCausalLM
        except ImportError:
            self.skipTest("Transformers' Qwen2 architecture is not available")
        config = Qwen2Config(
            vocab_size=40,
            hidden_size=16,
            intermediate_size=32,
            num_attention_heads=2,
            num_key_value_heads=1,
            num_hidden_layers=2,
            max_position_embeddings=32,
            use_cache=False,
        )
        model = Qwen2ForCausalLM(config)
        original = copy.deepcopy(model)
        original.eval()
        model.eval()
        ranks = plan_rank_match(model)
        inject_moe(model, rank=ranks["ranks"], dropout=0)
        mask = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0]])
        ids = torch.randint(config.vocab_size, (2, 6))
        labels = ids.masked_fill(~mask.bool(), -100)
        with torch.no_grad():
            torch.testing.assert_close(
                model(input_ids=ids, attention_mask=mask).logits,
                original(input_ids=ids, attention_mask=mask).logits,
            )
        model.train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
        optim = torch.optim.AdamW((parameter for parameter in model.parameters() if parameter.requires_grad), lr=0.01)
        baseline = adapter_state_dict(model)
        with collect_routing() as routes:
            outputs = model(input_ids=ids, attention_mask=mask, labels=labels)
        self.assertEqual(len(routes), 14)
        (outputs.loss + 0.01 * routing_aux_loss(routes, mask)).backward()
        optim.step()
        self.assertTrue(any(not torch.equal(value, baseline[key]) for key, value in adapter_state_dict(model).items()))
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                self.assertIsNone(parameter.grad)
                torch.testing.assert_close(parameter, original.get_parameter(name.replace(".base.", ".")))


if __name__ == "__main__":
    unittest.main()
