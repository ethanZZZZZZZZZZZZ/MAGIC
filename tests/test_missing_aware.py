"""Deterministic graph and numerical checks for missingness-aware KV experts.

From the repository root, run:
    python -m unittest discover -s tests -p test_missing_aware.py -v
"""
import unittest

import numpy as np
import torch

from magic.method.ma_model import MissingAwareMoEModel
from magic.method.ma_history import MissingAwareHistory
from magic.method.observations import Observations
from magic.objectives import object_balanced_ce
from magic.models.model import RanPACTokenMoEModel


POOL_NAMES = ("complete", "hsi_only", "lidar_only")


def weight_map(model):
    return {(layer, pool, expert): weight for layer, pool, expert, weight in model.expert_weights()}


def make_model(cls=MissingAwareMoEModel):
    return cls.from_local_backbone(
        seed=193, depth=4, in_chans=3, hsi_channels=2,
        expert_count=4, top_k=2, rank=3, base_full=False,
        zero_init_heads=False, routing="specific", classifier={"type": "linear"},
    )


class MissingAwareModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(910)
        torch.set_num_threads(1)
        self.model = make_model()
        self.model.expand_stage((0, 1), POOL_NAMES)
        self.model.eval()
        self.tokens = {name: torch.randn(1, 121, 192) for name in ("hsi", "lidar")}

    def test_each_view_backpropagates_only_to_its_pool(self):
        experts = weight_map(self.model)
        self.assertEqual(len(experts), 4 * 3 * 4)
        self.assertEqual(len({id(weight) for weight in experts.values()}), len(experts))
        for names, pools in [
            (("hsi", "lidar"), {"complete"}),
            (("hsi",), {"hsi_only"}),
            (("lidar",), {"lidar_only"}),
        ]:
            with self.subTest(names=names):
                inputs = {name: self.tokens[name] for name in names}
                out = self.model.forward_from_tokens(inputs, collect_inputs=True)
                self.assertEqual({key[1] for key in out["expert_inputs"]}, pools)
                for (layer, pool), u in out["expert_inputs"].items():
                    self.assertEqual(u.shape, (1, 122, 4, experts[layer, pool, 0].shape[1]))
                    self.assertFalse(u.requires_grad)
                margin = out["logits"][0, 0] - out["logits"][0, 1]
                grads = torch.autograd.grad(margin, tuple(experts.values()), allow_unused=True)
                participating = {key[1] for key, grad in zip(experts, grads)
                                 if grad is not None and grad.abs().sum().item() > 0}
                self.assertEqual(participating, pools)

    def test_full_object_trains_three_views_and_uses_one_at_inference(self):
        codes = np.arange(3)
        batch = Observations(codes, {k: v.expand(2, -1, -1) for k, v in self.tokens.items()})
        groups = batch.views(self.model, expand=True)
        self.assertEqual([groups[s][0].tolist() for s in POOL_NAMES], [[0], [0, 1], [0, 2]])
        experts = weight_map(self.model)
        loss = object_balanced_ce(groups, torch.tensor([0, 1, 0]))
        grads = torch.autograd.grad(loss, tuple(experts.values()), allow_unused=True)
        self.assertEqual({k[1] for k, g in zip(experts, grads) if g is not None and g.abs().sum()},
                         set(POOL_NAMES))
        natural = batch.views(self.model)
        self.assertEqual([natural[s][0].tolist() for s in POOL_NAMES], [[0], [1], [2]])
        reference = natural["complete"][1]["logits"].detach()
        with torch.no_grad():
            for (_, pool, _), weight in experts.items():
                if pool != "complete":
                    weight.add_(torch.randn_like(weight))
            got = self.model.forward_from_tokens(self.tokens)["logits"]
        torch.testing.assert_close(got, reference, atol=0, rtol=0)

    def test_observed_inputs_are_actual_routed_relu_features(self):
        # The reference expands the first HSI pool's ReLU(Ax) explicitly,
        # including the pool gate and fixed KV gain in the effective inputs.
        inp = {"hsi": self.tokens["hsi"]}
        net = self.model
        with torch.no_grad():
            out = net.forward_from_tokens(inp, collect_inputs=True)
            got = out["expert_inputs"][0, "hsi_only"]
            h = net.backbone.blocks[0].norm1(net._assemble(inp)[0])
            pool = net.columns[0].rows[0]["hsi_only"]
            fn = torch.nn.functional
            signatures = torch.stack([x.signature for x in pool.experts])
            logits = fn.normalize(h, dim=-1) @ fn.normalize(signatures, dim=-1).T
            probabilities = (logits / net.temperature).softmax(-1)
            top, ids = probabilities.topk(net.top_k, dim=-1)
            routing = torch.zeros_like(probabilities).scatter(-1, ids, top * (net.expert_count / net.top_k))
            gate = 2 * torch.sigmoid(fn.cosine_similarity(h, pool.signature[None, None, :], dim=-1)
                                     / net.temperature)
            for e, expert in enumerate(pool.experts):
                expected = (net.rho * gate * routing[..., e])[..., None] * (h @ expert.down.weight.T).relu()
                torch.testing.assert_close(got[:, :, e], expected, atol=1e-6, rtol=1e-5)
            self.assertFalse((got < 0).any().item())
            self.assertTrue((got > 0).any().item())

    def test_reference_initialization_and_three_view_gradients(self):
        reference = make_model(RanPACTokenMoEModel)
        torch.manual_seed(910)
        reference.expand_stage((0, 1), POOL_NAMES)
        reference.eval()
        ours = dict(self.model.named_parameters())
        theirs = dict(reference.named_parameters())
        self.assertEqual(set(ours), set(theirs))
        for n, w in ours.items():
            self.assertEqual(w.requires_grad, theirs[n].requires_grad, n)
            torch.testing.assert_close(w, theirs[n], atol=0, rtol=0)
            if n.endswith('.up.weight'):
                with torch.no_grad():
                    w.normal_(std=.02)
                    theirs[n].copy_(w)
        names = [n for n in ours if ours[n].requires_grad]
        for sensors in (('hsi','lidar'), ('hsi',), ('lidar',)):
            inputs = {k:self.tokens[k] for k in sensors}
            a = self.model.forward_from_tokens(inputs, collect_inputs=True)
            b = reference.forward_from_tokens(inputs)
            for key in ('features','logits'):
                torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
            grads = [torch.autograd.grad(out['logits'].sum(), [params[n] for n in names],
                                         allow_unused=True) for out,params in ((a,ours),(b,theirs))]
            for left, right in zip(*grads):
                torch.testing.assert_close(left, right, rtol=0, atol=0)

    def test_base_trains_a_then_freezes_it_and_restores_checkpoint(self):
        net = self.model
        experts = weight_map(net)
        downs = {n: p for n, p in net.named_parameters() if n.endswith(".down.weight")}
        self.assertEqual(len(downs), len(experts))
        for weight in downs.values():
            self.assertTrue(weight.requires_grad)
        starts = {n: p.detach().clone() for n, p in downs.items()}
        optimizer = torch.optim.SGD([p for p in net.parameters() if p.requires_grad], lr=0.03)
        for _ in range(2):  # B starts at zero, so A gets its first update in step two.
            optimizer.zero_grad(set_to_none=True)
            net.forward_from_tokens(self.tokens)["logits"][0, 0].backward()
            optimizer.step()
        self.assertTrue(any(p.detach().abs().max().item() > 0 for p in experts.values()))
        self.assertTrue(any(not torch.equal(p, starts[n]) for n, p in downs.items()))
        trained = {n: p.detach().clone() for n,p in downs.items()}
        net.freeze_interface()
        net.expand_stage((2,), POOL_NAMES)
        optimizer.zero_grad(set_to_none=True)
        net.forward_from_tokens(self.tokens)["logits"][0, 2].backward()
        optimizer.step()
        self.assertEqual({k: id(w) for k, w in experts.items()},
                         {k: id(w) for k, w in weight_map(net).items()})
        for n, p in downs.items():
            self.assertTrue(torch.equal(p, trained[n]))
            self.assertFalse(p.requires_grad)
        net.eval()
        restored = make_model()
        restored.load_compact_state_dict(net.compact_state_dict())
        restored.eval()
        for names in (("hsi", "lidar"), ("hsi",), ("lidar",)):
            inp = {key: self.tokens[key] for key in names}
            with torch.no_grad():
                expected = net.forward_from_tokens(inp)["logits"]
                result = restored.forward_from_tokens(inp)["logits"]
            self.assertEqual(result.shape, (1, 3))
            torch.testing.assert_close(result, expected, rtol=0, atol=0)


class MissingAwareHistoryTests(unittest.TestCase):
    """Compare the matrix penalty to an independently computed samplewise loss."""

    eps = 1e-5
    beta_f, beta_m, gamma = 0.7, 1.3, 2.0

    def setUp(self):
        torch.manual_seed(732)
        self.weights = [
            (layer, pool, expert, torch.nn.Parameter(torch.zeros(2, 2)))
            for layer in range(2) for pool in POOL_NAMES for expert in range(2)
        ]
        self.params = {(l, p, e): w for l, p, e, w in self.weights}
        self.history = self.make_history()
        self.history.begin_stage(self.weights, 0)
        self.observations = []

    def make_history(self, route='fused', gap_rule='relative_gradient'):
        return MissingAwareHistory(self.weights, beta_joint=self.beta_f,
                                   beta_modality=self.beta_m, gamma=self.gamma, eps=self.eps,
                                   view_routing=route, gap_rule=gap_rule)

    def make_view(self, state, labels, margins, n_tokens):
        # The strongest competitor is class 2, even when class 0 or 1 is correct.
        # Full gradients span the second layer, single HSI gradients span both.
        pools = POOL_NAMES if state == "complete" and self.history.view_routing == "fused" else (state,)
        basis = torch.tensor(0.0)
        for pool in pools:
            if state == "complete":
                coeff = (0.0, 5.0)
            elif state == "hsi_only":
                coeff = (6.0, 8.0)
            else:
                coeff = (1.0, 0.0)
            for layer, c in enumerate(coeff):
                basis = basis + c * self.params[layer, pool, 0][0, 0]
        labels = torch.as_tensor(labels)
        one_hot = torch.nn.functional.one_hot(labels, num_classes=3).float()
        logits = torch.tensor([0., 0., 1.]).expand(len(labels), 3)
        logits = logits + (torch.as_tensor(margins) + 1.0 + basis)[:, None] * one_hot
        inputs = {}
        for layer in range(2):
            for pool in pools:
                u = torch.randn(len(labels), n_tokens, 2, 2)
                u[:, 0::2, 0, :] = 0
                u[:, 1::2, 1, :] = 0
                inputs[layer, pool] = u
        return {"logits": logits, "expert_inputs": inputs}

    def explicit_penalty(self, anchor):
        # Evaluate each expert's actual response drift in output coordinates.
        # Each list element is one sample, with its own token count.
        joint, modality = [], []
        for layer, pool, expert, weight in self.weights:
            d = weight - anchor[layer, pool, expert]
            full, single, gap = [], [], []
            for view, inputs, gap_weight in self.observations:
                if (layer, pool) not in inputs:
                    continue
                response = inputs[layer, pool][:, expert] @ d.T
                mean_sq = response.square().sum(1).mean()
                if view == "complete":
                    full.append(mean_sq)
                else:
                    single.append(mean_sq)
                    gap.append(gap_weight * mean_sq)
            zero = weight.sum() * 0.
            if pool == "complete":
                joint.append(torch.stack(full).mean() if full else zero)
                continue
            present = [torch.stack(rows).mean() for rows in (full, single) if rows]
            base = torch.stack(present).mean() if present else zero
            extra = torch.stack(gap).mean() if gap else zero
            modality.append(base + self.gamma * extra)
        return 0.5 * (self.beta_f * torch.stack(joint).mean() +
                      self.beta_m * torch.stack(modality).mean())

    def remember(self, view, output, weights):
        for row, a in enumerate(weights):
            self.observations.append((view, {k: u[row] for k, u in output["expert_inputs"].items()}, a))

    def displace(self):
        anchor = {k: w.detach().clone() for k, w in self.params.items()}
        with torch.no_grad():
            for weight in self.params.values():
                weight.add_(torch.randn_like(weight))
        return anchor

    def check_penalty_and_gradient(self, anchor):
        computed = self.history.penalty(self.weights)
        expected = self.explicit_penalty(anchor)
        torch.testing.assert_close(computed.double(), expected.double(), atol=2e-5, rtol=1e-5)
        params = tuple(self.params.values())
        got = torch.autograd.grad(computed, params, allow_unused=True)
        want = torch.autograd.grad(expected, params)
        for w, actual, reference in zip(params, got, want):
            actual = torch.zeros_like(w) if actual is None else actual
            torch.testing.assert_close(actual, reference, atol=2e-5, rtol=1e-5)

    def test_paired_sensitivity_view_counts_gradient_and_resume(self):
        labels = torch.tensor([0, 1])
        views = {v: self.make_view(v, labels, [2., 0.] if v == "complete" else [1., 1.], 4)
                 for v in POOL_NAMES}
        acc = self.history.new_accumulator()
        self.history.collect_batch(acc, self.weights, labels, views)
        v_full, v_hsi = 5. / (2. + self.eps), 10. / (1. + self.eps)
        a = (v_hsi - v_full) / (v_full + v_hsi + self.eps)
        for view in POOL_NAMES:
            # Row 1 has a tied full margin. LiDAR alone is less sensitive.
            self.remember(view, views[view], [a, 0.] if view == "hsi_only" else [0., 0.])
        natural = self.make_view("hsi_only", [0], [1.0], 2)
        self.history.collect_batch(acc, self.weights, torch.tensor([0]), {"hsi_only": natural})
        self.remember("hsi_only", natural, [0.])
        report = self.history.commit(acc, 0)
        self.assertEqual(report["views"], {"complete": 2, "hsi_only": 3, "lidar_only": 2})
        self.assertEqual(report["paired_sensitivity"]["hsi_only"]["valid"], 1)
        self.assertEqual(report["paired_sensitivity"]["hsi_only"]["positive"], 1)
        self.assertEqual(report["paired_sensitivity"]["lidar_only"]["positive"], 0)
        self.history.begin_stage(self.weights, 1)
        self.assertEqual(float(self.history.penalty(self.weights)), 0.)
        start = self.displace()
        self.check_penalty_and_gradient(start)

        restored = self.make_history()
        restored.load_state_dict(self.history.state_dict())
        self.history = restored
        self.check_penalty_and_gradient(start)

        # Append a single unpaired LiDAR input in a later stage. All older
        # states keep their cumulative sums and counts, with B re-anchored.
        later = self.make_view("lidar_only", [0], [1.], 6)
        acc = self.history.new_accumulator()
        self.history.collect_batch(acc, self.weights, torch.tensor([0]), {"lidar_only": later})
        self.remember("lidar_only", later, [0.])
        self.history.commit(acc, 1)
        self.history.begin_stage(self.weights, 2)
        self.assertEqual(float(self.history.penalty(self.weights)), 0.)
        self.check_penalty_and_gradient(self.displace())

    def test_probability_margin_gap_and_object_weighted_penalty(self):
        self.history = self.make_history('exclusive', 'probability_margin')
        self.history.begin_stage(self.weights, 0)
        labels = torch.tensor([0, 1, 0])
        probs = {
            'complete': [[.85, .10, .05], [.15, .75, .10], [.20, .65, .15]],
            'hsi_only': [[.65, .30, .05], [.65, .25, .10], [.10, .80, .10]],
            'lidar_only': [[.9, .05, .05], [.15, .75, .10], [.30, .50, .20]],
        }
        expected = {'complete':[0.,0.,0.], 'hsi_only':[.20,.50,.125], 'lidar_only':[0.,0.,0.]}
        acc = self.history.new_accumulator()
        with torch.no_grad():
            outputs = {}
            for view in POOL_NAMES:
                out = self.make_view(view, labels, [1.]*3, 4)
                out['logits'] = torch.tensor(probs[view],dtype=torch.float64).log()
                outputs[view] = out
                self.remember(view,out,expected[view])
            self.history.collect_batch(acc, self.weights, labels, outputs)
            single = self.make_view('hsi_only', [0], [1.], 2)
            self.history.collect_batch(acc,self.weights,torch.tensor([0]),{'hsi_only':single})
            self.remember('hsi_only',single,[0.])
        report = self.history.commit(acc,0)
        diag = report['probability_margin_gap']['hsi_only']
        self.assertEqual((diag['paired'],diag['positive'],diag['positive_with_single_margin_nonpositive']), (3,3,2))
        self.assertAlmostEqual(diag['mean_a_all_objects'],sum(expected['hsi_only'])/4)
        self.assertEqual(report['views'],dict(complete=3,hsi_only=4,lidar_only=3))
        self.history.begin_stage(self.weights,1)
        self.check_penalty_and_gradient(self.displace())

    def test_pool_history_matches_weighted_sum_of_routed_responses(self):
        history = MissingAwareHistory(self.weights, view_routing='exclusive',
            gap_rule='probability_margin', response_scope='pool', gamma=1.,
            beta_joint=self.beta_f, beta_modality=self.beta_m)
        labels = torch.tensor([0, 0])
        history.begin_stage(self.weights, 0)
        acc = history.new_accumulator()
        views = {}
        for pool in POOL_NAMES:
            # Joint margin .8, single margin .2. Both experts are active.
            probs = [.9, .1] if pool == 'complete' else [.6, .4]
            views[pool] = dict(logits=torch.tensor(probs).log().repeat(2, 1),
                expert_inputs={(layer, pool): torch.randn(2, 3, 2, 2) for layer in range(2)})
        history.collect_batch(acc, self.weights, labels, views)
        natural = dict(logits=torch.zeros(1, 2),
            expert_inputs={(layer, 'hsi_only'): torch.randn(1, 2, 2, 2) for layer in range(2)})
        history.collect_batch(acc, self.weights, labels[:1], {'hsi_only': natural})
        history.commit(acc, 0)
        history.begin_stage(self.weights, 1)
        self.displace()

        def energy(inputs, layer, pool):
            u = inputs['expert_inputs'][layer, pool]
            responses = [u[:, :, e] @ self.params[layer, pool, e].T for e in range(2)]
            return sum(responses).square().sum(-1).mean(-1)

        terms = {pool: [] for pool in POOL_NAMES}
        for pool in POOL_NAMES:
            for layer in range(2):
                paired = energy(views[pool], layer, pool)
                values = paired * (1.0 if pool == 'complete' else 1.3)
                if pool == 'hsi_only':
                    values = torch.cat((values, energy(natural, layer, pool)))
                terms[pool].append(values.mean())
        joint = torch.stack(terms['complete']).mean()
        modal = torch.stack(terms['hsi_only'] + terms['lidar_only']).mean()
        expected = .5 * (self.beta_f * joint + self.beta_m * modal) / 2
        actual = history.penalty(self.weights)
        torch.testing.assert_close(actual, expected.double(), atol=2e-6, rtol=1e-6)
        params = tuple(self.params.values())
        for got, want in zip(torch.autograd.grad(actual, params), torch.autograd.grad(expected, params)):
            torch.testing.assert_close(got, want, atol=2e-6, rtol=1e-6)

        # Identical routed inputs with opposite B updates cancel within a pool.
        with torch.no_grad():
            for w in params:
                w.zero_()
            self.params[0, 'complete', 0].fill_(1.)
            self.params[0, 'complete', 1].fill_(-1.)
            group = history.groups[history.names[0, 'complete']]
            group.full.fill_(1.)
        self.assertEqual(float(history.penalty(self.weights)), 0.)

    def test_one_class_probability_margin_has_zero_gap(self):
        self.history = self.make_history('exclusive','probability_margin')
        self.history.begin_stage(self.weights,0)
        acc = self.history.new_accumulator()
        outputs = {v:self.make_view(v,[0],[1.],2) for v in POOL_NAMES}
        for out in outputs.values():
            out['logits'] = torch.ones(1,1)
        self.history.collect_batch(acc,self.weights,torch.tensor([0]),outputs)
        report = self.history.commit(acc,0)
        self.assertEqual(report['probability_margin_gap']['hsi_only']['sum_a'],0.)

    def test_no_complete_objects_full_weight_to_available_state(self):
        natural = self.make_view("hsi_only", [0], [1.], 4)
        acc = self.history.new_accumulator()
        self.history.collect_batch(acc, self.weights, torch.tensor([0]), {"hsi_only": natural})
        self.remember("hsi_only", natural, [0.])
        self.history.commit(acc, 0)
        self.history.begin_stage(self.weights, 1)
        self.check_penalty_and_gradient(self.displace())

    def test_exclusive_history_uses_only_executed_pools(self):
        self.history = self.make_history('exclusive')
        self.history.begin_stage(self.weights, 0)
        labels = torch.tensor([0, 1])
        views = {v: self.make_view(v, labels, [1., 0.], 4) for v in POOL_NAMES}
        acc = self.history.new_accumulator()
        self.history.collect_batch(acc, self.weights, labels, views)
        report = self.history.commit(acc, 0)
        self.remember("complete", views["complete"], [0., 0.])
        for pool, norm in (("hsi_only", 10.), ("lidar_only", 1.)):
            v = norm / (1. + self.eps)
            a = v / (v + self.eps)
            self.remember(pool, views[pool], [a, 0.])
            diag = report['paired_sensitivity'][pool]
            self.assertEqual((diag['valid'], diag['sum_full_v']), (1, 0.))
            self.assertAlmostEqual(diag['sum_a'], a)
            self.assertEqual(report['cumulative_counts']['l0_' + pool], [0, 2])
        self.history.begin_stage(self.weights, 1)
        self.check_penalty_and_gradient(self.displace())


if __name__ == "__main__":
    unittest.main()
