"""Execute the pinned author's actual source, without its Gym/torchmetrics imports.

Sources default to the bundled pinned files; RPEX_REFERENCE_ROOT optionally
points to a git checkout and reads the pinned git object instead.
Only unused LogCoshError construction is stubbed; the update/action code and
network definitions below are extracted unchanged from the pinned git object.
"""
import ast
import copy
import math
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
import torch
from torch import nn
import torch.distributions as td
from torch.optim.lr_scheduler import CosineAnnealingLR

from algorithms.iql import RIQL, RPEX, SOURCE_COMMIT, resolved_config


def reference_namespace():
    root = Path(os.environ.get("RPEX_REFERENCE_ROOT", Path(__file__).resolve().parents[1] / "reference" / "rpex"))
    ns = dict(torch=torch, nn=nn, td=td, copy=copy, math=math, np=np,
              DEFAULT_DEVICE=torch.device("cpu"), CosineAnnealingLR=CosineAnnealingLR,
              LogCoshError=nn.Identity, EXP_ADV_MAX=100., LOG_STD_MIN=-5., LOG_STD_MAX=2.)

    def extract(path, names):
        source = (subprocess.check_output(["git", "-C", str(root), "show", f"{SOURCE_COMMIT}:{path}"], text=True)
                  if (root / '.git').exists() else (root / path).read_text())
        tree = ast.parse(source)
        body = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
        if {node.name for node in body} != set(names):
            raise AssertionError(f"missing upstream definitions: {path}")
        exec(compile(ast.Module(body=body, type_ignores=[]), path, "exec"), ns)

    extract("pex/utils/util.py", ("Squeeze", "mlp", "get_mode", "epsilon_greedy_sample", "update_exponential_moving_average", "extract_sub_dict"))
    extract("pex/networks/policy.py", ("GaussianPolicy", "DiagMultivariateNormal", "weights_init_"))
    extract("pex/networks/value_functions.py", ("VectorizedLinear", "VectorizedQ", "ValueNetwork"))
    extract("pex/algorithms/riql.py", ("huber_loss", "expectile_loss", "RIQL"))
    extract("pex/algorithms/riql_online.py", ("RIQL_online",))
    extract("pex/algorithms/rpex.py", ("RPEX",))
    return ns


class IQLReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.ref = reference_namespace()

    def make(self, cls=RIQL):
        torch.manual_seed(7)
        return cls(4, 2, dict(hidden_dim=16, hidden_layers=2, offline_steps=7,
                             num_critics=3, sigma=.5, quantile=.25, seed=17), "cpu")

    def upstream(self, ours, rpex=False):
        ref = self.ref
        actor = ref["GaussianPolicy"](4, 2, hidden_dim=16, n_hidden=2)
        critic = ref["VectorizedQ"](4, 2, hidden_dim=16, n_hidden=2, num_critics=3)
        value = ref["ValueNetwork"](4, hidden_dim=16, n_hidden=2)
        actor.load_state_dict(ours.actor.state_dict())
        critic.load_state_dict(ours.critic.state_dict())
        value.load_state_dict(ours.value.state_dict())
        kw = dict(critic=critic, vf=value, policy=actor, online_policy=actor,
                  optimizer_ctor=lambda p: torch.optim.Adam(p, lr=3e-4),
                  tau=.7, beta=3., sigma=.5, quantile=.25, discount=.99, target_update_rate=.005)
        if rpex:
            obj = ref["RPEX"](**kw, ckpt_path=None, inv_temperature=3., kappa=.1)
            obj.policy_offline.load_state_dict(ours.offline_actor.state_dict())
        else:
            obj = ref["RIQL"](**kw, max_steps=7, use_lr_scheduler=ours.phase == "offline")
        obj.target_critic.load_state_dict(ours.target_critic.state_dict())
        return obj

    def batch(self):
        generator = torch.Generator().manual_seed(131)
        return {"observations": torch.randn(11, 4, generator=generator),
                "actions": torch.randn(11, 2, generator=generator),
                "next_observations": torch.randn(11, 4, generator=generator),
                # Exercise Huber's two regions, target clipping and terminal masks.
                "rewards": torch.tensor([-300., -2., 0., 2., 20., 3000., 1., 4., -5., 6., 7.])[:, None],
                "terminals": torch.tensor([0., 1., 0., 0., 1., 0., 1., 0., 0., 1., 0.])[:, None]}

    def assert_modules(self, left, right):
        for p, q in zip(left.parameters(), right.parameters()):
            torch.testing.assert_close(p, q, atol=2e-6, rtol=2e-5)
            if p.grad is not None or q.grad is not None:
                self.assertIsNotNone(p.grad)
                self.assertIsNotNone(q.grad)
                torch.testing.assert_close(p.grad, q.grad, atol=2e-5, rtol=2e-5)

    def test_riql_update_and_gradients_match_pinned_source(self):
        ours = self.make()
        upstream = self.upstream(ours)
        batch = self.batch()
        for _ in range(3):
            values = ours.update(batch)
            self.assertTrue(all(np.isfinite(x) for x in values.values()))
            upstream.update(batch["observations"], batch["actions"], batch["next_observations"],
                            batch["rewards"].flatten(), batch["terminals"].flatten())
            for own, ref in ((ours.actor, upstream.policy), (ours.critic, upstream.critic),
                             (ours.value, upstream.vf), (ours.target_critic, upstream.target_critic)):
                self.assert_modules(own, ref)
        self.assertEqual(ours.optimizers["actor"].param_groups[0]["lr"], upstream.policy_optimizer.param_groups[0]["lr"])

    def test_actual_online_checkpoint_constructors_and_consecutive_updates(self):
        for cls in (RIQL, RPEX):
            with self.subTest(algorithm=cls.__name__), tempfile.TemporaryDirectory() as directory:
                ours = self.make(cls)
                for _ in range(3): ours.update(self.batch())
                checkpoint = {prefix+"."+key:value.detach().clone()
                              for prefix,module in (("policy",ours.actor),("critic",ours.critic),
                                                    ("vf",ours.value),("target_critic",ours.target_critic))
                              for key,value in module.state_dict().items()}
                path = Path(directory)/"offline.pt"
                torch.save(checkpoint,path)
                self.assertTrue(any(not torch.equal(a,b) for a,b in
                                    zip(ours.critic.parameters(),ours.target_critic.parameters())))
                ours.begin_online()
                # Reproduce attack_online.py: policy, critic, value, then the real
                # checkpoint-loading constructor with copy_to_target=False.
                torch.manual_seed(17)
                actor = self.ref["GaussianPolicy"](4,2,hidden_dim=16,n_hidden=2)
                critic = self.ref["VectorizedQ"](4,2,hidden_dim=16,n_hidden=2,num_critics=3)
                value = self.ref["ValueNetwork"](4,hidden_dim=16,n_hidden=2)
                arguments = dict(critic=critic,vf=value,policy=actor,online_policy=actor,
                                 optimizer_ctor=lambda p:torch.optim.Adam(p,lr=3e-4),
                                 tau=.7,beta=3.,sigma=.5,quantile=.25,discount=.99,
                                 target_update_rate=.005,ckpt_path=path)
                if cls is RPEX: arguments.update(inv_temperature=3.,kappa=.1)
                public = self.ref["RPEX" if cls is RPEX else "RIQL_online"](**arguments)
                pairs = ((ours.actor,public.policy),(ours.critic,public.critic),
                         (ours.value,public.vf),(ours.target_critic,public.target_critic))
                for left,right in pairs:
                    for a,b in zip(left.parameters(),right.parameters()):torch.testing.assert_close(a,b)
                self.assertTrue(all(not optimizer.state for optimizer in ours.optimizers.values()))
                self.assertFalse(public.use_lr_scheduler)
                self.assertEqual(ours.schedulers,{})
                if cls is RPEX:
                    for a,b in zip(ours.offline_actor.parameters(),public.policy_offline.parameters()):
                        torch.testing.assert_close(a,b)
                batch = self.batch()
                for step in range(3):
                    torch.manual_seed(127+step);ours.update(batch)
                    torch.manual_seed(127+step)
                    public.update(batch["observations"],batch["actions"],batch["next_observations"],
                                  batch["rewards"].flatten(),batch["terminals"].flatten())
                    for left,right in pairs:self.assert_modules(left,right)

    def test_rpex_online_update_ipw_and_evaluation_match_source(self):
        ours = self.make(RPEX)
        ours.update(self.batch())
        ours.begin_online()
        upstream = self.upstream(ours, rpex=True)
        obs = self.batch()["observations"]
        for evaluate in (False, True):
            torch.manual_seed(199)
            with torch.no_grad():
                own_actions = ours.expansion_action(obs, evaluate)
            torch.manual_seed(199)
            with torch.no_grad():
                ref_actions = upstream.select_action(obs, evaluate=evaluate)
            torch.testing.assert_close(own_actions, ref_actions)
        batch = self.batch()
        torch.manual_seed(23)
        ours.update(batch)
        torch.manual_seed(23)
        upstream.update(batch["observations"], batch["actions"], batch["next_observations"],
                        batch["rewards"].flatten(), batch["terminals"].flatten())
        for own, ref in ((ours.actor, upstream.policy), (ours.critic, upstream.critic),
                         (ours.value, upstream.vf), (ours.target_critic, upstream.target_critic)):
            self.assert_modules(own, ref)

    def test_rpex_online_handoff_leaves_source_rng_state(self):
        ours = self.make(RPEX)
        ours.begin_online()
        own_rng = torch.get_rng_state()
        torch.manual_seed(17)
        self.ref['GaussianPolicy'](4, 2, hidden_dim=16, n_hidden=2)
        self.ref['VectorizedQ'](4, 2, hidden_dim=16, n_hidden=2, num_critics=3)
        self.ref['ValueNetwork'](4, hidden_dim=16, n_hidden=2)
        torch.testing.assert_close(own_rng, torch.get_rng_state(), rtol=0, atol=0)

    def test_online_phase_and_checkpoint_do_not_freeze_direct_actor(self):
        agent = self.make()
        for _ in range(7):
            agent.update(self.batch())
        self.assertEqual(agent.optimizers["actor"].param_groups[0]["lr"], 0.)
        before = copy.deepcopy(agent.actor.state_dict())
        agent.begin_online()
        self.assertEqual(agent.optimizers["actor"].param_groups[0]["lr"], 3e-4)
        self.assertEqual(agent.schedulers, {})
        agent.update(self.batch())
        self.assertTrue(any(not torch.equal(before[k], v) for k, v in agent.actor.state_dict().items()))
        restored = self.make()
        restored.restore(agent.checkpoint())
        torch.testing.assert_close(restored.act(np.ones(4), True), agent.act(np.ones(4), True))
        rpex = self.make(RPEX)
        rpex.begin_online()
        restored_rpex = self.make(RPEX)
        restored_rpex.restore(rpex.checkpoint())
        self.assertFalse(any(p.requires_grad for p in restored_rpex.offline_actor.parameters()))

    def test_source_rows_and_explicit_transfer_defaults(self):
        row = resolved_config(dict(task="halfcheetah-medium-v2", corruption="random", corruption_target="actions"))
        self.assertEqual((row["num_critics"], row["sigma"], row["quantile"]), (3, .5, .25))
        fallback = resolved_config(dict(task="swimmer", corruption="clean"))
        self.assertEqual(fallback["source_hyperparameter_row"], "clean_defaults_task_transfer")


if __name__ == "__main__":
    unittest.main()
