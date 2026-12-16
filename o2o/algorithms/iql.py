"""RIQL-direct and RPEX, ported from felix-thu/RPEX@35da71ee5151b6179d21b9a2b4ce1b6408aedd04.

Source: https://github.com/felix-thu/RPEX/tree/35da71ee5151b6179d21b9a2b4ce1b6408aedd04
Public learner code is the reference: stochastic, unsquashed Gaussian; AWR in
both phases; epsilon-switching evaluation for RPEX. The new runner selects replay
mixing; optional per-sample loss weights are a local extension. This is
distinct from RIQL-main's deterministic default and the RPEX paper's AlignIQL
observation recipe. Normalization, replay and corruption belong to the runner.
Swimmer/PointMaze have no source hyperparameter row: the clean source defaults
(5 critics, sigma=3, quantile=.1) are used and recorded as a task transfer.
"""
from __future__ import annotations

import math
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical, Independent, Normal

from .common import Agent, frozen_copy, soft_update

SOURCE_COMMIT = "35da71ee5151b6179d21b9a2b4ce1b6408aedd04"
DEFAULTS = dict(hidden_dim=256, hidden_layers=2, learning_rate=3e-4,
                expectile=.7, beta=3., discount=.99, target_update_rate=.005,
                num_critics=5, sigma=3., quantile=.1, kappa=.1,
                inv_temperature=3., offline_steps=500_000, online_steps=500_000,
                deterministic_policy=False, initial_collection_steps=5000,
                online_offline_ratio=0., action_execution="raw",
                normalize_states=True, normalization_epsilon=.001, normalization_fit="both",
                online_evaluation_epsilon=.1, replay_sampling="without_replacement", offline_sampler="torch",
                updates_before_transition=True, updates_per_step=1,
                offline_ipw_std="source_online_actor_std",
                near_policy_weighting=False, near_policy_temperature=1., near_policy_floor=.05)


def resolved_config(cfg):
    result = {**DEFAULTS, **cfg}
    task = str(cfg.get("env", cfg.get("task", ""))).lower()
    domain = next((name for name in ("halfcheetah", "hopper", "walker2d") if name in task), None)
    target = cfg.get("corruption_target", "none")
    mode = cfg.get("corruption", "clean")
    # Literal random-corruption rows of the source RIQL_TRAIN_CONFIG.py.
    rows = {
        "observations": {"halfcheetah": (5, .1, .1), "hopper": (3, .1, .25), "walker2d": (5, .1, .25)},
        "actions": {"halfcheetah": (3, .5, .25), "hopper": (5, .1, .25), "walker2d": (5, .5, .1)},
        "rewards": {"halfcheetah": (5, 3., .25), "hopper": (3, 1., .25), "walker2d": (5, 3., .1)},
        "dynamics": {"halfcheetah": (5, 3., .25), "hopper": (5, 1., .5), "walker2d": (3, 1., .25)},
    }
    if mode == "random" and domain and target in rows:
        values = rows[target][domain]
        for key, value in zip(("num_critics", "sigma", "quantile"), values):
            if key not in cfg:
                result[key] = value
        result["source_hyperparameter_row"] = f"random/{target}/{domain}"
    else:
        result["source_hyperparameter_row"] = "clean_defaults" if domain else "clean_defaults_task_transfer"
    result["source_commit"] = SOURCE_COMMIT
    for key in ("actor_lr", "critic_lr", "value_lr"):
        result.setdefault(key, result["learning_rate"])
    if result["deterministic_policy"]:
        raise ValueError("This reference profile uses the public RPEX stochastic offline policy; deterministic RIQL is a different recipe")
    if not np.isfinite(result['near_policy_temperature']) or result['near_policy_temperature'] <= 0:
        raise ValueError('near_policy_temperature must be positive and finite')
    if not 0 < result['near_policy_floor'] <= 1:
        raise ValueError('near_policy_floor must be in (0, 1]')
    return result


def _mlp(sizes):
    layers = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        layers.append(nn.Linear(a, b))
        if i < len(sizes) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class GaussianPolicy(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden_dim=256, hidden_layers=2):
        super().__init__()
        self.net = _mlp([obs_dim] + [hidden_dim] * hidden_layers)
        self.net.append(nn.ReLU())
        self.mean_linear = nn.Linear(hidden_dim, action_dim)
        self.log_std = nn.Parameter(torch.zeros(action_dim))
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, observations):
        mean = self.mean_linear(self.net(observations)).tanh()
        return Independent(Normal(mean, self.log_std.clamp(-5, 2).exp()), 1)

    def act(self, observations, deterministic=False):
        dist = self(observations)
        return dist.mean if deterministic else dist.sample()


class VectorizedLinear(nn.Module):
    def __init__(self, input_dim, output_dim, count):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(count, input_dim, output_dim))
        self.bias = nn.Parameter(torch.empty(count, 1, output_dim))
        # Preserve the source layout and its fan-in calculation, including the
        # transposed (input, output) tensor used by kaiming_uniform_.
        for member in self.weight:
            nn.init.kaiming_uniform_(member, a=math.sqrt(5))
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight[0])
        nn.init.uniform_(self.bias, -1 / math.sqrt(fan_in), 1 / math.sqrt(fan_in))

    def forward(self, x):
        return x @ self.weight + self.bias


class EnsembleQ(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden_dim=256, hidden_layers=2, num_critics=5):
        super().__init__()
        sizes = [obs_dim + action_dim] + [hidden_dim] * hidden_layers
        layers = []
        for a, b in zip(sizes[:-1], sizes[1:]):
            layers.extend((VectorizedLinear(a, b, num_critics), nn.ReLU()))
        layers.append(VectorizedLinear(sizes[-1], 1, num_critics))
        self.critic = nn.Sequential(*layers)
        self.num_critics = num_critics
        for layer in self.critic[::2]:
            nn.init.constant_(layer.bias, .1)
        nn.init.uniform_(self.critic[-1].weight, -.003, .003)
        nn.init.uniform_(self.critic[-1].bias, -.003, .003)

    def forward(self, observations, actions):
        inputs = torch.cat((observations, actions), -1)
        return self.critic(inputs.unsqueeze(0).expand(self.num_critics, -1, -1)).squeeze(-1)


class Value(nn.Module):
    def __init__(self, obs_dim, hidden_dim=256, hidden_layers=2):
        super().__init__()
        self.v = _mlp([obs_dim] + [hidden_dim] * hidden_layers + [1])

    def forward(self, observations):
        return self.v(observations).squeeze(-1)


def epsilon_sample(distribution, epsilon):
    """Source epsilon_greedy_sample, including its CPU mask draw order."""
    greedy = distribution.logits.argmax(-1) if isinstance(distribution, Categorical) else distribution.mean
    if epsilon >= 1:
        return distribution.sample()
    if epsilon == 0:
        return greedy
    sample = distribution.sample()
    mask = (torch.rand(sample.shape[0]) > epsilon).to(sample.device)
    sample[mask] = greedy[mask]
    return sample


class RIQL(Agent):
    def __init__(self, obs_dim, action_dim, cfg, device="cpu"):
        cfg = resolved_config(cfg)
        super().__init__(obs_dim, action_dim, cfg, device)
        dims = (cfg["hidden_dim"], cfg["hidden_layers"])
        # Public entrypoint constructs policy before critic/value.
        self.actor = GaussianPolicy(obs_dim, action_dim, *dims)
        self.critic = EnsembleQ(obs_dim, action_dim, *dims, cfg["num_critics"])
        self.value = Value(obs_dim, *dims)
        self.target_critic = frozen_copy(self.critic)
        self.to(self.device)
        self._optimizers()
        self.schedulers["actor"] = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizers["actor"], max(1, cfg["offline_steps"]))

    def _optimizers(self):
        self.optimizers = {name: torch.optim.Adam(module.parameters(), lr=self.cfg[lr])
                           for name, module, lr in (("actor", self.actor, "actor_lr"),
                                                    ("critic", self.critic, "critic_lr"),
                                                    ("value", self.value, "value_lr"))}

    def begin_online(self):
        if self.phase == "online":
            return
        self._optimizers()  # Public online entrypoint loads weights, not Adam state.
        self.schedulers = {}
        super().begin_online()

    def aggregate(self, critic, observations, actions):
        return torch.quantile(critic(observations, actions), self.cfg["quantile"], dim=0)

    @torch.no_grad()
    def act(self, obs, evaluate=False):
        observations = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        return self.actor.act(observations, deterministic=evaluate).cpu().numpy()

    def _actor_terms(self, observations, actions, advantage):
        return actions, advantage

    @torch.no_grad()
    def sample_weights(self, batch):
        """PQE-inspired proximity heuristic; not the PQE density-ratio estimator.

        During online finetuning, normalize proximity weights within the offline
        subset. Nearby offline actions gain relative mass; far actions lose it.
        Online transitions always keep weight one. No corruption labels are used.
        """
        actions = batch['actions']
        result = torch.ones(len(actions), device=actions.device)
        if self.phase == 'online' and self.cfg['near_policy_weighting']:
            if '_offline' not in batch:
                raise ValueError('Weighted online updates require the offline sample mask')
            offline = batch['_offline'].reshape(-1).bool()
            if offline.numel() != len(actions):
                raise ValueError('Offline sample mask has the wrong length')
            if offline.any():
                dist = self.actor(batch['observations'][offline]).base_dist
                distance = ((actions[offline] - dist.loc) / dist.scale).square().mean(-1)
                proximity = torch.exp(-distance / (2 * self.cfg['near_policy_temperature']))
                proximity = proximity.clamp(min=self.cfg['near_policy_floor'])
                result[offline] = proximity / proximity.mean()
        if 'weights' in batch:
            external = batch['weights'].detach().reshape(-1)
            if external.shape != result.shape or not torch.isfinite(external).all() or (external < 0).any() or external.sum() <= 0:
                raise ValueError('Sample weights must be finite, nonnegative, and nonzero')
            result *= external
            if result.sum() <= 0:
                raise ValueError('Combined sample weights have zero mass')
            result /= result.mean()
        return result

    def update(self, batch):
        s, a, ns = (batch[k] for k in ("observations", "actions", "next_observations"))
        r, done = batch["rewards"].reshape(-1), batch["terminals"].reshape(-1)
        sample_weight = self.sample_weights(batch)
        with torch.no_grad():
            target_q = self.aggregate(self.target_critic, s, a)
            next_v = self.value(ns)
        value = self.value(s)
        advantage = target_q - value
        v_loss = (torch.where(advantage > 0, self.cfg["expectile"], 1 - self.cfg["expectile"])
                  * advantage.square() * sample_weight).mean()
        self.optimizers["value"].zero_grad(set_to_none=True)
        v_loss.backward()
        self.optimizers["value"].step()
        targets = (r + (1 - done) * self.cfg["discount"] * next_v).clamp(-100, 1000)
        diff = (targets.unsqueeze(0) - self.critic(s, a)).abs()
        threshold = 1 / self.cfg["sigma"] ** 2
        q_loss = torch.where(diff < threshold, .5 * diff.square() / threshold,
                             diff - .5 * threshold)
        q_loss = (q_loss * sample_weight.unsqueeze(0)).mean()
        self.optimizers["critic"].zero_grad(set_to_none=True)
        q_loss.backward()
        self.optimizers["critic"].step()
        soft_update(self.critic, self.target_critic, self.cfg["target_update_rate"])
        actions, advantage = self._actor_terms(s, a, advantage)
        weights = (self.cfg["beta"] * advantage.detach()).exp().clamp(max=100)
        actor_loss = -(sample_weight * weights * self.actor(s).log_prob(actions.detach())).mean()
        self.optimizers["actor"].zero_grad(set_to_none=True)
        actor_loss.backward()
        self.optimizers["actor"].step()
        if "actor" in self.schedulers:
            self.schedulers["actor"].step()
        self.updates += 1
        return {"critic_loss": q_loss.item(), "value_loss": v_loss.item(),
                "actor_loss": actor_loss.item(), "td_error": diff.mean().item(),
                "weight_min": sample_weight.min().item(), "weight_max": sample_weight.max().item()}


class RPEX(RIQL):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.offline_actor = None

    def begin_online(self):
        if self.phase == "online":
            return
        self.offline_actor = frozen_copy(self.actor).eval()
        # The public online script starts a separately seeded process and
        # constructs a fresh policy, then loads only the frozen offline actor.
        torch.manual_seed(self.cfg.get("seed", 0))
        self.actor = GaussianPolicy(self.obs_dim, self.action_dim, self.cfg["hidden_dim"],
                                    self.cfg["hidden_layers"]).to(self.device)
        # The source online process constructs policy, critic, then value before
        # loading their offline weights. Consume those initialization draws so
        # that subsequent policy sampling starts at the same Torch RNG state.
        dims = (self.cfg["hidden_dim"], self.cfg["hidden_layers"])
        EnsembleQ(self.obs_dim, self.action_dim, *dims, self.cfg["num_critics"])
        Value(self.obs_dim, *dims)
        super().begin_online()

    def expansion_action(self, observations, evaluate=False):
        a1 = self.offline_actor.act(observations, deterministic=True)
        dist = self.actor(observations)
        eps = self.cfg["online_evaluation_epsilon"] if evaluate else 1.
        a2 = epsilon_sample(dist, eps)
        q1, q2 = (self.aggregate(self.critic, observations, action) for action in (a1, a2))
        value = self.value(observations)
        # Public GaussianPolicy stores log_std_linear as a lambda closing over
        # the original policy. deepcopy does not copy that closure: the frozen
        # actor's density therefore uses the ONLINE actor's current std. Make
        # this otherwise hidden source behavior explicit and checkpointable.
        offline_dist = Independent(Normal(a1, self.actor.log_std.clamp(-5, 2).exp()), 1)
        ipw1 = ((q1 - value) / (offline_dist.log_prob(a1).exp() + 1e-6)).clamp(-10000, 100)
        ipw2 = ((q2 - value) / (dist.log_prob(a2).exp() + 1e-6)).clamp(-10000, 100)
        coeff = self.cfg["kappa"] / self.cfg["inv_temperature"]
        logits = torch.stack((q1 + coeff * ipw1, q2 + coeff * ipw2), -1) * self.cfg["inv_temperature"]
        choice = epsilon_sample(Categorical(logits=logits), eps).unsqueeze(-1)
        return (1 - choice) * a1 + choice * a2

    @torch.no_grad()
    def act(self, obs, evaluate=False):
        if self.phase == "offline":
            return super().act(obs, evaluate)
        observations = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        single = observations.ndim == 1
        actions = self.expansion_action(observations.unsqueeze(0) if single else observations, evaluate)
        return (actions.squeeze(0) if single else actions).cpu().numpy()

    def _actor_terms(self, observations, actions, advantage):
        if self.phase == "offline":
            return actions, advantage
        with torch.no_grad():
            actions = self.expansion_action(observations)
            advantage = self.aggregate(self.target_critic, observations, actions) - self.value(observations)
        return actions, advantage
