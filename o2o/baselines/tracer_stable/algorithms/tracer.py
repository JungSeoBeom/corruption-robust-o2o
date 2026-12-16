"""Pinned public TRACER learner with an explicit online-direct extension.

The computational implementation is vendored, not re-derived: every update
executes its original value -> critic -> actor -> reconstruction/MAP -> target
order, including the second critic optimizer step inside MAP. Swimmer has no
published hyperparameter row. This is a declared task transfer, not a native
online TRACER implementation or a reproduction of its 3M-update benchmark.
"""
from __future__ import annotations

import contextlib
import io
import math

import numpy as np
import torch

from .common import Agent
from ..vendor.tracer_upstream.tracer import TRACER as NativeTRACER


def _stable_normalize_logweights(log_weights, lower, upper):
    """Evaluate public min-max(exp(log_weights)) with its 1e-6 preserved.

    Divide BOTH the exponential range and the additive epsilon by exp(c).
    expm1 also avoids cancellation in a nearly uniform exponential range.
    This is not softmax or a clipped/absolute-Q objective.
    """
    if not torch.isfinite(log_weights).all():
        raise FloatingPointError('Non-finite TRACER log weights before the MAP optimizer step')
    minimum, maximum = log_weights.min(), log_weights.max()
    if torch.equal(minimum, maximum):
        return torch.full_like(log_weights, lower)
    log_epsilon = log_weights.new_tensor(math.log(1e-6))
    shift = torch.maximum(maximum, log_epsilon)
    numerator = torch.exp(log_weights - shift) * (-torch.expm1(minimum - log_weights))
    denominator = (torch.exp(maximum - shift) * (-torch.expm1(minimum - maximum))
                   + torch.exp(log_epsilon - shift))
    normalized = numerator / denominator * (upper - lower) + lower
    if not torch.isfinite(normalized).all():
        raise FloatingPointError('Non-finite stable TRACER weights before the MAP optimizer step')
    return normalized


class _FiniteCheckedNativeTRACER(NativeTRACER):
    """Keep finite public results exactly; repair only exponential overflow.

    Non-finite inputs/entropy and an undefined mean-Q denominator still fail.
    All native reconstruction, target, loss and optimizer code stays vendored.
    """
    def d_entropy(self, d_vals, presum_tau):
        entropy, weight = super().d_entropy(d_vals, presum_tau)
        if not self.enable_entropy or (torch.isfinite(entropy).all() and torch.isfinite(weight).all()):
            return entropy, weight
        sorted_d = torch.sort(d_vals.view(-1, self.num_quantiles), dim=1)[0]
        denominator = sorted_d.mean() + 1e-6  # Same native dtype/reduction order.
        if (not torch.isfinite(d_vals).all() or not torch.isfinite(presum_tau).all()
                or not torch.isfinite(entropy).all() or not torch.isfinite(denominator)
                or denominator == 0):
            raise FloatingPointError(
                'Undefined TRACER entropy or mean-Q denominator before the MAP optimizer step; '
                f'update={self.update_steps if hasattr(self, "update_steps") else None}, '
                f'denominator={denominator.item()}, entropy_finite={bool(torch.isfinite(entropy).all())}')
        # CPU fallback supports MPS too, which cannot store float64 tensors.
        compute_device = 'cpu' if entropy.device.type == 'mps' else entropy.device
        logs = -entropy.to(device=compute_device, dtype=torch.float64) / denominator.to(
            device=compute_device, dtype=torch.float64)
        weight = _stable_normalize_logweights(logs, self.lower_bound, self.upper_bound).to(
            device=entropy.device, dtype=entropy.dtype)
        self.entropy_stable_fallbacks = getattr(self, 'entropy_stable_fallbacks', 0) + 1
        self.entropy_last_fallback = dict(denominator=denominator.item(),
            logweight_min=logs.min().item(), logweight_max=logs.max().item())
        return entropy, weight


SOURCE_COMMIT = "9368016c2acd1cce1a26517471cd010d60e3fb7a"
DEFAULTS = dict(
    hidden_dim=256, hidden_layers=2, learning_rate=3e-4,
    num_critics=5, num_quantiles=32, cosines_dim=64, num_models=3,
    expectile=.7, beta=3., quantile=.25, sigma=.1, obser_sigma=.1,
    discount=.99, target_update_rate=.005, actor_update_freq=1,
    critic_target_update_freq=2, clip_score=100., enable_entropy=True,
    entropy_lower_bound=.9, entropy_upper_bound=1.,
    obser_model_type="gaussian", std_architecture="mlp", activation="relu",
    critic_init_type="edac", obser_beta=[.0001, .01],
    obser_beta_steps=[5000, 2_000_000], offline_steps=100_000,
    online_steps=50_000, batch_size=256, initial_collection_steps=5000,
    online_offline_ratio=0., updates_per_step=1, updates_before_transition=True,
    action_execution="raw", normalize_states=True,
    normalization_epsilon=.001, normalization_fit="both",
    replay_sampling="with_replacement", offline_sampler="numpy",
)


def resolved_config(cfg):
    result = {**DEFAULTS, **cfg}
    for key in ("actor_lr", "critic_lr", "model_lr"):
        result.setdefault(key, result["learning_rate"])
    result["source_commit"] = SOURCE_COMMIT
    result["numerical_failure_policy"] = "public_finite_exact_stable_exp_minmax_epsilon_v1_fail_undefined"
    result["entropy_numerics"] = "native finite path; algebraic log-domain fallback, both public 1e-6 terms preserved"
    result["source_hyperparameter_row"] = "public_config_task_transfer"
    result["parameter_origin"] = (
        "public tracer.yaml and run_tracer.sh: 256-wide networks, Q5, "
        "32 quantiles, 3 reconstruction models, target period2, entropy enabled; "
        "batch256 is this project's declared full-batch profile (public run script uses16)"
    )
    replay_description = ("retained offline and online replay sampled uniformly" if result.get("algorithm") == "tracer_retained"
                          else "online-only replay")
    result["adaptation"] = (
        f"Task transfer; {replay_description} after actor collection, UTD1 and update-before-transition; "
        "fresh Adam for actor/critic/value/obser at phase handoff, preserved "
        "weights/target, phase-relative actor cosine, global auxiliary schedule; "
        "public current+next observation normalization and NumPy sampling "
        "with replacement; runner uses an isolated replay RNG instead of "
        "the public runner's global NumPy RNG"
    )
    if result["num_models"] < 3 or result["num_models"] % 3:
        raise ValueError("TRACER observation models must be a positive multiple of three")
    if result["actor_update_freq"] != 1:
        raise ValueError("This TRACER profile requires actor_update_freq=1")
    if result["updates_per_step"] != 1 or not result["updates_before_transition"]:
        raise ValueError("TRACER-direct requires UTD1 with update-before-transition")
    expected_ratio = "uniform_retained" if result.get("algorithm") == "tracer_retained" else 0
    if result["online_offline_ratio"] != expected_ratio:
        raise ValueError("TRACER replay configuration differs from selected method")
    if result["replay_sampling"] not in ("with_replacement", "without_replacement"):
        raise ValueError("Unknown TRACER replay sampling mode")
    if result["offline_sampler"] not in ("numpy", "torch"):
        raise ValueError("Unknown TRACER offline sampler")
    if not (0 < result["quantile"] <= 1 and 0 < result["expectile"] < 1):
        raise ValueError("TRACER quantile/expectile are outside their valid ranges")
    if result["sigma"] <= 0 or result["obser_sigma"] <= 0:
        raise ValueError("TRACER robust-loss sigma values must be positive")
    steps, beta = result["obser_beta_steps"], result["obser_beta"]
    if len(steps) != 2 or not (0 <= steps[0] < steps[1]) or len(beta) != 2:
        raise ValueError("TRACER auxiliary schedule needs two increasing step endpoints")
    return result


class TRACER(Agent):
    def __init__(self, obs_dim, action_dim, cfg, device="cpu"):
        cfg = resolved_config(cfg)
        super().__init__(obs_dim, action_dim, cfg, device)
        # Suppress the public constructor's model dump; no computational code
        # or RNG draws are removed by redirecting its stdout.
        with contextlib.redirect_stdout(io.StringIO()):
            self.native = _FiniteCheckedNativeTRACER(
                state_dim=obs_dim, action_dim=action_dim, action_limit=1.,
                actor_lr=cfg["actor_lr"], actor_update_freq=cfg["actor_update_freq"],
                critic_lr=cfg["critic_lr"], critic_tau=cfg["target_update_rate"],
                critic_target_update_freq=cfg["critic_target_update_freq"],
                num_q=cfg["num_critics"], cosines_dim=cfg["cosines_dim"],
                num_quantiles=cfg["num_quantiles"], gamma=cfg["discount"],
                l=cfg["hidden_layers"], hidden_dim=cfg["hidden_dim"],
                critic_init_type=cfg["critic_init_type"], device=self.device,
                beta=cfg["beta"], quantile=cfg["quantile"],
                iql_tau=cfg["expectile"], clip_score=cfg["clip_score"],
                sigma=cfg["sigma"], max_epochs=max(1, cfg["offline_steps"]),
                step_per_epoch=1, num_model=cfg["num_models"],
                model_lr=cfg["model_lr"], obser_sigma=cfg["obser_sigma"],
                obser_model_type=cfg["obser_model_type"],
                obser_beta=cfg["obser_beta"],
                obser_beta_epoch=cfg["obser_beta_steps"],
                enable_entropy=cfg["enable_entropy"],
                lower_bound=cfg["entropy_lower_bound"],
                upper_bound=cfg["entropy_upper_bound"],
                activation=cfg["activation"], std_architecture=cfg["std_architecture"],
            )
        # NativeTRACER is not an nn.Module. Register all five modules here so
        # state_dict includes every learned/target parameter and Agent.eval()
        # reaches all of them. Native methods retain the same module objects.
        self.actor = self.native.actor
        self.critic = self.native.critic
        self.target_critic = self.native.critic_targ
        self.value = self.native.value
        self.obser_model = self.native.obser_model
        self.phase_updates = 0
        self._bind_optimizers()

    def _bind_optimizers(self):
        self.optimizers = dict(
            actor=self.native.actor_optimizer, critic=self.native.critic_optimizer,
            value=self.native.value_optimizer, obser=self.native.obser_optimizer,
        )
        self.schedulers = {"actor": self.native.actor_lr_schedule}

    def _online_update_budget(self):
        # Runner update condition: replay size > warmup, before env.step().
        return max(1, self.cfg["online_steps"] - self.cfg["initial_collection_steps"] - 1)

    def begin_online(self):
        if self.phase == "online":
            return
        for name, module, lr_key in (
            ("actor", self.actor, "actor_lr"),
            ("critic", self.critic, "critic_lr"),
            ("value", self.value, "critic_lr"),
            ("obser", self.obser_model, "model_lr"),
        ):
            setattr(self.native, name + "_optimizer",
                    torch.optim.Adam(module.parameters(), lr=self.cfg[lr_key]))
        self.native.actor_lr_schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.native.actor_optimizer, self._online_update_budget())
        self._bind_optimizers()
        self.phase_updates = 0
        super().begin_online()

    @torch.no_grad()
    def act(self, obs, evaluate=False):
        observations = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        if observations.ndim != 1 or observations.numel() != self.obs_dim:
            raise ValueError("TRACER.act expects one observation vector")
        return self.native.select_action(observations, deterministic=evaluate)

    def update(self, batch):
        # Deliberately do not forward corruption masks or clean observations.
        s, a, ns = (batch[key] for key in
                    ("observations", "actions", "next_observations"))
        r, terminal = batch["rewards"].reshape(-1, 1), batch["terminals"].reshape(-1, 1)
        tensors = (s, a, ns, r, terminal)
        if not all(torch.isfinite(t).all().item() for t in tensors):
            raise ValueError("TRACER batch contains a non-finite value")
        data = dict(state=s, action=a, next_state=ns, reward=r, not_done=1. - terminal)
        step = self.updates + 1  # Official train_agent increments before update.
        critic_metrics, actor_metrics = self.native._update(data, None, step, save_log=False)
        self.native.total_time_steps = step
        self.updates = step
        self.phase_updates += 1
        metrics = {key: (value.detach().mean().item() if torch.is_tensor(value) else float(value))
                   for key, value in {**critic_metrics, **actor_metrics}.items()}
        if not all(math.isfinite(value) for value in metrics.values()):
            raise FloatingPointError("TRACER update produced non-finite metrics")
        metrics.update(critic_loss=metrics["LossQ"], value_loss=metrics["LossV"],
                       actor_loss=metrics["LossPi"], actor_lr=self.optimizers["actor"].param_groups[0]["lr"])
        metrics['entropy_stable_fallbacks'] = getattr(self.native, 'entropy_stable_fallbacks', 0)
        metrics.update({'entropy_last_' + key: value for key, value in
                        getattr(self.native, 'entropy_last_fallback', {}).items()})
        return metrics

    def checkpoint(self):
        result = super().checkpoint()
        result["tracer_state"] = dict(
            version=1, phase_updates=self.phase_updates,
            update_steps=self.native.update_steps,
            update_actor_steps=self.native.update_actor_steps,
            update_critic_steps=self.native.update_critic_steps,
            total_time_steps=self.native.total_time_steps,
            reconstruction_total_losses=self.obser_model.total_losses.copy(),
            actor_schedule_budget=(self._online_update_budget() if self.phase == "online"
                                   else max(1, self.cfg["offline_steps"])),
            entropy_stable_fallbacks=getattr(self.native, 'entropy_stable_fallbacks', 0),
            entropy_last_fallback=getattr(self.native, 'entropy_last_fallback', {}),
        )
        return result

    def restore(self, state):
        extra = state.get("tracer_state")
        if not isinstance(extra, dict) or extra.get("version") != 1:
            raise ValueError("TRACER checkpoint has no supported full learner state")
        expected_budget = (self._online_update_budget() if state["phase"] == "online"
                           else max(1, self.cfg["offline_steps"]))
        if extra["actor_schedule_budget"] != expected_budget:
            raise ValueError("TRACER checkpoint actor schedule budget differs")
        if set(state.get("optimizers", {})) != {"actor", "critic", "value", "obser"}:
            raise ValueError("TRACER checkpoint must contain all four optimizer states")
        schedule = state.get("schedulers", {}).get("actor")
        if (not isinstance(schedule, dict) or schedule.get("T_max") != expected_budget
                or schedule.get("last_epoch") != extra["phase_updates"]):
            raise ValueError("TRACER checkpoint actor schedule/counter is inconsistent")
        if not isinstance(extra["phase_updates"], int) or not 0 <= extra["phase_updates"] <= state["updates"]:
            raise ValueError("TRACER checkpoint phase counter is inconsistent")
        if any(extra[key] != state["updates"] for key in
               ("update_steps", "update_actor_steps", "update_critic_steps", "total_time_steps")):
            raise ValueError("TRACER checkpoint update counters are inconsistent")
        losses = np.asarray(extra["reconstruction_total_losses"])
        if losses.shape != (3, self.cfg["num_models"] // 3) or not np.isfinite(losses).all():
            raise ValueError("TRACER checkpoint reconstruction history is invalid")
        fallbacks = extra.get('entropy_stable_fallbacks', 0)
        last = extra.get('entropy_last_fallback', {})
        if (type(fallbacks) is not int or fallbacks < 0 or not isinstance(last, dict)
                or (fallbacks == 0 and last)
                or (fallbacks > 0 and (set(last) != {'denominator', 'logweight_min', 'logweight_max'}
                    or any(type(v) not in (int, float) or not math.isfinite(v) for v in last.values())
                    or last['denominator'] == 0 or last['logweight_min'] > last['logweight_max']))):
            raise ValueError('TRACER checkpoint entropy stability diagnostics are invalid')
        super().restore(state)
        self.phase_updates = extra["phase_updates"]
        for key in ("update_steps", "update_actor_steps", "update_critic_steps", "total_time_steps"):
            setattr(self.native, key, extra[key])
        self.obser_model.total_losses = np.array(losses, copy=True)
        self.native.entropy_stable_fallbacks = fallbacks
        self.native.entropy_last_fallback = dict(last)

    def to(self, *args, **kwargs):
        result = super().to(*args, **kwargs)
        if hasattr(self, "native"):
            self.device = next(self.actor.parameters()).device
            self.native.device = self.device
            self.obser_model.to(self.device)  # Public masks are plain tensors.
        return result
