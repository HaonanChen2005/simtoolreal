"""Read one M6S/Wuji SAPG policy without starting a trainer, ROS or Kit."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from rl_games.algos_torch.model_builder import ModelBuilder

from simtoolreal_shared.observation_layout import observation_layout
from simtoolreal_shared.robot_profile import RobotProfile
from simtoolreal_shared.task_progress import KEYPOINT_SCALE


def _space_width(value):
    # Lab serializes integer spaces to JSON when it composes Hydra settings.
    if isinstance(value, str):
        spec = json.loads(value)
        if not isinstance(spec, dict) or spec.get("type") != "python" or spec.get("space") != "Box":
            raise ValueError(f"Expected an integer Box space, received {value}")
        value = spec.get("value")
    if type(value) is not int:
        raise ValueError(f"Expected an integer space, received {value}")
    return value


def _updated(optimizer: dict) -> bool:
    # Reset-only tests can have a complete network and injected counters, but no
    # Adam updates. A real update leaves moments on at least one parameter.
    return any(
        float(row.get("step", 0)) > 0
        and isinstance(row.get("exp_avg_sq"), torch.Tensor)
        and bool((row["exp_avg_sq"] > 0).any())
        for row in optimizer.get("state", {}).values()
    )


def _restore(path, actor, critic, *, ids, block, widths):
    # Read the requested file only. The training loader may fall back to
    # .old, which would invalidate the selected checkpoint's provenance.
    from numpy.core.multiarray import scalar

    with torch.serialization.safe_globals([
        scalar, (scalar, "numpy.core.multiarray.scalar"), np.dtype,
        *(type(np.dtype(t)) for t in (np.float32, np.float64, np.int32, np.int64)),
    ]):
        archive = torch.load(path, map_location="cpu", weights_only=True)
    try:
        state = archive.get(0, archive)
        # The vendored trainer stores CentralValueTrain.state_dict(), whose
        # only trained module is called "model". Keep strict key checking.
        actor.load_state_dict(state["model"])
        torch.nn.ModuleDict({"model": critic}).load_state_dict(state["assymetric_vf_nets"])
        for part in ("model", "assymetric_vf_nets"):
            for name, tensor in state[part].items():
                if not torch.isfinite(tensor).all():
                    raise ValueError(f"Non-finite {name}")
        if state.get("obs") is not None:
            expected = ids.cpu().repeat_interleave(block)
            for name, width in zip(("obs", "states"), widths, strict=True):
                rollout = state["obs"][name]
                if rollout.shape != (len(expected), width + 1) or not torch.equal(rollout[:, -1], expected):
                    raise ValueError(f"Saved {name} dimensions or SAPG IDs disagree with training config")
        trained = (
            not any(item.get(flag) for item in (archive, state) for flag in ("test_only", "diagnostic_only"))
            and _updated(state.get("optimizer", {}))
            and _updated(state.get("central_value_train", {}).get("optimizer", {}))
        )
        return state["frame"], state["epoch"], state.get("lineage"), trained
    except (AttributeError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(f"Invalid SAPG checkpoint {path}: {exc}") from exc


class WujiSapgPlayer:
    """Evaluate a Hydra run's checkpoint for one explicit SAPG coefficient ID.

    The ID is the value stored in the last rollout column, not a group index.
    The final training block, used for logged episode statistics, has ID 0.
    """

    def __init__(
        self, config_path: str | Path, checkpoint_path: str | Path, *,
        profile: RobotProfile, group_id: int, device: str = "cpu", num_envs: int = 1,
    ):
        cfg = OmegaConf.load(config_path)
        if profile.name != "m6s-wuji" or OmegaConf.select(cfg, "env.assets.robot_profile") != profile.name:
            raise ValueError("Expected a m6s-wuji Hydra run and robot profile")
        env = cfg.env
        layout = observation_layout(profile, env.obs.obs_list, env.obs.state_list)
        self.num_observations = sum(layout.actor.values())
        self.num_states = sum(layout.critic.values())
        self.num_actions = len(profile.joint_names)
        # Hydra snapshots precede gym.make, which derives the live spaces.
        # Accept its original placeholders only as a consistent set.
        live = (self.num_actions, self.num_observations, self.num_states)
        keys = ("action_space", "observation_space", "state_space")
        if not any(all(_space_width(env.get(k, size)) == size for k, size in zip(keys, widths, strict=True))
                   for widths in (live, (29, 140, 162))):
            raise ValueError(f"Incorrect Hydra space sizes for {live}")
        params = OmegaConf.to_container(cfg.agent.params, resolve=True)
        train = params["config"]
        if (
            env.reward.object_base_size != 0.04 or env.reward.keypoint_scale != KEYPOINT_SCALE
            or env.obs.clamp_abs_observations != 10 or params["env"]["clip_observations"] != 10
            or params["env"]["clip_actions"] != 1
        ):
            raise ValueError("Observation scaling or clipping differs from the deployed policy inputs")
        if (
            train["expl_type"] != "mixed_expl_learn_param"
            or params["model"]["name"] != "continuous_a2c_logstd"
            or params["network"]["rnn"]["name"] != "lstm"
            or params["network"]["space"]["continuous"]["fixed_sigma"] != "coef_cond"
            or not train["central_value_config"]["network"]["central_value"]
        ):
            raise ValueError("Expected asymmetric SAPG with LSTM and learned group parameters")
        block = train["expl_coef_block_size"]
        if not 0 < block <= train["num_actors"] == env.scene.num_envs or train["num_actors"] % block:
            raise ValueError("Expected the training environment count to match whole SAPG blocks")
        groups = train["num_actors"] // block
        ids = torch.linspace(50.0, 0.0, groups, device=device)
        self.group_ids = tuple(ids.tolist())
        if group_id not in self.group_ids or isinstance(group_id, bool):
            raise ValueError(f"Select an explicit SAPG group ID from {self.group_ids}")
        self.group_id = group_id
        if num_envs < 1:
            raise ValueError("Expected a positive inference batch size")
        self._id = torch.full((num_envs, 1), float(group_id), device=device)
        central = train["central_value_config"]

        def build(spec, width, normalize_input):
            # Match vendored A2CAgent and CentralValueTrain. Normalize the
            # physical columns only. The trailing ID selects the embedding.
            return ModelBuilder().load(spec).build(dict(
                actions_num=self.num_actions, input_shape=(width + 1,), value_size=1, num_seqs=num_envs,
                normalize_input=normalize_input, normalize_value=train["normalize_value"],
                type="extra_param", coef_ids=ids, coef_id_idx=width,
            )).to(device).eval()

        self._actor = build(params, self.num_observations, train["normalize_input"])
        self._critic = build(dict(central, model={"name": "central_value"}), self.num_states, central["normalize_input"])
        self.frame, self.epoch, self.lineage, self.has_optimizer_updates = _restore(
            checkpoint_path, self._actor, self._critic, ids=ids, block=block,
            widths=(self.num_observations, self.num_states),
        )
        self._states = [x.to(device) for x in self._actor.get_default_rnn_state()]

    def _with_group(self, values, width):
        expected = (self._id.shape[0], width)
        data = torch.as_tensor(values, device=self._id.device, dtype=torch.float32)
        if data.shape != expected or not torch.isfinite(data).all():
            raise ValueError(f"Expected finite observations of shape {expected}")
        return torch.cat((data, self._id), dim=1)

    @torch.inference_mode()
    def reset(self, done_mask: torch.Tensor | None = None) -> None:
        """Start all episodes, or just those selected by a boolean batch mask."""
        if done_mask is None:
            done_mask = slice(None)
        elif done_mask.dtype != torch.bool or done_mask.shape != self._id.shape[:1]:
            raise ValueError("Expected a boolean mask with one entry per environment")
        for state in self._states:
            state[:, done_mask, :] = 0

    @torch.no_grad()
    def get_normalized_action(self, obs: torch.Tensor) -> torch.Tensor:
        """Run one deterministic policy step on a batch of environment observations."""
        batch = self._with_group(obs, self.num_observations)
        result = self._actor(dict(obs=batch, is_train=False, rnn_states=self._states))
        if not all(torch.isfinite(x).all() for x in (result["mus"], *result["rnn_states"])):
            raise ValueError("Non-finite SAPG action or recurrent state")
        self._states = result["rnn_states"]
        return result["mus"].clamp(-1, 1)

    @torch.no_grad()
    def get_value(self, states: torch.Tensor) -> torch.Tensor:
        """Run the separate simulation critic. Deployment actions do not need it."""
        batch = self._with_group(states, self.num_states)
        return self._critic(dict(obs=batch, is_train=False))["values"]
