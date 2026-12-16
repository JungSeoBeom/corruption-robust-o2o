# Sources and third-party notices

This project adapts existing learners and adds the corruption, replay and
checkpoint-transfer protocol described in the README. Existing license notices
are retained; this document does not relicense upstream code.

| Component | Upstream | Revision / notice |
| --- | --- | --- |
| Deterministic RIQL and the RIQL authors' IQL baseline | https://github.com/YangRui2015/RIQL | `cc07d81201e4cd44415560523fcd719f57bbf12c`; no separate upstream license file was present in the local reference snapshot. |
| Shared networks and legacy RIQL/RPEX | https://github.com/felix-thu/RPEX | `35da71ee5151b6179d21b9a2b4ce1b6408aedd04`; [MIT notice](o2o/LICENSE.RPEX). |
| Gaussian IQL compatibility | https://github.com/gwthomas/IQL-PyTorch | [MIT notice](o2o/licenses/IQL-LICENSE); separate from the deterministic entry point. |
| TD3 | https://github.com/sfujim/TD3 | `34770ccdcb51df6f6c7d85c1ba7e40d71b940d16`; [MIT notice](o2o/reference/td3/LICENSE), [manifest](o2o/reference/td3/SOURCE.json). Small reference files support parity tests. |
| PQE-inspired balanced replay | https://github.com/shlee94/Off2OnRL | [rlkit MIT notice](o2o/baselines/licenses/PQE-rlkit-LICENSE); not the complete PQE method. |
| TRACER | https://github.com/MIRALab-USTC/RL-TRACER | `9368016c2acd1cce1a26517471cd010d60e3fb7a`; [MIT notice](o2o/baselines/tracer_stable/vendor/tracer_upstream/LICENSE), [manifest](o2o/baselines/tracer_stable/vendor/tracer_upstream/SOURCE.json). Online continuation is a project extension. |
| PEX | https://github.com/Haichao-Zhang/PEX | `b0ae11e17e5fd9ae38840748ce043aff895e952b`; no separate license file in the pinned upstream tree. |
| UWMSG | https://github.com/YangRui2015/UWMSG | `8d44a3efe1972c318b5ff5fb4b7fc2810e651931`; no separate license file in the pinned upstream tree. Online continuation is a project extension. |
| RORL computation snapshot | https://github.com/YangRui2015/RORL | `c6040438b037180047e68d1f243d8f172e610e00`; [MIT notice](o2o/baselines/native_rorl/vendor/native_rorl_prototype/upstream/LICENSE). Not integrated into the current runner. |
| RO2O computation snapshot | https://github.com/BattleWen/RO2O | `d066702273944fa5ec15a3050c05cf30f1ce9e05`; no separate license file in the local upstream snapshot. Not integrated into the current runner. |

D4RL is installed separately from https://github.com/Farama-Foundation/D4RL at
`d842aa194b416e564e54b0730d9f934e3e32f854`. Datasets and checkpoints are not included.
