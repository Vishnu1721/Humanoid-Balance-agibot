import numpy as np
import pytest

from challenges.balance import Config, Phase, sequence, smoothstep


def test_smoothstep():
    assert smoothstep(0) == 0
    assert smoothstep(1) == 1
    assert smoothstep(0.5) == pytest.approx(0.5)
    assert smoothstep(-2) == 0
    assert smoothstep(2) == 1


def test_sequence_contains_both_supports_and_transfer():
    phases = sequence(Config())
    assert phases[0].name == "stand"
    assert phases[-1].name == "stand_final"
    assert {p.support for p in phases} == {"both", "left", "right"}
    assert any(p.name == "hold_left" and p.right_lift > 0 for p in phases)
    assert any(p.name == "hold_right" and p.left_lift > 0 for p in phases)
    assert all(not (p.left_lift > 0 and p.right_lift > 0) for p in phases)


@pytest.mark.parametrize("kwargs", [{"lift": -1}, {"lift": 1}, {"hold": 0}, {"shift": 0}])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        Config(**kwargs)


def test_phase_invalid():
    with pytest.raises(ValueError):
        Phase("bad", 1, 0, 1, 1, "both")


def test_model_and_ik():
    from challenges.balance import BalanceSimulation

    sim = BalanceSimulation(Config())
    assert sim.model.nq > 30
    assert sim.model.joint("free_joint").id >= 0
    left, right = sim.feet
    pose = sim.plan_pose(np.array([left[0], left[1]]), 0, 0.06, sim.initial)
    sim.planning_data.qpos[:] = pose
    sim.forward_kinematics(sim.planning_data)
    assert sim.planning_data.site("left_foot").xpos[2] == pytest.approx(left[2], abs=0.003)
    assert sim.planning_data.site("right_foot").xpos[2] == pytest.approx(
        right[2] + 0.06, abs=0.003
    )
    assert sim.planning_data.subtree_com[sim.pelvis, 1] == pytest.approx(left[1], abs=0.005)
    q = np.array([pose[a] for a in sim.leg_qpos])
    assert np.all(q >= sim.leg_limits[:, 0])
    assert np.all(q <= sim.leg_limits[:, 1])


def test_acceptance_refuses_false_success():
    from challenges.balance import evaluate
    assert not all(evaluate("completed", []).values())
    assert not all(evaluate("fell", []).values())


def test_acceptance_requires_clearance_no_contact_and_duration():
    from challenges.balance import evaluate
    samples = []
    for support, swing in (("left", "right"), ("right", "left")):
        for t in np.linspace(0, 2, 101):
            samples.append({"time": t, "phase": f"hold_{support}",
                            swing+"_clearance": .02, swing+"_force": 0.,
                            support+"_force": 570., "base_height": 1.})
    samples.append({"phase": "stand_final", "left_force": 280., "right_force": 280.})
    assert all(evaluate("completed", samples).values())
    samples[0]["right_force"] = 10.
    assert not evaluate("completed", samples)["left_single_support"]


def test_missing_model_path(tmp_path):
    from challenges.balance import load_model
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path/"not_found.xml")
