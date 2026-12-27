"""Simulation-only A3 Ultra weight transfer and single-foot balance.

No network, hardware SDK, physical robot commands, root welds or external forces.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from itertools import count
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "vendor/A3-A3U-robot-model/a3_ultra_t3d0/mjcf/a3_ultra_t3d0.xml"
SIDES = ("left", "right")
LEG = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
# Simulation-tuned posture: narrower feet and a modest inward shift target.
STANCE_INSET = .05  # radians of inward hip roll, compensated at the ankle
SUPPORT_SHIFT_FRACTION = .80


@dataclass(frozen=True)
class Config:
    lift: float = 0.16
    shift: float = 3.0
    hold: float = 2.0
    transition: float = 1.5
    idle: float = 4.0  # visible neutral two-foot pause at the end of each cycle

    def __post_init__(self):
        if not all(np.isfinite(x) for x in (self.lift, self.shift, self.hold, self.transition, self.idle)):
            raise ValueError("Configuration must be finite")
        if not 0.02 <= self.lift <= 0.18:
            raise ValueError("Simulation foot lift must be 0.02–0.18 m")
        if min(self.shift, self.hold, self.transition) <= 0:
            raise ValueError("Phase durations must be positive")
        if self.idle < 1.0:
            raise ValueError("Idle must last at least one second")


@dataclass(frozen=True)
class Phase:
    name: str
    duration: float
    weight: float  # -1 right; +1 left
    left_lift: float
    right_lift: float
    support: str

    def __post_init__(self):
        if (not all(np.isfinite(x) for x in (
                self.duration, self.weight, self.left_lift, self.right_lift))
                or self.duration <= 0 or abs(self.weight) > 1
                or min(self.left_lift, self.right_lift) < 0
                or (self.left_lift > 0 and self.right_lift > 0)
                or self.support not in ("both", "left", "right")):
            raise ValueError("Invalid phase")


def smoothstep(x):
    x = float(np.clip(x, 0, 1))
    return x*x*(3 - 2*x)


def sequence(c: Config):
    return [
        Phase("stand", 2, 0, 0, 0, "both"),
        Phase("shift_left", c.shift, 1, 0, 0, "both"),
        Phase("lift_right", c.transition, 1, 0, c.lift, "left"),
        Phase("hold_left", c.hold, 1, 0, c.lift, "left"),
        Phase("lower_right", c.transition, 1, 0, 0, "left"),
        Phase("transfer_right", 2*c.shift, -1, 0, 0, "both"),
        Phase("lift_left", c.transition, -1, c.lift, 0, "right"),
        Phase("hold_right", c.hold, -1, c.lift, 0, "right"),
        Phase("lower_left", c.transition, -1, 0, 0, "right"),
        Phase("center", c.shift, 0, 0, 0, "both"),
        Phase("stand_final", c.idle, 0, 0, 0, "both"),
    ]


def load_model(path: Path):
    """Supply only the terrain missing in vendor repository; preserve original assets."""
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Vendor model not found: {path}; run scripts/setup.sh")
    root = ET.parse(path).getroot()
    root.find("compiler").set("meshdir", str(path.parent.parent / "meshes"))
    for node in root.findall("include"):
        if "terrain/mujoco/flat.xml" in node.get("file", ""):
            root.remove(node)
    world = root.find("worldbody")
    ET.SubElement(world, "geom", {
        "name": "ground", "type": "plane", "size": "0 0 0.1",
        "friction": "1.5 0.005 0.0001", "contype": "1",
        "conaffinity": "1", "rgba": "0.65 0.65 0.65 1",
    })
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class BalanceSimulation:
    def __init__(self, config: Config, model_path: Path = MODEL):
        self.config = config
        self.model = m = load_model(model_path)
        self.data = mj.MjData(m)
        self.planning_data = mj.MjData(m)
        self.pelvis = m.body("pelvis_link").id
        self.leg_ids = [m.joint(f"{side}_{part}_joint").id for side in SIDES for part in LEG]
        self.leg_qpos = m.jnt_qposadr[self.leg_ids].copy()
        self.leg_limits = m.jnt_range[self.leg_ids].copy()
        self.foot_geoms = {
            side: [i for i in range(m.ngeom) if m.geom(i).name.startswith(side+"_foot")]
            for side in SIDES
        }
        if any(not g for g in self.foot_geoms.values()):
            raise ValueError("Expected vendor foot collision spheres")
        mj.mj_resetDataKeyframe(m, self.data, 0)
        q = self.data.qpos.copy()
        q[:7] = [0, 0, 1.1, 1, 0, 0, 0]
        for side, sign in zip(SIDES, (1, -1), strict=True):
            settings = {
                "hip_pitch": -.25, "hip_roll": -sign*STANCE_INSET, "hip_yaw": 0, "knee": .5,
                "ankle_pitch": -.25, "ankle_roll": sign*STANCE_INSET,
                "shoulder_pitch": 0, "shoulder_roll": sign*.45, "shoulder_yaw": 0,
                "elbow": .3, "wrist_roll": 0, "wrist_pitch": 0, "wrist_yaw": 0,
            }
            for name, value in settings.items():
                q[m.joint(f"{side}_{name}_joint").qposadr[0]] = value
        for name in ("waist_yaw", "waist_roll", "waist_pitch", "head_yaw"):
            q[m.joint(name+"_joint").qposadr[0]] = 0
        self.data.qpos[:] = q
        self.forward_kinematics(self.data)
        q[2] -= min(self.foot_clearance(side, self.data) for side in SIDES)
        q[2] -= .001
        self.data.qpos[:] = q
        self.data.qvel[:] = 0
        self.initial = q.copy()
        mj.mj_forward(m, self.data)
        self.feet = np.array([self.data.site(side+"_foot").xpos.copy() for side in SIDES])
        self.foot_rot = [self.data.site(side+"_foot").xmat.reshape(3, 3).copy() for side in SIDES]
        self.com0 = self.data.subtree_com[self.pelvis].copy()
        self.actuators = []
        for a in range(m.nu):
            j = m.actuator_trnid[a, 0]
            # Motors have no position feedback bias; finger position drives are separate.
            is_motor = int(m.actuator_biastype[a]) == int(mj.mjtBias.mjBIAS_NONE)
            self.actuators.append((a, j, m.jnt_qposadr[j], m.jnt_dofadr[j], is_motor))
        self.mass = np.zeros((m.nv, m.nv))
        self.leg_dof = {side: m.jnt_dofadr[self.leg_ids[i*6:(i+1)*6]]
                        for i, side in enumerate(SIDES)}
        self.error = np.zeros(m.nv)
        self.ground = m.geom("ground").id
        # Keep arm, head and waist posture separate from the leg tracking task.
        upper = [(q, v) for _, j, q, v, motor in self.actuators
                 if motor and j not in self.leg_ids]
        self.upper_qpos = np.array([q for q, _ in upper])
        self.upper_dof = np.array([v for _, v in upper])
        self.wrist_roll_dof = np.array(
            [m.joint(side+"_wrist_roll_joint").dofadr[0] for side in SIDES])
        self.torso_id = m.body("torso_Link").id
        self.torso0 = self.data.xmat[self.torso_id].reshape(3, 3).copy()
        self.torso_y0 = float(self.data.xpos[self.torso_id, 1])

    def forward_kinematics(self, data):
        mj.mj_kinematics(self.model, data)
        mj.mj_comPos(self.model, data)

    def foot_clearance(self, side, data=None):
        d = self.data if data is None else data
        return float(min(d.geom(i).xpos[2] - self.model.geom_size[i, 0]
                         for i in self.foot_geoms[side]))

    def plan_pose(self, com_xy, left_lift, right_lift, previous):
        """Bounded full-foot IK: foot pose, COM projection and nominal base height."""
        targets = self.feet.copy()
        targets[:, 2] += [left_lift, right_lift]
        d = self.planning_data
        x0 = np.r_[previous[:3], previous[self.leg_qpos]]
        lo = np.r_[[-.5, -.5, .65], self.leg_limits[:, 0]+.001]
        hi = np.r_[[.5, .5, 1.35], self.leg_limits[:, 1]-.001]

        def residual(x):
            d.qpos[:] = self.initial
            d.qpos[:3] = x[:3]
            d.qpos[self.leg_qpos] = x[3:]
            self.forward_kinematics(d)
            errors = []
            for i, side in enumerate(SIDES):
                foot = d.site(side+"_foot")
                rot = Rotation.from_matrix(
                    self.foot_rot[i].T @ foot.xmat.reshape(3, 3)
                ).as_rotvec()
                errors.extend((foot.xpos-targets[i])*16)
                errors.extend(rot*2)
            errors.extend((d.subtree_com[self.pelvis, :2]-com_xy)*14)
            errors.append((x[2]-self.initial[2])*2)
            errors.extend((x[3:]-x0[3:])*.025)
            return np.array(errors)

        result = least_squares(residual, np.clip(x0, lo, hi), bounds=(lo, hi),
                               max_nfev=35, ftol=1e-6)
        if not np.all(np.isfinite(result.x)):
            raise RuntimeError("IK returned non-finite joint targets")
        pose = self.initial.copy()
        pose[:3] = result.x[:3]
        pose[self.leg_qpos] = result.x[3:]
        d.qpos[:] = pose
        self.forward_kinematics(d)
        if any(np.linalg.norm(d.site(side+"_foot").xpos-targets[i]) > .008
               for i, side in enumerate(SIDES)):
            raise RuntimeError("IK foot target residual exceeds 8 mm")
        if np.linalg.norm(d.subtree_com[self.pelvis, :2]-com_xy) > .012:
            raise RuntimeError("IK center-of-mass target residual exceeds 12 mm")
        return pose

    def plan(self):
        previous = self.initial.copy()
        old = Phase("start", 1, 0, 0, 0, "both")
        elapsed = 0.
        result = [(0., previous.copy(), old)]
        for phase in sequence(self.config):
            count = max(1, int(np.ceil(phase.duration*8)))
            for i in range(1, count+1):
                u = smoothstep(i/count)
                weight = old.weight + u*(phase.weight-old.weight)
                left = old.left_lift + u*(phase.left_lift-old.left_lift)
                right = old.right_lift + u*(phase.right_lift-old.right_lift)
                target = self.com0[:2].copy()
                # Align CoM to midfoot y and a slightly forward support center x.
                side = 0 if weight >= 0 else 1
                target += abs(weight)*(self.feet[side, :2] - target)
                # Aim inside the inner half of the support footprint, not exactly
                # at the foot center. This retains margin while reducing body sway.
                target[1] = self.com0[1] + SUPPORT_SHIFT_FRACTION*(target[1]-self.com0[1])
                previous = self.plan_pose(target, left, right, previous)
                result.append((elapsed+phase.duration*i/count, previous.copy(), phase))
            elapsed += phase.duration
            old = phase
        return result

    def contacts(self):
        d = self.data
        forces = dict.fromkeys(SIDES, 0.)
        for c in range(d.ncon):
            contact = d.contact[c]
            g1, g2 = int(contact.geom1), int(contact.geom2)
            if self.ground not in (g1, g2):
                continue
            other = g2 if g1 == self.ground else g1
            force = np.zeros(6)
            mj.mj_contactForce(self.model, d, c, force)
            for side in SIDES:
                if other in self.foot_geoms[side]:
                    forces[side] += abs(float(force[0]))
        return forces

    def control(self, reference, reference_velocity, support, contact_weights=None):
        """Constrained inverse dynamics with joint/CoM PD; ground is the only support."""
        m, d = self.model, self.data
        mj.mj_differentiatePos(m, self.error, 1., d.qpos, reference)
        # PD acceleration tracking; free-root wrench must be supplied by ground contacts.
        desired = 100*self.error + 20*(reference_velocity-d.qvel)
        desired[:3] = 150*self.error[:3] + 25*(reference_velocity[:3]-d.qvel[:3])
        desired[3:6] = 120*self.error[3:6] - 22*d.qvel[3:6]
        upper = self.upper_dof
        desired[upper] = 185*self.error[upper] + 30*(reference_velocity[upper]-d.qvel[upper])
        if support != "both":
            swing = "right" if support == "left" else "left"
            idx = self.leg_dof[swing]
            desired[idx] = 350*self.error[idx] + 36*(reference_velocity[idx]-d.qvel[idx])
        desired = np.clip(desired, -150, 150)
        if hasattr(d, "qM"):
            mj.mj_fullM(m, self.mass, d.qM)
        else:
            mj.mj_fullM(m, d, self.mass)
        generalized = self.mass@desired + d.qfrc_bias - d.qfrc_passive
        matrices = []
        for side in SIDES:
            weight = (1. if support in ("both", side) else 0.) if contact_weights is None else contact_weights[side]
            if weight <= 1e-6:
                continue
            if self.foot_clearance(side) > .012:
                continue
            for g in self.foot_geoms[side]:
                point = d.geom(g).xpos.copy()
                point[2] -= m.geom_size[g, 0]
                if point[2] > .012:
                    continue
                jac = np.zeros((3, m.nv))
                mj.mj_jac(m, d, jac, None, point, int(m.geom_bodyid[g]))
                matrices.append(jac.T*weight)
        if matrices:
            Jt = np.concatenate(matrices, axis=1)
            # The root's generalized forces come from ground contact; solve for them.
            force = np.linalg.lstsq(Jt[:6], generalized[:6], rcond=1e-5)[0]
            generalized -= Jt@force
        # Small bounded wrist posture feedback prevents progressive roll drift.
        w = self.wrist_roll_dof
        generalized[w] += np.clip(8*self.error[w] - .12*d.qvel[w], -2., 2.)
        for a, j, q, v, motor in self.actuators:
            if motor:
                lo, hi = m.jnt_actfrcrange[j] if m.jnt_actfrclimited[j] else (-40,40)
                d.ctrl[a] = np.clip(generalized[v]/m.actuator_gear[a, 0], lo, hi)
            else:
                target = reference[q]
                if m.actuator_ctrllimited[a]:
                    target = np.clip(target, *m.actuator_ctrlrange[a])
                d.ctrl[a] = target

    def run(self, viewer=None, cancel=None, cycles=1, on_cycle=None, restart=False):
        """Repeat without resetting physics; None means until cancellation."""
        if cycles is not None and (not isinstance(cycles, int) or cycles < 1):
            raise ValueError("cycles must be a positive integer or None")
        self.completed_cycles = 0
        self.last_completed_records = []
        if (cancel and cancel()) or (viewer and not viewer.is_running()):
            return "cancelled", []
        plan = self.plan()
        d, m = self.data, self.model
        mj.mj_resetData(m, d)
        d.qpos[:] = self.initial
        mj.mj_forward(m, d)
        records = []
        dt = m.opt.timestep
        finish = plan[-1][0]
        idx = 0
        velocities = np.zeros(m.nv)
        steps = int(np.ceil(finish/dt))
        outcome = "completed"
        wall_start = time.monotonic()
        phase_starts = {}
        phase_start = 0.
        previous_support = "both"
        for phase in sequence(self.config):
            phase_starts[phase.name] = (phase_start, previous_support)
            phase_start += phase.duration
            previous_support = phase.support
        peak_speed = 0.
        peak_torso = 0.
        peak_upper = 0.
        peak_com_lateral = 0.
        peak_torso_lateral = 0.
        cycle_origin = 0.
        last_phase = None
        for i in count():
            cycle_step = i % steps
            if cycle_step == 0 and i:
                idx = 0
                if restart:
                    # Explicit demo replay: restart only between completed cycles.
                    mj.mj_resetData(m, d)
                    d.qpos[:] = self.initial
                    mj.mj_forward(m, d)
                    wall_start = time.monotonic()
                cycle_origin = float(d.time)
                records = []
            if cancel and cancel():
                outcome = "cancelled"
                break
            if viewer and not viewer.is_running():
                outcome = "cancelled"
                break
            t = d.time-cycle_origin
            while idx+1 < len(plan)-1 and t >= plan[idx+1][0]:
                idx += 1
            t0, q0, _ = plan[idx]
            t1, q1, phase = plan[idx+1]
            if viewer and phase.name != last_phase:
                if phase.name == "stand_final":
                    print(f"Idle: both feet down, centered for {self.config.idle:g} s.", flush=True)
                elif phase.name == "shift_left":
                    print("Starting next weight shift.", flush=True)
                last_phase = phase.name
            ratio = np.clip((t-t0)/(t1-t0), 0, 1)
            ref = (1-ratio)*q0+ratio*q1
            mj.mj_differentiatePos(m, velocities, t1-t0, q0, q1)
            phase_start, previous_support = phase_starts[phase.name]
            contact_weights = None
            if phase.support == "both" and previous_support != "both":
                # Reintroduce the newly landed foot gradually, avoiding a contact
                # force allocation step at the start of the weight transfer.
                blend = smoothstep((t-phase_start)/.60)
                contact_weights = {side: 1. if side == previous_support else blend
                                   for side in SIDES}
            self.control(ref, velocities, phase.support, contact_weights)
            mj.mj_step(m, d)
            if not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()
                    and np.isfinite(d.ctrl).all()):
                outcome = "invalid_state"
                break
            torso_rotation = self.torso0.T @ d.xmat[self.torso_id].reshape(3, 3)
            torso_deg = float(np.degrees(np.arccos(
                np.clip((np.trace(torso_rotation)-1)/2, -1, 1))))
            peak_torso = max(peak_torso, torso_deg)
            peak_upper = max(peak_upper, float(np.degrees(
                np.max(np.abs(d.qpos[self.upper_qpos]-self.initial[self.upper_qpos])))))
            peak_speed = max(peak_speed, float(np.max(np.abs(d.qvel[6:]))))
            peak_com_lateral = max(peak_com_lateral, abs(float(
                d.subtree_com[self.pelvis, 1]-self.com0[1])))
            peak_torso_lateral = max(peak_torso_lateral, abs(float(
                d.xpos[self.torso_id, 1]-self.torso_y0)))
            if d.qpos[2] < .65 or torso_deg > 35:
                outcome = "fell"
                break
            if cycle_step % 20 == 0 or cycle_step == steps-1:
                forces = self.contacts()
                records.append({"time": float(d.time-cycle_origin), "phase": phase.name,
                                "left_clearance": self.foot_clearance("left"),
                                "right_clearance": self.foot_clearance("right"),
                                "left_force": forces["left"], "right_force": forces["right"],
                                "com_y": float(d.subtree_com[self.pelvis, 1]),
                                "base_height": float(d.qpos[2]),
                                "torso_y": float(d.xpos[self.torso_id, 1]),
                                "com_lateral_m": peak_com_lateral,
                                "torso_lateral_m": peak_torso_lateral,
                                "torso_angle_deg": peak_torso,
                                "upper_joint_error_deg": peak_upper,
                                "joint_speed_rad_s": peak_speed})
                peak_torso = peak_upper = peak_speed = 0.
                peak_com_lateral = peak_torso_lateral = 0.
            if viewer and cycle_step % 20 == 0:
                viewer.sync()
                time.sleep(max(0., wall_start + d.time - time.monotonic()))
            if cycle_step == steps-1:
                self.completed_cycles += 1
                self.last_completed_records = records.copy()
                checks = evaluate("completed", records, self.config.hold, self.config.lift, self.config.idle)
                if on_cycle:
                    on_cycle(self.completed_cycles, checks, records)
                if not all(checks.values()):
                    outcome = "validation_failed"
                    break
                if cycles is not None and self.completed_cycles >= cycles:
                    break
        return outcome, records


def evaluate(outcome, records, expected_hold=2.0, expected_lift=0.16, expected_idle=4.0):
    """Verify real simulated clearance and contact, not just elapsed time."""
    checks = {"sequence_completed": outcome == "completed"}
    for support, swing in (("left", "right"), ("right", "left")):
        samples = [s for s in records if s["phase"] == f"hold_{support}"]
        duration = samples[-1]["time"]-samples[0]["time"] if len(samples)>1 else 0.
        checks[f"{support}_single_support"] = (
            duration >= expected_hold-.05 and
            all(s[swing+"_clearance"] >= max(.01, .60*expected_lift) and s[swing+"_force"] < 1.
                and s[support+"_force"] > 100. and s["base_height"] > .65 for s in samples)
        )
    final = [s for s in records if s["phase"] == "stand_final"]
    checks["returned_to_double_support"] = bool(final) and (
        final[-1]["left_force"] > 100. and final[-1]["right_force"] > 100.)
    # A genuine idle pause is verified by both feet loading the ground and the
    # final second being centered, upright, and nearly stationary.
    idle_duration = final[-1]["time"]-final[0]["time"] if len(final) > 1 else 0.
    settled = [s for s in final if s["time"] >= final[-1]["time"]-1.] if final else []
    checks["neutral_idle"] = idle_duration >= expected_idle-.05 and bool(settled) and all(
        s["left_force"] > 100. and s["right_force"] > 100.
        and abs(s.get("left_clearance", np.inf)) <= .005
        and abs(s.get("right_clearance", np.inf)) <= .005
        and s.get("com_lateral_m", np.inf) <= .02
        and s.get("torso_angle_deg", np.inf) <= 1.5
        and s.get("joint_speed_rad_s", np.inf) <= .20
        and .35 <= s["left_force"]/(s["left_force"]+s["right_force"]) <= .65
        for s in settled)
    # Peak statistics capture every physics step, not merely the displayed frames.
    checks["upright_torso"] = bool(records) and all(
        np.isfinite(s.get("torso_angle_deg", np.nan)) and s["torso_angle_deg"] <= 3.
        for s in records)
    checks["quiet_upper_body"] = bool(records) and all(
        np.isfinite(s.get("upper_joint_error_deg", np.nan)) and s["upper_joint_error_deg"] <= 6.
        for s in records)
    checks["bounded_joint_speed"] = bool(records) and all(
        np.isfinite(s.get("joint_speed_rad_s", np.nan)) and s["joint_speed_rad_s"] <= 4.
        for s in records)
    checks["limited_lateral_sway"] = bool(records) and all(
        np.isfinite(s.get("com_lateral_m", np.nan))
        and np.isfinite(s.get("torso_lateral_m", np.nan))
        and s["com_lateral_m"] <= .08 and s["torso_lateral_m"] <= .095
        for s in records)
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--lift", type=float, default=Config().lift)
    parser.add_argument("--hold", type=float, default=2.)
    parser.add_argument("--idle", type=float, default=Config().idle, help="Neutral standing pause in seconds")
    parser.add_argument("--viewer", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--once", action="store_true", help="Run exactly one cycle")
    mode.add_argument("--cycles", type=int, help="Run a fixed number of cycles")
    replay = parser.add_mutually_exclusive_group()
    replay.add_argument("--restart-each-cycle", action="store_true",
                        help="Begin every completed demo from neutral stance")
    replay.add_argument("--continuous", action="store_true",
                        help="Keep physics state across cycles; stop on validation failure")
    parser.add_argument("--output", type=Path, default=ROOT/"artifacts"/"report.json")
    args = parser.parse_args()
    try:
        config = Config(lift=args.lift, hold=args.hold, idle=args.idle)
    except ValueError as error:
        parser.error(str(error))
    if args.cycles is not None and args.cycles < 1:
        parser.error("--cycles must be positive")
    cycles = args.cycles if args.cycles is not None else (None if args.viewer and not args.once else 1)
    restart = args.restart_each_cycle
    sim = BalanceSimulation(config, args.model)
    stop = threading.Event()

    def listen_for_stop():
        for line in sys.stdin:
            if line.strip().lower() in ("stop", "quit", "q"):
                stop.set()
                return

    def cycle_complete(number, checks, records):
        report = {"outcome": "completed", "completed_cycles": number, "restart_between_cycles": restart,
                  "checks": checks, "samples": records}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2))
        print(f"Cycle {number}: {sum(checks.values())}/{len(checks)} checks passed.",
              flush=True)

    if args.viewer and cycles is None:
        print("Repeating balance demo (neutral restart between cycles)." if restart else
              "Repeating continuous balance demo (no reset).", flush=True)
        print("Close viewer, press Ctrl+C, or type stop and Enter.",
              flush=True)
        threading.Thread(target=listen_for_stop, daemon=True).start()
    try:
        if args.viewer:
            from mujoco import viewer
            with viewer.launch_passive(sim.model, sim.data) as v:
                v.cam.type = mj.mjtCamera.mjCAMERA_FREE
                v.cam.lookat[:] = [0, 0, 0.85]
                v.cam.distance = 3.1
                v.cam.azimuth = 180
                v.cam.elevation = -7
                outcome, records = sim.run(v, cancel=stop.is_set, cycles=cycles,
                                           on_cycle=cycle_complete, restart=restart)
        else:
            outcome, records = sim.run(cycles=cycles, on_cycle=cycle_complete, restart=restart)
    except KeyboardInterrupt:
        print("Cancelled simulation")
        return 130
    # An intentional stop after a full successful cycle is not a failure.
    # Keep the previous complete cycle's report rather than grading a partial one.
    if outcome == "cancelled" and sim.completed_cycles:
        records = sim.last_completed_records
        checks = evaluate("completed", records, args.hold, args.lift, args.idle)
    else:
        checks = evaluate(outcome, records, args.hold, args.lift, args.idle)
    report = {"outcome": outcome, "completed_cycles": sim.completed_cycles, "restart_between_cycles": restart,
              "checks": checks, "samples": records}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(outcome, "samples:", len(records), "report:", args.output)
    print("Acceptance:", checks)
    if records:
        print("Peak torso rotation:", max(s["torso_angle_deg"] for s in records), "deg")
        print("Peak upper joint deviation:",
              max(s["upper_joint_error_deg"] for s in records), "deg")
        print("Peak joint speed:", max(s["joint_speed_rad_s"] for s in records), "rad/s")
        print("Peak lateral CoM displacement:",
              max(s["com_lateral_m"] for s in records), "m")
        print("Peak lateral torso displacement:",
              max(s["torso_lateral_m"] for s in records), "m")
    for phase, foot in (("hold_left", "right"), ("hold_right", "left")):
        samples = [item for item in records if item["phase"] == phase]
        if samples:
            print(phase, "lifted foot clearance", min(s[foot+"_clearance"] for s in samples),
                  "to", max(s[foot+"_clearance"] for s in samples), "m")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
