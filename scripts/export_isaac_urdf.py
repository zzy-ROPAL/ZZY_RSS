#!/usr/bin/env python3
"""Export a weld-patch case as ONE URDF file for Isaac Sim (or any URDF viewer).

    python3 scripts/export_isaac_urdf.py --case two-chart --schunk PATH

Writes, from the SAME parameters the proofs use, into assets/isaac/<case>/:

    <case>.urdf   everything in one file: the LWA 4D arm (kinematics and joint
                  limits of ArmParams, the URDF values of the real robot), the
                  obstacle boxes (collision), and the weld patch with its start /
                  goal edges (visual only: the tool touches it)
    meshes/       the robot's STL meshes (with --schunk). URDF stores only a
                  file name for a mesh, never the mesh itself, so this folder
                  must stay next to the .urdf
    task.json     the patch, the boxes, and a start and a goal posture
                  (joint values for this URDF, radians)

With --schunk PATH (a checkout of ipa320/schunk_modular_robotics, Apache 2.0)
the arm is the official LWA 4D chain (lwa4d.urdf.xacro,
use_factory_settings:=false) with its STL meshes as VISUALS and the planner's
capsules as COLLISION, so the robot looks real and collides exactly as in the
proof. Without it the arm is drawn as the capsules (no external files at all).
Either way the joint values equal the planner's (checked: same FK on 202
postures).

--split also writes the older separate files (lwa4d_capsule.urdf, scene.urdf,
world.urdf, world_real.urdf).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_recursive import CASES  # noqa: E402
from zzy_rss.arm import SIGN_BRANCHES, SrsArm, rot_y, rot_z  # noqa: E402
from zzy_rss.page3 import choose_start_theta  # noqa: E402
from zzy_rss.params import Config, Page3Params, SceneParams  # noqa: E402
from zzy_rss.scene import Scene  # noqa: E402
from zzy_rss.weld import WeldSurface  # noqa: E402

# Rough masses (kg) per link, only for the simulator.
MASS = {"link1": 3.0, "link2": 2.5, "link3": 1.5, "link4": 2.0, "link5": 1.0,
        "link6": 1.0, "link7": 0.5}
GREY, DARK, PEDESTAL = "0.85 0.85 0.85 1", "0.23 0.23 0.23 1", "0.55 0.55 0.55 1"
CUBE_RGBA = ["0.95 0.82 0.18 1", "0.84 0.16 0.16 1", "0.95 0.82 0.18 1", "0.84 0.16 0.16 1"]


def f(x) -> str:
    return " ".join(f"{float(v):.6g}" for v in np.atleast_1d(x))


def rpy_of(R: np.ndarray) -> np.ndarray:
    """URDF roll-pitch-yaw (R = Rz(y) Ry(p) Rx(r))."""
    p = np.arcsin(-np.clip(R[2, 0], -1, 1))
    if abs(np.cos(p)) > 1e-9:
        r, y = np.arctan2(R[2, 1], R[2, 2]), np.arctan2(R[1, 0], R[0, 0])
    else:
        r, y = np.arctan2(-R[1, 2], R[1, 1]), 0.0
    return np.array([r, p, y])


def material(parent, name, rgba):
    m = ET.SubElement(parent, "material", name=name)
    ET.SubElement(m, "color", rgba=rgba)


def shape(parent, tag, geom: tuple, xyz=(0, 0, 0), rpy=(0, 0, 0), mat=None):
    """<visual> or <collision> with one primitive: ('cylinder', r, L) /
    ('sphere', r) / ('box', size3)."""
    el = ET.SubElement(parent, tag)
    ET.SubElement(el, "origin", xyz=f(xyz), rpy=f(rpy))
    g = ET.SubElement(el, "geometry")
    if geom[0] == "cylinder":
        ET.SubElement(g, "cylinder", radius=f(geom[1]), length=f(geom[2]))
    elif geom[0] == "sphere":
        ET.SubElement(g, "sphere", radius=f(geom[1]))
    else:
        ET.SubElement(g, "box", size=f(geom[1]))
    if mat is not None and tag == "visual":
        ET.SubElement(el, "material", name=mat)
    return el


def inertial(link, m, com=(0, 0, 0), r=0.05, L=0.0):
    """Solid cylinder along z (a point-ish blob when L = 0)."""
    ixx = m * (3 * r * r + L * L) / 12.0
    izz = m * r * r / 2.0
    el = ET.SubElement(link, "inertial")
    ET.SubElement(el, "origin", xyz=f(com), rpy="0 0 0")
    ET.SubElement(el, "mass", value=f(m))
    ET.SubElement(el, "inertia", ixx=f(ixx), ixy="0", ixz="0", iyy=f(ixx), iyz="0", izz=f(izz))


def capsule(link, r, L, mat, collide=True):
    """Capsule from the link origin along +z for length L: cylinder + end spheres."""
    parts = [(("sphere", r), (0, 0, 0)), (("sphere", r), (0, 0, L))]
    if L > 0:
        parts.insert(0, (("cylinder", r, L), (0, 0, L / 2)))
    for g, xyz in parts:
        shape(link, "visual", g, xyz, mat=mat)
        if collide:
            shape(link, "collision", g, xyz)


def add_arm(robot, ap, prefix=""):
    """The S-R-S chain of arm.py. Returns the name of the base link."""
    n = lambda s: prefix + s  # noqa: E731
    base = ET.SubElement(robot, "link", name=n("base_link"))
    # Pedestal from the floor to the shoulder: drawing only (the planner has no
    # base geometry), so no collision element.
    shape(base, "visual", ("cylinder", 0.075, ap.d_bs), (0, 0, ap.d_bs / 2), mat="pedestal")
    inertial(base, 5.0, (0, 0, ap.d_bs / 2), 0.075, ap.d_bs)
    # (joint, parent, child, origin z, axis)
    chain = [("joint1", "base_link", "link1", 0.0, "0 0 1"),
             ("joint2", "link1", "link2", ap.d_bs, "0 1 0"),
             ("joint3", "link2", "link3", 0.0, "0 0 1"),
             ("joint4", "link3", "link4", ap.d_se, "0 1 0"),
             ("joint5", "link4", "link5", 0.0, "0 0 1"),
             ("joint6", "link5", "link6", ap.d_ew, "0 1 0"),
             ("joint7", "link6", "link7", 0.0, "0 0 1")]
    geom = {  # link: (capsule radius, length along +z, collide)
        "link2": (ap.r_upper_arm, ap.d_se),   # shoulder -> elbow
        "link4": (ap.r_forearm, ap.d_ew),     # elbow -> wrist
        "link7": (ap.r_tool, ap.d_wt),        # wrist -> tool
    }
    for k, (jn, parent, child, z, axis) in enumerate(chain):
        link = ET.SubElement(robot, "link", name=n(child))
        if child in geom:
            r, L = geom[child]
            capsule(link, r, L, "link")
            inertial(link, MASS[child], (0, 0, L / 2), r, L)
        else:
            inertial(link, MASS[child], (0, 0, 0), 0.05, 0.0)
        # Joint spheres, drawing only (as fig_scene3d.py).
        if child in ("link2", "link4", "link6"):
            jr = {"link2": ap.r_upper_arm * 1.25, "link4": ap.r_upper_arm * 1.2,
                  "link6": ap.r_forearm * 1.2}[child]
            shape(link, "visual", ("sphere", jr), mat="joint")
        j = ET.SubElement(robot, "joint", name=n(jn), type="revolute")
        ET.SubElement(j, "parent", link=n(parent))
        ET.SubElement(j, "child", link=n(child))
        ET.SubElement(j, "origin", xyz=f((0, 0, z)), rpy="0 0 0")
        ET.SubElement(j, "axis", xyz=axis)
        ET.SubElement(j, "limit", lower=f(ap.q_min[k]), upper=f(ap.q_max[k]),
                      effort="100", velocity="1.2")
        ET.SubElement(j, "dynamics", damping="1.0", friction="0.0")
    tool = ET.SubElement(robot, "link", name=n("tool_tip"))
    inertial(tool, 0.01, r=0.005)
    j = ET.SubElement(robot, "joint", name=n("tool_joint"), type="fixed")
    ET.SubElement(j, "parent", link=n("link7"))
    ET.SubElement(j, "child", link=n("tool_tip"))
    ET.SubElement(j, "origin", xyz=f((0, 0, ap.d_wt)), rpy="0 0 0")
    return n("base_link")


def add_scene(robot, root, obstacles, surf):
    """Boxes (collision) and the weld patch (visual only), fixed to `root`."""
    def fixed(child, xyz, rpy=(0, 0, 0)):
        j = ET.SubElement(robot, "joint", name=f"{child}_joint", type="fixed")
        ET.SubElement(j, "parent", link=root)
        ET.SubElement(j, "child", link=child)
        ET.SubElement(j, "origin", xyz=f(xyz), rpy=f(rpy))

    for k, b in enumerate(obstacles):
        name = f"obstacle_{b.label}"
        material(robot, f"cube{k}", CUBE_RGBA[k % len(CUBE_RGBA)])
        link = ET.SubElement(robot, "link", name=name)
        size = 2 * np.asarray(b.half_extent, float)
        shape(link, "visual", ("box", size), mat=f"cube{k}")
        shape(link, "collision", ("box", size))
        inertial(link, 1.0, r=0.05)
        fixed(name, b.center)
    # The patch is a parallelogram p0 + u du + v dv; here a rectangle (du, dv
    # orthogonal), drawn as a 2 mm plate in its own frame.
    du, dv = surf.du, surf.dv
    ex, ey = du / np.linalg.norm(du), dv / np.linalg.norm(dv)
    R = np.column_stack([ex, ey, np.cross(ex, ey)])
    for name, u0, u1, rgba, th in (("weld_patch", 0.0, 1.0, "0.96 0.64 0.38 0.6", 0.002),
                                   ("start_edge", 0.0, 0.01, "0.16 0.62 0.56 1", 0.004),
                                   ("goal_edge", 0.99, 1.0, "0.76 0.07 0.12 1", 0.004)):
        material(robot, name, rgba)
        link = ET.SubElement(robot, "link", name=name)
        size = (np.linalg.norm(du) * (u1 - u0), np.linalg.norm(dv), th)
        shape(link, "visual", ("box", size), mat=name)
        inertial(link, 0.1, r=0.01)
        fixed(name, surf.position((u0 + u1) / 2, 0.5), rpy_of(R))


# The official chain (lwa4d.urdf.xacro, all axes +z): (origin xyz, origin rpy).
REAL_CHAIN = [((0, 0, 0), (0, 0, 0)),
              ((0, 0, 0.240), (-np.pi / 2, -np.pi / 2, 0)),
              ((0, 0, 0), (np.pi / 2, 0, np.pi / 2)),
              ((0, 0, 0.328), (-np.pi / 2, -np.pi / 2, 0)),
              ((0, 0, 0), (np.pi / 2, 0, np.pi / 2)),
              ((0, 0, 0.323), (-np.pi / 2, -np.pi / 2, 0)),
              ((0, 0, 0), (np.pi / 2, 0, np.pi / 2))]
SCHUNK_GREY, SCHUNK_BLACK = "0.79 0.81 0.83 1", "0.12 0.12 0.12 1"


def add_arm_real(robot, ap):
    """The official LWA 4D chain with its meshes (visual) and the planner's
    capsules (collision). Capsules hang on the link whose +z runs along the
    segment: link3 (shoulder -> elbow), link5 (elbow -> wrist), link7 (tool)."""
    material(robot, "schunk_grey", SCHUNK_GREY)
    material(robot, "schunk_black", SCHUNK_BLACK)
    base = ET.SubElement(robot, "link", name="arm_base_link")
    inertial(base, 0.1, r=0.05)
    caps = {3: (ap.r_upper_arm, ap.d_se), 5: (ap.r_forearm, ap.d_ew), 7: (ap.r_tool, ap.d_wt)}
    parent = "arm_base_link"
    for k, (xyz, rpy) in enumerate(REAL_CHAIN, start=1):
        name = f"arm_{k}_link"
        link = ET.SubElement(robot, "link", name=name)
        v = ET.SubElement(link, "visual")
        ET.SubElement(v, "origin", xyz="0 0 0", rpy="0 0 0")
        ET.SubElement(ET.SubElement(v, "geometry"), "mesh", filename=f"meshes/{name}.stl")
        ET.SubElement(v, "material", name="schunk_grey" if k % 2 else "schunk_black")
        if k in caps:
            r, L = caps[k]
            for g, c in ((("cylinder", r, L), (0, 0, L / 2)), (("sphere", r), (0, 0, 0)),
                         (("sphere", r), (0, 0, L))):
                shape(link, "collision", g, c)
        inertial(link, MASS[f"link{k}"], (0, 0, 0), 0.05, 0.0)
        j = ET.SubElement(robot, "joint", name=f"arm_{k}_joint", type="revolute")
        ET.SubElement(j, "parent", link=parent)
        ET.SubElement(j, "child", link=name)
        ET.SubElement(j, "origin", xyz=f(xyz), rpy=f(rpy))
        ET.SubElement(j, "axis", xyz="0 0 1")
        ET.SubElement(j, "limit", lower=f(ap.q_min[k - 1]), upper=f(ap.q_max[k - 1]),
                      effort="100", velocity="0.43")
        ET.SubElement(j, "dynamics", damping="1.0", friction="0.0")
        parent = name
    ee = ET.SubElement(robot, "link", name="arm_ee_link")
    inertial(ee, 0.01, r=0.005)
    j = ET.SubElement(robot, "joint", name="arm_ee_joint", type="fixed")
    ET.SubElement(j, "parent", link="arm_7_link")
    ET.SubElement(j, "child", link="arm_ee_link")
    ET.SubElement(j, "origin", xyz=f((0, 0, ap.d_wt)), rpy="0 0 0")
    return "arm_base_link"


def real_fk(q):
    """Link-frame origins of the official chain: shoulder = link2, elbow = link4,
    wrist = link6, tool = ee; and the tool rotation."""
    p, R, out = np.zeros(3), np.eye(3), {}
    for k, ((xyz, rpy), qi) in enumerate(zip(REAL_CHAIN, q), start=1):
        p = p + R @ np.array(xyz)
        r, pp, y = rpy
        R = R @ (rot_z(y) @ rot_y(pp) @ _rot_x(r)) @ rot_z(qi)
        out[k] = p.copy()
    return dict(shoulder=out[2], elbow=out[4], wrist=out[6], tool=p + R @ np.array([0, 0, 0.0824]),
                R07=R)


def _rot_x(a):
    c, s_ = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s_], [0, s_, c]])


def write(robot, path):
    ET.indent(robot, space="  ")
    ET.ElementTree(robot).write(path, xml_declaration=True, encoding="utf-8")


def urdf_fk(path, q, tip="tool_tip"):
    """World position of every link origin, from the URDF alone (rpy = 0 joints)."""
    tree = ET.parse(path).getroot()
    joints = {j.find("child").get("link"): j for j in tree.findall("joint")}
    pos = {}

    def pose(link):
        if link not in joints:
            return np.zeros(3), np.eye(3)
        j = joints[link]
        p, R = pose(j.find("parent").get("link"))
        o = np.array([float(v) for v in j.find("origin").get("xyz").split()])
        p = p + R @ o
        if j.get("type") == "revolute":
            k = int(j.get("name")[-1]) - 1
            ax = j.find("axis").get("xyz")
            R = R @ (rot_z(q[k]) if ax == "0 0 1" else rot_y(q[k]))
        return p, R

    for name in ("link2", "link4", "link6", tip):
        pos[name] = pose(name)
    return pos


def main() -> None:
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--case", choices=sorted(CASES), default="two-chart")
    ap_.add_argument("--out", default=None)
    ap_.add_argument("--schunk", default=None,
                     help="checkout of ipa320/schunk_modular_robotics: draw the real robot meshes")
    ap_.add_argument("--split", action="store_true",
                     help="also write the separate arm / scene / world files")
    args = ap_.parse_args()
    out = Path(args.out or f"assets/isaac/{args.case.replace('-', '_')}")
    out.mkdir(parents=True, exist_ok=True)

    sp, obstacles, start_signs, verdict = CASES[args.case]
    cfg = dataclasses.replace(Config(), scene=SceneParams(gap_open=True, obstacles=tuple(obstacles)))
    arm, scene, p3, surf = SrsArm(cfg.arm), Scene(cfg.arm, cfg.scene), Page3Params(), WeldSurface(sp)
    ap = cfg.arm

    def new_robot(name):
        r = ET.Element("robot", name=name)
        material(r, "link", GREY)
        material(r, "joint", DARK)
        material(r, "pedestal", PEDESTAL)
        return r

    import tempfile
    tmp = Path(tempfile.mkdtemp())
    single = out / f"{args.case.replace('-', '_')}.urdf"
    for old in ("lwa4d_capsule.urdf", "scene.urdf", "world.urdf", "world_real.urdf"):
        if not args.split and (out / old).exists():
            (out / old).unlink()

    if args.split:
        arm_urdf = new_robot("lwa4d_capsule")
        add_arm(arm_urdf, ap)
        write(arm_urdf, out / "lwa4d_capsule.urdf")
        scene_urdf = ET.Element("robot", name=f"{args.case}_scene")
        ET.SubElement(scene_urdf, "link", name="world")
        add_scene(scene_urdf, "world", obstacles, surf)
        write(scene_urdf, out / "scene.urdf")

    world = new_robot(f"{args.case}_world")
    ET.SubElement(world, "link", name="world")
    base = add_arm(world, ap)
    j = ET.SubElement(world, "joint", name="world_to_base", type="fixed")
    ET.SubElement(j, "parent", link="world")
    ET.SubElement(j, "child", link=base)
    ET.SubElement(j, "origin", xyz="0 0 0", rpy="0 0 0")
    add_scene(world, "world", obstacles, surf)
    write(world, tmp / "world.urdf")          # for the FK check below
    if args.split:
        write(world, out / "world.urdf")
    if not args.schunk:
        world.set("name", args.case.replace("-", "_"))
        write(world, single)

    if args.schunk:
        import shutil
        src = Path(args.schunk) / "schunk_description" / "meshes" / "lwa4d"
        (out / "meshes").mkdir(exist_ok=True)
        for k in range(1, 8):
            shutil.copy(src / f"arm_{k}_link.stl", out / "meshes" / f"arm_{k}_link.stl")
        lic = Path(args.schunk) / "LICENSE"
        if lic.exists():
            shutil.copy(lic, out / "meshes" / "LICENSE_schunk_description")
        real = new_robot(args.case.replace("-", "_"))
        ET.SubElement(real, "link", name="world")
        rb = add_arm_real(real, ap)
        j = ET.SubElement(real, "joint", name="world_to_base", type="fixed")
        ET.SubElement(j, "parent", link="world")
        ET.SubElement(j, "child", link=rb)
        ET.SubElement(j, "origin", xyz="0 0 0", rpy="0 0 0")
        add_scene(real, "world", obstacles, surf)
        write(real, single)
        if args.split:
            write(real, out / "world_real.urdf")

    # Start posture (as the proofs choose it) and one valid goal posture.
    def posture(u, signs_list):
        p = dataclasses.replace(p3, start_u=u)
        for sg in signs_list:
            th = choose_start_theta(cfg, arm, surf, scene, tuple(sg), p)
            if th is None:
                continue
            pos, rot = surf.pose(u, p3.start_v)
            r = arm.ik_branch(pos, rot, th, tuple(sg))
            if r.ok:
                return dict(u=u, v=p3.start_v, chart="".join("+" if s > 0 else "-" for s in sg),
                            arm_angle_rad=float(th), q=[float(x) for x in r.q])
        return None

    start = posture(p3.start_u, [start_signs])
    goal = posture(1.0, [start_signs] + [s for s in SIGN_BRANCHES if tuple(s) != tuple(start_signs)])

    # Check: URDF forward kinematics == SrsArm.frames on random and task postures.
    rng = np.random.default_rng(0)
    qs = [rng.uniform(arm.q_min, arm.q_max) for _ in range(200)]
    qs += [np.array(s["q"]) for s in (start, goal) if s]
    err = 0.0
    for q in qs:
        F = arm.frames(q)
        P = urdf_fk(tmp / "world.urdf", q)
        for a, b in (("link2", "shoulder"), ("link4", "elbow"), ("link6", "wrist"), ("tool_tip", "tool")):
            err = max(err, float(np.linalg.norm(P[a][0] - F[b])))
        err = max(err, float(np.abs(P["tool_tip"][1] - F["R07"]).max()))
    assert err < 1e-9, f"URDF FK differs from SrsArm by {err}"
    if args.schunk:
        e2 = 0.0
        for q in qs:
            F, G = arm.frames(q), real_fk(q)
            e2 = max(e2, max(float(np.linalg.norm(G[k] - F[k]))
                             for k in ("shoulder", "elbow", "wrist", "tool")),
                     float(np.abs(G["R07"] - F["R07"]).max()))
        assert e2 < 1e-9, f"official chain differs from SrsArm by {e2}"
        print(f"[urdf] official LWA 4D chain vs SrsArm: max error {e2:.1e} (same joint values)")
    for s in (start, goal):
        if s:
            p, R = arm.fk(np.array(s["q"]))
            tp, tR = surf.pose(s["u"], s["v"])
            s["tool_error_m"] = float(np.linalg.norm(p - tp))
            s["collision_free"] = bool(scene.check(arm.frames(np.array(s["q"]))).clearance > 0)

    task = dict(
        case=args.case, verdict=verdict,
        note=f"Joint values are for {single.name} (radians, joint 1..7 in order). "
             "Collision geometry is the planner's capsule model; the pedestal and the weld "
             "patch are visual only.",
        patch=dict(p0=list(map(float, surf.p0)), p1=list(map(float, surf.p1)),
                   sweep=list(map(float, surf.dv)),
                   tool_rotation=surf.rot.tolist(),
                   meaning="tool tip at p0 + u (p1 - p0) + v sweep, u = 0 start edge, "
                           "u = 1 goal edge; tool z-axis = tool_rotation[:, 2]"),
        obstacles=[dict(label=b.label, center=list(b.center), half_extent=list(b.half_extent))
                   for b in obstacles],
        start=start, goal_example=goal,
        joint_limits=dict(lower=list(ap.q_min), upper=list(ap.q_max)),
    )
    (out / "task.json").write_text(json.dumps(task, indent=2))
    print(f"[urdf] wrote {single} and {out / 'task.json'}"
          + (f" (meshes in {out / 'meshes'})" if args.schunk else ""))
    print(f"[urdf] URDF FK vs SrsArm: max error {err:.1e} over {len(qs)} postures")
    for k in ("start", "goal_example"):
        s = task[k]
        if s:
            print(f"[urdf] {k}: chart {s['chart']}, tool error {s['tool_error_m']:.1e} m, "
                  f"collision free {s['collision_free']}, q = {np.round(s['q'], 4).tolist()}")


if __name__ == "__main__":
    main()
