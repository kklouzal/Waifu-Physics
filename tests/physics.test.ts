import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import * as THREE from "three";
import {
  BODY_STATE_FLOATS,
  buildRagdollSpec,
  segmentDistance,
  DEFAULT_HIP_RANGE,
  DRIVE_FLOATS,
  FRAME_FLOATS,
  loadPhysicsEngine,
  MAX_WORLD_BODIES,
  PhysicsInputError,
  PoseBinding,
  Ragdoll,
  RagdollSpecError,
  withFootSole,
  type PhysicsEngine
} from "../src/index.js";
import { limbMiddle } from "../src/humanoid-ragdoll.js";
import { syntheticHumanoid, type SyntheticOptions } from "./synthetic-humanoid.js";

const wasm = (name: string) => readFile(new URL(`../wasm/${name}`, import.meta.url));
const engines = new Map<string, Promise<PhysicsEngine>>();
function engine(build: "simd" | "scalar" = "simd"): Promise<PhysicsEngine> {
  let e = engines.get(build);
  if (!e) {
    e = loadPhysicsEngine({ simd: () => wasm("box3d.simd.wasm"), scalar: () => wasm("box3d.scalar.wasm"), prefer: build });
    engines.set(build, e);
  }
  return e;
}

function rig(options: SyntheticOptions = {}) {
  const h = syntheticHumanoid(options);
  const spec = buildRagdollSpec(h.bones, [h.mesh], h.root);
  return { ...h, spec };
}

function restFrames(spec: ReturnType<typeof rig>["spec"], scale = 1, lift = 0): Float32Array {
  const out = new Float32Array(spec.bodies.length * FRAME_FLOATS);
  spec.bodies.forEach((b, i) => {
    out.set([b.position.x * scale, b.position.y * scale - spec.soleY * scale + lift, b.position.z * scale, b.quaternion.x, b.quaternion.y, b.quaternion.z, b.quaternion.w], i * FRAME_FLOATS);
  });
  return out;
}

test("both module builds load and create worlds", async () => {
  for (const build of ["simd", "scalar"] as const) {
    const e = await engine(build);
    assert.equal(e.build, build);
    const w = e.createWorld();
    assert.ok(w.addStaticBox([0, -0.5, 0, 0, 0, 0, 1], [5, 0.5, 5]) >= 0);
    w.dispose();
    assert.equal(e.worldCount, 0);
  }
});

test("a failed module instantiation rejects the load (it does not hang)", async () => {
  // Not a wasm module, and a fetch answered with an error: both builds' sources.
  const bad = new Uint8Array([0, 97, 115, 109, 9, 9, 9, 9]);
  for (const prefer of ["simd", "scalar"] as const) {
    let timer: NodeJS.Timeout | undefined;
    const hang = new Promise<"hang">((resolve) => (timer = setTimeout(() => resolve("hang"), 5000)));
    const outcome = await Promise.race([loadPhysicsEngine({ simd: bad, scalar: bad, prefer }).then(() => "loaded", (error: unknown) => error), hang]);
    clearTimeout(timer);
    assert.ok(outcome instanceof Error, `${prefer}: ${String(outcome)}`);
    assert.match(outcome.message, new RegExp(`wasm instantiation failed \\(${prefer} build\\)`));
  }
  const notFound = new Response("missing", { status: 404 });
  await assert.rejects(loadPhysicsEngine({ simd: notFound, scalar: notFound, prefer: "scalar" }), /wasm fetch failed \(404/);
});

test("a valid module with incompatible exports rejects promptly and a fresh load succeeds", { timeout: 5000 }, async () => {
  const empty = new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0]);
  assert.ok(WebAssembly.validate(empty));
  for (const prefer of ["simd", "scalar"] as const) {
    await assert.rejects(loadPhysicsEngine({ simd: empty, scalar: empty, prefer }), new RegExp(`wasm instantiation failed .*${prefer} build`));
    const fresh = await loadPhysicsEngine({ simd: () => wasm("box3d.simd.wasm"), scalar: () => wasm("box3d.scalar.wasm"), prefer });
    fresh.createWorld().dispose();
    fresh.dispose();
  }
});

test("the boundary rejects non-finite values, bad quaternions, bad indices and sizes", async () => {
  const e = await engine();
  const w = e.createWorld();
  const capsule = { c1: [0, 0, 0], c2: [0, 0.2, 0], radius: 0.05, density: 1000 };
  assert.throws(() => w.addCapsule([Number.NaN, 0, 0, 0, 0, 0, 1], capsule), (err: unknown) => err instanceof PhysicsInputError && err.code === -2);
  assert.throws(() => w.addCapsule([0, 0, 0, 0, 0, 0, 2], capsule), (err: unknown) => err instanceof PhysicsInputError && err.code === -3);
  assert.throws(() => w.addCapsule([0, 0, 0, 0, 0, 0, 1], { ...capsule, radius: 0 }), (err: unknown) => err instanceof PhysicsInputError && err.code === -5);
  assert.throws(() => w.addCapsule([0, 0, 0, 0, 0, 0, 1], { ...capsule, c2: [0, Infinity, 0] }), PhysicsInputError);
  // Near-unit quaternions are normalised (decomposed world rotations of scaled parents).
  const a = w.addCapsule([0, 1, 0, 0, 0, 0, 1.005], capsule);
  const b = w.addCapsule([0, 1.3, 0, 0, 0, 0, 1], capsule);
  const out = new Float32Array(BODY_STATE_FLOATS);
  w.read(a, 1, out);
  assert.ok(Math.abs(Math.hypot(out[3]!, out[4]!, out[5]!, out[6]!) - 1) < 1e-6);
  assert.throws(() => w.addSpherical(a, 99, new Array(14).fill(0).map((_, i) => (i % 7 === 6 ? 1 : 0)), 1, -1, 1, 0), (err: unknown) => err instanceof PhysicsInputError && err.code === -4);
  assert.throws(() => w.addSpherical(a, b, new Array(14).fill(0).map((_, i) => (i % 7 === 6 ? 1 : 0)), 1, 1, -1, 0), PhysicsInputError);
  assert.throws(() => w.step(Number.NaN), PhysicsInputError);
  assert.throws(() => w.step(0), PhysicsInputError);
  assert.throws(() => w.raycast([0, 0, Number.NaN], [0, 0, 1]), PhysicsInputError);
  assert.throws(() => w.read(0, 99, new Float32Array(99 * BODY_STATE_FLOATS)), PhysicsInputError);
  // A rejected batch changes nothing.
  const states = new Float32Array(2 * BODY_STATE_FLOATS);
  states.set([0, 5, 0, 0, 0, 0, 1], 0);
  states.set([0, 5, 0, 0, 0, 0, 1, Number.NaN], BODY_STATE_FLOATS);
  assert.throws(() => w.setBodies(a, 2, states), PhysicsInputError);
  w.read(a, 1, out);
  assert.ok(Math.abs(out[1]! - 1) < 1e-6);
  w.dispose();
  assert.throws(() => w.step(1 / 60), /disposed/);
});

test("spec: 16 bodies and 15 joints on a full rig; 15/14 without a chest; fallbacks for missing parts", () => {
  const full = rig();
  assert.equal(full.spec.bodies.length, 16);
  assert.equal(full.spec.joints.length, 15);
  const noChest = rig({ chest: false });
  assert.equal(noChest.spec.bodies.length, 15);
  assert.equal(noChest.spec.joints.length, 14);
  const bare = rig({ neck: false, toes: false, middleFinger: false, footVertices: false });
  assert.equal(bare.spec.bodies.length, 16);
  const hand = bare.spec.bodies[bare.spec.index.get("handL")!]!;
  const foot = bare.spec.bodies[bare.spec.index.get("footL")!]!;
  assert.ok(hand.notes.includes("fingerless-or-no-middle"));
  assert.ok(foot.notes.includes("no-foot-verts"));
  const missing = syntheticHumanoid();
  missing.bones.delete("leftFoot");
  assert.throws(() => buildRagdollSpec(missing.bones, [missing.mesh], missing.root), RagdollSpecError);
});

/** A ring of skin of 80 mm radius round (x, y) mm, a vertex every `step` degrees from `from` to `to`, `dense` more of them on its front quarter; metres. */
function ring(x: number, y: number, { from = 0, to = 360, step = 10, dense = 0 } = {}): number[] {
  const at = (deg: number) => [(x + 80 * Math.cos((deg * Math.PI) / 180)) / 1000, (y + 80 * Math.sin((deg * Math.PI) / 180)) / 1000];
  const out: number[] = [];
  for (let deg = from; deg < to; deg += step) out.push(...at(deg));
  for (let i = 0; i < dense; i++) out.push(...at((90 * i) / dense));
  return out;
}

test("limbMiddle: an off-centre ring's own middle, whatever is dense on one side; no answer for skin on one side only; no jump between", () => {
  const off = (section: number[], x: number, y: number) => {
    const [mx, my, shown] = limbMiddle(section);
    return Math.hypot(1000 * mx * shown - x, 1000 * my * shown - y);
  };
  for (const x of [10, 20, 30]) {
    assert.ok(off(ring(x, 0), x, 0) < 1.5, `${x} mm: ${off(ring(x, 0), x, 0)} off`);
    assert.ok(off(ring(x, 0, { dense: 200 }), x, 0) < 3, `dense, ${x} mm: ${off(ring(x, 0, { dense: 200 }), x, 0)} off`);
  }
  assert.ok(off(ring(-15, 25, { step: 40 }), -15, 25) < 2, "nine vertices in all");
  assert.equal(limbMiddle(ring(20, 0, { to: 130 }))[2], 0, "one side only");
  assert.equal(limbMiddle([])[2], 0);
  assert.deepEqual([60, 80, 130].map((x) => limbMiddle(ring(x, 0)).slice(2)), [[1, 0], [1, 0], [0, 1]], "a ring the bone runs through, one it runs along the edge of, one beside it");
  // The same shape in any units gets the same middle: the fit does not stop early on a small figure.
  const uneven = ring(20, 10, { dense: 200 }).map((v, i) => (i % 2 ? 0.7 * v : v)), [x1, y1] = limbMiddle(uneven);
  for (const k of [100, 0.1, 0.001]) {
    const [x, y] = limbMiddle(uneven.map((v) => k * v));
    assert.ok(1000 * Math.hypot(x / k - x1, y / k - y1) < 0.01, `in units of ${k}: ${1000 * Math.hypot(x / k - x1, y / k - y1)} mm off`);
  }
  // Ring by ring less skin, a vertex at a time: the answer goes over to the bone line in small steps.
  let last = 20, largest = 0;
  for (let to = 360; to >= 100; to -= 5) {
    const [x, y, shown] = limbMiddle(ring(20, 0, { to, step: 5 })), middle = 1000 * Math.hypot(x, y) * shown;
    largest = Math.max(largest, Math.abs(middle - last));
    last = middle;
  }
  assert.ok(last === 0 && largest < 3, `a step of ${largest} mm`);
});

test("a limb's capsule runs through the middle of its skin, and where that is cut away on one side through the rest of the limb's", () => {
  /** The left thigh's capsule ends off the bone line (m) with the skin round it changed by `change` (null: cut away). */
  const thigh = (change: (at: THREE.Vector3, across: number, down: number) => THREE.Vector3 | null) => {
    const h = syntheticHumanoid();
    const { position, skinIndex, skinWeight } = h.mesh.geometry.attributes as Record<string, THREE.BufferAttribute>;
    const bone = h.mesh.skeleton.bones.findIndex((b) => b.name === "leftUpperLeg"), hip = h.bones.get("leftUpperLeg")!.getWorldPosition(new THREE.Vector3());
    const kept: number[][] = [[], [], []];
    for (let i = 0; i < position!.count; i++) {
      let at: THREE.Vector3 | null = new THREE.Vector3().fromBufferAttribute(position!, i);
      if (skinIndex!.getX(i) === bone) at = change(at, at.x - hip.x, hip.y - at.y);
      if (!at) continue;
      kept[0]!.push(...at.toArray());
      kept[1]!.push(skinIndex!.getX(i), 0, 0, 0);
      kept[2]!.push(skinWeight!.getX(i), 0, 0, 0);
    }
    h.mesh.geometry = new THREE.BufferGeometry()
      .setAttribute("position", new THREE.Float32BufferAttribute(kept[0]!, 3))
      .setAttribute("skinIndex", new THREE.Uint16BufferAttribute(kept[1]!, 4))
      .setAttribute("skinWeight", new THREE.Float32BufferAttribute(kept[2]!, 4));
    const spec = buildRagdollSpec(h.bones, [h.mesh], h.root);
    const body = spec.bodies[spec.index.get("upperLegL")!]!;
    radius = body.radius;
    return [body.c1, body.c2].map((c) => c.clone().applyQuaternion(body.quaternion)).map((c) => [c.x, c.z] as const);
  };
  let radius = 0;
  const near = (ends: ReadonlyArray<readonly [number, number]>, x: number, z: number) => {
    for (const end of ends) assert.ok(Math.hypot(end[0] - x, end[1] - z) < 0.004, `${end.map((v) => v.toFixed(3)).join(", ")} for ${x}, ${z}`);
  };
  const moved = new THREE.Vector3(0.02, 0, 0.03);
  near(thigh((at) => at.add(moved)), 0.02, 0.03);
  near(thigh((at, across, down) => (down < 0.2 && across < 0.03 ? null : at.add(moved))), 0.02, 0.03);
  // Cut away on its inner side near the hip and on its outer side near the knee.
  near(thigh((at, across, down) => ((down < 0.2 ? across > 0.03 : across < -0.03) ? at.add(moved) : null)), 0, 0);
  // All cut away, and a holster beside it: neither through that nor as thick as it is far.
  near(thigh((at, across) => at.setX(at.x - 0.6 * across + 0.14)), 0, 0);
  assert.ok(radius > 0.04 && radius < 0.07, `${radius} m thick`);
});

test("a thigh's capsule does not take in the skirt hung from it, however few of a dense model's vertices are looked at", () => {
  const h = syntheticHumanoid();
  const hip = h.bones.get("leftUpperLeg")!, at = hip.getWorldPosition(new THREE.Vector3());
  const hem = Object.assign(new THREE.Bone(), { name: "hem" });
  hip.add(hem);
  hem.updateMatrixWorld(true);
  const points: number[] = [];
  for (let down = 0.02; down < 0.4; down += 0.01) for (let i = 0; i < 24; i++) points.push(at.x + 0.2 * Math.cos((i * Math.PI) / 12), at.y - down, at.z + 0.2 * Math.sin((i * Math.PI) / 12));
  const count = points.length / 3;
  const skirt = new THREE.SkinnedMesh(new THREE.BufferGeometry()
    .setAttribute("position", new THREE.Float32BufferAttribute(points, 3))
    .setAttribute("skinIndex", new THREE.Uint16BufferAttribute(new Uint16Array(4 * count), 4))
    .setAttribute("skinWeight", new THREE.Float32BufferAttribute(Array.from({ length: 4 * count }, (_, i) => (i % 4 ? 0 : 1)), 4)));
  skirt.bind(new THREE.Skeleton([hem]), new THREE.Matrix4());
  const thigh = (maxVertices?: number) => {
    const spec = buildRagdollSpec(h.bones, [h.mesh, skirt], h.root, maxVertices ? { maxVertices } : {});
    return spec.bodies[spec.index.get("upperLegL")!]!.radius;
  };
  const all = thigh(), total = h.mesh.geometry.attributes.position!.count + count;
  for (const every of [2, 4, 6]) assert.ok(Math.abs(thigh(Math.ceil(total / every)) - all) < 0.005, `every ${every}: ${thigh(Math.ceil(total / every))} for ${all}`);
});

test("a limb's capsule is the same however many other vertices a model has", () => {
  const h = syntheticHumanoid(), { position, skinIndex } = h.mesh.geometry.attributes as Record<string, THREE.BufferAttribute>;
  const bone = h.mesh.skeleton.bones.findIndex((b) => b.name === "leftUpperLeg");
  for (let i = 0; i < position!.count; i++) if (skinIndex!.getX(i) === bone) position!.setX(i, position!.getX(i) + 0.03);
  // Hair of 20000 vertices on the head: of a sample of 2000 the thigh has 9.
  const hair = new THREE.SkinnedMesh(new THREE.BufferGeometry()
    .setAttribute("position", new THREE.Float32BufferAttribute(new Float32Array(60000).fill(1), 3))
    .setAttribute("skinIndex", new THREE.Uint16BufferAttribute(new Uint16Array(80000), 4))
    .setAttribute("skinWeight", new THREE.Float32BufferAttribute(Array.from({ length: 80000 }, (_, i) => (i % 4 ? 0 : 1)), 4)));
  hair.bind(new THREE.Skeleton([h.bones.get("head") as THREE.Bone]), new THREE.Matrix4());
  const thigh = (maxVertices: number) => {
    const spec = buildRagdollSpec(h.bones, [h.mesh, hair], h.root, { maxVertices });
    return spec.bodies[spec.index.get("upperLegL")!]!;
  };
  const all = thigh(100000), few = thigh(2000);
  assert.ok(few.c1.distanceTo(all.c1) < 0.002 && few.c2.distanceTo(all.c2) < 0.002, `${few.c1.distanceTo(all.c1)}, ${few.c2.distanceTo(all.c2)} m from ${few.points}`);
});

test("a foot is fitted to its own vertices, however few of a dense model's are looked at", () => {
  const h = syntheticHumanoid({ toes: false }), total = h.mesh.geometry.attributes.position!.count;
  const foot = (every: number) => {
    const spec = buildRagdollSpec(h.bones, [h.mesh], h.root, { maxVertices: Math.ceil(total / every) });
    return spec.bodies[spec.index.get("footL")!]!;
  };
  const all = foot(1), few = foot(7);
  assert.ok(few.points < 20 && few.notes.length === 0, `${few.points} vertices: ${few.notes.join()}`);
  // The default foot's ends are 50 and 44 mm away.
  assert.ok(few.c1.distanceTo(all.c1) < 0.02 && few.c2.distanceTo(all.c2) < 0.02, `${few.c1.distanceTo(all.c1)}, ${few.c2.distanceTo(all.c2)} m`);
});

test("spec: frames orthonormal, hinge limits include straight, shares sum to 1, T and A poses agree", () => {
  const t = rig({ pose: "T" }).spec;
  const a = rig({ pose: "A" }).spec;
  for (const spec of [t, a]) {
    assert.ok(Math.abs(spec.bodies.reduce((s, b) => s + b.massShare, 0) - 1) < 1e-9);
    for (const j of spec.joints) {
      for (const f of [j.frameA, j.frameB]) assert.ok(Math.abs(f.quaternion.length() - 1) < 1e-6);
      if (j.type === "revolute") {
        assert.ok(j.lower <= 1e-9 && j.upper > 0, `${j.name} limits ${j.lower}..${j.upper}`);
      }
    }
    assert.ok(spec.crown > 1.45 && spec.crown < 1.75, `crown ${spec.crown}`);
  }
  // Anatomical-neutral frames: the shoulder cone axis is the same direction in T and A pose.
  const coneAxis = (spec: typeof t, name: string) => {
    const j = spec.joints.find((x) => x.name === name)!;
    const parent = spec.bodies[j.parent]!;
    return new THREE.Vector3(0, 0, 1).applyQuaternion(parent.quaternion.clone().multiply(j.frameA.quaternion));
  };
  assert.ok(coneAxis(t, "upperArmL").angleTo(coneAxis(a, "upperArmL")) < 1e-3);
});

test("withFootSole puts the foot capsules' lowest point the given height below the ankle", () => {
  const { spec } = rig();
  const adjusted = withFootSole(spec, 0.09);
  for (const name of ["footL", "footR"] as const) {
    const b = adjusted.bodies[adjusted.index.get(name)!]!;
    const low = Math.min(b.c1.clone().applyQuaternion(b.quaternion).y, b.c2.clone().applyQuaternion(b.quaternion).y) - b.radius;
    assert.ok(Math.abs(low + 0.09) < 1e-6);
  }
  assert.ok(Math.abs(adjusted.soleY - (spec.bodies[spec.index.get("footL")!]!.position.y - 0.09)) < 1e-6);
  assert.equal(adjusted.bodies[0], spec.bodies[0]);
});

test("spec is in root units: the same at any root scale and heading", () => {
  const one = rig();
  const two = syntheticHumanoid();
  two.root.scale.setScalar(2.5);
  two.root.rotation.y = 1.1;
  two.root.position.set(3, 0.2, -1);
  two.root.updateMatrixWorld(true);
  const spec2 = buildRagdollSpec(two.bones, [two.mesh], two.root);
  one.spec.bodies.forEach((b, i) => {
    const c = spec2.bodies[i]!;
    assert.ok(b.position.distanceTo(c.position) < 1e-5);
    assert.ok(b.c2.distanceTo(c.c2) < 1e-5);
    assert.ok(Math.abs(b.radius - c.radius) < 1e-6);
  });
});

function simulate(e: PhysicsEngine, spec: ReturnType<typeof rig>["spec"], frames: number, grab: string | null, massKg = 55) {
  const w = e.createWorld({ subSteps: 16, maxLinearSpeed: 40, constraintHertz: 240, constraintDamping: 2 });
  w.addStaticBox([0, -0.5, 0, 0, 0, 0, 1], [20, 0.5, 20], 0.8);
  const start = restFrames(spec, 1, 0.002);
  const rd = new Ragdoll(w, spec, { scale: 1, massKg, frames: start, kinematic: false });
  const hertz = new Float32Array(spec.joints.length).fill(8);
  const damping = new Float32Array(spec.joints.length).fill(1);
  let maxSep = 0;
  let hash = 0x811c9dc5;
  const p = new THREE.Vector3();
  const q = new THREE.Quaternion();
  const target = new THREE.Vector3();
  if (grab) {
    const bi = spec.index.get(grab as never)!;
    rd.bodyPose(bi, p, q);
    rd.grab(bi, p.clone(), { hertz: 4, damping: 0.9, forceScale: 3 });
    target.copy(p);
  }
  for (let f = 0; f < frames; f++) {
    if (grab) {
      target.y = Math.min(target.y + 0.02, 2.4);
      rd.grabMove(target, 1 / 60);
    }
    rd.support(start.subarray(0, FRAME_FLOATS), grab ? 0 : 1, 1 / 60);
    rd.drive(start, hertz, damping, DEFAULT_HIP_RANGE);
    w.step(1 / 60);
    rd.clampSpeeds(0, 30);
    rd.read();
    if (f > frames - 60) maxSep = Math.max(maxSep, ...rd.separations());
    const u = new Uint32Array(rd.state.buffer);
    for (let i = 0; i < u.length; i++) hash = Math.imul(hash ^ u[i]!, 16777619) >>> 0;
  }
  const health = rd.stateHealth();
  w.dispose();
  return { maxSep, hash, health, mass: rd.mass, rd };
}

test("a supported ragdoll stands still at the drive target; a hand lift hangs her with millimetre joint stretch", async () => {
  const e = await engine();
  const { spec } = rig();
  const stand = simulate(e, spec, 120, null);
  assert.ok(stand.health.finite);
  assert.ok(Math.abs(stand.mass - 55) < 1e-3, `mass ${stand.mass}`);
  assert.ok(stand.health.maxLinear < 0.2, `standing drift speed ${stand.health.maxLinear}`);
  const lift = simulate(e, spec, 240, "handR");
  assert.ok(lift.health.finite);
  assert.ok(lift.maxSep < 0.01, `hold stretch ${lift.maxSep} m`);
});

test("simulation is bit-identical on rerun, and the SIMD and scalar builds agree", async () => {
  const { spec } = rig({ pose: "A" });
  const a = simulate(await engine("simd"), spec, 120, "footL");
  const b = simulate(await engine("simd"), spec, 120, "footL");
  const c = simulate(await engine("scalar"), spec, 120, "footL");
  assert.equal(a.hash, b.hash);
  assert.equal(a.hash, c.hash);
});

test("kinematic and dynamic ragdolls report the requested mass; dynamic bodies get it from the engine", async () => {
  const e = await engine();
  const { spec } = rig();
  const w = e.createWorld();
  const rd = new Ragdoll(w, spec, { scale: 1, massKg: 61, frames: restFrames(spec), kinematic: true });
  assert.ok(Math.abs(rd.mass - 61) < 1e-3);
  rd.setKinematic(false);
  const engineMass = spec.bodies.reduce((sum, _, i) => sum + w.mass(rd.first + i), 0);
  assert.ok(Math.abs(engineMass - 61) < 0.05, `engine mass ${engineMass}`);
  w.dispose();
});

test("current-pose overlaps (a hand on the thigh) are filtered once; rest-pose filters are known", async () => {
  const e = await engine();
  const { spec } = rig();
  const w = e.createWorld();
  const frames = restFrames(spec);
  const rd = new Ragdoll(w, spec, { scale: 1, massKg: 55, frames });
  assert.equal(rd.filterCurrentOverlaps(), 0);
  const hand = spec.index.get("handR")!;
  const thigh = spec.index.get("upperLegR")!;
  const states = new Float32Array(rd.state);
  // Put the hand on the thigh.
  for (let k = 0; k < 3; k++) states[hand * 13 + k] = states[thigh * 13 + k]!;
  rd.teleport(states);
  assert.ok(rd.filterCurrentOverlaps() >= 1);
  assert.equal(rd.filterCurrentOverlaps(), 0);
  w.dispose();
});

test("raycast picks the capsule it passes through", async () => {
  const e = await engine();
  const { spec } = rig();
  const w = e.createWorld();
  const frames = restFrames(spec);
  new Ragdoll(w, spec, { scale: 1, massKg: 55, frames });
  const head = spec.index.get("head")!;
  const hy = frames[head * FRAME_FLOATS + 1]! + 0.1;
  const hit = w.raycast([0, hy, 3], [0, 0, -6]);
  assert.equal(hit?.body, head);
  assert.equal(w.raycast([3, 5, 3], [0, 0, -6]), null);
  w.dispose();
});

test("a ragdoll built disabled changes nothing in its world until enabled, then runs bit-identically to one built enabled there", async () => {
  const { spec } = rig({ pose: "A" });
  const filter = { category: 2, mask: -1 & ~32 };
  const at = restFrames(spec, 1, 0.002);
  const elsewhere = restFrames(spec, 1.2, 3);
  // A prop falling beside her (never touching her), the ragdoll built `early` (disabled, at other frames) or at once
  // where she is used; then 40 untouched steps, the ragdoll put where she is, made dynamic and lifted by a hand.
  const run = (e: PhysicsEngine, early: boolean | null) => {
    const w = e.createWorld({ subSteps: 16, maxLinearSpeed: 40, constraintHertz: 240, constraintDamping: 2, enableSleep: true });
    w.addStaticBox([0, -0.5, 0, 0, 0, 0, 1], [20, 0.5, 20], 0.8);
    let rd = early ? new Ragdoll(w, spec, { scale: 1, massKg: 55, frames: elsewhere, kinematic: true, filter, enabled: false }) : null;
    if (rd) {
      assert.equal(rd.enabled, false);
      assert.equal(w.raycast([0, 3.5, 3], [0, 0, -6]), null, "a disabled ragdoll is not hit");
    }
    const box = w.addBody([1.5, 1, 0, 0, 0, 0, 1], { type: "dynamic" });
    w.addShape(box, { kind: "box", half: [0.1, 0.1, 0.1] }, { density: 400, friction: 0.6 }, { category: 4, mask: -1 });
    const s = new Float32Array(BODY_STATE_FLOATS);
    let hash = 0x811c9dc5;
    const mix = (a: Float32Array) => {
      const u = new Uint32Array(a.buffer, a.byteOffset, a.length);
      for (let i = 0; i < u.length; i++) hash = Math.imul(hash ^ u[i]!, 16777619) >>> 0;
    };
    for (let f = 0; f < 40; f++) {
      w.step(1 / 60);
      w.read(box, 1, s);
      mix(s);
    }
    const untouched = hash;
    if (early === null) return { untouched, used: 0 };
    if (rd) rd.enable(at);
    else rd = new Ragdoll(w, spec, { scale: 1, massKg: 55, frames: at, kinematic: true, filter });
    assert.equal(rd.enabled, true);
    const states = new Float32Array(rd.state);
    rd.teleport(states);
    rd.setKinematic(false);
    const hand = spec.index.get("handR")!;
    const p = new THREE.Vector3();
    const q = new THREE.Quaternion();
    rd.bodyPose(hand, p, q);
    rd.grab(hand, p.clone(), { hertz: 4, damping: 0.9, forceScale: 3 });
    const hertz = new Float32Array(spec.joints.length).fill(8);
    const damping = new Float32Array(spec.joints.length).fill(1);
    for (let f = 0; f < 120; f++) {
      p.y = Math.min(p.y + 0.02, 2.4);
      rd.grabMove(p, 1 / 60);
      rd.drive(at, hertz, damping, DEFAULT_HIP_RANGE);
      w.step(1 / 60);
      mix(rd.read());
      w.read(box, 1, s);
      mix(s);
    }
    w.dispose();
    return { untouched, used: hash };
  };
  for (const build of ["simd", "scalar"] as const) {
    const e = await engine(build);
    const none = run(e, null);
    const early = run(e, true);
    const late = run(e, false);
    assert.equal(early.untouched, none.untouched, `${build}: the world before enable() is the world without her`);
    assert.equal(early.used, late.used, `${build}: enabled later = built there`);
  }
});

test("a ragdoll taken out by disable() leaves nothing in its world (no ray hits, grab and support pin gone) and goes back in kinematic at the given frames", async () => {
  const e = await engine();
  const { spec } = rig();
  const w = e.createWorld();
  const frames = restFrames(spec);
  const rd = new Ragdoll(w, spec, { scale: 1, massKg: 55, frames });
  const head = spec.index.get("head")!;
  const hy = frames[head * FRAME_FLOATS + 1]! + 0.1;
  rd.setKinematic(false);
  const p = new THREE.Vector3();
  rd.bodyPose(head, p, new THREE.Quaternion());
  rd.grab(head, p.clone(), { hertz: 4, damping: 0.9, forceScale: 3 });
  rd.support(frames.subarray(0, FRAME_FLOATS), 1, 1 / 60);
  w.step(1 / 60);
  rd.disable();
  assert.equal(rd.enabled, false);
  assert.equal(rd.grabbedBody, -1);
  assert.equal(w.raycast([0, hy, 3], [0, 0, -6]), null);
  assert.equal(w.awakeBodyCount(), 0, "nothing of hers is stepped");
  const lifted = restFrames(spec, 1, 0.5);
  rd.enable(lifted);
  assert.equal(rd.isKinematic(head), true);
  assert.equal(w.raycast([0, hy + 0.5, 3], [0, 0, -6])?.body, rd.first + head);
  assert.ok(Math.abs(rd.state[head * 13 + 1]! - lifted[head * FRAME_FLOATS + 1]!) < 1e-6);
  w.dispose();
});

test("disable() then enable(frames) leaves a used ragdoll as it would be had it stayed in the world kinematic and been placed there", async () => {
  const { spec } = rig({ pose: "A" });
  const at = restFrames(spec, 1, 0.002);
  const there = restFrames(spec, 1, 0.3);
  const hand = spec.index.get("handR")!;
  const hertz = new Float32Array(spec.joints.length).fill(8);
  const damping = new Float32Array(spec.joints.length).fill(1);
  const lift = (w: ReturnType<PhysicsEngine["createWorld"]>, rd: Ragdoll, target: Float32Array, frames: number, mix?: (a: Float32Array) => void) => {
    const states = new Float32Array(rd.state.length);
    for (let i = 0; i < rd.n; i++) states.set(target.subarray(i * FRAME_FLOATS, (i + 1) * FRAME_FLOATS), i * BODY_STATE_FLOATS);
    rd.teleport(states);
    rd.setKinematic(false);
    const p = new THREE.Vector3();
    rd.bodyPose(hand, p, new THREE.Quaternion());
    rd.grab(hand, p.clone(), { hertz: 4, damping: 0.9, forceScale: 3 });
    for (let f = 0; f < frames; f++) {
      p.y = Math.min(p.y + 0.02, 2.4);
      rd.grabMove(p, 1 / 60);
      rd.drive(target, hertz, damping, DEFAULT_HIP_RANGE);
      w.step(1 / 60);
      mix?.(rd.read());
    }
  };
  // Lifted by a hand (its joints' solver state is what a later grab warm-starts from), let go mid-air and made
  // kinematic; 30 steps either out of the world or kinematic in it; then lifted again from `there`.
  const run = (e: PhysicsEngine, out: boolean) => {
    const w = e.createWorld({ subSteps: 16, maxLinearSpeed: 40, constraintHertz: 240, constraintDamping: 2 });
    w.addStaticBox([0, -0.5, 0, 0, 0, 0, 1], [20, 0.5, 20], 0.8);
    const rd = new Ragdoll(w, spec, { scale: 1, massKg: 55, frames: at, kinematic: true });
    lift(w, rd, at, 60);
    rd.release();
    rd.setKinematic(true);
    if (out) rd.disable();
    for (let f = 0; f < 30; f++) w.step(1 / 60);
    if (out) rd.enable(there);
    let hash = 0x811c9dc5;
    lift(w, rd, there, 90, (a) => {
      const u = new Uint32Array(a.buffer, a.byteOffset, a.length);
      for (let i = 0; i < u.length; i++) hash = Math.imul(hash ^ u[i]!, 16777619) >>> 0;
    });
    w.dispose();
    return hash;
  };
  for (const build of ["simd", "scalar"] as const) {
    const e = await engine(build);
    assert.equal(run(e, true), run(e, false), build);
  }
});

test("pose binding: reading the rest pose gives the body frames; writing them back changes no bone", () => {
  const h = syntheticHumanoid({ pose: "A" });
  h.root.scale.setScalar(1.3);
  h.root.rotation.y = 0.7;
  h.root.updateMatrixWorld(true);
  const spec = buildRagdollSpec(h.bones, [h.mesh], h.root);
  const binding = new PoseBinding(spec, h.bones, h.root);
  const frames = new Float32Array(spec.bodies.length * FRAME_FLOATS);
  binding.readFrames(frames);
  const rootQ = h.root.quaternion;
  spec.bodies.forEach((b, i) => {
    const p = b.position.clone().multiplyScalar(1.3).applyQuaternion(rootQ);
    const q = rootQ.clone().multiply(b.quaternion);
    const o = i * FRAME_FLOATS;
    assert.ok(p.distanceTo(new THREE.Vector3(frames[o], frames[o + 1], frames[o + 2])) < 1e-5);
    assert.ok(q.angleTo(new THREE.Quaternion(frames[o + 3], frames[o + 4], frames[o + 5], frames[o + 6])) < 1e-4);
  });
  const before = [...h.bones.values()].map((bone) => [bone.position.clone(), bone.quaternion.clone()] as const);
  // Rotate the hips frame and write it: hips and its descendants rotate rigidly with it.
  binding.write(frames, 1, 1.3, FRAME_FLOATS);
  [...h.bones.values()].forEach((bone, i) => {
    assert.ok(bone.quaternion.angleTo(before[i]![1]) < 1e-4, `${bone.name} rotated`);
    assert.ok(bone.position.distanceTo(before[i]![0]) < 1e-5, `${bone.name} moved`);
  });
  // A folded bone (the shoulder rides the chest) keeps its animated local rotation (a shrug).
  const shoulder = h.bones.get("leftShoulder")!;
  const shrug = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), 0.3);
  shoulder.quaternion.copy(shrug);
  binding.write(frames, 1, 1.3, FRAME_FLOATS);
  assert.ok(shoulder.quaternion.angleTo(shrug) < 1e-6);
  shoulder.quaternion.copy(before[[...h.bones.keys()].indexOf("leftShoulder")]![1]);
  // Half weight from a turned pelvis: the hips rotate half way.
  const turned = frames.slice();
  const q = new THREE.Quaternion(turned[3], turned[4], turned[5], turned[6]).premultiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), 0.4));
  turned.set([q.x, q.y, q.z, q.w], 3);
  binding.write(turned, 0.5, 1.3, FRAME_FLOATS);
  assert.ok(Math.abs(h.bones.get("hips")!.quaternion.angleTo(before[0]![1]) - 0.2) < 1e-3);
});

test("worlds are released: build-step-dispose cycles keep memory flat; full world and body tables are rejected, not reached; slots are reused", async () => {
  // A fresh engine: the table test below raises this engine's memory high-water mark.
  const e = await loadPhysicsEngine({ simd: () => wasm("box3d.simd.wasm"), scalar: () => wasm("box3d.scalar.wasm") });
  const { spec } = rig();
  for (let i = 0; i < 10; i++) simulate(e, spec, 20, "handR");
  const warm = e.memoryBytes;
  for (let i = 0; i < 300; i++) simulate(e, spec, 20, "handR");
  assert.equal(e.worldCount, 0);
  assert.equal(e.memoryBytes, warm, "memory grew across world cycles");
  // Box3D holds at most 128 live worlds; the next create throws instead of handing out a null world.
  const live = [];
  let rejected: unknown = null;
  for (let i = 0; i < 129; i++) {
    try {
      live.push(e.createWorld());
    } catch (error) {
      rejected = error;
      break;
    }
  }
  assert.equal(live.length, 128);
  assert.ok(rejected instanceof PhysicsInputError);
  for (const w of live) w.dispose();
  // Destroyed bodies free their slots: add-destroy cycles never fill the table; MAX_WORLD_BODIES live bodies do.
  const w = e.createWorld();
  for (let i = 0; i < 3 * MAX_WORLD_BODIES; i++) w.destroyBody(w.addStaticBox([0, -0.5, 0, 0, 0, 0, 1], [1, 0.5, 1]));
  let added = 0;
  for (;;) {
    try {
      w.addStaticBox([0, -0.5, 0, 0, 0, 0, 1], [1, 0.5, 1]);
      added++;
    } catch (error) {
      assert.ok(error instanceof PhysicsInputError && error.code === -1);
      break;
    }
  }
  assert.equal(added, MAX_WORLD_BODIES);
  w.dispose();
  e.dispose();
});

test("hip range: a thigh within its range has no excess; past flexion, extension or abduction it has", async () => {
  const e = await engine();
  const { spec } = rig();
  const w = e.createWorld();
  const frames = restFrames(spec);
  const rd = new Ragdoll(w, spec, { scale: 1, massKg: 55, frames, kinematic: true });
  const thigh = spec.index.get("upperLegL")!;
  const k = spec.joints.findIndex((j) => j.child === thigh);
  const fwd = spec.axes.forward.clone();
  const out = spec.axes.left.clone().multiplyScalar(spec.bodies[thigh]!.side);
  const down = new THREE.Vector3(0, -1, 0);
  const excessAt = (forwardDeg: number, outwardDeg: number) => {
    const rad = Math.PI / 180;
    // Thigh direction: swung forward (negative: back) and outward from hanging straight down.
    const dir = down.clone().applyAxisAngle(out, -forwardDeg * rad);
    dir.applyAxisAngle(fwd, outwardDeg * rad * (out.dot(spec.axes.left) > 0 ? -1 : 1));
    const restQ = new THREE.Quaternion(...frames.subarray(thigh * FRAME_FLOATS + 3, thigh * FRAME_FLOATS + 7));
    const restDir = new THREE.Vector3(0, 0, 1).applyQuaternion(restQ.clone().multiply(spec.joints[k]!.frameB.quaternion));
    const q = new THREE.Quaternion().setFromUnitVectors(restDir, dir).multiply(restQ);
    const states = new Float32Array(spec.bodies.length * BODY_STATE_FLOATS);
    spec.bodies.forEach((_, i) => states.set(frames.subarray(i * FRAME_FLOATS, (i + 1) * FRAME_FLOATS), i * BODY_STATE_FLOATS));
    states.set([q.x, q.y, q.z, q.w], thigh * BODY_STATE_FLOATS + 3);
    rd.teleport(states);
    return rd.hipExcess(k, DEFAULT_HIP_RANGE);
  };
  assert.equal(excessAt(0, 0), 0);
  assert.equal(excessAt(45, 5), 0, "forward and out");
  assert.equal(excessAt(15, -10), 0, "forward and in");
  // There is no side swing in a forward leg. The frontal projection
  // reverses as it passes horizontal, even though the hip is still in range.
  for (const degrees of [89.9, 90, 90.1, 110]) {
    assert.equal(excessAt(degrees, 0), 0, `forward at ${degrees} degrees`);
  }
  assert.ok(excessAt(140, 0) > 0.1, "past flexion");
  assert.ok(excessAt(-40, 0) > 0.4, "past extension");
  assert.ok(excessAt(0, 65) > 0.2, "past abduction");
  w.dispose();
});

test("capsule fit: a limb's axis runs through its cross-section centre, the head is centred on the skull despite a dense face", () => {
  const h = syntheticHumanoid();
  const g = h.mesh.geometry;
  const bones = h.mesh.skeleton.bones;
  const legIndex = bones.indexOf(h.bones.get("leftUpperLeg") as THREE.Bone);
  const headIndex = bones.indexOf(h.bones.get("head") as THREE.Bone);
  const L = h.bones.get("leftUpperLeg")!.getWorldPosition(new THREE.Vector3()).sub(h.bones.get("rightUpperLeg")!.getWorldPosition(new THREE.Vector3())).setY(0).normalize();
  const F = new THREE.Vector3().crossVectors(L, new THREE.Vector3(0, 1, 0)).normalize();
  // The thigh's flesh sits 3 cm forward of its bone line.
  const pos = Array.from(g.attributes.position!.array as Float32Array);
  const si = Array.from(g.attributes.skinIndex!.array as Uint16Array);
  const sw = Array.from(g.attributes.skinWeight!.array as Float32Array);
  for (let v = 0; v < pos.length / 3; v++) if (si[4 * v] === legIndex) for (let k = 0; k < 3; k++) pos[3 * v + k] = pos[3 * v + k]! + 0.03 * F.getComponent(k);
  // A dense face: 300 vertices on the head's front surface, skinned to the head.
  const headRing: THREE.Vector3[] = [];
  for (let v = 0; v < pos.length / 3; v++) if (si[4 * v] === headIndex) headRing.push(new THREE.Vector3(pos[3 * v], pos[3 * v + 1], pos[3 * v + 2]));
  const headCentre = headRing.reduce((s, p) => s.add(p), new THREE.Vector3()).multiplyScalar(1 / headRing.length);
  const headRadius = headRing[0]!.clone().sub(headCentre).setY(0).length();
  for (let i = 0; i < 300; i++) {
    const p = headCentre.clone().addScaledVector(F, headRadius).addScaledVector(L, ((i % 15) / 15 - 0.5) * 0.4 * headRadius).add(new THREE.Vector3(0, (Math.floor(i / 15) / 20 - 0.5) * 0.6 * headRadius, 0));
    pos.push(p.x, p.y, p.z);
    si.push(headIndex, 0, 0, 0);
    sw.push(1, 0, 0, 0);
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  geometry.setAttribute("skinIndex", new THREE.Uint16BufferAttribute(si, 4));
  geometry.setAttribute("skinWeight", new THREE.Float32BufferAttribute(sw, 4));
  const mesh = new THREE.SkinnedMesh(geometry, new THREE.MeshBasicMaterial());
  h.root.add(mesh);
  mesh.bind(h.mesh.skeleton);
  h.mesh.removeFromParent();
  h.root.updateMatrixWorld(true);
  const spec = buildRagdollSpec(h.bones, [mesh], h.root);
  const world = (name: string) => {
    const b = spec.bodies.find((x) => x.name === name)!;
    return { a: b.c1.clone().applyQuaternion(b.quaternion).add(b.position), b: b.c2.clone().applyQuaternion(b.quaternion).add(b.position), r: b.radius };
  };
  const leg = world("upperLegL");
  const hip = h.bones.get("leftUpperLeg")!.getWorldPosition(new THREE.Vector3());
  const knee = h.bones.get("leftLowerLeg")!.getWorldPosition(new THREE.Vector3());
  const midFlesh = hip.clone().lerp(knee, 0.5).addScaledVector(F, 0.03);
  const axisDistance = segmentDistance(midFlesh, midFlesh, leg.a, leg.b);
  assert.ok(axisDistance < 0.004, `thigh axis ${axisDistance} m from the flesh centre`);
  const head = world("head");
  const offCentre = head.b.clone().sub(headCentre).setY(0).length();
  assert.ok(offCentre < 0.01, `skull centre ${offCentre} m off the head's centre despite the face`);
});

test("spherical parent edits preserve anchors and the world-space drive, with both WASM builds", async () => {
  for (const build of ["scalar", "simd"] as const) {
    const e = await engine(build);
    const { spec } = rig();
    const world = e.createWorld({ gravity: [0, 0, 0] });
    try {
      const frames = restFrames(spec);
      const rd = new Ragdoll(world, spec, { scale: 1, massKg: 55, frames, kinematic: true, frictionShare: 0 });
      const index = spec.joints.findIndex(j => j.group === "ankle");
      const joint = spec.joints[index]!;
      const rest = joint.frameA.quaternion.clone();
      const hinge = spec.joints.findIndex(j => j.type === "revolute");
      assert.throws(() => rd.setSphericalParent(hinge, rest), PhysicsInputError);
      assert.throws(() => rd.setSphericalParent(index, new THREE.Quaternion(0, 0, 0, 0)), PhysicsInputError);
      assert.throws(() => world.setSphericalParent(rd.jointFirst + index, [NaN, 0, 0, 1]), PhysicsInputError);
      assert.throws(() => rd.setSphericalParent(-1, rest), RangeError);
      assert.throws(() => world.setSphericalParent(2 ** 32, rest.toArray()), PhysicsInputError);
      rd.setKinematic(false, [joint.child]);
      const hertz = new Float32Array(rd.jointCount).fill(5);
      const damping = new Float32Array(rd.jointCount).fill(1);
      const frame = new THREE.Quaternion();
      const step = (angle: number) => {
        frame.setFromAxisAngle(new THREE.Vector3(0, 0, 1), angle).premultiply(rest);
        rd.setSphericalParent(index, frame);
        rd.drive(frames, hertz, damping);
        world.step(1 / 60);
        rd.read();
        return new THREE.Quaternion().fromArray(rd.state, joint.child * BODY_STATE_FLOATS + 3).normalize()
          .angleTo(spec.bodies[joint.child]!.quaternion);
      };
      for (let i = 0; i < 10; i++) assert.ok(step(joint.twist * 0.5) < 1e-4);
      assert.ok(step(joint.twist + 0.35) > 0.01, "the native limit follows the new frame");
      // The drive settles asymptotically. Check the initial return and
      // the eventual resting angle separately.
      for (let i = 0; i < 40; i++) step(0);
      assert.ok(step(0) < 0.01);
      for (let i = 0; i < 200; i++) step(0);
      const residual = step(0);
      assert.ok(residual < 1e-3, `restored drive residual ${residual} rad`);
      assert.ok(joint.frameA.quaternion.equals(rest), "the shared spec is unchanged");
      rd.dispose();
      assert.throws(() => world.setSphericalParent(rd.jointFirst + index, rest.toArray()), PhysicsInputError);
    } finally {
      world.dispose();
    }
  }
});

test("an antipodal parent frame is rejected before the twist Jacobian becomes singular", async () => {
  for (const build of ["scalar", "simd"] as const) {
    const world = (await engine(build)).createWorld({ gravity: [0, 0, 0], subSteps: 16 });
    try {
      const capsule = { c1: [0, -0.05, 0], c2: [0, 0.05, 0], radius: 0.03, density: 1000 };
      const a = world.addCapsule([0, 1, 0, 0, 0, 0, 1], capsule);
      const b = world.addCapsule([0, 0.8, 0, 0, 0, 0, 1], capsule);
      const joint = world.addSpherical(a, b, [0, -0.1, 0, 0, 0, 0, 1, 0, 0.1, 0, 0, 0, 0, 1], 1, -1, 1, 0);
      for (const w of [0, 1e-21]) {
        assert.throws(() => world.setSphericalParent(joint, [1, 0, 0, w]), (error: unknown) => error instanceof PhysicsInputError && error.code === -5);
      }
      world.drive(joint, 1, Float32Array.of(0, 0, 0, 1, 5, 1));
      world.step(1 / 60);
      const states = new Float32Array(2 * BODY_STATE_FLOATS);
      world.read(a, 2, states);
      assert.ok(states.every(Number.isFinite));
      assert.ok(Math.abs(states[1]! - 1) < 1e-6);
      assert.ok(Math.abs(states[BODY_STATE_FLOATS + 1]! - 0.8) < 1e-6);
    } finally {
      world.dispose();
    }
  }
});

test("opposite quaternion signs drive the same principal hinge angle", async () => {
  const { spec } = rig();
  const world = (await engine()).createWorld();
  try {
    const frames = restFrames(spec);
    const rd = new Ragdoll(world, spec, { scale: 1, massKg: 55, frames });
    const hinge = spec.joints.findIndex(j => j.group === "knee");
    const j = spec.joints[hinge]!;
    const parent = new THREE.Quaternion().fromArray(frames, j.parent * FRAME_FLOATS + 3);
    const drive = world.drive.bind(world);
    let actual = NaN;
    world.drive = (first, count, values) => {
      actual = values[DRIVE_FLOATS * hinge]!;
      drive(first, count, values);
    };
    const hz = new Float32Array(rd.jointCount).fill(2);
    const damping = new Float32Array(rd.jointCount).fill(1);
    for (const angle of [-0.04, 1e-7, 1.8]) {
      const child = parent.clone().multiply(j.frameA.quaternion)
        .multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), angle))
        .multiply(j.frameB.quaternion.clone().invert());
      for (const sign of [1, -1]) {
        frames.set(child.toArray().map(x => sign * x), j.child * FRAME_FLOATS + 3);
        rd.drive(frames, hz, damping);
        assert.ok(Math.abs(actual - angle) < (angle === 1e-7 ? 1e-8 : 2e-7), `expected ${angle} rad, got ${actual}`);
      }
    }
  } finally {
    world.dispose();
  }
});

test("direct revolute drives accept equivalent target angles across turns", async () => {
  for (const build of ["scalar", "simd"] as const) {
    const e = await engine(build);
    const drive = (angle: number, shift = 0) => {
      const world = e.createWorld({ gravity: [0, 0, 0] });
      try {
        const capsule = { c1: [0, -0.05, 0], c2: [0, 0.05, 0], radius: 0.03, density: 1000 };
        const a = world.addCapsule([0, 1, 0, 0, 0, 0, 1], capsule);
        const b = world.addCapsule([0, 0.8, 0, 0, 0, 0, 1], capsule);
        const j = world.addRevolute(a, b, [0, -0.1, 0, 0, 0, 0, 1, 0, 0.1, 0, 0, 0, 0, 1], -2, 2, 0);
        if (shift) {
          assert.throws(() => world.setSphericalParent(j, [0, 0, 0, 1]), PhysicsInputError);
          world.setJointParent(j, [0, 0, Math.sin(shift / 2), Math.cos(shift / 2)], "revolute");
        }
        world.drive(j, 1, Float32Array.of(angle, 0, 0, 0, 5, 1));
        for (let step = 0; step < 6; step++) world.step(1 / 60);
        const states = new Float32Array(2 * BODY_STATE_FLOATS);
        world.read(a, 2, states);
        return states;
      } finally {
        world.dispose();
      }
    };
    const fullTurn = Math.fround(2 * Math.PI);
    const bent = drive(1);
    assert.notDeepEqual(bent, drive(0));
    assert.deepEqual(drive(1 - fullTurn), bent);
    assert.deepEqual(drive(1 + fullTurn), bent);
    const shifted = drive(0, 1);
    assert.notDeepEqual(shifted, drive(0));
    assert.ok(shifted.every((x, i) => Math.abs(x - bent[i]!) < 1e-4), "rotating the reference shifts the hinge target");
  }
});
