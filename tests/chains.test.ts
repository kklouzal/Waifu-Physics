import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import * as THREE from "three";
import { ChainRig, ChainSet, loadPhysicsEngine, PhysicsInputError, setWorldSubSteps, type ChainLinkParams, type PhysicsEngine, type PhysicsWorld } from "../src/index.js";

const wasm = (name: string) => readFile(new URL(`../wasm/${name}`, import.meta.url));
let enginePromise: Promise<PhysicsEngine> | null = null;
const engine = () => (enginePromise ??= loadPhysicsEngine({ simd: () => wasm("box3d.simd.wasm"), scalar: () => wasm("box3d.scalar.wasm"), prefer: "simd" }));
const DT = 1 / 60;

function world(e: PhysicsEngine, subSteps = 8): PhysicsWorld {
  return e.createWorld({ subSteps, maxLinearSpeed: 40, constraintHertz: 0.25 * 60 * subSteps, constraintDamping: 2 });
}

/** A root object with a chain of n bones of length len along dir (root units = metres). */
function chain(n: number, len: number, dir: [number, number, number]) {
  const root = new THREE.Object3D();
  root.position.set(0, 1.5, 0);
  const bones: THREE.Bone[] = [];
  let parent: THREE.Object3D = root;
  for (let j = 0; j < n; j++) {
    const b = new THREE.Bone();
    b.name = `b${j}`;
    if (j > 0) b.position.set(dir[0] * len, dir[1] * len, dir[2] * len);
    parent.add(b);
    bones.push(b);
    parent = b;
  }
  root.updateMatrixWorld(true);
  return { root, bones, tail: new THREE.Vector3(dir[0] * len, dir[1] * len, dir[2] * len) };
}

function params(over: Partial<ChainLinkParams> = {}): ChainLinkParams {
  return { radius: 0.01, density: 200, frequency: 0, sag: 0.3, loadShare: 1, zeta: 0.3, drag: 1, angularDrag: 0.2, gravityScale: 1, acceleration: null, cone: 2, twist: 0.3, friction: 0.3, category: 8, mask: 1, ...over };
}

function rigFor(w: PhysicsWorld, c: ReturnType<typeof chain>, over: Partial<ChainLinkParams> = {}) {
  return new ChainRig(w, [{ parent: c.root, bones: c.bones, restLocal: c.bones.map((b) => b.quaternion.clone()), tail: c.tail, links: c.bones.map(() => params(over)) }], [], [], { maxHertz: 120 });
}

function step(rig: ChainRig, w: PhysicsWorld, root: THREE.Object3D): void {
  root.updateMatrixWorld(true);
  rig.sample(DT);
  rig.preStep(DT);
  w.step(DT);
  rig.postStep();
  rig.write(1);
}

test("chain sets validate at the boundary and survive repeated small-set lifecycles", async () => {
  const e = await engine();
  for (let run = 0; run < 4; run++) {
    // Sets smaller than one link definition (4 I/O slots) once overflowed their buffer.
    const w = world(e);
    const set = new ChainSet(w, 2);
    const anchor = set.addDriver([0, 1, 0, 0, 0, 0, 1], null, { category: 0, mask: 0 });
    const base = { parent: anchor, frame: [0, 1, 0, 0, 0, 0, 1], c1: [0, 0, 0], c2: [0, -0.1, 0], radius: 0.01, density: 100, friction: 0.3, linearDamping: 0, angularDamping: 0, gravityScale: 1, frameA: [0, 0, 0, 0, 0, 0, 1], frameB: [0, 0, 0, 0, 0, 0, 1], cone: 1, twistLo: -0.2, twistHi: 0.2, hertz: 5, dampingRatio: 0.5, force: null, sleepThreshold: 0, category: 8, mask: 1 };
    assert.throws(() => set.addLink({ ...base, frame: [Number.NaN, 0, 0, 0, 0, 0, 1] }), (err: unknown) => err instanceof PhysicsInputError && err.code === -2);
    assert.throws(() => set.addLink({ ...base, frame: [0, 0, 0, 0, 0, 0, 2] }), (err: unknown) => err instanceof PhysicsInputError && err.code === -3);
    assert.throws(() => set.addLink({ ...base, parent: 7 }), (err: unknown) => err instanceof PhysicsInputError && err.code === -4);
    assert.throws(() => set.addLink({ ...base, radius: 0 }), (err: unknown) => err instanceof PhysicsInputError && err.code === -5);
    assert.throws(() => set.addLink({ ...base, twistLo: 1, twistHi: -1 }), PhysicsInputError);
    const link = set.addLink(base);
    assert.throws(() => set.addLink(base), (err: unknown) => err instanceof PhysicsInputError && err.code === -1, "capacity");
    assert.throws(() => set.track(link, 1, new Float32Array(7), DT), PhysicsInputError, "links are not tracked");
    w.step(DT);
    const out = new Float32Array(13);
    set.read(link, 1, out);
    assert.ok(out.every(Number.isFinite));
    if (run % 2) set.dispose();
    w.dispose();
    set.dispose();
  }
});

test("a horizontal chain holds its style within the sag limit, stays connected and settles", async () => {
  const e = await engine();
  for (const subSteps of [8, 16]) {
    const w = world(e, subSteps);
    const c = chain(6, 0.05, [1, 0, 0]);
    const rig = rigFor(w, c, { sag: 0.2 });
    for (let s = 0; s < 240; s++) step(rig, w, c.root);
    const m = rig.metrics();
    assert.ok(m.finite);
    assert.ok(m.stretchMax < 0.002, `stretch ${m.stretchMax} m at ${subSteps} substeps`);
    assert.ok(m.relSpeedMax < 0.1, `still moving ${m.relSpeedMax} rad/s at ${subSteps} substeps`);
    // The tip droops: below the root, but the chain is not hanging.
    const tip = c.bones.at(-1)!.localToWorld(c.tail.clone());
    const droop = Math.atan2(1.5 - tip.y, tip.x);
    assert.ok(droop > 0.1 && droop < 1.2, `droop ${droop} rad`);
    rig.dispose();
    w.dispose();
  }
});

test("a shaken chain stays finite and connected; feel scales the drives live", async () => {
  const e = await engine();
  const w = world(e, 8);
  const c = chain(10, 0.05, [0, -1, 0]);
  const rig = rigFor(w, c, { sag: 0.4, mask: 0 });
  for (let s = 0; s < 300; s++) {
    c.root.position.x = 0.08 * Math.sin(2 * Math.PI * 2 * s * DT);
    c.root.rotation.y = 0.8 * Math.sin(2 * Math.PI * 0.7 * s * DT);
    step(rig, w, c.root);
  }
  const m = rig.metrics();
  assert.ok(m.finite);
  assert.ok(m.stretchMax < 0.01, `stretch ${m.stretchMax} m`);
  const before = rig.driveTable()[5]!;
  rig.setFeel({ stiffness: 4, damping: 1, gravity: 0 });
  const after = rig.driveTable()[5]!;
  assert.ok(Math.abs(after.k / before.k - 4) < 1e-6, "stiffness feel multiplies k");
  assert.ok(Math.abs(after.hertz / before.hertz - 2) < 1e-3 || after.hertz === 120, "hertz scales with sqrt(k) below the cap");
  assert.throws(() => rig.setFeel({ stiffness: 1, damping: 1, gravity: 2 }));
  rig.dispose();
  w.dispose();
});

test("gravity realism blends a weightless (authored) chain toward true gravity, holding its sag limit", async () => {
  const e = await engine();
  const droopAt = (gravity: number) => {
    const w = world(e, 8);
    const c = chain(4, 0.05, [1, 0, 0]);
    const rig = new ChainRig(w, [{ parent: c.root, bones: c.bones, restLocal: c.bones.map((b) => b.quaternion.clone()), tail: c.tail, links: c.bones.map(() => params({ frequency: 3, sag: 0.3, gravityScale: 0, zeta: 0.3, mask: 0 })) }], [], [], { maxHertz: 120, feel: { stiffness: 1, damping: 1, gravity } });
    for (let s = 0; s < 240; s++) step(rig, w, c.root);
    const tip = c.bones.at(-1)!.localToWorld(c.tail.clone());
    rig.dispose();
    w.dispose();
    return Math.atan2(1.5 - tip.y, tip.x);
  };
  const authored = droopAt(0);
  const real = droopAt(1);
  assert.ok(Math.abs(authored) < 0.01, `weightless chain droops ${authored} rad`);
  assert.ok(real > 0.1 && real < 1.2, `true gravity droop ${real} rad`);
});

test("world substeps are validated", async () => {
  const e = await engine();
  const w = world(e, 16);
  setWorldSubSteps(w, 8);
  w.step(DT);
  assert.throws(() => setWorldSubSteps(w, 0), PhysicsInputError);
  assert.throws(() => setWorldSubSteps(w, 65), PhysicsInputError);
  w.dispose();
});
