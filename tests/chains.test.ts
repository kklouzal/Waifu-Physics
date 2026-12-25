import assert from "node:assert/strict";
import test from "node:test";
import * as THREE from "three";
import { CHAIN_MASS_RATIO, ChainRig, ChainSet, loadPhysicsEngine, worldProfile, PhysicsInputError, segmentDistance, type ChainDef, type ChainLinkParams, type PhysicsEngine, type PhysicsWorld, type WorldOptions } from "../src/index.js";
import { engine, wasm } from "./engine.js";

const DT = 1 / 60;

function world(e: PhysicsEngine, subSteps = 8, options: WorldOptions = {}): PhysicsWorld {
  return e.createWorld({ subSteps, maxLinearSpeed: 40, constraintHertz: 0.25 * 60 * subSteps, constraintDamping: 2, ...options });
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

test("a horizontal chain holds its style (the spring target carries its sag as she stood at build), stays connected and settles; gravity still acts when she turns over", async () => {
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
    // At rest as built: the styled (rest) shape.
    let tip = c.bones.at(-1)!.localToWorld(c.tail.clone());
    const droop = Math.atan2(1.5 - tip.y, tip.x);
    assert.ok(Math.abs(droop) < 0.02, `droop at build ${droop} rad`);
    // A live feel change re-aims the targets with the new stiffness: still styled.
    rig.setFeel({ stiffness: 2, damping: 1, gravity: 0 });
    for (let s = 0; s < 120; s++) step(rig, w, c.root);
    tip = c.bones.at(-1)!.localToWorld(c.tail.clone());
    assert.ok(Math.abs(Math.atan2(1.5 - tip.y, tip.x)) < 0.02, "styled after a feel change");
    // Rolled a quarter turn about the chain (she lies on her side): gravity bends it across its styled plane.
    c.root.rotation.x = Math.PI / 2;
    for (let s = 0; s < 240; s++) step(rig, w, c.root);
    c.root.updateMatrixWorld(true);
    tip = c.bones.at(-1)!.localToWorld(c.tail.clone());
    const across = Math.atan2(1.5 - tip.y, tip.x);
    assert.ok(across > 0.1 && across < 1.2, `droop rolled ${across} rad at ${subSteps} substeps`);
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

test("short links with a lot of drag, pointing ahead at a walking pace, trail steadily at any damping feel", async () => {
  const e = await engine();
  for (const damping of [1, 4]) {
    const w = world(e, 16);
    const c = chain(3, 0.012, [0, 0, 1]);
    const rig = rigFor(w, c, { radius: 0.006, density: 900, sag: 0.08, zeta: 0.02, drag: 198, gravityScale: 0, cone: 0.35, twist: 0.09, mask: 0 });
    rig.setFeel({ stiffness: 1, damping, gravity: 1 });
    const last = c.bones.map((b) => b.quaternion.clone());
    let most = 0;
    for (let s = 0; s < 180; s++) {
      c.root.position.z += 1.3 * DT;
      c.root.position.y = 1.5 + 0.02 * Math.sin(2 * Math.PI * 2 * s * DT);
      c.root.rotation.y = 0.1 * Math.sin(2 * Math.PI * s * DT);
      step(rig, w, c.root);
      c.bones.forEach((b, i) => {
        if (s >= 60) most = Math.max(most, THREE.MathUtils.radToDeg(b.quaternion.angleTo(last[i]!)));
        last[i]!.copy(b.quaternion);
      });
    }
    rig.dispose();
    w.dispose();
    assert.ok(most < 15, `damping ${damping}: ${most.toFixed(1)} degrees in a frame`);
  }
});

test("gravity realism blends a weightless (authored) chain toward true gravity, holding its style", async () => {
  const e = await engine();
  const droopAt = (gravity: number) => {
    const w = world(e, 8);
    const c = chain(4, 0.05, [1, 0, 0]);
    const rig = new ChainRig(w, [{ parent: c.root, bones: c.bones, restLocal: c.bones.map((b) => b.quaternion.clone()), tail: c.tail, links: c.bones.map(() => params({ frequency: 3, sag: 0.3, gravityScale: 0, zeta: 0.3, mask: 0 })) }], [], [], { maxHertz: 120, feel: { stiffness: 1, damping: 1, gravity } });
    for (let s = 0; s < 240; s++) step(rig, w, c.root);
    const built = c.bones.at(-1)!.localToWorld(c.tail.clone());
    // Rolled a quarter turn about the chain: the weight acts across the styled plane.
    c.root.rotation.x = Math.PI / 2;
    for (let s = 0; s < 240; s++) step(rig, w, c.root);
    c.root.updateMatrixWorld(true);
    const rolled = c.bones.at(-1)!.localToWorld(c.tail.clone());
    rig.dispose();
    w.dispose();
    return { built: Math.atan2(1.5 - built.y, built.x), rolled: Math.atan2(1.5 - rolled.y, rolled.x) };
  };
  const authored = droopAt(0);
  const real = droopAt(1);
  assert.ok(Math.abs(authored.built) < 0.01 && Math.abs(authored.rolled) < 0.01, `weightless chain droops ${JSON.stringify(authored)} rad`);
  assert.ok(Math.abs(real.built) < 0.02, `true gravity at build: ${real.built} rad (styled shape held)`);
  assert.ok(real.rolled > 0.1 && real.rolled < 1.2, `true gravity rolled: ${real.rolled} rad`);
});

/** root -> b0 (b0's child b1 `first` m below) -> b1 (tail `second` m below): a short helper above a long link. */
function helperChain(first: number, second: number) {
  const root = new THREE.Object3D();
  root.position.set(0, 1.5, 0);
  const b0 = new THREE.Bone();
  const b1 = new THREE.Bone();
  b1.position.set(0, -first, 0);
  root.add(b0);
  b0.add(b1);
  root.updateMatrixWorld(true);
  return { root, bones: [b0, b1], tail: new THREE.Vector3(0, -second, 0) };
}

test("a light helper link carrying a heavy one: its mass and inertia are floored, the joints hold under shaking", async () => {
  const e = await engine();
  const w = world(e, 16);
  const c = helperChain(0.003, 0.08);
  const rig = new ChainRig(w, [{ parent: c.root, bones: c.bones, restLocal: c.bones.map((b) => b.quaternion.clone()), tail: c.tail, links: [params({ radius: 0.0015 }), params({ radius: 0.02 })] }], [], [], { maxHertz: 120 });
  const masses = rig.set.masses(rig.driverCount, 2);
  assert.ok(masses[0]! >= masses[1]! / CHAIN_MASS_RATIO - 1e-9, `helper ${masses[0]} kg under ${masses[1]} kg`);
  let stretch = 0;
  for (let i = 0; i < 180; i++) {
    c.root.position.x = 0.08 * Math.sin(i * DT * 2 * Math.PI * 2);
    step(rig, w, c.root);
    stretch = Math.max(stretch, rig.metrics().stretchMax);
  }
  assert.ok(stretch < 0.003, `stretch ${stretch} m`);
  rig.dispose();
  w.dispose();
});

/** A hanging 3-link chain and a kinematic capsule collider on its own bone (category 16). */
function hangingWithCollider(e: PhysicsEngine, colliderAt: THREE.Vector3, linkRadius = 0.01, over: Partial<ChainLinkParams> = {}, softHertz = 0) {
  const w = world(e, 16, { softContact: { hertz: softHertz } });
  const c = chain(3, 0.06, [0, -1, 0]);
  const holder = new THREE.Object3D();
  holder.position.copy(colliderAt);
  c.root.add(holder);
  c.root.updateMatrixWorld(true);
  const collider = { bone: holder, c1: new THREE.Vector3(0, 0, -0.1), c2: new THREE.Vector3(0, 0, 0.1), radius: 0.04, category: 16, mask: 8, soft: softHertz > 0 };
  const rig = new ChainRig(w, [{ parent: c.root, bones: c.bones, restLocal: c.bones.map((b) => b.quaternion.clone()), tail: c.tail, links: c.bones.map(() => params({ mask: 1 | 16, radius: linkRadius, ...over })) }], [collider], [], { maxHertz: 120 });
  return { w, c, holder, rig };
}

test("contacts: a collider over a link's joint anchor is passed (it cannot be resolved), one below the anchor pushes the link aside and out of it", async () => {
  const e = await engine();
  // The collider covers the first joint (the anchor at the root): no fight, the chain hangs at rest through it.
  const covered = hangingWithCollider(e, new THREE.Vector3(0.01, -0.01, 0));
  let stretch = 0;
  for (let i = 0; i < 120; i++) {
    step(covered.rig, covered.w, covered.c.root);
    stretch = Math.max(stretch, covered.rig.metrics().stretchMax);
  }
  assert.ok(stretch < 0.002, `covered anchor: stretch ${stretch} m`);
  assert.ok(covered.rig.metrics().deviationMax < 0.1, `covered anchor: deviation ${covered.rig.metrics().deviationMax} rad`);
  covered.rig.dispose();
  covered.w.dispose();
  // Below the anchor, moved 10 mm into the links with their axis outside it: they are pushed out to the side, joints hold.
  const below = hangingWithCollider(e, new THREE.Vector3(0.08, -0.12, 0), 0.02);
  stretch = 0;
  for (let i = 0; i < 180; i++) {
    below.holder.position.x = Math.max(0.05, 0.08 - i * 0.001);
    step(below.rig, below.w, below.c.root);
    stretch = Math.max(stretch, below.rig.metrics().stretchMax);
  }
  const m = below.rig.metrics();
  assert.ok(m.penetrationMax < 0.0015, `below: penetration ${m.penetrationMax} m`);
  assert.ok(m.deviationMax > 0.03, `below: pushed aside ${m.deviationMax} rad`);
  assert.ok(stretch < 0.002, `below: stretch ${stretch} m`);
  below.rig.dispose();
  below.w.dispose();
});

test("contacts: a thin strand lying along a collider is lifted by it as it rises, though its joints are close to the surface", async () => {
  const e = await engine();
  // Links of 3 mm, their joints 4 mm off a thigh along them; it comes up against them, turning about its upper end.
  const { rig, w, c, holder } = hangingWithCollider(e, new THREE.Vector3(0.044, 0, 0), 0.003);
  let inside = 0;
  for (let i = 0; i < 240; i++) {
    const angle = -Math.min(i * 0.01, 0.35);
    holder.rotation.set(Math.PI / 2, 0, angle, "ZXY");
    step(rig, w, c.root);
    if (i > 5) inside = Math.max(inside, rig.metrics().penetrationAnyMax);
  }
  // Contacts at joints this close were dropped once: the strand hung straight on, 34 mm inside.
  assert.ok(inside < 0.004, `${inside} m inside`);
  assert.ok(rig.metrics().deviationMax > 0.3, `turned by ${rig.metrics().deviationMax} rad`);
  rig.dispose();
  w.dispose();
});

test("contacts: a strand lying on a collider stays on it as the collider comes over its joint", async () => {
  const e = await engine();
  // As above, but the thigh turns so far that its surface passes the strand's own joint, 4 mm off it at first.
  const { rig, w, c, holder } = hangingWithCollider(e, new THREE.Vector3(0.044, 0, 0), 0.003);
  for (let i = 0; i < 240; i++) {
    holder.rotation.set(Math.PI / 2, 0, -Math.min(i * 0.005, 0.6), "ZXY");
    step(rig, w, c.root);
  }
  // The contact is dropped then; the strand fell back through the thigh (straight again, 43 mm inside).
  const m = rig.metrics();
  assert.ok(m.deviationMax > 0.4, `turned by ${m.deviationMax} rad`);
  assert.ok(m.penetrationAnyMax < 0.02, `${m.penetrationAnyMax} m inside`);
  rig.dispose();
  w.dispose();
});

test("contacts: links pressed onto a collider by their springs (a skirt held in its shape as the thigh rises) lie still on it, however stiff", async () => {
  const e = await engine();
  for (const [sag, inside] of [[0.02, 0.0035], [0.05, 0.002], [0.1, 0.0015], [0.2, 0.001]] as const) {
    const { rig, w, c, holder } = hangingWithCollider(e, new THREE.Vector3(0.12, -0.13, 0), 0.01, { sag, zeta: 0.5 });
    const tip = c.bones.at(-1)!, track: THREE.Vector3[] = [];
    for (let i = 0; i < 480; i++) {
      holder.position.x = Math.max(0.035, 0.12 - i * 0.002);
      step(rig, w, c.root);
      if (i >= 360) track.push(tip.localToWorld(c.tail.clone()));
    }
    const m = rig.metrics();
    // The contact alone bears the spring: a little inside, and at rest. Turned out of it after each step as well, the
    // tip went to and fro by up to 1.8 mm.
    assert.ok(m.penetrationAnyMax < inside, `sag ${sag}: ${m.penetrationAnyMax} m inside`);
    assert.ok(m.stretchMax < 0.002, `sag ${sag}: stretch ${m.stretchMax} m`);
    assert.ok(m.deviationMax > 0.03, `sag ${sag}: pushed aside`);
    const span = new THREE.Box3().setFromPoints(track).getSize(new THREE.Vector3()).length();
    assert.ok(span < 0.00005, `sag ${sag}: moves by ${(span * 1000).toFixed(3)} mm in two seconds`);
    rig.dispose();
    w.dispose();
  }
});

test("contacts: what is in or against a collider as built keeps its styled place, and is pushed as soon as the collider comes nearer", async () => {
  const e = await engine();
  // Link axis at x = 0, radius 20 mm; collider radius 40 mm with its axis at x: 12 mm deep in the link, the axis 10 and 28 mm inside (that one comes past the link's own).
  // The nearer its joints lie to the collider's axis, the less a turn can do for it: that one is pushed a little only.
  for (const [x, pushed] of [[0.048, 0.015], [0.03, 0.015], [0.012, 0.003]] as const) {
    const { rig, w, c, holder } = hangingWithCollider(e, new THREE.Vector3(x, -0.12, 0), 0.02, { sag: 0.1, zeta: 0.5 });
    const styled = c.bones.map((b) => b.getWorldPosition(new THREE.Vector3()));
    const off = () => Math.max(...c.bones.map((b, i) => b.getWorldPosition(new THREE.Vector3()).distanceTo(styled[i]!)));
    for (let i = 0; i < 120; i++) step(rig, w, c.root);
    assert.ok(off() < 0.0005, `collider at ${x} m: ${off()} m off its place at rest`);
    // Evenly, to the side it was built on: also as the collider's axis comes past the link's.
    const tip = () => c.bones.at(-1)!.localToWorld(c.tail.clone()), track = [tip()];
    for (let i = 0; i < 240; i++) {
      holder.position.x = Math.max(x - 0.02, x - i * 0.0005);
      step(rig, w, c.root);
      track.push(tip());
    }
    assert.ok(off() > pushed, `collider at ${x} m: pushed aside by ${off()} m as it comes 20 mm nearer`);
    const ways = track.slice(1).map((p, i) => p.clone().sub(track[i]!)), jerk = Math.max(...ways.slice(1).map((v, i) => v.distanceTo(ways[i]!)));
    assert.ok(jerk < 0.0015, `collider at ${x} m: the tip jerks by ${jerk} m`);
    rig.dispose();
    w.dispose();
  }
});

test("contacts: a stiff strand on a collider as built goes no deeper as its styled place turns into it, lies still, and hangs as styled again after", async () => {
  const e = await engine();
  // As stiff as the contact (sag 0.02) and softer; lying along a chest (a lock on a back), its axis on the surface: 10 mm in it, no contact.
  for (const sag of [0.02, 0.2]) {
    const w = world(e, 16), c = chain(2, 0.052, [0, -1, 0]), chest = new THREE.Object3D();
    chest.position.set(0.1, 1.41, 0);
    const base = new THREE.Object3D();
    c.root.position.set(0, 1.5, 0);
    base.add(c.root, chest);
    base.updateMatrixWorld(true);
    const rig = new ChainRig(w, [{ parent: c.root, bones: c.bones, restLocal: c.bones.map((b) => b.quaternion.clone()), tail: c.tail, links: c.bones.map(() => params({ mask: 1 | 16, radius: 0.01, sag, zeta: 0.35 })) }],
      [{ bone: chest, c1: new THREE.Vector3(0, -0.2, 0), c2: new THREE.Vector3(0, 0.2, 0), radius: 0.1, category: 16, mask: 8, friction: 0 }], [], { maxHertz: 120 });
    const depth = () => {
      base.updateMatrixWorld(true);
      return Math.max(...c.bones.map((b) => 0.11 - segmentDistance(b.localToWorld(new THREE.Vector3(0, -0.01, 0)), b.localToWorld(new THREE.Vector3(0, -0.042, 0)), new THREE.Vector3(0.1, 1.21, 0), new THREE.Vector3(0.1, 1.61, 0))));
    };
    const turned = () => Math.max(...c.bones.map((b) => b.quaternion.angleTo(new THREE.Quaternion())));
    const settle = (angle: number) => {
      let last = new THREE.Vector3(), way = 0;
      for (let i = 0; i < 240; i++) {
        c.root.rotation.z += THREE.MathUtils.clamp(angle - c.root.rotation.z, -0.02, 0.02);
        step(rig, w, base);
        const p = c.bones.at(-1)!.localToWorld(c.tail.clone());
        if (i > 200) way = Math.max(way, p.distanceTo(last));
        last = p;
      }
      return way;
    };
    settle(0);
    const still = settle(0.9);
    assert.ok(turned() > 0.2, `sag ${sag}: it is held aside, by ${turned()} rad`);
    assert.ok(depth() < 0.012, `sag ${sag}: ${depth()} m deep`);
    assert.ok(still < 0.00005, `sag ${sag}: it lies still, ${still} m in a step`);
    settle(0);
    assert.ok(turned() < 0.02, `sag ${sag}: as styled again, ${turned()} rad off`);
    rig.dispose();
    w.dispose();
  }
});

test("contacts: a soft collider moved into a stiff panel (a forearm into a skirt) presses it aside without whipping it", async () => {
  const e = await engine();
  // The panel's tip: its largest way in one step, the largest change of that from step to step, and its way at the end.
  const swept = (softHertz: number) => {
    const { rig, w, c, holder } = hangingWithCollider(e, new THREE.Vector3(0.16, -0.05, 0), 0.02, { sag: 0.02, zeta: 0.5 }, softHertz);
    const tip = c.bones.at(-1)!, track: THREE.Vector3[] = [];
    for (let i = 0; i < 180; i++) {
      // 12 cm in a quarter of a second, and held there.
      holder.position.x = 0.16 - 0.12 * THREE.MathUtils.smoothstep(i, 60, 75);
      step(rig, w, c.root);
      track.push(tip.localToWorld(c.tail.clone()));
    }
    const ways = track.slice(1).map((p, i) => p.clone().sub(track[i]!));
    rig.dispose();
    w.dispose();
    return { most: Math.max(...ways.map((v) => v.length())), jerk: Math.max(...ways.slice(1).map((v, i) => v.distanceTo(ways[i]!))), last: ways.at(-1)!.length() };
  };
  const soft = swept(3), regular = swept(0);
  assert.ok(soft.most > 0.005, `it is pressed aside: ${soft.most} m in a step`);
  assert.ok(soft.most < 0.018, `the tip moves ${soft.most} m in a step`);
  assert.ok(soft.jerk < 0.013 && soft.jerk < 0.7 * regular.jerk, `the tip jerks by ${soft.jerk} m (regular contact ${regular.jerk})`);
  assert.ok(soft.last < 0.0001, `it comes to rest: ${soft.last} m in the last step`);
});

test("a chain branching off a link (a VRM 0.x branch) is jointed to it: the link carries it and the tree holds its shape", async () => {
  const e = await engine();
  // Chain A: one light 4 cm link hanging down; chain B (three heavy links) hangs sideways (-x) from a plain bone at A's
  // tail. Jointed to A's link, B's weight is A's load: A's drive counts it and its target holds the tree in its pose
  // (driven from A's drawn bone instead, B would weigh nothing on A and follow it kinematically).
  const build = (withBranch: boolean) => {
    const w = world(e, 16);
    const a = chain(1, 0.04, [0, -1, 0]);
    const fork = new THREE.Bone();
    fork.name = "fork";
    fork.position.set(0, -0.04, 0);
    a.bones[0]!.add(fork);
    const bones: THREE.Bone[] = [];
    let parent: THREE.Object3D = fork;
    for (let j = 0; j < 3; j++) {
      const b = new THREE.Bone();
      b.name = `branch${j}`;
      if (j > 0) b.position.set(-0.05, 0, 0);
      parent.add(b);
      bones.push(b);
      parent = b;
    }
    a.root.updateMatrixWorld(true);
    const defs = [{ parent: a.root, bones: a.bones, restLocal: a.bones.map((b) => b.quaternion.clone()), tail: a.tail, links: [params({ sag: 0.3, mask: 0 })] }];
    if (withBranch) defs.push({ parent: fork, bones, restLocal: bones.map((b) => b.quaternion.clone()), tail: new THREE.Vector3(-0.05, 0, 0), links: bones.map(() => params({ sag: 0.3, density: 1500, radius: 0.01, mask: 0 })) });
    const rig = new ChainRig(w, defs, [], [], { maxHertz: 120 });
    return { w, a, rig, bones };
  };
  const alone = build(false);
  const kAlone = (alone.rig.driveTable()[0]!).k;
  alone.rig.dispose();
  alone.w.dispose();
  const tree = build(true);
  assert.ok(tree.rig.driveTable()[0]!.k > 5 * kAlone, `the link's drive counts the branch: k ${tree.rig.driveTable()[0]!.k} vs ${kAlone} alone`);
  for (let i = 0; i < 180; i++) step(tree.rig, tree.w, tree.a.root);
  const m = tree.rig.metrics();
  assert.ok(m.finite && m.stretchMax < 0.002, `joined: stretch ${m.stretchMax} m`);
  assert.ok(m.deviationMax < (6 * Math.PI) / 180, `holds its pose: ${(m.deviationMax * 180) / Math.PI} deg (${m.worst.stretch})`);
  tree.rig.dispose();
  tree.w.dispose();
  // A hair block: five strands branching off a 45 mm link, anchored 12 cm out on a plain bone at its tail (a VRM 0.x
  // back-hair block). Swayed: the joints hold (no recovery), the tree stays joined.
  const w = world(e, 8);
  const a = chain(1, 0.045, [0, -1, 0]);
  const fork = new THREE.Bone();
  fork.position.set(0, -0.045, 0);
  a.bones[0]!.add(fork);
  const defs: ChainDef[] = [{ parent: a.root, bones: a.bones, restLocal: a.bones.map((b) => b.quaternion.clone()), tail: a.tail, links: [params({ sag: 0.2, mask: 0 })] }];
  for (let k = 0; k < 5; k++) {
    const bones: THREE.Bone[] = [];
    let parent: THREE.Object3D = fork;
    for (let j = 0; j < 3; j++) {
      const b = new THREE.Bone();
      b.position.set(j === 0 ? 0.03 * (k - 2) : 0, -0.12, j === 0 ? 0.02 : 0);
      parent.add(b);
      bones.push(b);
      parent = b;
    }
    defs.push({ parent: fork, bones, restLocal: bones.map((b) => b.quaternion.clone()), tail: new THREE.Vector3(0, -0.13, 0), links: bones.map(() => params({ sag: 0.3, density: 120, radius: 0.015, mask: 0 })) });
  }
  a.root.updateMatrixWorld(true);
  const block = new ChainRig(w, defs, [], [], { maxHertz: 120 });
  let stretch = 0;
  for (let i = 0; i < 240; i++) {
    a.root.position.x = 0.15 * Math.sin(i / 6);
    step(block, w, a.root);
    stretch = Math.max(stretch, block.metrics().stretchMax);
  }
  assert.equal(block.recoveries, 0, "no joint failed");
  assert.ok(block.metrics().finite && stretch < 0.005, `joined: stretch ${stretch} m`);
  block.dispose();
  w.dispose();
});

test("contacts: a collider swept through a chain faster than the contact margin per step does not fling it", async () => {
  const e = await engine();
  for (const speed of [0.3, 6]) {
    const s = hangingWithCollider(e, new THREE.Vector3(-0.3, -0.12, 0));
    let stretch = 0;
    let tail = 0;
    let deviation = 0;
    for (let i = 0; i < 150; i++) {
      s.holder.position.x = Math.min(0.3, -0.3 + speed * i * DT);
      step(s.rig, s.w, s.c.root);
      const m = s.rig.metrics();
      stretch = Math.max(stretch, m.stretchMax);
      tail = Math.max(tail, m.tailSpeedMax);
      deviation = Math.max(deviation, m.deviationMax);
      assert.ok(m.finite);
    }
    assert.ok(stretch < 0.005, `${speed} m/s: stretch ${stretch} m`);
    assert.ok(tail < 3, `${speed} m/s: tail speed ${tail} m/s`);
    // The slow sweep pushes the chain aside on its way.
    if (speed < 1) assert.ok(deviation > 0.3, `${speed} m/s: pushed ${deviation} rad`);
    s.rig.dispose();
    s.w.dispose();
  }
});

test("anchors move at the sampled speed whatever the frame/step phase: steps placed by the fixed-step clock", async () => {
  const e = await engine();
  // Frame deltas (in steps) and whether the steps run before the frame's sample (a grab stepping at its own stage) or
  // after it; each step ends `acc` before the frame time (a fixed-step accumulator as the physics scene's).
  const cases = [
    { name: "0/2 steps, early", deltas: [0.4, 1.6], early: true, hold: false },
    { name: "0/2 steps, early, holding the sample", deltas: [0.4, 1.6], early: true, hold: true },
    { name: "144 Hz, late", deltas: [60 / 144], early: false, hold: false },
    { name: "60 Hz jittered, late", deltas: [0.97, 1.05, 0.99, 1.02, 0.96, 1.01], early: false, hold: false }
  ];
  for (const c of cases) {
    const w = world(e, 8);
    const ch = chain(2, 0.05, [0, -1, 0]);
    const rig = rigFor(w, ch);
    const v = 1;
    const speeds: number[] = [];
    const state = new Float32Array(13);
    let t = 0;
    let acc = 0;
    let since = 0;
    rig.sample(0);
    const steps = () => {
      while (acc >= DT - 1e-12) {
        acc -= DT;
        rig.preStep(DT, c.hold ? 0 : since - acc);
        w.step(DT);
        rig.postStep();
        rig.set.read(0, 1, state);
        if (t > 6 * DT) speeds.push(state[7]!);
      }
    };
    for (let frame = 0; frame < 60; frame++) {
      const delta = c.deltas[frame % c.deltas.length]! * DT;
      t += delta;
      acc += delta;
      since += delta;
      if (c.early) steps();
      ch.root.position.x = v * t;
      ch.root.updateMatrixWorld(true);
      rig.sample(since);
      since = 0;
      if (!c.early) steps();
    }
    const spread = Math.max(...speeds) - Math.min(...speeds);
    if (c.hold) assert.ok(spread > 0.5 * v, `${c.name}: holding the last sample stops and jumps (the case the clock removes)`);
    else assert.ok(spread < 0.02 * v, `${c.name}: anchor speeds ${Math.min(...speeds)}..${Math.max(...speeds)}`);
    rig.dispose();
    w.dispose();
  }
});

test("write-back draws each link's direction without its roll: twisted links do not twist the bones", async () => {
  const e = await engine();
  const w = world(e);
  // Bones with non-identity rest rotations (an exported rig), hanging down from the root.
  const c = chain(5, 0.06, [0, -1, 0]);
  const acc = new THREE.Quaternion();
  c.bones.forEach((bone, j) => {
    const r = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0.3, 1, 0.2).normalize(), 0.4 + 0.3 * j);
    bone.quaternion.copy(r);
    // Straight down in the world: the offset in the parent bone's frame.
    if (j > 0) bone.position.set(0, -0.06, 0).applyQuaternion(acc.clone().invert());
    acc.multiply(r);
  });
  const tail = new THREE.Vector3(0, -0.06, 0).applyQuaternion(acc.clone().invert());
  c.root.updateMatrixWorld(true);
  const rig = new ChainRig(w, [{ parent: c.root, bones: c.bones, restLocal: c.bones.map((b) => b.quaternion.clone()), tail, links: c.bones.map(() => params({ twist: 1.2 })) }], [], [], { maxHertz: 120 });
  rig.sample(0);
  // Physical state: every link swung 0.3 rad about x and rolled 1 rad about its own (vertical) axis, accumulated.
  const n = c.bones.length;
  const states = new Float32Array(n * 13);
  rig.readLinks(states);
  const swing = new THREE.Quaternion();
  const roll = new THREE.Quaternion();
  const linkWorld = new THREE.Quaternion();
  const axes: THREE.Vector3[] = [];
  const pos = new THREE.Vector3(0, 1.5, 0);
  for (let j = 0; j < n; j++) {
    const s = states.subarray(j * 13);
    const rest = new THREE.Quaternion(s[3], s[4], s[5], s[6]);
    swing.setFromAxisAngle(new THREE.Vector3(1, 0, 0), 0.3 * (j + 1));
    roll.setFromAxisAngle(new THREE.Vector3(0, 1, 0), 1.0 * (j + 1));
    linkWorld.copy(swing).multiply(roll).multiply(rest);
    s.set([pos.x, pos.y, pos.z, linkWorld.x, linkWorld.y, linkWorld.z, linkWorld.w, 0, 0, 0, 0, 0, 0]);
    const axis = new THREE.Vector3(0, -1, 0).applyQuaternion(swing);
    axes.push(axis);
    pos.addScaledVector(axis, 0.06);
  }
  (rig as unknown as { set: ChainSet; firstLink: number }).set.set((rig as unknown as { firstLink: number }).firstLink, n, states);
  rig.postStep();
  rig.write(1);
  c.root.updateMatrixWorld(true);
  const restAxis = new THREE.Vector3();
  c.bones.forEach((bone, j) => {
    // Drawn bone direction = the link's.
    const head = bone.getWorldPosition(new THREE.Vector3());
    const tip = j + 1 < n ? c.bones[j + 1]!.getWorldPosition(new THREE.Vector3()) : bone.localToWorld(tail.clone());
    const dir = tip.sub(head).normalize();
    assert.ok(dir.distanceTo(axes[j]!) < 1e-4, `bone ${j} direction ${dir.toArray().join(",")} vs link ${axes[j]!.toArray().join(",")}`);
    // No roll: the local rotation is the rest rotation times a swing about an axis across the bone.
    const delta = (rig as unknown as { links: Array<{ restLocal: THREE.Quaternion; axis: THREE.Vector3 }> }).links[j]!;
    const d = delta.restLocal.clone().invert().multiply(bone.quaternion);
    restAxis.copy(delta.axis);
    const twist = 2 * Math.atan2(d.x * restAxis.x + d.y * restAxis.y + d.z * restAxis.z, d.w);
    assert.ok(Math.abs(twist) < 1e-4, `bone ${j} twist ${twist}`);
  });
  rig.dispose();
  w.dispose();
});

test("a short stiff strand flung beyond what the solver resolves is placed back on its bones, not left spinning", async () => {
  const e = await engine();
  const lengths = [12.8, 12.2, 11.5, 11.2, 13.6, 11.6, 11.6].map((x) => x / 1000);
  for (const amp of [0.5, 1.5]) {
    const w = world(e, 16);
    const head = new THREE.Object3D();
    head.position.set(0, 1.5, 0);
    const anchor = new THREE.Object3D();
    anchor.position.set(0, 0.16, 0);
    head.add(anchor);
    const bones: THREE.Bone[] = [];
    let p: THREE.Object3D = anchor;
    lengths.forEach((_, j) => {
      const b = new THREE.Bone();
      if (j > 0) b.position.set(0, lengths[j - 1]!, 0.002);
      p.add(b);
      bones.push(b);
      p = b;
    });
    head.updateMatrixWorld(true);
    const link = params({ radius: 0.005, density: 120, frequency: 3, sag: 0.55, zeta: 0.02, drag: 7, gravityScale: 0, cone: 1.9, twist: 0.26, mask: 0 });
    const rig = new ChainRig(w, [{ parent: anchor, bones, restLocal: bones.map((b) => b.quaternion.clone()), tail: new THREE.Vector3(0, 0.0116, 0.002), links: bones.map(() => link) }], [], [], { maxHertz: 120, feel: { stiffness: 1, damping: 1, gravity: 1 } });
    let after = 0;
    for (let k = 1; k <= 420; k++) {
      // A fling: the head swung at 3 Hz (amp 1.5: up to 28 rad/s and 8 m/s, about 20 g at the strand), then held.
      const t = k * DT;
      const a = t < 4 ? amp : 0;
      head.position.set(0.3 * a * Math.sin(2 * Math.PI * 3 * t), 1.5 + 0.2 * a * Math.sin(2 * Math.PI * 3.9 * t), 0);
      head.rotation.set(a * Math.sin(2 * Math.PI * 3 * t), 0.5 * a * Math.sin(2 * Math.PI * 2.1 * t), 0);
      head.updateMatrixWorld(true);
      rig.sample(k === 1 ? 0 : DT);
      rig.preStep(DT, 0);
      w.step(DT);
      rig.postStep();
      rig.write(1);
      if (t > 5) after = Math.max(after, rig.metrics().relSpeedMax);
    }
    if (amp < 1) assert.equal(rig.recoveries, 0, "loads the solver resolves are left alone");
    else assert.ok(rig.recoveries > 0, "the runaway was caught");
    assert.ok(after < 5, `amp ${amp}: settled after the fling (relative speed ${after} rad/s; a runaway spins at 1000+)`);
    rig.dispose();
    w.dispose();
  }
});

test("a heavy part on a millimetre mount holds its pose: the joint springs get the inertia they need under the hertz cap", async () => {
  const e = await engine();
  const w = world(e, 16);
  // A wing of 6 broad links sticking out sideways from a 14 mm mount link, stiff (sag 0.06 rad) under true gravity.
  const lengths = [14, 30, 35, 60, 69, 66, 66].map((x) => x / 1000);
  const radii = [6.9, 15, 15, 15, 15.6, 15, 15].map((x) => x / 1000);
  const root = new THREE.Object3D();
  root.position.set(0, 1, 0);
  const dir = new THREE.Vector3(0.8, -0.6, 0).normalize();
  const bones: THREE.Bone[] = [];
  let p: THREE.Object3D = root;
  lengths.forEach((_, j) => {
    const b = new THREE.Bone();
    if (j > 0) b.position.copy(dir).multiplyScalar(lengths[j - 1]!);
    p.add(b);
    bones.push(b);
    p = b;
  });
  root.updateMatrixWorld(true);
  const rest = bones.map((b) => b.quaternion.clone());
  const links = lengths.map((_, j) => params({ radius: radii[j]!, density: 200, sag: 0.06, zeta: 0.5, cone: 0.52, twist: 0.14, mask: 0 }));
  const rig = new ChainRig(w, [{ parent: root, bones, restLocal: rest.map((q) => q.clone()), tail: dir.clone().multiplyScalar(lengths.at(-1)!), links }], [], [], { maxHertz: 120 });
  for (let k = 0; k < 240; k++) step(rig, w, root);
  const hertz = rig.driveTable().map((d) => d.hertz);
  assert.ok(Math.max(...hertz) <= 120 * 0.8 + 1e-6, `drives within the headroom: ${hertz.map((h) => h.toFixed(0)).join("/")}`);
  bones.forEach((b, j) => {
    const deg = (b.quaternion.angleTo(rest[j]!) * 180) / Math.PI;
    // Holding the part horizontal would sag 0.06 rad (3.4 deg); a capped spring on the bare mount hung 20 deg.
    assert.ok(deg < 4, `joint ${j} hangs ${deg.toFixed(1)} deg off its pose`);
  });
  rig.dispose();
  w.dispose();
});

test("a rest offset turns a link's spring target: it settles turned, on its spring, and back when cleared", async () => {
  const e = await engine();
  const w = world(e, 16);
  const c = chain(1, 0.1, [0, -1, 0]);
  const rig = rigFor(w, c, { sag: 0.05, mask: 0 });
  const lean = () => {
    const tip = c.bones[0]!.localToWorld(c.tail.clone()).sub(c.root.getWorldPosition(new THREE.Vector3()));
    return (Math.atan2(tip.x, -tip.y) * 180) / Math.PI;
  };
  for (let i = 0; i < 60; i++) step(rig, w, c.root);
  assert.ok(Math.abs(lean()) < 1, `rests in its pose: ${lean()} deg`);
  // 25 deg toward +x in the bone's rest frame (the tail along -y).
  rig.setRestOffsets(() => new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), (25 * Math.PI) / 180));
  for (let i = 0; i < 120; i++) step(rig, w, c.root);
  assert.ok(Math.abs(lean() - 25) < 2, `settles on the turned target: ${lean()} deg`);
  rig.setRestOffsets(() => null);
  for (let i = 0; i < 120; i++) step(rig, w, c.root);
  assert.ok(Math.abs(lean()) < 1, `back in its pose: ${lean()} deg`);
  rig.dispose();
  w.dispose();
});

test("a chain linked through static basis nodes (not bones) moves like the same chain of direct children", async () => {
  const e = await engine();
  const tips: THREE.Vector3[][] = [];
  for (const basis of [false, true]) {
    const w = world(e, 16);
    const root = new THREE.Object3D();
    root.position.set(0, 1.5, 0);
    const bones: THREE.Bone[] = [];
    let parent: THREE.Object3D = root;
    const turn = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), 0.4);
    for (let j = 0; j < 4; j++) {
      const b = new THREE.Bone();
      const offset = new THREE.Vector3(0.06, -0.02, 0).multiplyScalar(j > 0 ? 1 : 0);
      if (basis && j > 0) {
        // The basis node holds the offset and a rotation; the bone sits at its origin with the inverse rotation.
        const node = new THREE.Object3D();
        node.position.copy(offset);
        node.quaternion.copy(turn);
        b.quaternion.copy(turn).invert();
        parent.add(node);
        node.add(b);
      } else {
        b.position.copy(offset);
        parent.add(b);
      }
      bones.push(b);
      parent = b;
    }
    root.updateMatrixWorld(true);
    const tail = new THREE.Vector3(0.06, -0.02, 0).applyQuaternion(bones[3]!.getWorldQuaternion(new THREE.Quaternion()).invert());
    const rig = new ChainRig(w, [{ parent: root, bones, restLocal: bones.map((b) => b.quaternion.clone()), tail, links: bones.map(() => params()) }], [], [], { maxHertz: 120 });
    const run: THREE.Vector3[] = [];
    for (let i = 0; i < 90; i++) {
      root.position.x = 0.1 * Math.sin(i * DT * 2 * Math.PI * 1.5);
      step(rig, w, root);
      root.updateMatrixWorld(true);
      run.push(bones[3]!.getWorldPosition(new THREE.Vector3()));
    }
    assert.ok(rig.metrics().stretchMax < 0.003);
    tips.push(run);
    rig.dispose();
    w.dispose();
  }
  const moved = tips[0]!.reduce((m, p) => Math.max(m, p.distanceTo(tips[0]![0]!)), 0);
  const apart = tips[0]!.reduce((m, p, i) => Math.max(m, p.distanceTo(tips[1]![i]!)), 0);
  assert.ok(moved > 0.02, `the chain swings (${moved} m)`);
  assert.ok(apart < 0.002, `basis-linked and direct chains apart by ${apart} m`);
});

test("world profile: Box3D's breakdown of the last step, finite and non-negative", async () => {
  const e = await engine();
  const w = world(e, 8);
  const c = chain(3, 0.05, [0, -1, 0]);
  const rig = rigFor(w, c);
  step(rig, w, c.root);
  const p = worldProfile(w);
  for (const v of Object.values(p)) assert.ok(Number.isFinite(v) && v >= 0);
  assert.ok(p.step >= p.solve);
  rig.dispose();
  w.dispose();
});

test("a rig carried through the world with her bones continues as if nothing had happened: shapes and velocities relative to her", async () => {
  const e = await engine();
  // Two identical swaying figures; B is carried (2.3 m, far beyond the teleport distance, and turned by `yaw` about the
  // vertical) mid-swing, then small carries every frame, as a character kept at her place on a moving view is.
  const run = (announce: boolean, yaw: number) => {
    const a = { w: world(e), c: chain(5, 0.08, [0, -1, 0]) };
    const b = { w: world(e), c: chain(5, 0.08, [0, -1, 0]) };
    const rigs = [a, b].map(({ w, c }) => rigFor(w, c, { frequency: 2, zeta: 0.15, drag: 0.2 }));
    // B's root is A's sway seen from the frame she was carried into.
    const frame = new THREE.Matrix4();
    const sway = new THREE.Matrix4();
    let worst = 0;
    let swing = 0;
    for (let i = 0; i < 150; i++) {
      const t = i * DT;
      a.c.root.position.set(0.25 * Math.sin(t * 6), 1.5, 0.1 * Math.cos(t * 4));
      a.c.root.rotation.set(0, 0.4 * Math.sin(t * 3), 0.3 * Math.sin(t * 5));
      a.c.root.updateMatrixWorld(true);
      const move = i === 60 ? new THREE.Matrix4().makeRotationY(THREE.MathUtils.degToRad(yaw)).setPosition(2.3, 0, -0.7) : i > 60 ? new THREE.Matrix4().makeTranslation(0.004, 0, -0.002) : null;
      if (move) {
        // The carry: her root and bones first (the pose of the last frame, moved), then the rig.
        const before = frame.clone();
        frame.premultiply(move);
        sway.copy(frame).multiply(before.invert()).multiply(b.c.root.matrixWorld).decompose(b.c.root.position, b.c.root.quaternion, b.c.root.scale);
        b.c.root.updateMatrixWorld(true);
        if (announce) rigs[1]!.carry(move);
      }
      sway.copy(frame).multiply(a.c.root.matrixWorld).decompose(b.c.root.position, b.c.root.quaternion, b.c.root.scale);
      step(rigs[0]!, a.w, a.c.root);
      step(rigs[1]!, b.w, b.c.root);
      a.c.bones.forEach((bone, j) => {
        worst = Math.max(worst, bone.quaternion.angleTo(b.c.bones[j]!.quaternion));
        swing = Math.max(swing, bone.quaternion.angleTo(new THREE.Quaternion()));
      });
    }
    const resets = rigs[1]!.resets;
    rigs.forEach((rig) => rig.dispose());
    a.w.dispose();
    b.w.dispose();
    return { worst, swing, resets };
  };
  const carried = run(true, 0);
  assert.ok(carried.swing > 0.2, `the chain swung (${carried.swing} rad)`);
  assert.ok(carried.worst < 2e-3, `the carried chain matches the one left alone (worst ${carried.worst} rad)`);
  assert.equal(carried.resets, 1, "nothing was placed back on the bones after the build");
  // Turned as well, the solve is the same up to the solver's own dependence on the world's axes.
  const turned = run(true, 70);
  assert.ok(turned.worst < 0.03, `the turned chain matches the one left alone (worst ${turned.worst} rad)`);
  assert.equal(turned.resets, 1);
  // Sensitive: unannounced, the same move is a teleport (chains placed at rest) and then a drag on every frame.
  const silent = run(false, 0);
  assert.ok(silent.worst > 0.1, `an unannounced carry disturbs the chain (worst ${silent.worst} rad)`);
});

test("a rig simulated away from where she is drawn (shift): a figure drawn under the floor keeps her chains on it", async () => {
  const e = await engine();
  // Two identical figures swaying low over a floor, their chains' ends lying on it; B is then drawn `lowered` further
  // down (inside the floor) while her rig goes on where it was.
  const run = (lowered: number, announce: boolean) => {
    const [a, b] = [0, 1].map(() => {
      const w = world(e);
      const floor = w.addBody([0, -0.5, 0, 0, 0, 0, 1], { type: "static" });
      w.addShape(floor, { kind: "box", half: [5, 0.5, 5] }, { density: 0, friction: 0.5 }, { category: 1, mask: -1 });
      const c = chain(5, 0.08, [0, -1, 0]);
      return { w, c, rig: rigFor(w, c, { frequency: 2, zeta: 0.15, drag: 0.2 }) };
    }) as [{ w: PhysicsWorld; c: ReturnType<typeof chain>; rig: ChainRig }, { w: PhysicsWorld; c: ReturnType<typeof chain>; rig: ChainRig }];
    let worst = 0;
    let bent = 0;
    for (let i = 0; i < 150; i++) {
      const t = i * DT;
      a.c.root.position.set(0.25 * Math.sin(t * 6), 0.3 + 0.04 * Math.sin(t * 4), 0);
      b.c.root.position.copy(a.c.root.position);
      if (i >= 60) b.c.root.position.y -= lowered;
      if (i === 60 && announce) b.rig.shift.y = lowered;
      step(a.rig, a.w, a.c.root);
      step(b.rig, b.w, b.c.root);
      a.c.bones.forEach((bone, j) => {
        worst = Math.max(worst, bone.quaternion.angleTo(b.c.bones[j]!.quaternion));
        bent = Math.max(bent, bone.quaternion.angleTo(new THREE.Quaternion()));
      });
    }
    const resets = b.rig.resets;
    for (const { w, rig } of [a, b]) {
      rig.dispose();
      w.dispose();
    }
    return { worst, bent, resets };
  };
  const shifted = run(0.9, true);
  assert.ok(shifted.bent > 0.3, `the chain lies on the floor (${shifted.bent} rad)`);
  // The carried rig's bound (above): her frames differ from the other's in float rounding only (y - 0.9 + 0.9).
  assert.ok(shifted.worst < 2e-3, `drawn lower, the chain moves as the one left alone (worst ${shifted.worst} rad)`);
  assert.equal(shifted.resets, 1, "nothing was placed back on the bones after the build");
  // Sensitive: followed where she is drawn, the chain is put inside the floor and thrown out of it.
  const followed = run(0.9, false);
  assert.ok(followed.worst > 0.1, `without the shift the floor disturbs the chain (worst ${followed.worst} rad)`);
});

/**
 * A link (no gravity, on its spring) pressed by `colliders` coincident capsule colliders of its set that move into it, in a
 * world with `options`; with `floor`, a static floor under it and a prop box dropped onto the floor against it. Returns the
 * link's and the prop's states after every step.
 */
function softContactRun(e: PhysicsEngine, options: WorldOptions, softContact: boolean, colliders: number, floor = false): Float32Array {
  const w = e.createWorld({ subSteps: 8, maxLinearSpeed: 40, constraintHertz: 120, constraintDamping: 2, ...options });
  const identity = [0, 0, 0, 0, 0, 0, 1];
  const set = new ChainSet(w, 2 + colliders);
  const anchor = set.addDriver([0, 1, 0, 0, 0, 0, 1], null, { category: 0, mask: 0 });
  const first = set.count;
  const frames = new Float32Array(Math.max(1, colliders) * 7);
  const place = (x: number) => {
    for (let k = 0; k < colliders; k++) frames.set([x, 0.9, 0, 0, 0, 0, 1], k * 7);
  };
  place(0.06);
  for (let k = 0; k < colliders; k++) set.addDriver(frames.subarray(k * 7, k * 7 + 7), { c1: [0, 0, -0.05], c2: [0, 0, 0.05], radius: 0.03 }, { category: 16, mask: 8 }, undefined, softContact);
  const link = set.addLink({ parent: anchor, frame: [0, 1, 0, 0, 0, 0, 1], c1: [0, 0, 0], c2: [0, -0.2, 0], radius: 0.02, density: 200, friction: 0.3, linearDamping: 0, angularDamping: 0, gravityScale: floor ? 1 : 0, frameA: identity, frameB: identity, cone: 1.5, twistLo: -0.2, twistHi: 0.2, hertz: 8, dampingRatio: 0.5, force: null, sleepThreshold: 0, category: 8, mask: 1 | 4 | 16 });
  let prop = -1;
  if (floor) {
    w.addStaticBox([0, 0.7, 0, 0, 0, 0, 1], [1, 0.05, 1], 0.8);
    prop = w.addBody([0.05, 0.85, 0, 0, 0, 0, 1], { type: "dynamic", angularDamping: 0.05 });
    w.addShape(prop, { kind: "box", half: [0.03, 0.03, 0.03] }, { density: 500, friction: 0.6 }, { category: 4, mask: 1 | 4 | 8 });
  }
  const steps = 60;
  const trace = new Float32Array(steps * 26);
  for (let i = 0; i < steps; i++) {
    if (colliders > 0) {
      place(Math.max(0, 0.06 - i * 0.002));
      set.track(first, colliders, frames, DT);
    }
    w.step(DT);
    set.read(link, 1, trace.subarray(i * 26, i * 26 + 13));
    if (prop >= 0) w.read(prop, 1, trace.subarray(i * 26 + 13, i * 26 + 26));
  }
  set.dispose();
  w.dispose();
  return trace;
}

test("soft contact: links meet soft colliders with the world's soft tuning, exactly as a world-wide tuning would (wide and overflow solvers); other contacts are unchanged", async () => {
  for (const prefer of ["simd", "scalar"] as const) {
    const e = await loadPhysicsEngine({ simd: () => wasm("box3d.simd.wasm"), scalar: () => wasm("box3d.scalar.wasm"), prefer });
    // 1 collider: a coloured (wide) constraint. 30 coincident ones on one link: more than the graph colours one dynamic
    // body can take (23), so some contacts are solved by the overflow solver.
    for (const n of [1, 30]) {
      const soft = softContactRun(e, { softContact: { hertz: 4 } }, true, n);
      const worldWide = softContactRun(e, { contactHertz: 4 }, false, n);
      assert.deepEqual(soft, worldWide, `${prefer}, ${n} colliders: soft class at 4 Hz = world-wide 4 Hz`);
      const regular = softContactRun(e, {}, false, n);
      assert.deepEqual(softContactRun(e, { softContact: { hertz: 4 } }, false, n), regular, `${prefer}, ${n}: a collider that is not soft keeps the regular contact`);
      assert.deepEqual(softContactRun(e, {}, true, n), regular, `${prefer}, ${n}: soft tuning defaults to the regular one`);
      // Softer: the link stays deeper inside the colliders while they press it (x of its tip, pushed toward -x).
      const x = (t: Float32Array, i: number) => {
        const o = i * 26;
        return t[o]! - 0.4 * (t[o + 3]! * t[o + 4]! - t[o + 6]! * t[o + 5]!);
      };
      assert.ok(x(soft, 30) > x(regular, 30) + 0.005, `${prefer}, ${n}: soft ${x(soft, 30)} vs regular ${x(regular, 30)}`);
      // Push-out speed and damping ratio are the soft class's own.
      const slow = softContactRun(e, { softContact: { hertz: 4, pushSpeed: 0.002 } }, true, n);
      assert.ok(x(slow, 59) > x(soft, 59) + 0.002, `${prefer}, ${n}: push-out speed ${x(slow, 59)} vs ${x(soft, 59)}`);
      assert.notDeepEqual(softContactRun(e, { softContact: { hertz: 4, dampingRatio: 1 } }, true, n), soft, `${prefer}, ${n}: damping ratio`);
    }
    // The floor and a prop are not soft: the link's contacts with them, and theirs, are the regular ones.
    const plain = softContactRun(e, {}, false, 0, true);
    assert.deepEqual(softContactRun(e, { softContact: { hertz: 4 } }, true, 0, true), plain, `${prefer}: floor and prop contacts unchanged`);
    assert.ok(plain[59 * 26 + 14]! > 0.75 + 0.03 - 0.002, `${prefer}: the prop rests on the floor (y ${plain[59 * 26 + 14]})`);
    e.dispose();
  }
});
