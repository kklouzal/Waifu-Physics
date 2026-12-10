// Rigid bodies, filters, sleep and slot reuse in a persistent world (native section "Persistent scenes and
// rigid bodies"), on synthetic shapes.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import {
  BODY_STATE_FLOATS,
  buildRagdollSpec,
  FRAME_FLOATS,
  loadPhysicsEngine,
  MAX_WORLD_PINS,
  PhysicsInputError,
  Ragdoll,
  type PhysicsEngine,
  type PhysicsWorld,
  type ShapeSpec
} from "../src/index.js";
import { syntheticHumanoid } from "./synthetic-humanoid.js";

const wasm = (name: string) => readFile(new URL(`../wasm/${name}`, import.meta.url));
let shared: Promise<PhysicsEngine> | null = null;
const engine = () => (shared ??= loadPhysicsEngine({ simd: () => wasm("box3d.simd.wasm"), scalar: () => wasm("box3d.scalar.wasm") }));

const STATIC = 1;
const RAGDOLL = 2;
const PROP = 4;
const SUPPORT = 16;
const ALL = -1;
const identity = (x: number, y: number, z: number) => [x, y, z, 0, 0, 0, 1];

function sceneWorld(e: PhysicsEngine): PhysicsWorld {
  const w = e.createWorld({ subSteps: 4, enableSleep: true });
  w.addStaticBox(identity(0, -0.5, 0), [10, 0.5, 10], 0.8);
  return w;
}

function prop(w: PhysicsWorld, y: number, shape: ShapeSpec, density = 500, extra: { bullet?: boolean; v?: number[] } = {}): number {
  const body = w.addBody(identity(0, y, 0), { type: "dynamic", bullet: extra.bullet ?? false, angularDamping: 0.05 });
  w.addShape(body, shape, { density, friction: 0.6 }, { category: PROP, mask: ALL });
  if (extra.v) {
    const s = new Float32Array(BODY_STATE_FLOATS);
    s.set([0, y, 0, 0, 0, 0, 1, ...extra.v, 0, 0, 0]);
    w.setBodies(body, 1, s);
  }
  return body;
}

function run(w: PhysicsWorld, steps: number, onStep?: () => void): void {
  for (let i = 0; i < steps; i++) {
    w.step(1 / 60);
    onStep?.();
  }
}

function cylinderPoints(radius: number, height: number, sides = 12): number[] {
  const points: number[] = [];
  for (const y of [-height / 2, height / 2]) {
    for (let i = 0; i < sides; i++) points.push(radius * Math.cos((2 * Math.PI * i) / sides), y, radius * Math.sin((2 * Math.PI * i) / sides));
  }
  return points;
}

test("box, hull, capsule and sphere bodies get their mass from density, fall, rest on the floor and sleep", async () => {
  const e = await engine();
  const w = sceneWorld(e);
  const shapes: Array<[ShapeSpec, number, number]> = [
    // shape, volume, resting centre height
    [{ kind: "box", half: [0.036, 0.0045, 0.075] }, 0.072 * 0.009 * 0.15, 0.0045],
    [{ kind: "hull", points: cylinderPoints(0.04, 0.12, 16) }, Math.PI * 0.04 * 0.04 * 0.12 * (16 / (2 * Math.PI)) * Math.sin((2 * Math.PI) / 16), 0.04],
    [{ kind: "capsule", c1: [-0.05, 0, 0], c2: [0.05, 0, 0], radius: 0.02 }, Math.PI * 0.02 * 0.02 * 0.1 + (4 / 3) * Math.PI * 0.02 ** 3, 0.02],
    [{ kind: "sphere", radius: 0.03 }, (4 / 3) * Math.PI * 0.03 ** 3, 0.03]
  ];
  const bodies = shapes.map(([shape], i) => {
    const b = prop(w, 0.5, shape);
    const s = new Float32Array(BODY_STATE_FLOATS);
    s.set([i * 0.5 - 0.75, 0.5, 0, 0, 0, 0, 1]);
    w.setBodies(b, 1, s);
    return b;
  });
  // A real mass whatever the hull's volume; a bad one is refused.
  const cup = prop(w, 2, { kind: "hull", points: cylinderPoints(0.04, 0.12, 16) });
  w.setMass(cup, 0.2);
  assert.ok(Math.abs(w.mass(cup) - 0.2) < 1e-6);
  assert.throws(() => w.setMass(cup, 0), PhysicsInputError);
  assert.throws(() => w.setMass(cup, Number.NaN), PhysicsInputError);
  w.destroyBody(cup);
  shapes.forEach(([, volume], i) => assert.ok(Math.abs(w.mass(bodies[i]!) - 500 * volume) / (500 * volume) < 0.02, `mass ${i}: ${w.mass(bodies[i]!)} vs ${500 * volume}`));
  run(w, 300);
  const state = new Float32Array(BODY_STATE_FLOATS);
  const awake = new Float32Array(bodies.length);
  // The sphere rolls on (no rolling resistance): everything else rests.
  for (let i = 0; i < 3; i++) {
    w.read(bodies[i]!, 1, state);
    assert.ok(Number.isFinite(state[1]!));
  }
  for (const b of bodies) w.awakeStates(b, 1, awake.subarray(bodies.indexOf(b)));
  assert.deepEqual(Array.from(awake.subarray(0, 3)), [0, 0, 0], "box, hull and capsule asleep after 5 s");
  // The phone-sized box lies flat on its largest face at its half thickness.
  w.read(bodies[0]!, 1, state);
  assert.ok(Math.abs(state[1]! - shapes[0]![2]) < 0.006, `box rests at ${state[1]}`);
  w.dispose();
});

test("the shape boundary rejects non-finite, degenerate and out-of-range input", async () => {
  const e = await engine();
  const w = sceneWorld(e);
  const body = w.addBody(identity(0, 1, 0), { type: "dynamic" });
  const filter = { category: PROP, mask: ALL };
  const code = (n: number) => (err: unknown) => err instanceof PhysicsInputError && err.code === n;
  assert.throws(() => w.addShape(body, { kind: "box", half: [0.1, Number.NaN, 0.1] }, { density: 1 }, filter), code(-2));
  assert.throws(() => w.addShape(body, { kind: "box", half: [0.1, 0, 0.1] }, { density: 1 }, filter), code(-5));
  assert.throws(() => w.addShape(body, { kind: "box", half: [0.1, 0.1, 0.1] }, { density: 0 }, filter), code(-5));
  assert.throws(() => w.addShape(body, { kind: "box", half: [0.1, 0.1, 0.1] }, { density: 1, restitution: 2 }, filter), code(-5));
  assert.throws(() => w.addShape(body, { kind: "box", half: [0.1, 0.1, 0.1], rotation: [0, 0, 0, 3] }, { density: 1 }, filter), code(-3));
  assert.throws(() => w.addShape(body, { kind: "sphere", radius: -1 }, { density: 1 }, filter), code(-5));
  assert.throws(() => w.addShape(body, { kind: "capsule", c1: [0, 0, 0], c2: [0, 1e6, 0], radius: 0.1 }, { density: 1 }, filter), code(-5));
  // A flat point cloud has no hull; too few points are refused before Box3D sees them.
  assert.throws(() => w.addShape(body, { kind: "hull", points: [0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1] }, { density: 1 }, filter), code(-5));
  assert.throws(() => w.addShape(body, { kind: "hull", points: [0, 0, 0, 1, 0, 0, 0, 1, 0] }, { density: 1 }, filter), code(-5));
  assert.throws(() => w.addShape(99, { kind: "sphere", radius: 1 }, { density: 1 }, filter), code(-4));
  assert.throws(() => w.addBody(identity(0, 1, Number.POSITIVE_INFINITY), { type: "dynamic" }), code(-2));
  assert.throws(() => w.addBody(identity(0, 1, 0), { type: "dynamic", linearDamping: -1 }), code(-5));
  assert.throws(() => w.setFilter(body, 2, filter), code(-4));
  assert.throws(() => w.reserveBodies(0), code(-5));
  // A static body takes density 0.
  const wall = w.addBody(identity(2, 1, 0), { type: "static" });
  w.addShape(wall, { kind: "box", half: [0.1, 1, 1] }, { density: 0 }, { category: STATIC, mask: ALL });
  w.dispose();
});

test("a small fast bullet does not tunnel a thin static plate", async () => {
  const e = await engine();
  const w = e.createWorld({ subSteps: 4, enableSleep: true, maxLinearSpeed: 40 });
  const plate = w.addBody(identity(0, 0.5, 0), { type: "static" });
  w.addShape(plate, { kind: "box", half: [1, 0.005, 1] }, { density: 0 }, { category: STATIC, mask: ALL });
  // A phone thrown straight down at 20 m/s, flat and edge-on: 33 cm per step against a 1 cm plate.
  for (const rotation of [[0, 0, 0, 1], [Math.SQRT1_2, 0, 0, Math.SQRT1_2]]) {
    const body = w.addBody([0, 1.5, 0, ...rotation], { type: "dynamic", bullet: true });
    w.addShape(body, { kind: "box", half: [0.036, 0.0045, 0.075] }, { density: 1200 }, { category: PROP, mask: ALL });
    const s = new Float32Array(BODY_STATE_FLOATS);
    s.set([0, 1.5, 0, ...rotation, 0, -20, 0, 0, 0, 0]);
    w.setBodies(body, 1, s);
    let lowest = Infinity;
    run(w, 90, () => {
      w.read(body, 1, s);
      lowest = Math.min(lowest, s[1]!);
    });
    assert.ok(lowest > 0.5, `went through the plate (lowest ${lowest})`);
    w.destroyBody(body);
  }
  w.dispose();
});

test("filters: a support collider stops ragdoll bodies only; a prop falls through it onto the floor", async () => {
  const e = await engine();
  const w = sceneWorld(e);
  const support = w.addBody(identity(0, 0.4, 0), { type: "static" });
  w.addShape(support, { kind: "box", half: [1, 0.05, 1] }, { density: 0 }, { category: SUPPORT, mask: RAGDOLL });
  const p = prop(w, 1, { kind: "box", half: [0.05, 0.05, 0.05] });
  const limb = w.addCapsule(identity(0.3, 1, 0), { c1: [-0.1, 0, 0], c2: [0.1, 0, 0], radius: 0.04, density: 1000, kinematic: false });
  run(w, 120);
  const s = new Float32Array(BODY_STATE_FLOATS);
  w.read(p, 1, s);
  assert.ok(Math.abs(s[1]! - 0.05) < 0.01, `prop on the floor (${s[1]})`);
  w.read(limb, 1, s);
  assert.ok(Math.abs(s[1]! - 0.49) < 0.01, `limb on the support (${s[1]})`);
  // Re-filtered as a prop, the limb falls through too.
  w.setFilter(limb, 1, { category: PROP, mask: STATIC | PROP });
  w.setAwake(limb, true);
  run(w, 120);
  w.read(limb, 1, s);
  assert.ok(s[1]! < 0.1, `re-filtered limb fell through (${s[1]})`);
  w.dispose();
});

test("sleep: settled props sleep, a kinematic body moving into one wakes it, a body that may not sleep stays awake", async () => {
  const e = await engine();
  const w = sceneWorld(e);
  const box = prop(w, 0.05, { kind: "box", half: [0.05, 0.05, 0.05] });
  const keep = prop(w, 0.05, { kind: "box", half: [0.05, 0.05, 0.05] });
  const s = new Float32Array(BODY_STATE_FLOATS);
  s.set(identity(1, 0.05, 0));
  w.setBodies(keep, 1, s);
  w.setSleepEnabled(keep, 1, false);
  run(w, 180);
  const awake = new Float32Array(1);
  assert.equal(w.awakeStates(box, 1, awake), 0);
  assert.equal(w.awakeStates(keep, 1, awake), 1);
  // A kinematic capsule tracked into the sleeping box pushes it.
  const pusher = w.addCapsule(identity(-0.5, 0.05, 0), { c1: [0, -0.04, 0], c2: [0, 0.04, 0], radius: 0.04, density: 1000, kinematic: true });
  const frame = new Float32Array(FRAME_FLOATS);
  for (let i = 1; i <= 60; i++) {
    frame.set(identity(-0.5 + i * 0.01, 0.05, 0));
    w.track(pusher, 1, frame, 1 / 60);
    w.step(1 / 60);
  }
  w.read(box, 1, s);
  assert.ok(s[0]! > 0.05, `box pushed (x ${s[0]})`);
  // Explicit wake and sleep.
  run(w, 240);
  w.setAwake(box, true);
  assert.equal(w.awakeStates(box, 1, awake), 1);
  w.setAwake(box, false);
  assert.equal(w.awakeStates(box, 1, awake), 0);
  w.dispose();
});

test("a persistent world: ragdolls rebuilt over and over among other bodies keep contiguous indices; pins, joints and the grab go with their bodies", async () => {
  const e = await engine();
  const w = sceneWorld(e);
  const h = syntheticHumanoid();
  const spec = buildRagdollSpec(h.bones, [h.mesh], h.root);
  const frames = new Float32Array(spec.bodies.length * FRAME_FLOATS);
  spec.bodies.forEach((b, i) => frames.set([b.position.x, b.position.y - spec.soleY + 0.01, b.position.z, b.quaternion.x, b.quaternion.y, b.quaternion.z, b.quaternion.w], i * FRAME_FLOATS));
  const loose: number[] = [];
  for (let round = 0; round < 40; round++) {
    // Props come and go between the rebuilds: free slots end up scattered.
    loose.push(prop(w, 2 + round * 0.01, { kind: "sphere", radius: 0.02 }));
    if (round % 3 === 0) w.destroyBody(loose.splice(0, 1)[0]!);
    const rd = new Ragdoll(w, spec, { scale: 1, massKg: 55, frames, kinematic: false, filter: { category: RAGDOLL, mask: ALL & ~SUPPORT } });
    rd.filterCurrentOverlaps();
    // More pins over the rounds than the table holds: each goes with its ragdoll.
    rd.support(frames.subarray(0, FRAME_FLOATS), 1, 1 / 60);
    rd.grab(spec.index.get("handR")!, h.root.position.clone().setY(1.2), { hertz: 4, damping: 0.9, forceScale: 3 });
    const awake = new Float32Array(rd.n);
    assert.equal(w.awakeStates(rd.first, rd.n, awake), rd.n);
    w.step(1 / 60);
    rd.read();
    assert.ok(rd.stateHealth().finite);
    rd.dispose();
  }
  assert.ok(40 > MAX_WORLD_PINS);
  // The world still steps the props, and a pin slot is free.
  run(w, 10);
  const rd = new Ragdoll(w, spec, { scale: 1, massKg: 55, frames });
  rd.support(frames.subarray(0, FRAME_FLOATS), 1, 1 / 60);
  rd.dispose();
  w.dispose();
});
