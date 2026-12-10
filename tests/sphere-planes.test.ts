import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import * as THREE from "three";
import { loadPhysicsEngine, PhysicsInputError, SpherePlaneBatch, type PhysicsEngine } from "../src/index.js";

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

type Plane = { n: THREE.Vector3; d: number };
function planes(batch: SpherePlaneBatch, i: number): Plane[] {
  const out: Plane[] = [];
  const o = i * batch.stride;
  for (let k = 0; k < batch.planeCount(i); k++) {
    const p = batch.output.subarray(o + 1 + 4 * k, o + 5 + 4 * k);
    out.push({ n: new THREE.Vector3(p[0], p[1], p[2]), d: p[3]! });
  }
  return out;
}

/** Signed distance from a point to an oriented box (independent of Box3D). */
function boxDistance(point: THREE.Vector3, centre: THREE.Vector3, q: THREE.Quaternion, half: THREE.Vector3): number {
  const local = point.clone().sub(centre).applyQuaternion(q.clone().invert());
  const d = new THREE.Vector3(Math.abs(local.x) - half.x, Math.abs(local.y) - half.y, Math.abs(local.z) - half.z);
  const outside = new THREE.Vector3(Math.max(d.x, 0), Math.max(d.y, 0), Math.max(d.z, 0)).length();
  return outside + Math.min(Math.max(d.x, d.y, d.z), 0);
}

function boxCorners(centre: THREE.Vector3, q: THREE.Quaternion, half: THREE.Vector3): THREE.Vector3[] {
  const corners: THREE.Vector3[] = [];
  for (const sx of [-1, 1]) for (const sy of [-1, 1]) for (const sz of [-1, 1]) corners.push(new THREE.Vector3(sx * half.x, sy * half.y, sz * half.z).applyQuaternion(q).add(centre));
  return corners;
}

test("floor: a sphere within reach gets the top face plane; beyond reach, none", async () => {
  const w = (await engine()).createWorld();
  w.addStaticBox([0, -0.5, 0, 0, 0, 0, 1], [5, 0.5, 5]);
  const batch = new SpherePlaneBatch(4);
  batch.add(0.3, 0.04, -0.2, 0.02, 0.05);
  batch.add(0.3, 0.2, -0.2, 0.02, 0.05);
  assert.equal(batch.run(w), 1);
  const [top] = planes(batch, 0);
  assert.ok(top!.n.distanceTo(new THREE.Vector3(0, 1, 0)) < 1e-5);
  assert.ok(Math.abs(top!.d) < 1e-5);
  assert.equal(batch.planeCount(1), 0);
  batch.dispose();
  w.dispose();
});

test("rotated box: planes are conservative (the whole box behind each) and tight (offset = true distance) from outside", async () => {
  const w = (await engine()).createWorld();
  const centre = new THREE.Vector3(0.2, 0.6, -0.1);
  const q = new THREE.Quaternion().setFromEuler(new THREE.Euler(0.4, 0.9, -0.3));
  const half = new THREE.Vector3(0.3, 0.05, 0.2);
  w.addStaticBox([...centre.toArray(), q.x, q.y, q.z, q.w], half.toArray());
  const corners = boxCorners(centre, q, half);
  const random = (() => {
    let s = 7;
    return () => ((s = (s * 1103515245 + 12345) % 2147483648) / 2147483648);
  })();
  const batch = new SpherePlaneBatch(512);
  const points: THREE.Vector3[] = [];
  for (let i = 0; i < 512; i++) {
    const p = new THREE.Vector3(random() - 0.5, random() - 0.5, random() - 0.5).multiplyScalar(1.0).add(centre);
    points.push(p);
    batch.add(p.x, p.y, p.z, 0.01, 0.15);
  }
  batch.run(w);
  let outside = 0;
  let inside = 0;
  points.forEach((p, i) => {
    const truth = boxDistance(p, centre, q, half);
    const found = planes(batch, i);
    if (truth > 0.15 + 1e-4) return assert.equal(found.length, 0, `point ${i} at ${truth} m reported`);
    if (truth < 0.15 - 1e-4) assert.equal(found.length, 1, `point ${i} at ${truth} m not reported`);
    if (found.length === 0) return;
    const { n, d } = found[0]!;
    assert.ok(Math.abs(n.length() - 1) < 1e-5);
    for (const c of corners) assert.ok(n.dot(c) <= d + 1e-5, `point ${i}: a corner is in front of the plane`);
    const sep = n.dot(p) - d;
    if (truth > 1e-3) {
      outside++;
      assert.ok(Math.abs(sep - truth) < 2e-5, `point ${i}: plane distance ${sep} vs true ${truth}`);
    } else if (truth < -1e-3) {
      inside++;
      // Least penetration: the face plane is the nearest exit.
      assert.ok(Math.abs(sep - truth) < 2e-5, `point ${i}: inside ${sep} vs true ${truth}`);
    }
  });
  assert.ok(outside > 50 && inside > 5, `coverage: ${outside} outside, ${inside} inside`);
  batch.dispose();
  w.dispose();
});

test("capsules: plane from the core segment; the ignore mask and the category mask skip them", async () => {
  const w = (await engine()).createWorld();
  const floor = w.addStaticBox([0, -0.5, 0, 0, 0, 0, 1], [5, 0.5, 5]);
  const a = w.addCapsule([0, 1, 0, 0, 0, 0, 1], { c1: [0, -0.2, 0], c2: [0, 0.2, 0], radius: 0.1, density: 1000, kinematic: true });
  const b = w.addCapsule([0.5, 1, 0, 0, 0, 0, 1], { c1: [0, -0.2, 0], c2: [0, 0.2, 0], radius: 0.1, density: 1000, kinematic: true });
  assert.deepEqual([floor, a, b], [0, 1, 2]);
  const batch = new SpherePlaneBatch(4);
  batch.add(0.14, 1.1, 0, 0.02, 0.06);
  batch.add(0.14, 1.1, 0, 0.02, 0.06, 1 << 0); // ignore bit 0 = body ignoreFirst (a)
  batch.add(0.14, 1.1, 0, 0.02, 0.06, 1 << 1); // ignores b (not near): a stays
  assert.equal(batch.run(w, { ignoreFirst: a }), 2);
  const [p] = planes(batch, 0);
  assert.ok(p!.n.distanceTo(new THREE.Vector3(1, 0, 0)) < 1e-5 && Math.abs(p!.d - 0.1) < 1e-5);
  assert.equal(batch.planeCount(1), 0);
  assert.equal(batch.planeCount(2), 1);
  // Static shapes only (category 1): the ragdoll capsules (category 2) are not reported.
  assert.equal(batch.run(w, { maskBits: 1 }), 0);
  batch.dispose();
  w.dispose();
});

test("several shapes: the closest maxPlanes, closest first; reruns and the two builds agree", async () => {
  const results: Float32Array[] = [];
  for (const build of ["simd", "scalar"] as const) {
    const w = (await engine(build)).createWorld();
    w.addStaticBox([0, -0.5, 0, 0, 0, 0, 1], [5, 0.5, 5]); // floor top y = 0
    w.addStaticBox([0.5, 0.5, 0, 0, 0, 0, 1], [0.1, 0.5, 0.5]); // wall face x = 0.4
    w.addStaticBox([0, 0.5, 0.5, 0, 0, 0, 1], [0.5, 0.5, 0.1]); // wall face z = 0.4
    const batch = new SpherePlaneBatch(2, 2);
    batch.add(0.37, 0.05, 0.38, 0.01, 0.2);
    batch.add(0.37, 0.05, 0.38, 0.01, 0.2);
    assert.equal(batch.run(w), 4);
    const found = planes(batch, 0);
    assert.equal(found.length, 2);
    assert.ok(found[0]!.n.distanceTo(new THREE.Vector3(0, 0, -1)) < 1e-5, "nearest: the z wall (2 cm)");
    assert.ok(found[1]!.n.distanceTo(new THREE.Vector3(-1, 0, 0)) < 1e-5, "next: the x wall (3 cm); the floor (5 cm) dropped");
    results.push(batch.output.slice());
    batch.run(w);
    assert.deepEqual(batch.output, results.at(-1));
    batch.dispose();
    w.dispose();
  }
  assert.deepEqual(results[0], results[1]);
});

test("the boundary rejects non-finite centres, reach below the hit radius and invalid masks; nothing is reported", async () => {
  const w = (await engine()).createWorld();
  w.addStaticBox([0, -0.5, 0, 0, 0, 0, 1], [5, 0.5, 5]);
  const batch = new SpherePlaneBatch(2);
  const bad: Array<[number, number, number, number, number, number]> = [
    [NaN, 0, 0, 0.01, 0.02, 0],
    [0, Infinity, 0, 0.01, 0.02, 0],
    [0, 0, 0, 0.03, 0.02, 0],
    [0, 0, 0, -0.01, 0.02, 0],
    [0, 0, 0, 0.01, 1000, 0],
    [0, 0, 0, 0.01, 0.02, 0.5],
    [0, 0, 0, 0.01, 0.02, 1 << 24],
    [0, 0, 0, 0.01, 0.02, -1]
  ];
  for (const sphere of bad) {
    batch.clear();
    batch.add(0, 0.01, 0, 0.01, 0.02);
    batch.add(...sphere);
    assert.throws(() => batch.run(w), PhysicsInputError, `${sphere.join(",")}`);
    assert.equal(batch.planeCount(0), 0);
  }
  assert.throws(() => batch.run(w, { ignoreFirst: -1 }), PhysicsInputError);
  assert.throws(() => new SpherePlaneBatch(0), RangeError);
  assert.throws(() => new SpherePlaneBatch(8, 9), RangeError);
  batch.clear();
  batch.add(0, 0, 0, 0, 0);
  batch.add(0, 0, 0, 0, 0);
  assert.throws(() => batch.add(0, 0, 0, 0, 0), RangeError);
  batch.dispose();
  w.dispose();
});

test("regions are allocated once per engine and freed: repeated batches keep memory flat", async () => {
  const e = await engine();
  const w = e.createWorld();
  w.addStaticBox([0, -0.5, 0, 0, 0, 0, 1], [5, 0.5, 5]);
  const before = e.memoryBytes;
  for (let i = 0; i < 200; i++) {
    const batch = new SpherePlaneBatch(4096, 8);
    for (let k = 0; k < 4096; k++) batch.add((k % 64) * 0.02, 0.01, Math.floor(k / 64) * 0.02, 0.01, 0.03);
    assert.equal(batch.run(w), 4096);
    batch.dispose();
  }
  assert.equal(e.memoryBytes, before);
  w.dispose();
});
