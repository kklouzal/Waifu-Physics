import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import * as THREE from "three";
import { ENTRY_PLANE, ENTRY_SHAPE, loadPhysicsEngine, PhysicsInputError, SHAPE_BOX, SHAPE_CAPSULE, SPHERE_ENTRY_FLOATS, SPHERE_SHAPE_FLOATS, SphereQueryBatch, type ContactPlane, type PhysicsEngine } from "../src/index.js";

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

type Entry = { kind: number; a: number; n: THREE.Vector3; d: number };
function entries(batch: SphereQueryBatch, i: number): Entry[] {
  const out: Entry[] = [];
  const o = i * batch.stride;
  for (let k = 0; k < batch.entryCount(i); k++) {
    const e = batch.entries.subarray(o + 1 + SPHERE_ENTRY_FLOATS * k, o + 1 + SPHERE_ENTRY_FLOATS * (k + 1));
    out.push({ kind: e[0]!, a: e[1]!, n: new THREE.Vector3(e[1], e[2], e[3]), d: e[4]! });
  }
  return out;
}
const plane = (): ContactPlane => ({ nx: 0, ny: 0, nz: 0, d: 0, separation: 0 });
const v = (p: ContactPlane) => new THREE.Vector3(p.nx, p.ny, p.nz);

/** Signed distance from a point to an oriented box (independent of Box3D). */
function boxDistance(point: THREE.Vector3, centre: THREE.Vector3, q: THREE.Quaternion, half: THREE.Vector3): number {
  const local = point.clone().sub(centre).applyQuaternion(q.clone().invert());
  const d = new THREE.Vector3(Math.abs(local.x) - half.x, Math.abs(local.y) - half.y, Math.abs(local.z) - half.z);
  const outside = new THREE.Vector3(Math.max(d.x, 0), Math.max(d.y, 0), Math.max(d.z, 0)).length();
  return outside + Math.min(Math.max(d.x, d.y, d.z), 0);
}

test("floor: a sphere within reach references the floor box; its plane is the top face; beyond reach, nothing", async () => {
  const w = (await engine()).createWorld();
  w.addStaticBox([0, -0.5, 0, 0, 0, 0, 1], [5, 0.5, 5]);
  const batch = new SphereQueryBatch(4);
  batch.add(0.3, 0.04, -0.2, 0.02, 0.05);
  batch.add(0.3, 0.2, -0.2, 0.02, 0.05);
  batch.run(w);
  assert.equal(batch.shapeCount, 1);
  const [e] = entries(batch, 0);
  assert.equal(e!.kind, ENTRY_SHAPE);
  assert.equal(batch.shapes[SPHERE_SHAPE_FLOATS * e!.a], SHAPE_BOX);
  assert.deepEqual([...batch.shapes.subarray(11, 14)], [5, 0.5, 5]);
  const p = batch.shapePlane(e!.a, 0.3, 0.04, -0.2, plane());
  assert.ok(v(p).distanceTo(new THREE.Vector3(0, 1, 0)) < 1e-6 && Math.abs(p.d) < 1e-6 && Math.abs(p.separation - 0.04) < 1e-6);
  assert.equal(batch.entryCount(1), 0);
  batch.dispose();
  w.dispose();
});

test("rotated box: shapePlane gives the true signed distance (oracle) and a conservative plane, inside and out", async () => {
  const w = (await engine()).createWorld();
  const centre = new THREE.Vector3(0.2, 0.6, -0.1);
  const q = new THREE.Quaternion().setFromEuler(new THREE.Euler(0.4, 0.9, -0.3));
  const half = new THREE.Vector3(0.3, 0.05, 0.2);
  w.addStaticBox([...centre.toArray(), q.x, q.y, q.z, q.w], half.toArray());
  const corners: THREE.Vector3[] = [];
  for (const sx of [-1, 1]) for (const sy of [-1, 1]) for (const sz of [-1, 1]) corners.push(new THREE.Vector3(sx * half.x, sy * half.y, sz * half.z).applyQuaternion(q).add(centre));
  let seed = 7;
  const random = () => (seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648;
  const batch = new SphereQueryBatch(512);
  const points: THREE.Vector3[] = [];
  for (let i = 0; i < 512; i++) {
    const p = new THREE.Vector3(random() - 0.5, random() - 0.5, random() - 0.5).add(centre);
    points.push(p);
    batch.add(p.x, p.y, p.z, 0.01, 0.15);
  }
  batch.run(w);
  let outside = 0, inside = 0;
  const out = plane();
  points.forEach((p, i) => {
    const truth = boxDistance(p, centre, q, half);
    const found = entries(batch, i);
    if (truth > 0.15 + 1e-4) return assert.equal(found.length, 0, `point ${i} at ${truth} m reported`);
    if (truth < 0.15 - 1e-4) assert.equal(found.length, 1, `point ${i} at ${truth} m not reported`);
    if (!found.length) return;
    batch.shapePlane(found[0]!.a, p.x, p.y, p.z, out);
    assert.ok(Math.abs(v(out).length() - 1) < 1e-5);
    for (const c of corners) assert.ok(v(out).dot(c) <= out.d + 1e-5, `point ${i}: a corner is in front of the plane`);
    assert.ok(Math.abs(out.separation - truth) < 2e-5, `point ${i}: ${out.separation} vs true ${truth}`);
    assert.ok(Math.abs(v(out).dot(p) - out.d - truth) < 2e-5);
    if (truth > 1e-3) outside++;
    else if (truth < -1e-3) inside++;
  });
  assert.ok(outside > 50 && inside > 5, `coverage: ${outside} outside, ${inside} inside`);
  batch.dispose();
  w.dispose();
});

test("a point that crossed the midplane of a thin slab, or passed right through it, is behind the face it entered (given where it came from)", async () => {
  const w = (await engine()).createWorld();
  w.addStaticBox([0, 1, 0, 0, 0, 0, 1], [0.5, 0.5, 0.01]); // faces z = -0.01 and +0.01
  const batch = new SphereQueryBatch(1);
  batch.add(0, 1, -0.004, 0.01, 0.05);
  batch.run(w);
  const shape = entries(batch, 0)[0]!.a;
  const nearest = batch.shapePlane(shape, 0, 1, -0.004, plane());
  assert.ok(v(nearest).distanceTo(new THREE.Vector3(0, 0, -1)) < 1e-6, "without history: the nearest face (back)");
  const entered = batch.shapePlane(shape, 0, 1, -0.004, plane(), { x: 0.02, y: 1.01, z: 0.05 });
  assert.ok(v(entered).distanceTo(new THREE.Vector3(0, 0, 1)) < 1e-6, "from the front: the front face");
  assert.ok(Math.abs(entered.separation + 0.014) < 1e-6);
  // Right through it in one step (outside again on the far side): still the face it entered, behind it.
  const through = batch.shapePlane(shape, 0, 1, -0.03, plane(), { x: 0.02, y: 1.01, z: 0.05 });
  assert.ok(v(through).distanceTo(new THREE.Vector3(0, 0, 1)) < 1e-6, "passed through from the front: the front face");
  assert.ok(Math.abs(through.separation + 0.04) < 1e-6);
  // Around its edge (the path misses the box): the ordinary closest-point plane on the far side.
  const around = batch.shapePlane(shape, 0.55, 1, -0.03, plane(), { x: 0.55, y: 1, z: 0.05 });
  assert.ok(around.separation > 0 && Math.abs(around.separation - Math.hypot(0.05, 0.02)) < 1e-6, "missed: the true distance");
  batch.dispose();
  w.dispose();
});

test("capsules: shape entries with the core segment; the ignore mask and category mask skip them; other hulls give planes", async () => {
  const w = (await engine()).createWorld();
  const floor = w.addStaticBox([0, -0.5, 0, 0, 0, 0, 1], [5, 0.5, 5]);
  const a = w.addCapsule([0, 1, 0, 0, 0, 0, 1], { c1: [0, -0.2, 0], c2: [0, 0.2, 0], radius: 0.1, density: 1000, kinematic: true });
  const b = w.addCapsule([0.5, 1, 0, 0, 0, 0, 1], { c1: [0, -0.2, 0], c2: [0, 0.2, 0], radius: 0.1, density: 1000, kinematic: true });
  // A tetrahedron (a hull that is not a box) at x = -1.
  const tet = w.addBody([-1, 0.1, 0, 0, 0, 0, 1], { type: "static" });
  w.addShape(tet, { kind: "hull", points: [0, 0, 0, 0.2, 0, 0, 0, 0.2, 0, 0, 0, 0.2] }, { density: 0, friction: 0.5 }, { category: 4, mask: -1 });
  assert.deepEqual([floor, a, b], [0, 1, 2]);
  const batch = new SphereQueryBatch(5);
  batch.add(0.14, 1.1, 0, 0.02, 0.06);
  batch.add(0.14, 1.1, 0, 0.02, 0.06, 1 << 0); // bit 0 = body ignoreFirst (a)
  batch.add(0.14, 1.1, 0, 0.02, 0.06, 1 << 1); // ignores b (not near): a stays
  batch.add(-0.95, 0.35, 0.05, 0.02, 0.1); // above the tetrahedron's apex
  batch.run(w, { ignoreFirst: a });
  const [e] = entries(batch, 0);
  assert.equal(batch.shapes[SPHERE_SHAPE_FLOATS * e!.a], SHAPE_CAPSULE);
  const p = batch.shapePlane(e!.a, 0.14, 1.1, 0, plane());
  assert.ok(v(p).distanceTo(new THREE.Vector3(1, 0, 0)) < 1e-6 && Math.abs(p.d - 0.1) < 1e-6 && Math.abs(p.separation - 0.04) < 1e-6);
  assert.equal(batch.entryCount(1), 0);
  assert.equal(batch.entryCount(2), 1);
  const [h] = entries(batch, 3);
  assert.equal(h!.kind, ENTRY_PLANE);
  // The apex (-1, 0.3, 0) lies on the plane; the whole tetrahedron behind it.
  for (const c of [[-1, 0.1, 0], [-0.8, 0.1, 0], [-1, 0.3, 0], [-1, 0.1, 0.2]]) assert.ok(h!.n.dot(new THREE.Vector3(...c)) <= h!.d + 1e-5);
  assert.ok(Math.abs(h!.n.dot(new THREE.Vector3(-1, 0.3, 0)) - h!.d) < 1e-5);
  // Static shapes only (category 1): the ragdoll capsules (category 2) are not reported.
  batch.run(w, { maskBits: 1 });
  assert.equal(batch.entryCount(0), 0);
  batch.dispose();
  w.dispose();
});

test("several shapes: the closest maxEntries, closest first; reruns and the two builds agree", async () => {
  const results: Float32Array[] = [];
  for (const build of ["simd", "scalar"] as const) {
    const w = (await engine(build)).createWorld();
    w.addStaticBox([0, -0.5, 0, 0, 0, 0, 1], [5, 0.5, 5]); // floor top y = 0
    w.addStaticBox([0.5, 0.5, 0, 0, 0, 0, 1], [0.1, 0.5, 0.5]); // wall face x = 0.4
    w.addStaticBox([0, 0.5, 0.5, 0, 0, 0, 1], [0.5, 0.5, 0.1]); // wall face z = 0.4
    const batch = new SphereQueryBatch(2, 2);
    batch.add(0.37, 0.05, 0.38, 0.01, 0.2);
    batch.add(0.37, 0.05, 0.38, 0.01, 0.2);
    batch.run(w);
    assert.equal(batch.shapeCount, 2, "the floor (5 cm) is not among the two closest");
    const out = plane();
    const [first, second] = entries(batch, 0).map((e) => v(batch.shapePlane(e.a, 0.37, 0.05, 0.38, out)).clone());
    assert.ok(first!.distanceTo(new THREE.Vector3(0, 0, -1)) < 1e-6, "nearest: the z wall (2 cm)");
    assert.ok(second!.distanceTo(new THREE.Vector3(-1, 0, 0)) < 1e-6, "next: the x wall (3 cm)");
    results.push(batch.entries.slice());
    batch.run(w);
    assert.deepEqual(batch.entries, results.at(-1));
    batch.dispose();
    w.dispose();
  }
  assert.deepEqual(results[0], results[1]);
});

test("the boundary rejects non-finite centres, reach below the hit radius and invalid masks; nothing is reported", async () => {
  const w = (await engine()).createWorld();
  w.addStaticBox([0, -0.5, 0, 0, 0, 0, 1], [5, 0.5, 5]);
  const batch = new SphereQueryBatch(2);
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
    assert.equal(batch.entryCount(0), 0);
  }
  assert.throws(() => batch.run(w, { ignoreFirst: -1 }), PhysicsInputError);
  assert.throws(() => new SphereQueryBatch(0), RangeError);
  assert.throws(() => new SphereQueryBatch(8, 9), RangeError);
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
    const batch = new SphereQueryBatch(4096, 8);
    for (let k = 0; k < 4096; k++) batch.add((k % 64) * 0.02, 0.01, Math.floor(k / 64) * 0.02, 0.01, 0.03);
    batch.run(w);
    assert.equal(batch.shapeCount, 1);
    batch.dispose();
  }
  assert.equal(e.memoryBytes, before);
  w.dispose();
});
