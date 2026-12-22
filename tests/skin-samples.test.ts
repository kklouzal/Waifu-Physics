import assert from "node:assert/strict";
import test from "node:test";
import * as THREE from "three";
import { buildRagdollSpec, buildRagdollSpecSteps, forEachSkinnedVertex, forEachSkinnedVertexSteps } from "../src/index.js";
import { syntheticHumanoid } from "./synthetic-humanoid.js";

function primitive(size: number, part: number): THREE.SkinnedMesh {
  const geometry = new THREE.BufferGeometry();
  const positions = new THREE.Float32BufferAttribute(new Float32Array(size * 3), 3);
  const weights = new THREE.Float32BufferAttribute(new Float32Array(size * 4), 4);
  for (let i = 0; i < size; i++) {
    positions.setXYZ(i, part, i, 0);
    weights.setX(i, 1);
  }
  geometry.setAttribute("position", positions);
  geometry.setAttribute("skinWeight", weights);
  geometry.setAttribute("skinIndex", new THREE.Uint16BufferAttribute(new Uint16Array(size * 4), 4));
  const mesh = new THREE.SkinnedMesh(geometry);
  mesh.bind(new THREE.Skeleton([new THREE.Bone()]));
  return mesh;
}

test("skinned scans respect small and uneven budgets without shifting the original grid", () => {
  for (const sizes of [[0], [18], [1, 0, 1, 1, 1, 1], [1, 1, 98], [21, 13, 7, 0, 1, 1, 1, 1, 1], [17, 17, 17]]) {
    const meshes = sizes.map(primitive);
    const total = sizes.reduce((a, b) => a + b);
    for (let budget = 1; budget <= total + 1; budget++) {
      const stride = Math.max(1, Math.ceil(total / budget));
      const grid = sizes.map(n => Array.from({ length: Math.ceil(n / stride) }, (_, i) => i * stride));
      const visited = sizes.map((): number[] => []);
      forEachSkinnedVertex(meshes, budget, (_, p) => visited[p.x]!.push(p.y));
      assert.equal(visited.flat().length, Math.min(grid.flat().length, budget));
      assert.equal(visited.filter(v => v.length).length, Math.min(sizes.filter(Boolean).length, budget));
      if (grid.flat().length <= budget) assert.deepEqual(visited, grid);
      visited.forEach((indices, i) => {
        const source = grid[i]!;
        assert.deepEqual(indices, source.filter(j => indices.includes(j)));
        if (indices.length) assert.equal(indices[0], 0);
        if (indices.length > 1) assert.equal(indices.at(-1), source.at(-1));
      });
    }
  }
});

test("rejected bones do not reallocate samples and unskinned primitives use no slots", () => {
  const meshes = [5, 5, 5, 5].map(primitive);
  meshes[1]!.geometry.deleteAttribute("skinWeight");
  const visited: number[] = [];
  let accepted = 0;
  forEachSkinnedVertex(meshes, 5, (_, p) => visited.push(p.x), bone => {
    accepted++;
    return bone !== meshes[0]!.skeleton.bones[0];
  });
  assert.equal(accepted, 5);
  assert.deepEqual(visited, [2, 2, 3, 3]);
});

test("zero is an empty scan, Infinity is uncapped and malformed budgets fail before scanning", () => {
  const { bones, root, mesh } = syntheticHumanoid();
  forEachSkinnedVertex([mesh], 0, assert.fail, () => assert.fail("zero budget must not test bones"));
  assert.deepEqual(buildRagdollSpec(bones, [mesh], root, { maxVertices: 0 }), buildRagdollSpec(bones, [], root));
  let visited = 0;
  forEachSkinnedVertex([mesh], Infinity, () => visited++);
  assert.equal(visited, mesh.geometry.attributes.position!.count);
  for (const bad of [-1, -Infinity, NaN, 0.1, Number.MAX_SAFE_INTEGER + 1]) {
    assert.throws(() => forEachSkinnedVertex([mesh], bad, assert.fail), RangeError);
  }
});

test("primitives over the same vertices (a glTF mesh's materials) are scanned once, so a budget samples distinct vertices", () => {
  const base = primitive(40, 0);
  // One more material of the same mesh: the same attributes, bones and placement.
  const material = new THREE.SkinnedMesh(new THREE.BufferGeometry());
  for (const name of ["position", "skinIndex", "skinWeight"]) material.geometry.setAttribute(name, base.geometry.getAttribute(name));
  material.bind(new THREE.Skeleton(base.skeleton.bones));
  const other = primitive(40, 1);
  const scan = (meshes: THREE.SkinnedMesh[], budget: number) => {
    const visited: number[][] = [];
    forEachSkinnedVertex(meshes, budget, (_, p) => visited.push([p.x, p.y]));
    return visited;
  };
  assert.deepEqual(scan([base, material, other], 80), scan([base, other], 80));
  assert.equal(scan([base, material, other], 40).length, 40);
  // Not the same vertices: placed elsewhere, other bones, or other morph influences.
  const moved = new THREE.SkinnedMesh(material.geometry);
  moved.bind(new THREE.Skeleton(base.skeleton.bones));
  moved.position.x = 5;
  assert.equal(scan([base, moved], Infinity).length, 80);
  const rebound = new THREE.SkinnedMesh(material.geometry);
  rebound.bind(new THREE.Skeleton([new THREE.Bone()]));
  assert.equal(scan([base, rebound], Infinity).length, 80);
  // The same bones bound otherwise: another bind matrix, or other bone inverses.
  const rebind = new THREE.SkinnedMesh(material.geometry);
  rebind.bind(new THREE.Skeleton(base.skeleton.bones), new THREE.Matrix4().makeTranslation(0, 0, 2));
  assert.equal(scan([base, rebind], Infinity).length, 80);
  const reinverse = new THREE.SkinnedMesh(material.geometry);
  reinverse.bind(new THREE.Skeleton(base.skeleton.bones, [new THREE.Matrix4().makeTranslation(0, 0, 2)]), base.bindMatrix);
  assert.equal(scan([base, reinverse], Infinity).length, 80);
  const morphed = [base, material].map((mesh) => {
    const m = new THREE.SkinnedMesh(mesh.geometry.clone());
    for (const name of ["position", "skinIndex", "skinWeight"]) m.geometry.setAttribute(name, base.geometry.getAttribute(name));
    m.geometry.morphAttributes.position = [new THREE.Float32BufferAttribute(new Float32Array(40 * 3).fill(1), 3)];
    m.bind(new THREE.Skeleton(base.skeleton.bones));
    m.updateMorphTargets();
    return m;
  });
  morphed[1]!.geometry.morphAttributes.position = morphed[0]!.geometry.morphAttributes.position;
  morphed[1]!.morphTargetInfluences![0] = 1;
  assert.equal(scan(morphed, Infinity).length, 80);
  morphed[1]!.morphTargetInfluences![0] = 0;
  assert.equal(scan(morphed, Infinity).length, 40);
});

test("a scan and a ragdoll's fit in steps give what they give in one go, two characters' steps taken in turn", () => {
  const primitives = [3000, 20000, 0, 700].map(primitive);
  const scan = (budget: number, steps: boolean) => {
    const visited: number[][] = [];
    let most = 0, last = 0;
    if (steps) {
      const work = forEachSkinnedVertexSteps(primitives, budget, (_, p) => visited.push([p.x, p.y]));
      while (!work.next().done) {
        most = Math.max(most, visited.length - last);
        last = visited.length;
      }
      assert.ok(most <= 256 && visited.length - last <= 256, `${most} vertices in one step`);
    } else forEachSkinnedVertex(primitives, budget, (_, p) => visited.push([p.x, p.y]));
    return visited;
  };
  for (const budget of [900, 5000, 100000]) assert.deepEqual(scan(budget, true), scan(budget, false));

  const casts = [syntheticHumanoid(), syntheticHumanoid({ pose: "A", size: 1.4, chest: false })].map((h) => [h.bones, [h.mesh], h.root, { maxVertices: 500 }] as const);
  const whole = casts.map((of) => buildRagdollSpec(...of)), stepped: unknown[] = [];
  const works = casts.map((of) => buildRagdollSpecSteps(...of));
  for (let turns = 0; stepped.filter(Boolean).length < works.length; turns++) works.forEach((work, i) => {
    if (stepped[i]) return;
    const next = work.next();
    if (next.done) {
      assert.ok(turns > 15, `${turns} steps`);
      stepped[i] = next.value;
    }
  });
  assert.deepEqual(stepped, whole);
});
