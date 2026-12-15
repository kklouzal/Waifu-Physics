import assert from "node:assert/strict";
import test from "node:test";
import * as THREE from "three";
import { buildRagdollSpec, forEachSkinnedVertex } from "../src/index.js";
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
