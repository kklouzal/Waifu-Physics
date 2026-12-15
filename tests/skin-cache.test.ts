import assert from "node:assert/strict";
import test from "node:test";
import * as THREE from "three";
import { forEachSkinnedVertex } from "../src/index.js";

test("dominant vertices follow edits and replacement of either skin accessor", () => {
  const a = new THREE.Bone(), b = new THREE.Bone(), c = new THREE.Bone();
  const index = new THREE.Uint16BufferAttribute([0, 1, 0, 0], 4);
  const weight = new THREE.Uint8BufferAttribute([255, 0, 0, 0], 4, true);
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute([1, 2, 3], 3));
  g.setAttribute("skinIndex", index);
  g.setAttribute("skinWeight", weight);
  const mesh = new THREE.SkinnedMesh(g);
  mesh.bind(new THREE.Skeleton([a, b, c]));
  const check = (expected: THREE.Bone) => {
    const visited: THREE.Bone[] = [];
    forEachSkinnedVertex([mesh], 1, bone => visited.push(bone));
    assert.equal(visited.length, 1);
    assert.equal(visited[0], expected);
  };
  check(a);
  weight.setXYZW(0, 0, 1, 0, 0);
  weight.needsUpdate = true;
  check(b);
  index.setY(0, 2);
  index.needsUpdate = true;
  check(c);
  g.setAttribute("skinWeight", new THREE.Uint8BufferAttribute([128, 128, 0, 0], 4, true));
  check(a);
  g.setAttribute("skinIndex", new THREE.Uint16BufferAttribute([1, 2, 0, 0], 4));
  check(b);
  const data = new THREE.InterleavedBuffer(new Uint8Array([99, 0, 1, 0, 0, 255, 0, 0, 0]), 9);
  const si = new THREE.InterleavedBufferAttribute(data, 4, 1);
  const sw = new THREE.InterleavedBufferAttribute(data, 4, 5, true);
  g.setAttribute("skinIndex", si);
  g.setAttribute("skinWeight", sw);
  check(a);
  sw.setXYZW(0, 0, 1, 0, 0);
  data.needsUpdate = true;
  check(b);
  si.setY(0, 2);
  si.needsUpdate = true;
  check(c);
  // Skeleton slots, not a mesh's bone objects, are shared between users.
  mesh.bind(new THREE.Skeleton([a, c, b]));
  check(b);
});
