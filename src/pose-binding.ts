/**
 * Maps between a skeleton's animated bones and the ragdoll's body frames, both ways.
 *
 * Built in the rest pose (the same moment as the spec), from the bones that carry the animated pose
 * (for VRM: the normalized humanoid rig; for plain glTF rigs: the skinning bones). Each mapped bone
 * keeps its rest offset to its body, in root units.
 *
 * - readFrames: body world frames from the bones' current world matrices (the drive target and the
 *   kinematic tracking pose).
 * - write: sets the key bone of each body to the body's rotation (and the hips to its position),
 *   blended over the animated local pose by a weight. Bones folded into a body (shoulders, upper
 *   chest, head on a neck body, toes) keep their animated local rotation, so they ride the body
 *   rigidly with the animation's own shrug or nod (re-imposing their rest offset would move them).
 *   Parents are resolved first from the physics pose itself (no world-matrix refresh per bone), so
 *   the cost is O(mapped bones); the caller refreshes world matrices once afterwards. Unmapped
 *   children (fingers, hair) keep their local pose.
 */
import * as THREE from "three";
import { BODY_STATE_FLOATS, FRAME_FLOATS } from "./engine.js";
import type { RagdollSpec } from "./humanoid-ragdoll.js";

interface Item {
  bone: THREE.Object3D;
  /** Body the bone follows (its key bone), or -1: folded or in between, it keeps its local rotation. */
  body: number;
  /** Rest offset: body-local rotation of the bone. */
  oq: THREE.Quaternion;
  /** Rest offset of the bone origin from the body origin (body-local, root units). */
  op: THREE.Vector3;
  /** Index of the parent item, or -1: the parent is outside the mapped chain (its world matrix is used). */
  parent: number;
  /** The bone's position is written (the root of the mapped chain). */
  writePosition: boolean;
}

const q1 = new THREE.Quaternion();
const q2 = new THREE.Quaternion();
const v1 = new THREE.Vector3();
const v2 = new THREE.Vector3();
const s1 = new THREE.Vector3();
const m1 = new THREE.Matrix4();

export class PoseBinding {
  private readonly items: Item[] = [];
  /** Rest offset of every mapped bone (key and folded) in its body's frame. */
  private readonly rest: ReadonlyMap<THREE.Object3D, { body: number; oq: THREE.Quaternion; op: THREE.Vector3 }>;
  /** Key bone (and its inverse rest offset) per body, for readFrames. */
  private readonly keys: Array<{ bone: THREE.Object3D; oqInv: THREE.Quaternion }>;
  private readonly worldQ: THREE.Quaternion[];
  private readonly worldP: THREE.Vector3[];

  constructor(
    readonly spec: RagdollSpec,
    bones: ReadonlyMap<string, THREE.Object3D>,
    root: THREE.Object3D
  ) {
    root.updateMatrixWorld(true);
    const toRoot = root.matrixWorld.clone().invert();
    const rootQInv = root.getWorldQuaternion(new THREE.Quaternion()).invert();
    const restQ = (o: THREE.Object3D) => rootQInv.clone().multiply(o.getWorldQuaternion(new THREE.Quaternion())).normalize();
    const restP = (o: THREE.Object3D) => o.getWorldPosition(new THREE.Vector3()).applyMatrix4(toRoot);
    const mapped = new Map<THREE.Object3D, { body: number; oq: THREE.Quaternion; op: THREE.Vector3 }>();
    this.keys = spec.bodies.map((b, i) => {
      const bone = bones.get(b.bone);
      if (!bone) throw new Error(`pose binding: no bone ${b.bone}`);
      const bodyInv = b.quaternion.clone().invert();
      for (const name of [b.bone, ...b.fold]) {
        const node = bones.get(name);
        if (!node || mapped.has(node)) continue;
        mapped.set(node, { body: i, oq: bodyInv.clone().multiply(restQ(node)).normalize(), op: restP(node).sub(b.position).applyQuaternion(bodyInv) });
      }
      return { bone, oqInv: mapped.get(bone)!.oq.clone().invert() };
    });
    this.rest = mapped;
    const hips = bones.get(spec.bodies[0]!.bone)!;
    // The mapped chain plus the unmapped nodes between mapped bones, parent-first.
    const nodes = new Set<THREE.Object3D>();
    for (const node of mapped.keys()) {
      nodes.add(node);
      for (let p = node.parent; p && p !== hips && !mapped.has(p); p = p.parent) {
        if (!isDescendant(p, hips)) break;
        nodes.add(p);
      }
    }
    const ordered = [...nodes].sort((a, b) => depth(a) - depth(b));
    const indexOf = new Map(ordered.map((node, i) => [node, i]));
    for (const node of ordered) {
      const m = mapped.get(node);
      const isKey = m !== undefined && spec.bodies[m.body]!.bone === boneName(bones, node);
      this.items.push({
        bone: node,
        body: isKey ? m!.body : -1,
        oq: m?.oq ?? new THREE.Quaternion(),
        op: m?.op ?? new THREE.Vector3(),
        parent: node.parent ? (indexOf.get(node.parent) ?? -1) : -1,
        writePosition: node === hips
      });
    }
    this.worldQ = this.items.map(() => new THREE.Quaternion());
    this.worldP = this.items.map(() => new THREE.Vector3());
  }

  /**
   * The rest offset of a mapped bone (a body's key bone or a bone folded into it) in its body's frame: the body
   * index, the bone's rotation and its origin (body-local, root units). Null for other bones. A shape fitted in the
   * body frame rides on a folded bone through it (a head shape on the head bone rather than the neck).
   */
  restOffset(bone: THREE.Object3D): { body: number; quaternion: THREE.Quaternion; position: THREE.Vector3 } | null {
    const r = this.rest.get(bone);
    return r ? { body: r.body, quaternion: r.oq.clone(), position: r.op.clone() } : null;
  }

  /** Number of bones written (mapped and in-between). */
  get boneCount(): number {
    return this.items.length;
  }

  /** Body world frames (FRAME_FLOATS each) from the bones' current world matrices. */
  readFrames(out: Float32Array): void {
    for (let i = 0; i < this.keys.length; i++) {
      const key = this.keys[i]!;
      key.bone.matrixWorld.decompose(v1, q1, s1);
      q1.multiply(key.oqInv).normalize();
      const o = i * FRAME_FLOATS;
      out[o] = v1.x;
      out[o + 1] = v1.y;
      out[o + 2] = v1.z;
      out[o + 3] = q1.x;
      out[o + 4] = q1.y;
      out[o + 5] = q1.z;
      out[o + 6] = q1.w;
    }
  }

  /**
   * Writes the body poses (`states`, BODY_STATE_FLOATS or FRAME_FLOATS per body as `stride`) onto the
   * bones with weight w (0: animated pose untouched; 1: physics pose). `scale`: metres per root unit.
   * World matrices are not refreshed here.
   */
  write(states: Float32Array, weight: number, scale: number, stride: number = BODY_STATE_FLOATS): void {
    if (!(weight > 0)) return;
    const w = Math.min(1, weight);
    for (let i = 0; i < this.items.length; i++) {
      const it = this.items[i]!;
      const wq = this.worldQ[i]!;
      const wp = this.worldP[i]!;
      // Parent world rotation in the physics pose.
      if (it.parent >= 0) q2.copy(this.worldQ[it.parent]!);
      else {
        it.bone.parent!.matrixWorld.decompose(v2, q2, s1);
      }
      if (it.body < 0) {
        wq.copy(q2).multiply(it.bone.quaternion);
        continue;
      }
      const o = it.body * stride;
      q1.set(states[o + 3]!, states[o + 4]!, states[o + 5]!, states[o + 6]!);
      wq.copy(q1).multiply(it.oq).normalize();
      // Local = parent^-1 * world.
      const local = q2.invert().multiply(wq);
      if (w >= 1) it.bone.quaternion.copy(local);
      else it.bone.quaternion.slerp(local, w);
      if (it.writePosition) {
        wp.copy(it.op).multiplyScalar(scale).applyQuaternion(q1).add(v1.set(states[o]!, states[o + 1]!, states[o + 2]!));
        m1.copy(it.bone.parent!.matrixWorld).invert();
        v2.copy(wp).applyMatrix4(m1);
        if (w >= 1) it.bone.position.copy(v2);
        else it.bone.position.lerp(v2, w);
      }
    }
  }
}

function depth(o: THREE.Object3D): number {
  let d = 0;
  for (let p = o.parent; p; p = p.parent) d++;
  return d;
}

function isDescendant(node: THREE.Object3D, ancestor: THREE.Object3D): boolean {
  for (let p: THREE.Object3D | null = node; p; p = p.parent) if (p === ancestor) return true;
  return false;
}

function boneName(bones: ReadonlyMap<string, THREE.Object3D>, node: THREE.Object3D): string | null {
  for (const [name, bone] of bones) if (bone === node) return name;
  return null;
}
