/**
 * Humanoid ragdoll generator: capsules, joints, limits and mass shares from any humanoid skeleton
 * (VRM humanoid bone names) and its skinned meshes, in the rest pose.
 *
 * Everything is expressed in the avatar root's local space ("root units"): the spec does not change
 * when the root moves, turns about the vertical or scales uniformly. Multiply lengths by the root's
 * world scale to place it (see Ragdoll). The root's up axis must be world up.
 *
 * Bodies come from the humanoid map only (no bone-name heuristics): hips, spine, chest (when the rig
 * has a chest or upperChest), head (on the neck when present), and per side upper arm, forearm, hand,
 * thigh, shin and foot: 16 bodies, 15 without a chest. Missing optional bones have explicit branches.
 */
import * as THREE from "three";

/** Joint groups (muscle tone is set per group). */
export type JointGroup = "spine" | "neck" | "shoulder" | "elbow" | "wrist" | "hip" | "knee" | "ankle";
export const JOINT_GROUPS: readonly JointGroup[] = ["spine", "neck", "shoulder", "elbow", "wrist", "hip", "knee", "ankle"];

export type BodyKind = "torso" | "head" | "limb" | "hand" | "foot";
export type BodyName =
  | "hips" | "spine" | "chest" | "head"
  | "upperArmL" | "lowerArmL" | "handL" | "upperLegL" | "lowerLegL" | "footL"
  | "upperArmR" | "lowerArmR" | "handR" | "upperLegR" | "lowerLegR" | "footR";

type Neutral = "up" | "armNeutral" | "legNeutral" | "childRest";
interface JointRow {
  type: "sph" | "hinge";
  group: JointGroup;
  neutral?: Neutral;
  /** Degrees. */
  cone?: number;
  twist?: number;
  axis?: "elbow" | "knee";
  flexMax?: number;
}
interface BodyRow {
  name: BodyName;
  bone: string;
  parent: BodyName | null;
  kind: BodyKind;
  /** +1 left, -1 right, 0 centre. */
  side: number;
  /** Humanoid bones that ride rigidly on this body. */
  fold: string[];
  joint?: JointRow;
}

const SIDES: ReadonlyArray<readonly ["left" | "right", "L" | "R", number]> = [
  ["left", "L", 1],
  ["right", "R", -1]
];

function bodyTable(has: (bone: string) => boolean): BodyRow[] {
  const chestBone = has("chest") ? "chest" : has("upperChest") ? "upperChest" : null;
  const torsoTop: BodyName = chestBone ? "chest" : "spine";
  const rows: BodyRow[] = [
    { name: "hips", bone: "hips", parent: null, kind: "torso", side: 0, fold: [] },
    { name: "spine", bone: "spine", parent: "hips", kind: "torso", side: 0, fold: [], joint: { type: "sph", group: "spine", neutral: "up", cone: 30, twist: 25 } }
  ];
  if (chestBone) {
    rows.push({
      name: "chest", bone: chestBone, parent: "spine", kind: "torso", side: 0,
      fold: ["upperChest", "leftShoulder", "rightShoulder"].filter((bone) => bone !== chestBone),
      joint: { type: "sph", group: "spine", neutral: "up", cone: 25, twist: 20 }
    });
  } else rows[1]!.fold = ["leftShoulder", "rightShoulder"];
  rows.push({ name: "head", bone: has("neck") ? "neck" : "head", parent: torsoTop, kind: "head", side: 0, fold: ["head", "jaw", "leftEye", "rightEye"], joint: { type: "sph", group: "neck", neutral: "up", cone: 40, twist: 55 } });
  for (const [side, S, sign] of SIDES) {
    rows.push(
      { name: `upperArm${S}`, bone: `${side}UpperArm`, parent: torsoTop, kind: "limb", side: sign, fold: [], joint: { type: "sph", group: "shoulder", neutral: "armNeutral", cone: 100, twist: 70 } },
      { name: `lowerArm${S}`, bone: `${side}LowerArm`, parent: `upperArm${S}`, kind: "limb", side: sign, fold: [], joint: { type: "hinge", group: "elbow", axis: "elbow", flexMax: 145 } },
      { name: `hand${S}`, bone: `${side}Hand`, parent: `lowerArm${S}`, kind: "hand", side: sign, fold: [], joint: { type: "sph", group: "wrist", neutral: "childRest", cone: 70, twist: 50 } },
      { name: `upperLeg${S}`, bone: `${side}UpperLeg`, parent: "hips", kind: "limb", side: sign, fold: [], joint: { type: "sph", group: "hip", neutral: "legNeutral", cone: 75, twist: 35 } },
      { name: `lowerLeg${S}`, bone: `${side}LowerLeg`, parent: `upperLeg${S}`, kind: "limb", side: sign, fold: [], joint: { type: "hinge", group: "knee", axis: "knee", flexMax: 150 } },
      { name: `foot${S}`, bone: `${side}Foot`, parent: `lowerLeg${S}`, kind: "foot", side: sign, fold: [`${side}Toes`], joint: { type: "sph", group: "ankle", neutral: "childRest", cone: 35, twist: 20 } }
    );
  }
  return rows;
}

const LIMB_END: Partial<Record<BodyName, string>> = {
  upperArmL: "leftLowerArm", lowerArmL: "leftHand", upperLegL: "leftLowerLeg", lowerLegL: "leftFoot",
  upperArmR: "rightLowerArm", lowerArmR: "rightHand", upperLegR: "rightLowerLeg", lowerLegR: "rightFoot"
};
const FINGER_PREFIX = /^(left|right)(Thumb|Index|Middle|Ring|Little)/;
const REQUIRED_BONES = ["hips", "spine", "head", "leftUpperArm", "leftLowerArm", "leftHand", "rightUpperArm", "rightLowerArm", "rightHand", "leftUpperLeg", "leftLowerLeg", "leftFoot", "rightUpperLeg", "rightLowerLeg", "rightFoot"];
const DEG = Math.PI / 180;
const UP = new THREE.Vector3(0, 1, 0);

/** de Leva (1996) female segment mass fractions. A missing chest folds its share into the spine. */
const DE_LEVA: Record<string, number> = { hips: 0.1247, spine: 0.1465, chest: 0.1545, head: 0.0668, upperArm: 0.0255, lowerArm: 0.0138, hand: 0.0056, upperLeg: 0.1478, lowerLeg: 0.0481, foot: 0.0129 };

export interface RagdollBody {
  name: BodyName;
  /** Key humanoid bone: the body frame is this bone's rest frame. */
  bone: string;
  kind: BodyKind;
  side: number;
  /** Humanoid bones that ride rigidly on this body (present in the rig). */
  fold: string[];
  parentIndex: number;
  /** Rest frame (root units, root-local). */
  position: THREE.Vector3;
  quaternion: THREE.Quaternion;
  /** Capsule segment (body-local, root units) and radius. */
  c1: THREE.Vector3;
  c2: THREE.Vector3;
  radius: number;
  /** Share of the total mass (sums to 1). */
  massShare: number;
  /** Skinned vertices used for the capsule; notes on fallbacks taken. */
  points: number;
  notes: string[];
}

export interface RagdollJoint {
  name: BodyName;
  type: "spherical" | "revolute";
  group: JointGroup;
  parent: number;
  child: number;
  /** Joint frames, body-local (root units). Spherical: cone about frame A z, twist about frame B z. Revolute: hinge about z. */
  frameA: { position: THREE.Vector3; quaternion: THREE.Quaternion };
  frameB: { position: THREE.Vector3; quaternion: THREE.Quaternion };
  /** Radians. Spherical: cone half-angle and symmetric twist; revolute: lower/upper. */
  cone: number;
  twist: number;
  lower: number;
  upper: number;
}

export interface RagdollSpec {
  bodies: RagdollBody[];
  joints: RagdollJoint[];
  index: ReadonlyMap<BodyName, number>;
  /** Character axes (root-local): left, forward, up. */
  axes: { left: THREE.Vector3; forward: THREE.Vector3; up: THREE.Vector3 };
  /** Head bone height above the lower ankle (root units). */
  height: number;
  /** Crown (top of head) above the lowest sole (root units). */
  crown: number;
  /** Lowest sole height (root units, root-local y). */
  soleY: number;
  /** Always empty: a rig missing a required bone throws RagdollSpecError instead (kept for API compatibility). */
  missing: string[];
}

export class RagdollSpecError extends Error {
  constructor(message: string) {
    super(`ragdoll spec: ${message}`);
    this.name = "RagdollSpecError";
  }
}

export interface BuildRagdollSpecOptions {
  /**
   * At most this many skinned vertices are scanned (evenly strided); default 120000. A limb left with few of its own is
   * scanned again more closely: at most 15360 more in all.
   */
  maxVertices?: number;
}

/**
 * Work in steps: a generator that yields where its caller may let something else run (a frame, input) before it goes on.
 * The step functions here yield every millisecond or so of work; nothing they read may change until they are done.
 */
export type Steps<T> = Generator<void, T, void>;

/** Runs `steps` to the end in one go. */
function inOneGo<T>(steps: Steps<T>): T {
  for (;;) {
    const next = steps.next();
    if (next.done) return next.value;
  }
}

/** Vertices looked at in one step, and how many of them one skinned on the CPU costs. */
const VERTICES_PER_STEP = 8192, SKINNING = 32;

type SkinAttribute = THREE.BufferAttribute | THREE.InterleavedBufferAttribute;
type DominantSkin = { indexVersion: number; weightVersion: number; bones: Uint32Array };

/** Geometry and skeleton identity do not identify a skin. Primitives can
 * share the same two accessors and a fit can edit either one in place. */
const dominantCache = new WeakMap<SkinAttribute, WeakMap<SkinAttribute, DominantSkin>>();
function* dominantBones(si: SkinAttribute, sw: SkinAttribute): Steps<Uint32Array> {
  const indexVersion = "isInterleavedBufferAttribute" in si ? si.data.version : si.version;
  const weightVersion = "isInterleavedBufferAttribute" in sw ? sw.data.version : sw.version;
  let weights = dominantCache.get(si);
  const cached = weights?.get(sw);
  if (cached && cached.indexVersion === indexVersion && cached.weightVersion === weightVersion && cached.bones.length === si.count) return cached.bones;
  const out = new Uint32Array(si.count);
  for (let i = 0; i < si.count; i++) {
    if (i % VERTICES_PER_STEP === VERTICES_PER_STEP - 1) yield;
    let best = 0;
    let bestWeight = -1;
    for (let k = 0; k < 4; k++) {
      const w = sw.getComponent(i, k);
      if (w > bestWeight) {
        bestWeight = w;
        best = si.getComponent(i, k);
      }
    }
    out[i] = best;
  }
  if (!weights) dominantCache.set(si, weights = new WeakMap());
  weights.set(sw, { indexVersion, weightVersion, bones: out });
  return out;
}

// Restarting the stride on each primitive rounds every partial interval up.
// Preserve the existing sample set whenever it fits. Otherwise spread the
// surplus across the largest spans, protecting first and last samples in
// preference to interiors and one sample per primitive in preference to two.
function sampleLimits(meshes: readonly THREE.SkinnedMesh[], stride: number, budget: number): number[] | undefined {
  if (stride === 1 || meshes.length < 2) return;
  const limits = meshes.map(mesh => {
    const a = mesh.geometry.attributes;
    return a.skinIndex && a.skinWeight && mesh.skeleton ? Math.ceil(a.position!.count / stride) : 0;
  });
  let excess = limits.reduce((sum, n) => sum + n, 0) - budget;
  if (excess <= 0) return;
  const active: number[] = [];
  limits.forEach((n, i) => { if (n) active.push(i); });
  if (budget < active.length) {
    // There are too few slots even for one per primitive. Space the
    // represented primitives across traversal order, including the first.
    limits.fill(0);
    let next = 0;
    for (const part of active) {
      if (next <= 0) {
        limits[part] = 1;
        next += active.length;
      }
      next -= budget;
    }
    return limits;
  }
  active.sort((a, b) => limits[b]! - limits[a]!);
  for (const keep of [2, 1]) {
    // Each complete pass reduces a sorted prefix uniformly. Stop at
    // the first protected primitive, including on highly skewed rigs.
    while (excess && limits[active[0]!]! > keep) {
      for (const part of active) {
        if (!excess || limits[part]! <= keep) break;
        limits[part] = limits[part]! - 1;
        excess--;
      }
    }
  }
  return limits;
}

/**
 * Whether two skinned meshes are the same vertices: the primitives of one glTF mesh (one per material) are separate
 * three meshes over the very same position and skin attributes, bones, bind and placement (and morph state). A scan visits
 * them once: counted per primitive, a mesh of seven materials spent seven slots of the budget on every vertex it
 * sampled, and a limb kept a handful of distinct vertices for its fit.
 */
function sameSkinnedVertices(a: THREE.SkinnedMesh, b: THREE.SkinnedMesh): boolean {
  const ga = a.geometry;
  const gb = b.geometry;
  if (ga.attributes.position !== gb.attributes.position || ga.attributes.skinIndex !== gb.attributes.skinIndex || ga.attributes.skinWeight !== gb.attributes.skinWeight) return false;
  if (!a.skeleton || !b.skeleton) return false;
  const ba = a.skeleton.bones;
  const bb = b.skeleton.bones;
  if (ba.length !== bb.length || ba.some((bone, i) => bone !== bb[i]) || !a.matrixWorld.equals(b.matrixWorld)) return false;
  // getVertexPosition skins through each mesh's bind matrix and its skeleton's bone inverses: the same bind too (glTF
  // primitives get a skeleton each, with equal inverses).
  const inv = b.skeleton.boneInverses;
  if (!a.bindMatrix.equals(b.bindMatrix) || (a.skeleton !== b.skeleton && a.skeleton.boneInverses.some((m, i) => !inv[i] || !m.equals(inv[i])))) return false;
  // getVertexPosition applies the morph targets at each mesh's influences.
  const ma = ga.morphAttributes.position ?? [];
  const mb = gb.morphAttributes.position ?? [];
  const ia = a.morphTargetInfluences ?? [];
  const ib = b.morphTargetInfluences ?? [];
  return ga.morphTargetsRelative === gb.morphTargetsRelative && ma.length === mb.length && ma.every((m, i) => m === mb[i] && (ia[i] ?? 0) === (ib[i] ?? 0));
}

/**
 * Calls `visit` with the dominant bone (largest skin weight) and world rest position of skinned vertices of
 * `meshes`, evenly strided so that at most `maxVertices` are visited in total, whose dominant bone `accept`s (default:
 * all; the stride is over every vertex either way). Meshes that are the same vertices (sameSkinnedVertices: a glTF
 * mesh's primitives) are scanned once. The vector is reused. Returns the stride: one vertex of how many it looked at.
 * Use a nonnegative whole number, or Infinity for an uncapped scan. Zero visits nothing.
 * Publish in-place changes to either skin attribute with Three's needsUpdate before scanning.
 */
export function forEachSkinnedVertex(
  meshes: readonly THREE.SkinnedMesh[],
  maxVertices: number,
  visit: (bone: THREE.Bone, world: THREE.Vector3) => void,
  accept?: (bone: THREE.Bone) => boolean
): number {
  return inOneGo(forEachSkinnedVertexSteps(meshes, maxVertices, visit, accept));
}

/** forEachSkinnedVertex in steps. */
export function* forEachSkinnedVertexSteps(
  meshes: readonly THREE.SkinnedMesh[],
  maxVertices: number,
  visit: (bone: THREE.Bone, world: THREE.Vector3) => void,
  accept: (bone: THREE.Bone) => boolean = () => true
): Steps<number> {
  if (maxVertices === 0) return Infinity;
  if (maxVertices !== Infinity && (!Number.isSafeInteger(maxVertices) || maxVertices < 0)) {
    throw new RangeError("maxVertices must be a nonnegative safe integer or Infinity");
  }
  const distinct: THREE.SkinnedMesh[] = [];
  for (const mesh of meshes) {
    mesh.updateMatrixWorld(true);
    if (!distinct.some((kept) => sameSkinnedVertices(kept, mesh))) distinct.push(mesh);
  }
  const total = distinct.reduce((sum, mesh) => sum + mesh.geometry.attributes.position!.count, 0);
  const stride = Math.max(1, Math.ceil(total / maxVertices));
  const limits = sampleLimits(distinct, stride, maxVertices);
  const v = new THREE.Vector3();
  let work = 0;
  for (let part = 0; part < distinct.length; part++) {
    const mesh = distinct[part]!;
    const limit = limits?.[part];
    if (limit === 0) continue;
    const g = mesh.geometry;
    const si = g.attributes.skinIndex;
    const sw = g.attributes.skinWeight;
    if (!si || !sw || !mesh.skeleton) continue;
    const count = g.attributes.position!.count;
    const dominant = yield* dominantBones(si, sw);
    const end = limit === 1 ? 1 : count;
    const samples = limit === undefined ? 0 : Math.ceil(count / stride);
    const drop = limit === undefined ? 0 : samples - limit;
    let skip = 0;
    for (let i = 0; i < end; i += stride) {
      if (++work > VERTICES_PER_STEP) {
        work = 0;
        yield;
      }
      // Distribute omissions over the interior of the original grid.
      if (drop && i > 0 && i + stride < count) {
        skip += drop;
        if (skip >= samples - 2) {
          skip -= samples - 2;
          continue;
        }
      }
      const bone = mesh.skeleton.bones[dominant[i]!];
      // Skinned on the CPU only when wanted (the skinning is most of the cost).
      if (!bone || !accept(bone)) continue;
      mesh.getVertexPosition(i, v);
      visit(bone, v.applyMatrix4(mesh.matrixWorld));
      work += SKINNING;
    }
  }
  return stride;
}

/** Fit several quantiles of the same sample without copying and sorting it again. */
function sorted(values: readonly number[]): Float64Array {
  return Float64Array.from(values).sort();
}

function pct(values: Float64Array, p: number): number {
  if (!values.length) return Number.NaN;
  return values[Math.min(values.length - 1, Math.max(0, Math.round(p * (values.length - 1))))]!;
}

/** The middle of the robust extent of `values` (between the p and 1 - p quantiles). */
function mid(values: Float64Array, p: number): number {
  return (pct(values, p) + pct(values, 1 - p)) / 2;
}

/** A limb with fewer sampled vertices of its own than the first is read again, as many times as closely as the second. */
const LIMB_SAMPLE = 240, LIMB_CLOSER = 8;
/** Directions round a limb that count the same in limbMiddle, however many vertices each has. */
const LIMB_SECTORS = 12;
/** Pull of limbMiddle toward the bone line, against the spread of the skin: keeps a fit to nearly straight skin sane. */
const LIMB_PULL = 0.02;
/** Widest angle without any skin up to which a cross-section shows its middle, and from which it shows none (rad). */
const LIMB_OPEN = [(140 * Math.PI) / 180, (200 * Math.PI) / 180] as const;
/** How far off the bone line, in its own radii, what is found is still the limb, and from where it is something beside it. */
const LIMB_BESIDE = [1, 1.5] as const;
/** Vertices of a cross-section up to which it shows no middle, and from which it does. */
const LIMB_VERTICES = [4, 8] as const;
const limbSector = (x: number, y: number) => Math.floor((Math.atan2(y, x) / (2 * Math.PI) + 1) * LIMB_SECTORS) % LIMB_SECTORS;

/**
 * The middle of a limb's cross-section, as [x, y] from the bone line, how far its skin shows it (0-1), and how far what
 * was found is not the limb but something beside it (0-1). `section` holds the skin's vertices (x, y, x, y ...). It is
 * the centre of the circle through them, every direction round it counting the same: dense vertices on one side (a
 * pleat, a pocket, a knee) do not pull it there. Skin missing on a whole side (cut away under clothes) shows no middle;
 * the mean of what is left lay up to 5 cm off the limb. Nor does a ring the bone does not run through: a holster on a
 * thigh whose own skin is cut away.
 */
export function limbMiddle(section: readonly number[]): [x: number, y: number, shown: number, beside: number] {
  const length = section.length;
  const vertices = THREE.MathUtils.clamp((length / 2 - LIMB_VERTICES[0]) / (LIMB_VERTICES[1] - LIMB_VERTICES[0]), 0, 1);
  if (vertices === 0) return [0, 0, 0, 0];
  let x = 0, y = 0;
  for (let i = 0; i < length; i += 2) {
    x += (2 * section[i]!) / length;
    y += (2 * section[i + 1]!) / length;
  }
  const counts = new Uint32Array(LIMB_SECTORS);
  // The circle by least squares (2 cx px + 2 cy py + const = px^2 + py^2), its directions seen from the last centre,
  // until that moves by less than a thousandth of the limb's thickness (in whatever units the model has).
  for (let step = 0; step < 6; step++) {
    counts.fill(0);
    for (let i = 0; i < length; i += 2) counts[limbSector(section[i]! - x, section[i + 1]! - y)]!++;
    let sum = 0, mx = 0, my = 0, mz = 0, xx = 0, xy = 0, yy = 0, xz = 0, yz = 0;
    for (let i = 0; i < length; i += 2) {
      const px = section[i]!, py = section[i + 1]!, pz = px * px + py * py, weight = 1 / counts[limbSector(px - x, py - y)]!;
      sum += weight;
      mx += weight * px;
      my += weight * py;
      mz += weight * pz;
      xx += weight * px * px;
      xy += weight * px * py;
      yy += weight * py * py;
      xz += weight * px * pz;
      yz += weight * py * pz;
    }
    xx -= (mx * mx) / sum;
    xy -= (mx * my) / sum;
    yy -= (my * my) / sum;
    xz -= (mx * mz) / sum;
    yz -= (my * mz) / sum;
    const pull = LIMB_PULL * (xx + yy), d = (xx + pull) * (yy + pull) - xy * xy;
    if (!(d > 0)) return [0, 0, 0, 0];
    const nx = ((yy + pull) * xz - xy * yz) / (2 * d), ny = ((xx + pull) * yz - xy * xz) / (2 * d), moved = (nx - x) ** 2 + (ny - y) ** 2;
    x = nx;
    y = ny;
    if (moved * sum < 1e-6 * (xx + yy)) break;
  }
  const angles = new Float64Array(length / 2);
  let spread = 0;
  for (let i = 0; i < length; i += 2) {
    const px = section[i]! - x, py = section[i + 1]! - y;
    angles[i / 2] = Math.atan2(py, px);
    spread += (2 * (px * px + py * py)) / length;
  }
  angles.sort();
  let open = angles[0]! + 2 * Math.PI - angles.at(-1)!;
  for (let i = 1; i < angles.length; i++) open = Math.max(open, angles[i]! - angles[i - 1]!);
  const beside = THREE.MathUtils.smoothstep(Math.hypot(x, y) / Math.sqrt(spread), ...LIMB_BESIDE);
  return [x, y, vertices * (1 - THREE.MathUtils.smoothstep(open, ...LIMB_OPEN)) * (1 - beside), beside];
}

function frameQuat(z: THREE.Vector3, xHint: THREE.Vector3): THREE.Quaternion {
  const x = xHint.clone().addScaledVector(z, -xHint.dot(z));
  if (x.lengthSq() < 1e-6) x.set(1, 0, 0).addScaledVector(z, -z.x);
  x.normalize();
  const y = new THREE.Vector3().crossVectors(z, x);
  return new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(x, y, z));
}

const swing = (from: THREE.Vector3, to: THREE.Vector3) => new THREE.Quaternion().setFromUnitVectors(from.clone().normalize(), to.clone().normalize());

/**
 * Builds the spec from humanoid bones in their rest pose (world matrices current) and the body's
 * skinned meshes (not clothing or accessories). `root` defines root units: its world scale and
 * heading are divided out. Throws RagdollSpecError when the rig lacks a required bone or yields a
 * non-finite or empty body (such a spec must never reach the engine).
 */
export function buildRagdollSpec(
  humanBones: ReadonlyMap<string, THREE.Object3D>,
  meshes: readonly THREE.SkinnedMesh[],
  root: THREE.Object3D,
  options: BuildRagdollSpecOptions = {}
): RagdollSpec {
  return inOneGo(buildRagdollSpecSteps(humanBones, meshes, root, options));
}

/**
 * buildRagdollSpec in steps, for a caller that must not hold its thread (a character loading beside one on show): one per
 * body, and as many as the skin takes to read.
 */
export function* buildRagdollSpecSteps(
  humanBones: ReadonlyMap<string, THREE.Object3D>,
  meshes: readonly THREE.SkinnedMesh[],
  root: THREE.Object3D,
  options: BuildRagdollSpecOptions = {}
): Steps<RagdollSpec> {
  const missing = REQUIRED_BONES.filter((bone) => !humanBones.has(bone));
  if (missing.length) throw new RagdollSpecError(`missing humanoid bones ${missing.join(", ")}`);
  const has = (bone: string) => humanBones.has(bone);
  const rows = bodyTable(has).filter((row) => has(row.bone));
  root.updateMatrixWorld(true);
  const toRoot = root.matrixWorld.clone().invert();
  const rootQuatInv = root.getWorldQuaternion(new THREE.Quaternion()).invert();
  const boneP = (name: string) => humanBones.get(name)!.getWorldPosition(new THREE.Vector3()).applyMatrix4(toRoot);
  const boneQ = (name: string) => rootQuatInv.clone().multiply(humanBones.get(name)!.getWorldQuaternion(new THREE.Quaternion())).normalize();

  const L = boneP("leftUpperLeg").sub(boneP("rightUpperLeg")).setY(0);
  if (!(L.lengthSq() > 0)) throw new RagdollSpecError("the hips have no left-right extent");
  L.normalize();
  const F = new THREE.Vector3().crossVectors(L, UP).normalize();
  const height = boneP("head").y - Math.min(boneP("leftFoot").y, boneP("rightFoot").y);
  if (!(height > 0)) throw new RagdollSpecError(`non-positive standing height ${height}`);

  // Bone -> body ownership. strict: humanoid bones of the body (key, fold, fingers); loose: other descendants.
  const keyOf = new Map<THREE.Object3D, number>();
  const strictOf = new Map<THREE.Object3D, number>();
  rows.forEach((row, i) => {
    const bone = humanBones.get(row.bone)!;
    keyOf.set(bone, i);
    strictOf.set(bone, i);
    for (const fold of row.fold) if (has(fold)) strictOf.set(humanBones.get(fold)!, i);
  });
  for (const [name, bone] of humanBones) {
    const m = FINGER_PREFIX.exec(name);
    if (!m) continue;
    const hand = rows.findIndex((row) => row.bone === `${m[1]}Hand`);
    if (hand >= 0) strictOf.set(bone, hand);
  }
  const ownerCache = new Map<THREE.Object3D, { body: number; strict: boolean }>();
  const ownerOf = (bone: THREE.Object3D) => {
    const cached = ownerCache.get(bone);
    if (cached) return cached;
    const strict = strictOf.get(bone);
    let owner = strict ?? -1;
    if (owner < 0) {
      // Unmapped bones (hair, skirt, twist helpers) belong loosely to the nearest body ancestor.
      let b: THREE.Object3D | null = bone;
      while (b && !keyOf.has(b) && !strictOf.has(b)) b = b.parent;
      owner = b ? (strictOf.get(b) ?? keyOf.get(b) ?? -1) : -1;
    }
    const result = { body: owner, strict: strict !== undefined };
    ownerCache.set(bone, result);
    return result;
  };

  // Skinned rest-pose vertices by dominant bone (root units).
  const pts = rows.map(() => ({ strict: [] as number[], loose: [] as number[] }));
  const maxVertices = options.maxVertices ?? 120000;
  const visit = (bone: THREE.Bone, v: THREE.Vector3) => {
    const owner = ownerOf(bone);
    if (owner.body < 0) return;
    v.applyMatrix4(toRoot);
    const bucket = pts[owner.body]!;
    (owner.strict ? bucket.strict : bucket.loose).push(v.x, v.y, v.z);
  };
  const stride = yield* forEachSkinnedVertexSteps(meshes, maxVertices, visit);
  // A sample leaves a slim limb of a dense model a handful of vertices in a third of its length: such a limb's own skin
  // is read again, LIMB_CLOSER times as closely.
  const sparse = new Set<number>();
  let closer = stride;
  if (stride > 1 && maxVertices > 0) {
    rows.forEach((row, i) => {
      if (row.kind !== "limb" || pts[i]!.strict.length / 3 >= LIMB_SAMPLE) return;
      pts[i]!.strict.length = 0;
      sparse.add(i);
    });
    if (sparse.size) closer = yield* forEachSkinnedVertexSteps(meshes, LIMB_CLOSER * maxVertices, visit, (bone) => {
      const owner = ownerOf(bone);
      return owner.strict && sparse.has(owner.body);
    });
  }
  // A body with little skin of its own (60 vertices of all, fewer of a sample) counts what hangs from it too: twist
  // helpers carry a forearm's skin in some rigs. Held to 60 of a sample, the thighs of a dense model took in the skirt
  // hung from them and came out twice as thick.
  const min = (i: number) => Math.max(8, 60 / (sparse.has(i) ? closer : stride));
  const pointsOf = (i: number): THREE.Vector3[] => {
    const bucket = pts[i]!;
    const p = bucket.strict.length / 3 >= min(i) ? bucket.strict : bucket.strict.concat(bucket.loose);
    const out: THREE.Vector3[] = [];
    for (let k = 0; k < p.length; k += 3) out.push(new THREE.Vector3(p[k], p[k + 1], p[k + 2]));
    return out;
  };

  const s16 = height / 1.6;
  let crownY = -Infinity;
  const bodies: RagdollBody[] = [];
  for (const [i, row] of rows.entries()) {
    yield;
    const pos = boneP(row.bone);
    const quat = boneQ(row.bone);
    const inv = quat.clone().invert();
    const toLocal = (w: THREE.Vector3) => w.clone().sub(pos).applyQuaternion(inv);
    const P = pointsOf(i);
    let c1: THREE.Vector3;
    let c2: THREE.Vector3;
    let radius: number;
    const notes: string[] = [];
    if (row.kind === "torso") {
      const src = P.length ? P : [pos.clone()];
      if (!P.length) notes.push("no-verts");
      const lat = sorted(src.map((p) => p.dot(L)));
      const fwd = sorted(src.map((p) => p.dot(F)));
      const up = sorted(src.map((p) => p.y));
      const halfW = (pct(lat, 0.9) - pct(lat, 0.1)) / 2;
      const depth = pct(fwd, 0.9) - pct(fwd, 0.1);
      radius = THREE.MathUtils.clamp(0.45 * depth, 0.05 * s16, 0.2 * s16);
      const half = Math.max(halfW - radius, 0.01 * s16);
      // Centred on the middle of the robust extents, not the medians (dense front vertices of a bust or a face pull
      // a median forward).
      const centre = L.clone().multiplyScalar(mid(lat, 0.1)).addScaledVector(F, mid(fwd, 0.1));
      // The hips capsule sits at the hip bone height; spine/chest at the middle of their own vertices.
      const c = centre.addScaledVector(UP, row.name === "hips" ? pos.y : pct(up, 0.5));
      c1 = toLocal(c.clone().addScaledVector(L, half));
      c2 = toLocal(c.clone().addScaledVector(L, -half));
    } else if (row.kind === "limb") {
      const end = boneP(LIMB_END[row.name]!);
      const dir = end.clone().sub(pos);
      const len = dir.length();
      dir.normalize();
      // The axis runs through the middle of the limb's cross-section (near and far thirds, limbMiddle), not along the bone
      // line, which sits off centre in many rigs; the radius is the median skin distance from that axis (a default as far
      // as all there is lies beside the limb). A third whose skin does not show its middle takes the other's, and the bone
      // line when neither does.
      const u = new THREE.Vector3().crossVectors(dir, Math.abs(dir.y) < 0.9 ? UP : F).normalize();
      const w = new THREE.Vector3().crossVectors(dir, u);
      /** The skin off the bone line (x along u, y along w): the near third, the far third, and all between with its place along the limb. */
      const nearSkin: number[] = [], farSkin: number[] = [], skin: number[] = [];
      for (const p of P) {
        const px = p.x - pos.x, py = p.y - pos.y, pz = p.z - pos.z, t = (px * dir.x + py * dir.y + pz * dir.z) / len;
        if (!(t > 0.15 && t < 0.85)) continue;
        const x = px * u.x + py * u.y + pz * u.z, y = px * w.x + py * w.y + pz * w.z;
        if (t < 0.45) nearSkin.push(x, y);
        else if (t > 0.55) farSkin.push(x, y);
        if (t > 0.2 && t < 0.8) skin.push(t, x, y);
      }
      const near = limbMiddle(nearSkin), far = limbMiddle(farSkin);
      const nearRest = (1 - near[2]) * far[2], farRest = (1 - far[2]) * near[2];
      const nearX = near[2] * near[0] + nearRest * far[0], nearY = near[2] * near[1] + nearRest * far[1];
      const farX = far[2] * far[0] + farRest * near[0], farY = far[2] * far[1] + farRest * near[1];
      const across = (from: number, to: number, t: number) => from + ((to - from) * (t - 0.3)) / 0.4;
      const axisAt = (t: number) => pos.clone().addScaledVector(dir, t * len).addScaledVector(u, across(nearX, farX, t)).addScaledVector(w, across(nearY, farY, t));
      const d = new Float64Array(skin.length / 3);
      for (let i = 0; i < d.length; i++) {
        const t = skin[3 * i]!;
        d[i] = Math.hypot(skin[3 * i + 1]! - across(nearX, farX, t), skin[3 * i + 2]! - across(nearY, farY, t));
      }
      d.sort();
      const beside = (near[3] * nearSkin.length + far[3] * farSkin.length) / Math.max(1, nearSkin.length + farSkin.length);
      radius = THREE.MathUtils.clamp(THREE.MathUtils.lerp(pct(d, 0.5), 0.12 * len, beside), 0.015 * s16, 0.3 * len);
      if (!Number.isFinite(radius)) {
        radius = 0.12 * len;
        notes.push("no-verts");
      }
      c1 = toLocal(axisAt((0.5 * radius) / len));
      c2 = toLocal(axisAt(1 - (0.5 * radius) / len));
    } else if (row.kind === "hand") {
      const side = row.bone.startsWith("left") ? "left" : "right";
      const mid = has(`${side}MiddleProximal`) ? boneP(`${side}MiddleProximal`) : null;
      const centroid = P.reduce((sum, p) => sum.add(p), new THREE.Vector3()).multiplyScalar(1 / Math.max(1, P.length));
      if (!mid) notes.push("fingerless-or-no-middle");
      let dir = (mid ?? centroid).clone().sub(pos);
      if (dir.lengthSq() < 1e-10) {
        // No middle finger and no vertices: continue the forearm.
        dir = pos.clone().sub(boneP(`${side}LowerArm`));
        notes.push("hand-axis-from-forearm");
      }
      dir.normalize();
      const t = P.map((p) => p.clone().sub(pos).dot(dir));
      const len = THREE.MathUtils.clamp(P.length ? pct(sorted(t), 0.97) : 0.1 * s16, 0.06 * s16, 0.22 * s16);
      const d = P.map((p) => {
        const rel = p.clone().sub(pos);
        return rel.addScaledVector(dir, -rel.dot(dir)).length();
      });
      radius = THREE.MathUtils.clamp(P.length ? pct(sorted(d), 0.4) : 0.025 * s16, 0.012 * s16, 0.035 * s16);
      c1 = toLocal(pos.clone().addScaledVector(dir, radius));
      c2 = toLocal(pos.clone().addScaledVector(dir, Math.max(len - radius, radius * 1.2)));
    } else if (row.kind === "foot") {
      // A base meant to be worn with boots may have no foot vertices: a bone-proportioned default foot.
      const FP = P.length >= Math.min(20, min(i)) ? P : null;
      if (!FP) notes.push("no-foot-verts");
      const fwd = sorted(FP ? FP.map((p) => p.dot(F)) : [pos.dot(F) - 0.03 * height, pos.dot(F) + 0.13 * height]);
      const lat = sorted(FP ? FP.map((p) => p.dot(L)) : [pos.dot(L) - 0.03 * height, pos.dot(L) + 0.03 * height]);
      const ys = sorted(FP ? FP.map((p) => p.y) : [pos.y - 0.06 * height]);
      const sole = pct(ys, 0.02);
      const width = pct(lat, 0.9) - pct(lat, 0.1);
      radius = THREE.MathUtils.clamp(Math.min(width / 2, (pos.y - sole) / 2), 0.02 * s16, 0.05 * s16);
      const latC = pct(lat, 0.5);
      const heel = pct(fwd, 0.02) + radius;
      const toe = Math.max(pct(fwd, 0.98) - radius, heel + radius);
      const at = (f: number) => L.clone().multiplyScalar(latC).addScaledVector(F, f).addScaledVector(UP, sole + radius);
      c1 = toLocal(at(heel));
      c2 = toLocal(at(toe));
    } else {
      // Head: the skull. Radius from the head's robust width; centre from the middle of the cranium's robust extents
      // (the vertices above the face's lower half) across and front to back, with the crown on top: the face, a chin
      // and the neck do not pull it forward or down. The capsule spans the neck base to that centre.
      const headPts = P.length ? P : [pos.clone().addScaledVector(UP, 0.12 * height)];
      if (!P.length) notes.push("no-verts");
      const lat = sorted(headPts.map((p) => p.dot(L)));
      const ys = sorted(headPts.map((p) => p.y));
      const top = pct(ys, 0.99);
      crownY = Math.max(crownY, pct(ys, 0.995));
      radius = THREE.MathUtils.clamp((0.9 * (pct(lat, 0.95) - pct(lat, 0.05))) / 2, 0.05 * s16, 0.14 * s16);
      const cranium = headPts.filter((p) => p.y > top - 1.4 * radius);
      const src = cranium.length >= 30 ? cranium : headPts;
      const headC = L.clone()
        .multiplyScalar(mid(src === headPts ? lat : sorted(src.map((p) => p.dot(L))), 0.05))
        .addScaledVector(F, mid(sorted(src.map((p) => p.dot(F))), 0.05))
        .setY(top - radius);
      c2 = toLocal(headC);
      c1 = toLocal(pos.clone().addScaledVector(UP, Math.min(0.5 * radius, Math.max(0, headC.y - pos.y))));
    }
    const share = row.name === "spine" && !rows.some((r) => r.name === "chest") ? DE_LEVA.spine! + DE_LEVA.chest! : DE_LEVA[row.name.replace(/[LR]$/, "")]!;
    bodies.push({ name: row.name, bone: row.bone, kind: row.kind, side: row.side, fold: row.fold.filter(has), parentIndex: -1, position: pos, quaternion: quat, c1, c2, radius, massShare: share, points: P.length, notes });
  }
  yield;
  const shareSum = bodies.reduce((sum, b) => sum + b.massShare, 0);
  for (const b of bodies) b.massShare /= shareSum;
  for (const b of bodies) {
    const values = [b.radius, ...b.c1.toArray(), ...b.c2.toArray(), ...b.position.toArray(), ...b.quaternion.toArray()];
    if (values.some((x) => !Number.isFinite(x)) || !(b.radius > 0)) {
      throw new RagdollSpecError(`body ${b.name} has a non-finite or empty capsule (${b.notes.join(",") || "no vertices"})`);
    }
  }
  const index = new Map<BodyName, number>(bodies.map((b, i) => [b.name, i]));
  rows.forEach((row, i) => {
    bodies[i]!.parentIndex = row.parent ? (index.get(row.parent) ?? -1) : -1;
  });

  // Joints: anchor at the child bone origin; frames from anatomical neutral directions, so T-pose and
  // A-pose rigs get the same limits.
  const axisOf = (b: RagdollBody) => b.c2.clone().sub(b.c1).applyQuaternion(b.quaternion).normalize();
  const joints: RagdollJoint[] = [];
  bodies.forEach((b, ci) => {
    if (b.parentIndex < 0) return;
    const p = bodies[b.parentIndex]!;
    const row = rows[ci]!;
    const J = row.joint!;
    const anchor = b.position.clone();
    const childDir = b.kind === "torso" ? nextTorsoDir(bodies, ci) : b.kind === "limb" ? limbDir(b, boneP) : b.kind === "head" ? b.c2.clone().applyQuaternion(b.quaternion).normalize() : b.kind === "hand" ? axisOf(b) : F.clone();
    const parentDir = p.kind === "limb" ? limbDir(p, boneP) : UP.clone();
    let qa: THREE.Quaternion;
    let qb: THREE.Quaternion;
    let lower = 0;
    let upper = 0;
    if (J.type === "sph") {
      const side = L.clone().multiplyScalar(b.side);
      const neutral = {
        up: UP.clone(),
        armNeutral: side.clone().addScaledVector(F, 0.4),
        legNeutral: UP.clone().negate().addScaledVector(F, 0.5).addScaledVector(side, 0.15),
        childRest: childDir.clone()
      }[J.neutral!].normalize();
      const hint = Math.abs(neutral.dot(F)) > 0.9 ? UP : F;
      qa = frameQuat(neutral, hint);
      qb = swing(neutral, childDir).multiply(qa);
    } else {
      // Hinge: +angle = flexion. The elbow folds the forearm forward, the knee folds the shin backward.
      let axis = J.axis === "elbow" ? new THREE.Vector3().crossVectors(parentDir, F) : new THREE.Vector3().crossVectors(parentDir, F.clone().negate());
      if (axis.lengthSq() < 1e-4) axis = L.clone().multiplyScalar(J.axis === "knee" ? 1 : b.side);
      axis.normalize();
      qa = frameQuat(axis, parentDir);
      qb = qa.clone();
      // The rest bend (A-pose elbows, bent knees) shifts the limits so "straight" stays the hyperextension stop.
      const rest = Math.atan2(new THREE.Vector3().crossVectors(parentDir, childDir).dot(axis), parentDir.dot(childDir));
      lower = -rest - 5 * DEG;
      upper = J.flexMax! * DEG - rest;
    }
    const local = (body: RagdollBody, q: THREE.Quaternion) => {
      const inv = body.quaternion.clone().invert();
      return { position: anchor.clone().sub(body.position).applyQuaternion(inv), quaternion: inv.multiply(q).normalize() };
    };
    joints.push({
      name: b.name,
      type: J.type === "sph" ? "spherical" : "revolute",
      group: J.group,
      parent: b.parentIndex,
      child: ci,
      frameA: local(p, qa),
      frameB: local(b, qb),
      cone: (J.cone ?? 0) * DEG,
      twist: (J.twist ?? 0) * DEG,
      lower,
      upper
    });
  });
  const soleY = Math.min(
    ...bodies.filter((b) => b.kind === "foot").map((b) => Math.min(b.c1.clone().applyQuaternion(b.quaternion).add(b.position).y, b.c2.clone().applyQuaternion(b.quaternion).add(b.position).y) - b.radius)
  );
  const crown = (Number.isFinite(crownY) ? crownY : boneP("head").y + 0.1 * height) - soleY;
  return { bodies, joints, index, axes: { left: L, forward: F, up: UP.clone() }, height, crown, soleY, missing: [] };
}

function limbDir(b: RagdollBody, boneP: (name: string) => THREE.Vector3): THREE.Vector3 {
  return boneP(LIMB_END[b.name]!).sub(b.position).normalize();
}

function nextTorsoDir(bodies: readonly RagdollBody[], i: number): THREE.Vector3 {
  const b = bodies[i]!;
  const next = bodies.find((o) => o.parentIndex === i && (o.kind === "torso" || o.kind === "head"));
  return next ? next.position.clone().sub(b.position).normalize() : UP.clone();
}

/** World-space capsule end points of body i at pose (p, q) with the spec scaled by `scale`. */
export function capsuleWorld(spec: RagdollSpec, i: number, p: THREE.Vector3, q: THREE.Quaternion, scale = 1): [THREE.Vector3, THREE.Vector3, number] {
  const b = spec.bodies[i]!;
  return [b.c1.clone().multiplyScalar(scale).applyQuaternion(q).add(p), b.c2.clone().multiplyScalar(scale).applyQuaternion(q).add(p), b.radius * scale];
}

/** Closest distance between segments p1-q1 and p2-q2 (Ericson 5.1.9). */
export function segmentDistance(p1: THREE.Vector3, q1: THREE.Vector3, p2: THREE.Vector3, q2: THREE.Vector3): number {
  const d1 = q1.clone().sub(p1);
  const d2 = q2.clone().sub(p2);
  const r = p1.clone().sub(p2);
  const a = d1.dot(d1);
  const e = d2.dot(d2);
  const f = d2.dot(r);
  const c = d1.dot(r);
  const bb = d1.dot(d2);
  const den = a * e - bb * bb;
  let s = den > 1e-12 ? THREE.MathUtils.clamp((bb * f - c * e) / den, 0, 1) : 0;
  let t = e > 1e-12 ? (bb * s + f) / e : 0;
  if (t < 0) {
    t = 0;
    s = a > 1e-12 ? THREE.MathUtils.clamp(-c / a, 0, 1) : 0;
  } else if (t > 1) {
    t = 1;
    s = a > 1e-12 ? THREE.MathUtils.clamp((bb - c) / a, 0, 1) : 0;
  }
  return p1.clone().addScaledVector(d1, s).distanceTo(p2.clone().addScaledVector(d2, t));
}

/** Non-jointed body pairs whose capsules overlap (with margin, root units) in the rest pose: filter them. */
export function overlappingPairs(spec: RagdollSpec, margin = 0.01): Array<[number, number]> {
  const out: Array<[number, number]> = [];
  const n = spec.bodies.length;
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const bi = spec.bodies[i]!;
      const bj = spec.bodies[j]!;
      if (bi.parentIndex === j || bj.parentIndex === i) continue;
      const [a1, a2, ra] = capsuleWorld(spec, i, bi.position, bi.quaternion);
      const [b1, b2, rb] = capsuleWorld(spec, j, bj.position, bj.quaternion);
      if (segmentDistance(a1, a2, b1, b2) < ra + rb + margin) out.push([i, j]);
    }
  }
  return out;
}

/**
 * A copy of the spec whose foot capsules rest with their lowest point `ankleToSole` (root units) below
 * the ankle (the foot bone), measured vertically in the rest pose. The generator fits the feet to the
 * bare body's rest-pose vertices; shoes and foot shape keys (applied by the application) can put the
 * shown sole elsewhere, and the feet must touch the floor where the shown soles do.
 */
export function withFootSole(spec: RagdollSpec, ankleToSole: number): RagdollSpec {
  if (!(ankleToSole > 0) || !Number.isFinite(ankleToSole)) throw new RagdollSpecError(`invalid ankle-to-sole height ${ankleToSole}`);
  const bodies = spec.bodies.map((b) => {
    if (b.kind !== "foot") return b;
    const y1 = b.c1.clone().applyQuaternion(b.quaternion).y;
    const y2 = b.c2.clone().applyQuaternion(b.quaternion).y;
    const bottom = Math.min(y1, y2) - b.radius;
    const shift = new THREE.Vector3(0, -ankleToSole - bottom, 0).applyQuaternion(b.quaternion.clone().invert());
    return { ...b, c1: b.c1.clone().add(shift), c2: b.c2.clone().add(shift), notes: [...b.notes] };
  });
  const soleY = Math.min(...bodies.filter((b) => b.kind === "foot").map((b) => b.position.y - ankleToSole));
  return { ...spec, bodies, soleY, crown: spec.crown + spec.soleY - soleY };
}
