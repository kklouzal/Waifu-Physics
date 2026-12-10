/**
 * Articulated secondary-motion chains on a skeleton (hair strands, skirt panels, tails, ears, ribbons):
 * each chain bone becomes a dynamic capsule ("link") joined to its parent by a limited spherical joint
 * whose spring pulls toward the bone's rest rotation; the chain root hangs from a kinematic anchor that
 * follows the root's parent bone with velocity, so the animated body's motion transfers into the chain.
 * Kinematic capsule colliders follow body bones the same way.
 *
 * Drives come from physical quantities, not per-avatar numbers: a joint's stiffness is either the gravity
 * moment of everything it carries (its subtree held horizontal) divided by an allowed sag angle, or the
 * stiffness that gives its subtree's swing a natural frequency; its damping is a ratio of the critical
 * damping of that swing. Box3D springs are soft constraints
 * normalised to the effective rotational mass of the two bodies they join (inv(invI_parent + invI_link)
 * about the centres of mass), so the engine hertz and damping ratio are derived from that stiffness and
 * damping with the same effective mass (see drives()).
 *
 * Frames: a link's body frame is its bone's world frame (scale stripped), so the rotation of a link
 * relative to its parent body is the bone's local rotation and the write-back is one quaternion per
 * bone. Joint frames have z along the bone (cone axis) and coincide in the rest pose: the spring target
 * is the identity.
 *
 * Per frame: sample() reads the driver bones once; for each fixed step, preStep(t) moves the drivers to
 * the pose interpolated at fraction t of the frame, the world steps, postStep() reads all local
 * rotations in one call; write(alpha) sets the bones, interpolated between the last two steps. No
 * per-frame allocation.
 */
import * as THREE from "three";
import { BODY_STATE_FLOATS, FRAME_FLOATS, type PhysicsWorld } from "./engine.js";
import { ChainSet, DRIVE_TUNE_FLOATS, LOCAL_FLOATS } from "./chains.js";
import { segmentDistance } from "./humanoid-ragdoll.js";

export const CHAIN_GRAVITY = 9.81;

/** Physical parameters of one link and the joint to its parent. */
export interface ChainLinkParams {
  /** Capsule radius (m). */
  radius: number;
  /** Effective density (kg/m^3) of the capsule (hair volume is mostly air). */
  density: number;
  /**
   * Stiffness: the larger of `frequency` (when > 0), the natural frequency (Hz) of the subtree's swing about this
   * joint (k = (2 pi f)^2 I_sub), and `sag` (when > 0), the static sag (rad) of this joint holding its subtree
   * horizontal under true gravity (k = M_sub g r_sub / sag).
   */
  frequency: number;
  sag: number;
  /**
   * With `frequency`: how much of the subtree's inertia the frequency refers to, 0..1. 1: the whole subtree
   * swings at `frequency`; 0: the link alone would (the subtree then swings slower): k = (2 pi f)^2 I_link^(1-l) I_sub^l.
   */
  loadShare: number;
  /** Damping ratio of the subtree's swing about this joint (relative to its parent). */
  zeta: number;
  /** Air drag: linear and angular damping (1/s). */
  drag: number;
  angularDrag: number;
  /** Gravity scale on this body. */
  gravityScale: number;
  /** Extra constant acceleration (m/s^2, world), e.g. an authored non-vertical gravity direction; or null. */
  acceleration: readonly [number, number, number] | null;
  /** Joint limits (rad): cone about the rest bone direction, symmetric twist about the bone. */
  cone: number;
  twist: number;
  friction: number;
  category: number;
  mask: number;
}

export interface ChainDef {
  /** The bone the chain hangs from (animated). */
  parent: THREE.Object3D;
  /** Link bones, root first; each is the parent of the next. */
  bones: readonly THREE.Object3D[];
  /** Rest local rotation per bone (the spring target). */
  restLocal: readonly THREE.Quaternion[];
  /** Tail of the last bone in its local space (local units). */
  tail: THREE.Vector3;
  links: readonly ChainLinkParams[];
}

export interface ChainColliderDef {
  bone: THREE.Object3D;
  /** Capsule end points in the bone's local space (local units) and radius (m). */
  c1: THREE.Vector3;
  c2: THREE.Vector3;
  radius: number;
  category: number;
  mask: number;
  friction?: number;
}

export interface ChainPairDef {
  /** Chain index and link index of each end; the joint anchors at the link tails. */
  a: readonly [number, number];
  b: readonly [number, number];
  /** Allowed stretch beyond the rest distance (fraction) and compression (fraction of rest length kept). */
  stretch: number;
  compress: number;
  hertz: number;
  zeta: number;
}

export interface ChainFeel {
  /** Multiplies every joint stiffness. */
  stiffness: number;
  /** Multiplies every joint damping and the air drag. */
  damping: number;
}

export interface ChainRigOptions {
  /** A root jump beyond this (m) between frames is a teleport: chains are placed rigidly. Default 0.6. */
  teleportDistance?: number;
  /** Island sleep threshold of links (m/s); 0 never sleeps. Default 0. */
  sleepThreshold?: number;
  feel?: ChainFeel;
  /** Caps on the engine drive (stability with few substeps): spring hertz and damping ratio. Default none. */
  maxHertz?: number;
  maxDampingRatio?: number;
}

export interface ChainMetrics {
  links: number;
  awake: number;
  /** Joint separation at the anchors (m): max and mean over links. */
  stretchMax: number;
  stretchMean: number;
  /** Angular speed of links relative to their parents (rad/s): max and mean. */
  relSpeedMax: number;
  relSpeedMean: number;
  /** Deepest overlap of a link with a collider it collides with (m, 0 when none). */
  penetrationMax: number;
  /** Largest deviation from the rest rotation (rad). */
  deviationMax: number;
}

interface LinkRec {
  bone: THREE.Object3D;
  restLocal: THREE.Quaternion;
  /** Body index in the set, and the parent's. */
  body: number;
  parent: number;
  /** Joint anchor in the parent body (m) and tail in this body (m). */
  anchor: THREE.Vector3;
  tail: THREE.Vector3;
  /** Capsule (body-local, m). */
  c1: THREE.Vector3;
  c2: THREE.Vector3;
  radius: number;
  mask: number;
  mass: number;
  /** Transverse inertia about the centre of mass. */
  inertia: number;
  /** Stiffness (N m/rad) and damping (N m s/rad) at feel 1, and the effective rotational mass of the joint. */
  k: number;
  c: number;
  rotMass: number;
  /** Air drag at feel 1 (1/s). */
  drag: number;
  angularDrag: number;
}

interface DriverRec {
  bone: THREE.Object3D;
  c1: THREE.Vector3 | null;
  c2: THREE.Vector3 | null;
  radius: number;
  category: number;
}

const v1 = new THREE.Vector3();
const v2 = new THREE.Vector3();
const v3 = new THREE.Vector3();
const q1 = new THREE.Quaternion();
const q2 = new THREE.Quaternion();
const s1 = new THREE.Vector3();
const Z = new THREE.Vector3(0, 0, 1);

/** Capsule mass and transverse inertia about its centre (cylinder plus two hemispheres). */
export function capsuleMass(length: number, radius: number, density: number): { mass: number; inertia: number } {
  const h = length;
  const r = radius;
  const mc = density * Math.PI * r * r * h;
  const mh = density * (4 / 3) * Math.PI * r ** 3;
  const inertia = mc * (h * h / 12 + r * r / 4) + mh * ((2 * r * r) / 5 + (h * h) / 4 + (3 * h * r) / 8);
  return { mass: mc + mh, inertia };
}

function worldScale(o: THREE.Object3D): number {
  o.matrixWorld.decompose(v3, q2, s1);
  return (Math.abs(s1.x) + Math.abs(s1.y) + Math.abs(s1.z)) / 3;
}

function writeFrame(o: THREE.Object3D, out: Float32Array, at: number): void {
  o.matrixWorld.decompose(v3, q2, s1);
  q2.normalize();
  out[at] = v3.x;
  out[at + 1] = v3.y;
  out[at + 2] = v3.z;
  out[at + 3] = q2.x;
  out[at + 4] = q2.y;
  out[at + 5] = q2.z;
  out[at + 6] = q2.w;
}

export class ChainRig {
  readonly set: ChainSet;
  private readonly links: LinkRec[] = [];
  private readonly drivers: DriverRec[] = [];
  private readonly firstLink: number;
  private readonly prevDriver: Float32Array;
  private readonly curDriver: Float32Array;
  private readonly stepDriver: Float32Array;
  private readonly prevLocal: Float32Array;
  private readonly curLocal: Float32Array;
  private readonly drives: Float32Array;
  private readonly states: Float32Array;
  private readonly teleport: number;
  private feelNow: ChainFeel;
  private readonly maxHertz: number;
  private readonly maxZeta: number;
  private sampled = false;
  private stepped = 0;
  awake = 0;
  /** Placements (build and teleports). */
  resets = 0;

  constructor(
    readonly world: PhysicsWorld,
    chains: readonly ChainDef[],
    colliders: readonly ChainColliderDef[],
    pairs: readonly ChainPairDef[] = [],
    options: ChainRigOptions = {}
  ) {
    this.teleport = options.teleportDistance ?? 0.6;
    this.feelNow = { ...(options.feel ?? { stiffness: 1, damping: 1 }) };
    this.maxHertz = options.maxHertz ?? Infinity;
    this.maxZeta = options.maxDampingRatio ?? Infinity;
    const sleep = options.sleepThreshold ?? 0;
    for (const chain of chains) chain.parent.updateWorldMatrix(true, false);
    // Drivers: one anchor per distinct chain parent, then the colliders.
    const anchorOf = new Map<THREE.Object3D, number>();
    for (const chain of chains) {
      if (!anchorOf.has(chain.parent)) {
        anchorOf.set(chain.parent, this.drivers.length);
        this.drivers.push({ bone: chain.parent, c1: null, c2: null, radius: 0, category: 0 });
      }
    }
    for (const c of colliders) this.drivers.push({ bone: c.bone, c1: c.c1, c2: c.c2, radius: c.radius, category: c.category });
    const linkCount = chains.reduce((n, c) => n + c.bones.length, 0);
    this.set = new ChainSet(world, this.drivers.length + linkCount, pairs.length);
    const frame = new Float32Array(FRAME_FLOATS);
    try {
      this.drivers.forEach((d, i) => {
        d.bone.updateWorldMatrix(true, false);
        writeFrame(d.bone, frame, 0);
        const s = worldScale(d.bone);
        const col = i >= anchorOf.size ? colliders[i - anchorOf.size]! : null;
        const capsule = d.c1 && d.c2 ? { c1: [d.c1.x * s, d.c1.y * s, d.c1.z * s], c2: [d.c2.x * s, d.c2.y * s, d.c2.z * s], radius: d.radius } : null;
        this.set.addDriver(frame, capsule, { category: col?.category ?? 0, mask: col?.mask ?? 0 }, col?.friction ?? 0.4);
      });
      this.firstLink = this.drivers.length;
      for (const chain of chains) this.addChain(chain, anchorOf.get(chain.parent)!, sleep, frame);
      this.drives = new Float32Array(this.links.length * DRIVE_TUNE_FLOATS);
      this.computeDrives(chains);
      for (const p of pairs) this.addPair(p, chains);
    } catch (error) {
      this.set.dispose();
      throw error;
    }
    const n = this.links.length;
    this.prevDriver = new Float32Array(this.drivers.length * FRAME_FLOATS);
    this.curDriver = new Float32Array(this.drivers.length * FRAME_FLOATS);
    this.stepDriver = new Float32Array(this.drivers.length * FRAME_FLOATS);
    this.prevLocal = new Float32Array(n * LOCAL_FLOATS);
    this.curLocal = new Float32Array(n * LOCAL_FLOATS);
    this.states = new Float32Array(Math.max(n, this.drivers.length) * BODY_STATE_FLOATS);
    this.links.forEach((l, i) => {
      // Before the first step, the shown pose (the bones as they were at build).
      for (const buffer of [this.prevLocal, this.curLocal]) {
        buffer.set([l.bone.quaternion.x, l.bone.quaternion.y, l.bone.quaternion.z, l.bone.quaternion.w, 1], i * LOCAL_FLOATS);
      }
    });
    this.resets = 1;
  }

  get linkCount(): number {
    return this.links.length;
  }

  get driverCount(): number {
    return this.drivers.length;
  }

  /** The bones (anchors, then collider bones) whose world matrices sample() reads. */
  driverBones(): THREE.Object3D[] {
    return this.drivers.map((d) => d.bone);
  }

  get feel(): ChainFeel {
    return { ...this.feelNow };
  }

  /** Total link mass (kg). */
  get mass(): number {
    return this.links.reduce((m, l) => m + l.mass, 0);
  }

  private addChain(chain: ChainDef, anchor: number, sleep: number, frame: Float32Array): void {
    const n = chain.bones.length;
    if (chain.restLocal.length !== n || chain.links.length !== n) throw new Error("chain rig: bones, rest rotations and link params differ in length");
    let parentBody = anchor;
    let parentScale = worldScale(chain.parent);
    for (let j = 0; j < n; j++) {
      const bone = chain.bones[j]!;
      const p = chain.links[j]!;
      if (bone.parent !== (j === 0 ? chain.parent : chain.bones[j - 1])) throw new Error(`chain rig: ${bone.name} is not the child of the previous chain bone`);
      bone.updateWorldMatrix(false, false);
      const s = worldScale(bone);
      const tailLocal = j + 1 < n ? chain.bones[j + 1]!.position : chain.tail;
      const length = tailLocal.length() * s;
      if (!(length > 1e-4) || !(p.radius > 0)) throw new Error(`chain rig: ${bone.name} has no length or radius`);
      const dir = tailLocal.clone().normalize();
      const align = new THREE.Quaternion().setFromUnitVectors(Z, dir);
      const radius = Math.min(p.radius, 0.5 * length);
      const c1 = dir.clone().multiplyScalar(radius);
      const c2 = dir.clone().multiplyScalar(Math.max(radius, length - radius));
      const anchorPos = bone.position.clone().multiplyScalar(parentScale);
      const frameA = new THREE.Quaternion().copy(chain.restLocal[j]!).multiply(align);
      writeFrame(bone, frame, 0);
      const { mass, inertia } = capsuleMass(c1.distanceTo(c2), radius, p.density);
      const force = p.acceleration ? [p.acceleration[0] * mass, p.acceleration[1] * mass, p.acceleration[2] * mass] : null;
      const body = this.set.addLink({
        parent: parentBody,
        frame,
        c1: c1.toArray(),
        c2: c2.toArray(),
        radius,
        density: p.density,
        friction: p.friction,
        linearDamping: p.drag,
        angularDamping: p.angularDrag,
        gravityScale: p.gravityScale,
        frameA: [anchorPos.x, anchorPos.y, anchorPos.z, frameA.x, frameA.y, frameA.z, frameA.w],
        frameB: [0, 0, 0, align.x, align.y, align.z, align.w],
        cone: p.cone,
        twistLo: -p.twist,
        twistHi: p.twist,
        hertz: 0,
        dampingRatio: 0,
        force,
        sleepThreshold: sleep,
        category: p.category,
        mask: p.mask
      });
      this.links.push({
        bone,
        restLocal: chain.restLocal[j]!.clone(),
        body,
        parent: parentBody,
        anchor: anchorPos,
        tail: dir.clone().multiplyScalar(length),
        c1,
        c2,
        radius,
        mask: p.mask,
        mass,
        inertia,
        k: 0,
        c: 0,
        rotMass: 0,
        drag: p.drag,
        angularDrag: p.angularDrag
      });
      parentBody = body;
      parentScale = s;
    }
  }

  /**
   * Stiffness k = M_sub g r_sub / sag or (2 pi f)^2 I_sub, and damping c = 2 zeta sqrt(k I_sub) per joint, from
   * the rest geometry (subtree mass M_sub, its centre's distance r_sub from the joint, its inertia I_sub about
   * the joint).
   */
  private computeDrives(chains: readonly ChainDef[]): void {
    let at = 0;
    for (const chain of chains) {
      const n = chain.bones.length;
      const recs = this.links.slice(at, at + n);
      // Rest geometry in the parent's frame (m): joint positions and link centres.
      const joints: THREE.Vector3[] = [];
      const centres: THREE.Vector3[] = [];
      const rot = new THREE.Quaternion();
      const pos = new THREE.Vector3();
      for (let j = 0; j < n; j++) {
        const r = recs[j]!;
        pos.add(v1.copy(r.anchor).applyQuaternion(rot));
        rot.multiply(r.restLocal);
        joints.push(pos.clone());
        centres.push(v2.copy(r.c1).add(r.c2).multiplyScalar(0.5).applyQuaternion(rot).add(pos).clone());
      }
      for (let j = 0; j < n; j++) {
        let M = 0;
        const com = new THREE.Vector3();
        for (let i = j; i < n; i++) {
          M += recs[i]!.mass;
          com.addScaledVector(centres[i]!, recs[i]!.mass);
        }
        com.multiplyScalar(1 / M);
        let I = 0;
        for (let i = j; i < n; i++) I += recs[i]!.inertia + recs[i]!.mass * centres[i]!.distanceToSquared(joints[j]!);
        const own = recs[j]!.inertia + recs[j]!.mass * centres[j]!.distanceToSquared(joints[j]!);
        const p = chain.links[j]!;
        const lever = Math.max(com.distanceTo(joints[j]!), 0.25 * recs[j]!.tail.length());
        const kFrequency = p.frequency > 0 ? (2 * Math.PI * p.frequency) ** 2 * own ** (1 - p.loadShare) * I ** p.loadShare : 0;
        const kSag = p.sag > 0 ? (M * CHAIN_GRAVITY * lever) / p.sag : 0;
        const k = Math.max(kFrequency, kSag);
        const r = recs[j]!;
        r.k = k;
        r.drag = p.drag;
        r.angularDrag = p.angularDrag;
        r.c = 2 * p.zeta * Math.sqrt(k * I);
        r.rotMass = 1 / (1 / r.inertia + (j > 0 ? 1 / recs[j - 1]!.inertia : 0));
      }
      at += n;
    }
    this.applyFeel();
  }

  private applyFeel(): void {
    const { stiffness, damping } = this.feelNow;
    this.links.forEach((l, i) => {
      const k = l.k * stiffness;
      const c = l.c * damping;
      const omega = Math.sqrt(k / l.rotMass);
      const d = DRIVE_TUNE_FLOATS * i;
      this.drives[d] = Math.min(this.maxHertz, omega / (2 * Math.PI));
      this.drives[d + 1] = Math.min(this.maxZeta, omega > 0 ? c / (2 * l.rotMass * omega) : 0);
      this.drives[d + 2] = l.drag * damping;
      this.drives[d + 3] = l.angularDrag * damping;
    });
    if (this.links.length) this.set.tune(this.firstLink, this.links.length, this.drives);
  }

  /** Live feel multipliers (owner-tunable): stiffness and damping scale every joint's drive. */
  setFeel(feel: ChainFeel): void {
    if (!(feel.stiffness >= 0) || !(feel.damping >= 0)) throw new Error(`chain rig: invalid feel ${feel.stiffness}, ${feel.damping}`);
    this.feelNow = { ...feel };
    this.applyFeel();
  }

  /** Engine drives per link (hertz, damping ratio), for diagnostics. */
  driveTable(): Array<{ bone: string; hertz: number; dampingRatio: number; k: number; mass: number }> {
    return this.links.map((l, i) => ({ bone: l.bone.name, hertz: this.drives[DRIVE_TUNE_FLOATS * i]!, dampingRatio: this.drives[DRIVE_TUNE_FLOATS * i + 1]!, k: l.k * this.feelNow.stiffness, mass: l.mass }));
  }

  private addPair(p: ChainPairDef, chains: readonly ChainDef[]): void {
    const linkIndex = ([c, j]: readonly [number, number]) => {
      let at = 0;
      for (let i = 0; i < c; i++) at += chains[i]!.bones.length;
      if (c >= chains.length || j >= chains[c]!.bones.length) throw new Error("chain rig: pair end out of range");
      return at + j;
    };
    const a = this.links[linkIndex(p.a)]!;
    const b = this.links[linkIndex(p.b)]!;
    const tipA = v1.copy(a.tail).applyMatrix4(worldMatrixNoScale(a.bone));
    const tipB = v2.copy(b.tail).applyMatrix4(worldMatrixNoScale(b.bone));
    const length = Math.max(1e-3, tipA.distanceTo(tipB));
    this.set.addPair({
      a: a.body,
      b: b.body,
      localA: a.tail.toArray(),
      localB: b.tail.toArray(),
      length,
      minLength: length * p.compress,
      maxLength: length * (1 + p.stretch),
      hertz: p.hertz,
      dampingRatio: p.zeta
    });
  }

  /**
   * Frame start: reads the driver bones (world matrices must be current for them). A driver jump beyond
   * the teleport distance (or the first sample) places every chain rigidly where the bones are.
   */
  sample(): void {
    const d = this.curDriver;
    for (let i = 0; i < this.drivers.length; i++) writeFrame(this.drivers[i]!.bone, d, i * FRAME_FLOATS);
    if (!this.sampled) {
      this.prevDriver.set(d);
      this.sampled = true;
      return;
    }
    for (let i = 0; i < this.drivers.length; i++) {
      const o = i * FRAME_FLOATS;
      const jump = Math.hypot(d[o]! - this.prevDriver[o]!, d[o + 1]! - this.prevDriver[o + 1]!, d[o + 2]! - this.prevDriver[o + 2]!);
      if (jump > this.teleport) {
        this.place();
        return;
      }
    }
  }

  /** Places drivers and links where the bones are now, at rest relative to them. */
  place(): void {
    const s = this.states;
    s.fill(0);
    for (let i = 0; i < this.drivers.length; i++) writeFrame(this.drivers[i]!.bone, s, i * BODY_STATE_FLOATS);
    this.set.set(0, this.drivers.length, s);
    s.fill(0);
    this.links.forEach((l, i) => {
      l.bone.updateWorldMatrix(false, false);
      writeFrame(l.bone, s, i * BODY_STATE_FLOATS);
    });
    if (this.links.length) this.set.set(this.firstLink, this.links.length, s);
    for (let i = 0; i < this.drivers.length; i++) writeFrame(this.drivers[i]!.bone, this.curDriver, i * FRAME_FLOATS);
    this.prevDriver.set(this.curDriver);
    this.links.forEach((l, i) => {
      for (const buffer of [this.prevLocal, this.curLocal]) buffer.set([l.bone.quaternion.x, l.bone.quaternion.y, l.bone.quaternion.z, l.bone.quaternion.w, 1], i * LOCAL_FLOATS);
    });
    this.sampled = true;
    this.resets++;
  }

  /** Before a world step: drivers move to the sampled pose at fraction t (0..1] of this frame. */
  preStep(t: number, dt: number): void {
    const a = this.prevDriver;
    const b = this.curDriver;
    const o = this.stepDriver;
    for (let i = 0; i < this.drivers.length; i++) {
      const f = i * FRAME_FLOATS;
      o[f] = a[f]! + (b[f]! - a[f]!) * t;
      o[f + 1] = a[f + 1]! + (b[f + 1]! - a[f + 1]!) * t;
      o[f + 2] = a[f + 2]! + (b[f + 2]! - a[f + 2]!) * t;
      q1.set(a[f + 3]!, a[f + 4]!, a[f + 5]!, a[f + 6]!);
      q2.set(b[f + 3]!, b[f + 4]!, b[f + 5]!, b[f + 6]!);
      q1.slerp(q2, t);
      o[f + 3] = q1.x;
      o[f + 4] = q1.y;
      o[f + 5] = q1.z;
      o[f + 6] = q1.w;
    }
    this.set.track(0, this.drivers.length, o, dt);
  }

  /** After a world step: the links' local rotations (one call). */
  postStep(): void {
    this.prevLocal.set(this.curLocal);
    this.awake = this.links.length ? this.set.readLocal(this.firstLink, this.links.length, this.curLocal) : 0;
    this.stepped++;
  }

  /** Frame end bookkeeping: this frame's driver pose is the next frame's start. */
  endFrame(): void {
    this.prevDriver.set(this.curDriver);
  }

  /** Writes the bones' local rotations, interpolated at alpha (0..1) between the last two steps. */
  write(alpha: number): void {
    const a = this.prevLocal;
    const b = this.curLocal;
    for (let i = 0; i < this.links.length; i++) {
      const o = i * LOCAL_FLOATS;
      let x = b[o]!;
      let y = b[o + 1]!;
      let z = b[o + 2]!;
      let w = b[o + 3]!;
      if (alpha < 1) {
        const ax = a[o]!;
        const ay = a[o + 1]!;
        const az = a[o + 2]!;
        const aw = a[o + 3]!;
        const sign = ax * x + ay * y + az * z + aw * w < 0 ? -1 : 1;
        x = ax + (sign * x - ax) * alpha;
        y = ay + (sign * y - ay) * alpha;
        z = az + (sign * z - az) * alpha;
        w = aw + (sign * w - aw) * alpha;
      }
      const inv = 1 / Math.hypot(x, y, z, w);
      this.links[i]!.bone.quaternion.set(x * inv, y * inv, z * inv, w * inv);
    }
  }

  /** Restores every chain bone to its rest rotation (switching the rig off). */
  restoreRest(): void {
    for (const l of this.links) l.bone.quaternion.copy(l.restLocal);
  }

  /** Stretch, relative speed, penetration and deviation from the current world state (diagnostics; allocates). */
  metrics(): ChainMetrics {
    const n = this.links.length;
    const links = new Float32Array(n * BODY_STATE_FLOATS);
    const drivers = new Float32Array(this.drivers.length * BODY_STATE_FLOATS);
    if (n) this.set.read(this.firstLink, n, links);
    this.set.read(0, this.drivers.length, drivers);
    const body = (index: number) => (index < this.firstLink ? drivers.subarray(index * BODY_STATE_FLOATS) : links.subarray((index - this.firstLink) * BODY_STATE_FLOATS));
    const pose = (s: Float32Array, p: THREE.Vector3, q: THREE.Quaternion) => {
      p.set(s[0]!, s[1]!, s[2]!);
      q.set(s[3]!, s[4]!, s[5]!, s[6]!);
    };
    let stretchMax = 0;
    let stretchSum = 0;
    let relMax = 0;
    let relSum = 0;
    let penetration = 0;
    let deviation = 0;
    const pp = new THREE.Vector3();
    const pq = new THREE.Quaternion();
    const lp = new THREE.Vector3();
    const lq = new THREE.Quaternion();
    const caps = this.drivers.map((d, i) => {
      if (!d.c1 || !d.c2) return null;
      const s = drivers.subarray(i * BODY_STATE_FLOATS);
      const sc = worldScale(d.bone);
      const p = new THREE.Vector3(s[0], s[1], s[2]);
      const q = new THREE.Quaternion(s[3], s[4], s[5], s[6]);
      return { a: d.c1.clone().multiplyScalar(sc).applyQuaternion(q).add(p), b: d.c2.clone().multiplyScalar(sc).applyQuaternion(q).add(p), r: d.radius, category: d.category };
    });
    this.links.forEach((l, i) => {
      const ls = links.subarray(i * BODY_STATE_FLOATS);
      const ps = body(l.parent);
      pose(ps, pp, pq);
      pose(ls, lp, lq);
      const gap = v1.copy(l.anchor).applyQuaternion(pq).add(pp).distanceTo(lp);
      stretchMax = Math.max(stretchMax, gap);
      stretchSum += gap;
      const rel = Math.hypot(ls[10]! - ps[10]!, ls[11]! - ps[11]!, ls[12]! - ps[12]!);
      relMax = Math.max(relMax, rel);
      relSum += rel;
      deviation = Math.max(deviation, q1.copy(pq).invert().multiply(lq).angleTo(l.restLocal));
      const a = l.c1.clone().applyQuaternion(lq).add(lp);
      const b = l.c2.clone().applyQuaternion(lq).add(lp);
      for (const cap of caps) {
        if (!cap || (cap.category & l.mask) === 0) continue;
        penetration = Math.max(penetration, cap.r + l.radius - segmentDistance(a, b, cap.a, cap.b));
      }
    });
    return {
      links: n,
      awake: this.awake,
      stretchMax,
      stretchMean: n ? stretchSum / n : 0,
      relSpeedMax: relMax,
      relSpeedMean: n ? relSum / n : 0,
      penetrationMax: Math.max(0, penetration),
      deviationMax: deviation
    };
  }

  /** World states of the links (BODY_STATE_FLOATS each), for diagnostics. */
  readLinks(out: Float32Array): void {
    if (this.links.length) this.set.read(this.firstLink, this.links.length, out);
  }

  dispose(): void {
    this.set.dispose();
  }
}

const mScratch = new THREE.Matrix4();
function worldMatrixNoScale(o: THREE.Object3D): THREE.Matrix4 {
  o.matrixWorld.decompose(v3, q2, s1);
  return mScratch.compose(v3, q2, s1.set(1, 1, 1));
}
