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
 * Per frame: sample(dt) reads the driver bones once (timestamped); for each fixed step, preStep(dt) moves the
 * drivers to their pose at the step's time (interpolated between samples), the world steps, postStep(dt) reads
 * all local rotations in one call; write(alpha) sets the bones, interpolated between the last two steps. No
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
  /** Gravity scale on this body (at gravity realism 0; see ChainFeel.gravity). */
  gravityScale: number;
  /** Extra constant acceleration (m/s^2, world), e.g. an authored non-vertical gravity direction; or null. */
  acceleration: readonly [number, number, number] | null;
  /** Joint limits (rad): cone about the rest bone direction, symmetric twist about the bone. */
  cone: number;
  twist: number;
  friction: number;
  category: number;
  mask: number;
  /** Bodies of the world's own table this link must not collide with (filter joints), or none. */
  ignore?: readonly number[];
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
  /**
   * Gravity realism, 0..1: each link's gravity scale blends from its own toward 1, and links stiffened by
   * `frequency` also hold their `sag` limit by this share (the style holds under the added weight).
   */
  gravity: number;
}

export interface ChainRigOptions {
  /** A root jump beyond this (m) between frames is a teleport: chains are placed rigidly. Default 0.6. */
  teleportDistance?: number;
  /**
   * Holding (the rig's sleep): a chain whose links have settled relative to their parents, and whose anchor moves
   * gently enough that the simulation would deviate from riding rigidly by less than this (m), stops simulating
   * and rides its anchor rigidly until the estimate exceeds it (or something touches it). 0 disables. Default 0.003.
   */
  holdTolerance?: number;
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
  /**
   * Deepest overlap with a shape a link collides with (m, 0 when none), of the links' free halves (from the middle to
   * the tail, as the classic springs test their tails): the half at the joint cannot leave a shape it is anchored
   * in (a skirt panel's top inside a seated thigh).
   */
  penetrationMax: number;
  /** The same over whole links. */
  penetrationAnyMax: number;
  /** Largest deviation from the rest rotation (rad). */
  deviationMax: number;
  /** Every link state is finite. */
  finite: boolean;
  /** Where the maxima are (bone names; the penetrated shape: "collider <i>", "body <world index>" or "floor"). */
  worst: { stretch: string; relSpeed: string; penetration: string; shape: string };
}

/** World shapes metrics() checks links against (capsules with their category and world-table body, a floor). */
export interface ChainMetricsWorld {
  capsules?: ReadonlyArray<{ a: THREE.Vector3; b: THREE.Vector3; radius: number; category: number; body?: number }>;
  floorY?: number;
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
  /** World-table bodies it does not collide with. */
  ignore: readonly number[];
  mass: number;
  /** Transverse inertia about the centre of mass. */
  inertia: number;
  /** Subtree inertia about the joint, damping ratio, and the effective rotational mass of the joint. */
  inertiaSub: number;
  zeta: number;
  rotMass: number;
  /** Air drag at feel 1 (1/s). */
  drag: number;
  angularDrag: number;
  /** Stiffness parts (N m/rad): from the frequency, and from the sag limit; and the own gravity scale. */
  kFrequency: number;
  kSag: number;
  gravityScale: number;
}

interface ChainRec {
  /** First link (index into links) and count; anchor driver; total length (m). */
  link: number;
  count: number;
  anchor: number;
  length: number;
  /** Slowest joint mode (rad^2/s^2), largest drag (1/s) and gravity (m/s^2) at the current feel. */
  omega2: number;
  drag: number;
  gravity: number;
  held: boolean;
  /** Time (s) the chain has been settled. */
  settle: number;
  /** Anchor rotation and velocity when the hold began. */
  holdQ: THREE.Quaternion;
  holdV: THREE.Vector3;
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
/**
 * A chain is settled when no joint turns faster than this relative to its parent (rad/s; idle breathing and sway
 * keep light chains moving at 0.1-0.5 rad/s with sub-millimetre amplitude, which the deviation estimate covers) ...
 */
const HOLD_SPEED = 0.6;
/** ... for this long (s). */
const HOLD_AFTER_S = 0.5;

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
  private readonly nextDriver: Float32Array;
  /** Times (s, rig clock) of the last two samples and of the last step's end. */
  private prevTime = 0;
  private curTime = 0;
  private stepTime = 0;
  private readonly prevLocal: Float32Array;
  private readonly curLocal: Float32Array;
  private readonly drives: Float32Array;
  private readonly states: Float32Array;
  private readonly teleport: number;
  private feelNow: ChainFeel;
  private maxHertz: number;
  private readonly maxZeta: number;
  private sampled = false;
  private stepped = 0;
  private readonly holdTolerance: number;
  private readonly chainRecs: ChainRec[] = [];
  /** Driver velocities and accelerations (per driver: linear v, angular w; magnitudes of a and alpha) from sample(). */
  private readonly driverV: Float32Array;
  private readonly driverW: Float32Array;
  private readonly driverA: Float32Array;
  private kinematicsValid = false;
  /** Chains held now. */
  held = 0;
  /** Hold and release events (diagnostics). */
  holds = 0;
  holdsRefused = 0;
  releases = 0;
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
    this.feelNow = { ...(options.feel ?? { stiffness: 1, damping: 1, gravity: 0 }) };
    this.maxHertz = options.maxHertz ?? Infinity;
    this.maxZeta = options.maxDampingRatio ?? Infinity;
    this.holdTolerance = options.holdTolerance ?? 0.003;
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
    const ignores = chains.reduce((n, c) => n + c.links.reduce((m, l) => m + (l.ignore?.length ?? 0), 0), 0);
    this.set = new ChainSet(world, this.drivers.length + linkCount, pairs.length + ignores);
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
      for (const chain of chains) this.addChain(chain, anchorOf.get(chain.parent)!, frame);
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
    this.nextDriver = new Float32Array(this.drivers.length * FRAME_FLOATS);
    this.prevLocal = new Float32Array(n * LOCAL_FLOATS);
    this.curLocal = new Float32Array(n * LOCAL_FLOATS);
    this.states = new Float32Array(Math.max(n, this.drivers.length) * BODY_STATE_FLOATS);
    this.driverV = new Float32Array(this.drivers.length * 3);
    this.driverW = new Float32Array(this.drivers.length * 3);
    this.driverA = new Float32Array(this.drivers.length * 2);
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

  private addChain(chain: ChainDef, anchor: number, frame: Float32Array): void {
    const n = chain.bones.length;
    if (chain.restLocal.length !== n || chain.links.length !== n) throw new Error("chain rig: bones, rest rotations and link params differ in length");
    this.chainRecs.push({ link: this.links.length, count: n, anchor, length: 0, omega2: 0, drag: 0, gravity: 0, held: false, settle: 0, holdQ: new THREE.Quaternion(), holdV: new THREE.Vector3() });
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
        // The engine's own (world-velocity) sleep stays off: holding decides relative to the anchor.
        sleepThreshold: 0,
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
        ignore: p.ignore ?? [],
        mass,
        inertia,
        inertiaSub: 0,
        zeta: 0,
        rotMass: 0,
        drag: p.drag,
        angularDrag: p.angularDrag,
        kFrequency: 0,
        kSag: 0,
        gravityScale: p.gravityScale
      });
      for (const other of p.ignore ?? []) this.set.ignore(body, other);
      this.chainRecs.at(-1)!.length += length;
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
        const r = recs[j]!;
        r.kFrequency = kFrequency;
        r.kSag = kSag;
        r.drag = p.drag;
        r.angularDrag = p.angularDrag;
        r.inertiaSub = I;
        r.zeta = p.zeta;
        r.rotMass = 1 / (1 / r.inertia + (j > 0 ? 1 / recs[j - 1]!.inertia : 0));
      }
      at += n;
    }
    this.applyFeel();
  }

  /** Stiffness at feel stiffness 1 and gravity realism `g`. */
  private static stiffness(l: LinkRec, g: number): number {
    return Math.max(l.kFrequency, (l.kFrequency > 0 ? g : 1) * l.kSag);
  }

  private applyFeel(): void {
    const { stiffness, damping, gravity } = this.feelNow;
    this.links.forEach((l, i) => {
      const k0 = ChainRig.stiffness(l, gravity);
      const k = k0 * stiffness;
      // Damping scales with the critical damping of the subtree at this stiffness, times the damping feel.
      const c = 2 * l.zeta * Math.sqrt(k * l.inertiaSub) * damping;
      const omega = Math.sqrt(k / l.rotMass);
      const d = DRIVE_TUNE_FLOATS * i;
      this.drives[d] = Math.min(this.maxHertz, omega / (2 * Math.PI));
      this.drives[d + 1] = Math.min(this.maxZeta, omega > 0 ? c / (2 * l.rotMass * omega) : 0);
      this.drives[d + 2] = l.drag * damping;
      this.drives[d + 3] = l.angularDrag * damping;
      this.drives[d + 4] = l.gravityScale + gravity * (1 - l.gravityScale);
    });
    if (this.links.length) this.set.tune(this.firstLink, this.links.length, this.drives);
    for (const c of this.chainRecs) {
      c.omega2 = Infinity;
      c.drag = 0;
      c.gravity = 0;
      for (let i = c.link; i < c.link + c.count; i++) {
        const l = this.links[i]!;
        c.omega2 = Math.min(c.omega2, (ChainRig.stiffness(l, gravity) * stiffness) / l.inertiaSub);
        c.drag = Math.max(c.drag, this.drives[DRIVE_TUNE_FLOATS * i + 2]!);
        c.gravity = Math.max(c.gravity, CHAIN_GRAVITY * this.drives[DRIVE_TUNE_FLOATS * i + 4]!);
      }
    }
  }

  /** Live feel multipliers (owner-tunable): stiffness and damping scale every joint's drive. */
  setFeel(feel: ChainFeel): void {
    if (!(feel.stiffness >= 0) || !(feel.damping >= 0) || !(feel.gravity >= 0 && feel.gravity <= 1)) throw new Error(`chain rig: invalid feel ${JSON.stringify(feel)}`);
    this.feelNow = { ...feel };
    this.applyFeel();
  }

  /**
   * The spring hertz cap (stability with the world's substeps: a quarter of the substep rate, as Box3D clamps its own
   * joint constraints); re-tunes when it changes.
   */
  setMaxHertz(hertz: number): void {
    if (!(hertz > 0)) throw new Error(`chain rig: invalid hertz cap ${hertz}`);
    if (hertz === this.maxHertz) return;
    this.maxHertz = hertz;
    this.applyFeel();
  }

  /** Engine drives per link (hertz, damping ratio), for diagnostics. */
  driveTable(): Array<{ bone: string; hertz: number; dampingRatio: number; k: number; mass: number }> {
    return this.links.map((l, i) => ({ bone: l.bone.name, hertz: this.drives[DRIVE_TUNE_FLOATS * i]!, dampingRatio: this.drives[DRIVE_TUNE_FLOATS * i + 1]!, k: ChainRig.stiffness(l, this.feelNow.gravity) * this.feelNow.stiffness, mass: l.mass }));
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
   * Frame start: reads the driver bones (world matrices must be current for them). A driver jump beyond the
   * teleport distance (or the first sample) places every chain rigidly where the bones are. `dt` (s) since the
   * last sample measures the drivers' velocities and accelerations, which release held chains that the motion
   * would move (0: not measured this frame).
   */
  sample(dt = 0): void {
    const next = this.nextDriver;
    for (let i = 0; i < this.drivers.length; i++) writeFrame(this.drivers[i]!.bone, next, i * FRAME_FLOATS);
    if (!this.sampled) {
      this.curDriver.set(next);
      this.prevDriver.set(next);
      this.prevTime = this.curTime = this.stepTime;
      this.sampled = true;
      this.kinematicsValid = false;
      return;
    }
    for (let i = 0; i < this.drivers.length; i++) {
      const o = i * FRAME_FLOATS;
      const jump = Math.hypot(next[o]! - this.curDriver[o]!, next[o + 1]! - this.curDriver[o + 1]!, next[o + 2]! - this.curDriver[o + 2]!);
      if (jump > this.teleport) {
        this.place();
        return;
      }
    }
    this.prevDriver.set(this.curDriver);
    this.curDriver.set(next);
    this.prevTime = this.curTime;
    this.curTime += Math.max(0, dt);
    if (dt > 0) this.measureDrivers(dt);
    if (this.held === 0) return;
    for (const c of this.chainRecs) {
      if (!c.held) continue;
      if (this.deviation(c, true) > this.holdTolerance) this.releaseChain(c);
    }
  }

  /** Driver velocities (finite differences of the sampled frames) and acceleration magnitudes. */
  private measureDrivers(dt: number): void {
    const a = this.prevDriver;
    const b = this.curDriver;
    for (let i = 0; i < this.drivers.length; i++) {
      const f = i * FRAME_FLOATS;
      const k = i * 3;
      const vx = (b[f]! - a[f]!) / dt;
      const vy = (b[f + 1]! - a[f + 1]!) / dt;
      const vz = (b[f + 2]! - a[f + 2]!) / dt;
      // w = 2 (q_b - q_a) conj(q_a) / dt (shortest arc).
      q1.set(a[f + 3]!, a[f + 4]!, a[f + 5]!, a[f + 6]!);
      q2.set(b[f + 3]!, b[f + 4]!, b[f + 5]!, b[f + 6]!);
      if (q1.dot(q2) < 0) q2.set(-q2.x, -q2.y, -q2.z, -q2.w);
      const dq = q2.set(q2.x - q1.x, q2.y - q1.y, q2.z - q1.z, q2.w - q1.w).multiply(q1.invert());
      const wx = (2 * dq.x) / dt;
      const wy = (2 * dq.y) / dt;
      const wz = (2 * dq.z) / dt;
      if (this.kinematicsValid) {
        this.driverA[2 * i] = Math.hypot(vx - this.driverV[k]!, vy - this.driverV[k + 1]!, vz - this.driverV[k + 2]!) / dt;
        this.driverA[2 * i + 1] = Math.hypot(wx - this.driverW[k]!, wy - this.driverW[k + 1]!, wz - this.driverW[k + 2]!) / dt;
      } else {
        this.driverA[2 * i] = 0;
        this.driverA[2 * i + 1] = 0;
      }
      this.driverV[k] = vx;
      this.driverV[k + 1] = vy;
      this.driverV[k + 2] = vz;
      this.driverW[k] = wx;
      this.driverW[k + 1] = wy;
      this.driverW[k + 2] = wz;
    }
    this.kinematicsValid = true;
  }

  /**
   * How far (m) the chain's free motion would deviate from riding its anchor rigidly: the anchor's linear and
   * angular acceleration, and (held: since the hold began) its velocity change against the air drag and its turn
   * against gravity, over the chain's slowest joint mode.
   */
  private deviation(c: ChainRec, sinceHold: boolean): number {
    const i = c.anchor;
    let load = this.driverA[2 * i]! + this.driverA[2 * i + 1]! * c.length;
    if (sinceHold) {
      const k = i * 3;
      load += c.drag * Math.hypot(this.driverV[k]! - c.holdV.x, this.driverV[k + 1]! - c.holdV.y, this.driverV[k + 2]! - c.holdV.z);
      const f = i * FRAME_FLOATS;
      q1.set(this.curDriver[f + 3]!, this.curDriver[f + 4]!, this.curDriver[f + 5]!, this.curDriver[f + 6]!);
      load += c.gravity * Math.sin(Math.min(Math.PI / 2, q1.angleTo(c.holdQ)));
    }
    return c.omega2 > 0 ? load / c.omega2 : Infinity;
  }

  private holdChain(c: ChainRec): void {
    const f = c.anchor * FRAME_FLOATS;
    c.holdQ.set(this.curDriver[f + 3]!, this.curDriver[f + 4]!, this.curDriver[f + 5]!, this.curDriver[f + 6]!);
    const k = c.anchor * 3;
    c.holdV.set(this.driverV[k]!, this.driverV[k + 1]!, this.driverV[k + 2]!);
    if (!this.set.hold(this.firstLink + c.link, c.count)) {
      // Touching something that moves: settle again before the next try.
      c.settle = 0;
      this.holdsRefused++;
      return;
    }
    c.held = true;
    c.settle = 0;
    this.held++;
    this.holds++;
  }

  private releaseChain(c: ChainRec): void {
    this.set.release(this.firstLink + c.link, c.count);
    c.held = false;
    c.settle = 0;
    this.held--;
    this.releases++;
  }

  /** Places drivers and links where the bones are now, at rest relative to them. */
  place(): void {
    for (const c of this.chainRecs) if (c.held) this.releaseChain(c);
    this.kinematicsValid = false;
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
    this.prevTime = this.curTime = this.stepTime;
    this.links.forEach((l, i) => {
      for (const buffer of [this.prevLocal, this.curLocal]) buffer.set([l.bone.quaternion.x, l.bone.quaternion.y, l.bone.quaternion.z, l.bone.quaternion.w, 1], i * LOCAL_FLOATS);
    });
    this.sampled = true;
    this.resets++;
  }

  /**
   * Before a world step of dt: drivers move to their pose at the step's end time, interpolated between the last two
   * samples by time (or extrapolated by at most one step past the last one), so their velocities are smooth whatever
   * the phase of the steps against the frames (the world may take 0, 1 or 2 steps in a frame).
   */
  preStep(dt: number): void {
    this.stepTime += dt;
    const span = this.curTime - this.prevTime;
    // Physics and frame time drift apart only through dropped time (a long frame): resynchronise.
    if (Math.abs(this.stepTime - this.curTime) > 2 * dt + span) this.stepTime = this.curTime;
    const u = span > 0 ? Math.min(Math.max((this.stepTime - this.prevTime) / span, 0), 1 + dt / Math.max(span, dt)) : 1;
    const a = this.prevDriver;
    const b = this.curDriver;
    const o = this.stepDriver;
    for (let i = 0; i < this.drivers.length; i++) {
      const f = i * FRAME_FLOATS;
      o[f] = a[f]! + (b[f]! - a[f]!) * u;
      o[f + 1] = a[f + 1]! + (b[f + 1]! - a[f + 1]!) * u;
      o[f + 2] = a[f + 2]! + (b[f + 2]! - a[f + 2]!) * u;
      q1.set(a[f + 3]!, a[f + 4]!, a[f + 5]!, a[f + 6]!);
      q2.set(b[f + 3]!, b[f + 4]!, b[f + 5]!, b[f + 6]!);
      if (u <= 1) q1.slerp(q2, u);
      else {
        // Beyond the last sample: continue its turn, (q_b q_a^-1)^(u - 1) q_b.
        const d = q1.invert().premultiply(q2);
        if (d.w < 0) d.set(-d.x, -d.y, -d.z, -d.w);
        const angle = 2 * Math.acos(Math.min(1, d.w));
        const sn = Math.sqrt(Math.max(0, 1 - d.w * d.w));
        const half = (angle * (u - 1)) / 2;
        const k = sn > 1e-6 ? Math.sin(half) / sn : 0;
        q1.set(d.x * k, d.y * k, d.z * k, Math.cos(half)).multiply(q2).normalize();
      }
      o[f + 3] = q1.x;
      o[f + 4] = q1.y;
      o[f + 5] = q1.z;
      o[f + 6] = q1.w;
    }
    this.set.track(0, this.drivers.length, o, dt);
    if (this.held > 0) this.set.follow();
  }

  /** After a world step: the links' local rotations (one call). */
  postStep(dt: number): void {
    this.prevLocal.set(this.curLocal);
    this.awake = this.links.length ? this.set.readLocal(this.firstLink, this.links.length, this.curLocal) : 0;
    this.stepped++;
    if (!(this.holdTolerance > 0)) return;
    const a = this.prevLocal;
    const b = this.curLocal;
    for (const c of this.chainRecs) {
      if (c.held) {
        // Something touched it: the engine woke it (rd_chains_follow released it).
        if (b[c.link * LOCAL_FLOATS + 4]! > 0) {
          c.held = false;
          c.settle = 0;
          this.held--;
          this.releases++;
        }
        continue;
      }
      // Settled: every joint turning slower than HOLD_SPEED relative to its parent, the anchor gentle.
      let still = this.kinematicsValid && this.deviation(c, false) < 0.5 * this.holdTolerance;
      for (let i = c.link; still && i < c.link + c.count; i++) {
        const o = i * LOCAL_FLOATS;
        const dot = Math.abs(a[o]! * b[o]! + a[o + 1]! * b[o + 1]! + a[o + 2]! * b[o + 2]! + a[o + 3]! * b[o + 3]!);
        if (2 * Math.acos(Math.min(1, dot)) > HOLD_SPEED * dt) still = false;
      }
      c.settle = still ? c.settle + dt : 0;
      if (c.settle >= HOLD_AFTER_S) this.holdChain(c);
    }
  }

  /** Writes the bones' local rotations (and local matrices), interpolated at alpha (0..1) between the last two steps. */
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
      const bone = this.links[i]!.bone;
      bone.quaternion.set(x * inv, y * inv, z * inv, w * inv);
      // Spring-bone solvers (three-vrm) switch matrixAutoUpdate off on their bones and compose the matrix themselves.
      bone.updateMatrix();
    }
  }

  /**
   * Stretch, relative speed, penetration (against the rig's colliders and `world`'s shapes the links collide
   * with) and deviation from the current world state (diagnostics; allocates).
   */
  metrics(world: ChainMetricsWorld = {}): ChainMetrics {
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
    let finite = true;
    let penetrationAny = 0;
    const worst = { stretch: "", relSpeed: "", penetration: "", shape: "" };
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
      if (gap > stretchMax) worst.stretch = l.bone.name;
      stretchMax = Math.max(stretchMax, gap);
      stretchSum += gap;
      const rel = Math.hypot(ls[10]! - ps[10]!, ls[11]! - ps[11]!, ls[12]! - ps[12]!);
      if (rel > relMax) worst.relSpeed = l.bone.name;
      relMax = Math.max(relMax, rel);
      relSum += rel;
      deviation = Math.max(deviation, q1.copy(pq).invert().multiply(lq).angleTo(l.restLocal));
      const a = l.c1.clone().applyQuaternion(lq).add(lp);
      const b = l.c2.clone().applyQuaternion(lq).add(lp);
      const mid = a.clone().add(b).multiplyScalar(0.5);
      const hit = (r: number, ca: THREE.Vector3, cb: THREE.Vector3, shape: string) => {
        penetrationAny = Math.max(penetrationAny, r + l.radius - segmentDistance(a, b, ca, cb));
        const depth = r + l.radius - segmentDistance(mid, b, ca, cb);
        if (depth <= penetration) return;
        penetration = depth;
        worst.penetration = l.bone.name;
        worst.shape = shape;
      };
      caps.forEach((cap, ci) => {
        if (cap && (cap.category & l.mask) !== 0) hit(cap.r, cap.a, cap.b, `collider ${ci}`);
      });
      for (const cap of world.capsules ?? []) {
        if ((cap.category & l.mask) === 0 || (cap.body !== undefined && l.ignore.includes(cap.body))) continue;
        hit(cap.radius, cap.a, cap.b, `body ${cap.body ?? "?"}`);
      }
      if (world.floorY !== undefined) {
        penetrationAny = Math.max(penetrationAny, world.floorY - (Math.min(a.y, b.y) - l.radius));
        const depth = world.floorY - (Math.min(mid.y, b.y) - l.radius);
        if (depth > penetration) {
          penetration = depth;
          worst.penetration = l.bone.name;
          worst.shape = "floor";
        }
      }
      for (let k = 0; k < BODY_STATE_FLOATS; k++) if (!Number.isFinite(ls[k]!)) finite = false;
    });
    return {
      links: n,
      awake: this.awake,
      stretchMax,
      stretchMean: n ? stretchSum / n : 0,
      relSpeedMax: relMax,
      relSpeedMean: n ? relSum / n : 0,
      penetrationMax: Math.max(0, penetration),
      penetrationAnyMax: Math.max(0, penetrationAny),
      deviationMax: deviation,
      finite,
      worst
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
