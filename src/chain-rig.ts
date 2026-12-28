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
 * relative to its parent body is the bone's local rotation. The write-back is one quaternion per bone: the
 * swing from its rest rotation that points it along its link (the link's roll about its own axis is not
 * drawn, see write()). Joint frames have z along the bone (cone axis) and coincide in the rest pose: the
 * spring target is the identity.
 *
 * Per frame: sample(dt) reads the driver bones once (timestamped); for each fixed step, preStep(dt, end) moves the
 * drivers to their pose at the step's time (interpolated between samples), the world steps, postStep(dt) reads
 * all local rotations in one call; write(alpha) sets the bones, interpolated between the last two steps. No
 * per-frame allocation.
 */
import * as THREE from "three";
import { BODY_STATE_FLOATS, FRAME_FLOATS, type PhysicsWorld } from "./engine.js";
import { ChainSet, DRIVE_TUNE_FLOATS, LOCAL_FLOATS } from "./chains.js";
import { segmentDistance } from "./humanoid-ragdoll.js";

export const CHAIN_GRAVITY = 9.81;
/**
 * Box3D's joints are soft constraints normalised to the two bodies they join, so a light link cannot hold a much
 * heavier child (a 3 mm helper bone above a 10 g skirt panel stretched its joints by 10 cm and spun the panel).
 * A link's mass and inertia are floored at its child's divided by this ratio (only such light links change).
 */
export const CHAIN_MASS_RATIO = 4;
/**
 * A link's axial inertia is at least this share of its transverse inertia. A thin capsule spins about its own axis
 * at almost no cost (a 77 cm strand: 0.2%), and its twist rattled at 100-200 rad/s inside the twist limit; strand
 * cards and skirt panels have width (a card a quarter as wide as long: 6%; a square panel: 100%).
 */
export const CHAIN_AXIAL_INERTIA = 0.25;
/**
 * A joint whose link has come this far (m) off its anchor has failed: under accelerations beyond what the solver resolves
 * at the world's substeps (a fling at 20 g, millimetre links) a chain of short stiff links can run away into a spin
 * that never settles (joints 0.1-0.4 m apart, 1000+ rad/s). Such a chain is placed back in the shape its bones are
 * drawn in, hung from its anchor and moving rigidly with it (ChainRig.recoveries counts it). Loads the solver does resolve stretch a joint 30 mm at most.
 */
export const CHAIN_BREAK_DISTANCE = 0.05;
/** Largest spring-target turn (rad) against the rest sag (applyFeel). */
export const CHAIN_SAG_COMPENSATION = 0.6;
/** Joint springs are sized to need at most this share of the rig's maxHertz (inertia floors, see addChain). */
export const CHAIN_DRIVE_HEADROOM = 0.8;
/** Drivers continue their last sampled motion at most this long (s) before or after the samples (a long frame). */
export const CHAIN_MAX_EXTRAPOLATION = 0.1;
/**
 * Largest air drag (1/s) of a link, at any damping feel. Drag pushes a link as a headwind at the pace of whatever carries
 * it: at a walk (1.3 m/s) and from about 90 1/s on it outweighed the springs of links of a few centimetres that point into
 * it, and they flipped from one joint limit to the other at every step.
 */
const CHAIN_MAX_DRAG = 60;
/** A link with less room than this (m) beside a collider as built passes through it (ChainRig.roomAsBuilt). */
const CHAIN_LEAST_ROOM = 0.001;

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
  /** No friction where this link or one below it lies in a collider as built: held back by it, it kept that one pressed deep in (a stiff lock on her back). */
  slips?: boolean;
  category: number;
  mask: number;
  /** Bodies of the world's own table this link must not collide with (filter joints), or none. */
  ignore?: readonly number[];
  /** Colliders of the rig (indices into its `colliders`) this link must not collide with (filter joints), or none. */
  ignoreColliders?: readonly number[];
}

export interface ChainDef {
  /**
   * The bone the chain hangs from (animated). When it hangs (through bones the rig does not simulate) from a link
   * of another chain of the rig (a VRM 0.x branch: two chains on a bone below a strand's link), the chain is jointed
   * to that link: the tree is one body system, the link carries the branches' weight and inertia.
   */
  parent: THREE.Object3D;
  /**
   * Link bones, root first; each is the parent of the next, directly or through static nodes that are not bones
   * (an exported rig's basis nodes holding the lower bone's rest offset and rotation).
   */
  bones: readonly THREE.Object3D[];
  /** Rest local rotation per bone (the spring target; relative to its own parent node). */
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
  /**
   * Links meet it with the world's soft contact tuning (WorldOptions.softContact) instead of the regular contact. For a
   * part that moves among cloth (an arm, a hand): the regular contact threw a panel's stiff joints about as it came in.
   */
  soft?: boolean;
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
   * Largest speed of a link's tail relative to its parent body from that relative rotation (m/s; the rotation about
   * axes across the link): what the drawn bone shows (a millimetre helper spinning fast moves nothing visible; a long
   * strand at the same rate does).
   */
  tailSpeedMax: number;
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
  worst: { stretch: string; relSpeed: string; tailSpeed: string; penetration: string; shape: string };
}

/** World shapes metrics() checks links against (capsules with their category and world-table body, a floor). */
export interface ChainMetricsWorld {
  capsules?: ReadonlyArray<{ a: THREE.Vector3; b: THREE.Vector3; radius: number; category: number; body?: number }>;
  floorY?: number;
}

interface LinkRec {
  bone: THREE.Object3D;
  /** Rest rotation relative to the parent body (the bone's rest local rotation behind any static nodes). */
  restLocal: THREE.Quaternion;
  /** Rotation of the static nodes between the parent body's bone and this bone, and its inverse, or null (a direct child). */
  via: THREE.Quaternion | null;
  viaInverse: THREE.Quaternion | null;
  /** Body index in the set, and the parent's; the parent's index in the rig's links (-1: the chain's parent). */
  body: number;
  parent: number;
  parentLink: number;
  /** The chain's first link (its parent is a driver, or a link of the chain it branches off). */
  chainStart: boolean;
  /** What it carries of the chains branching off it (its frame). */
  loads: readonly PointLoad[];
  /** Unit bone axis (this body). */
  axis: THREE.Vector3;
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
  /** Joint frame A in the parent body (the rest relation and the cone axis), and frame B's rotation in the bone. */
  frameA: THREE.Quaternion;
  align: THREE.Quaternion;
  /** The spring target's turn off the rest pose (joint frame A; identity: the styled rest). */
  restOffset: THREE.Quaternion;
  /** Gravity's torque on the joint's subtree at rest under true gravity as she stood at build (N m, joint frame A). */
  gravityTorque: THREE.Vector3;
  /** Stiffness parts (N m/rad): from the frequency, and from the sag limit; and the own gravity scale. */
  kFrequency: number;
  kSag: number;
  gravityScale: number;
}

interface DriverRec {
  bone: THREE.Object3D;
  c1: THREE.Vector3 | null;
  c2: THREE.Vector3 | null;
  radius: number;
  category: number;
  soft: boolean;
}

const v1 = new THREE.Vector3();
const v2 = new THREE.Vector3();
const v3 = new THREE.Vector3();
const q1 = new THREE.Quaternion();
const q2 = new THREE.Quaternion();
const q3 = new THREE.Quaternion();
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

/** A link's rest geometry and mass properties, as the drives see them (body-local, metres). */
interface DriveSegment {
  anchor: THREE.Vector3;
  restLocal: THREE.Quaternion;
  c1: THREE.Vector3;
  c2: THREE.Vector3;
  mass: number;
  inertia: number;
  length: number;
  /** What the link carries besides the rest of its chain (the links of chains branching off it), in its frame. */
  loads?: readonly PointLoad[];
}

/** A mass (kg) with its centre (m) and its inertia about the centre (kg m^2). */
interface PointLoad {
  mass: number;
  centre: THREE.Vector3;
  inertia: number;
}

/**
 * Per joint of one chain: stiffness from the frequency and from the sag limit (N m/rad), and the inertia of everything
 * it carries about it, from the rest geometry (subtree mass, its centre's distance from the joint, its inertia).
 */
function chainStiffness(
  segs: readonly DriveSegment[],
  params: readonly ChainLinkParams[],
  gravity: THREE.Vector3 | null = null
): Array<{ kFrequency: number; kSag: number; inertiaSub: number; torque: THREE.Vector3 }> {
  const n = segs.length;
  // Rest geometry in the parent's frame (m): joint positions and link centres; and the frame of each joint's parent body.
  const joints: THREE.Vector3[] = [];
  const centres: THREE.Vector3[] = [];
  const above: THREE.Quaternion[] = [];
  // Every mass each link carries along: its own, then its loads (in the chain parent's frame).
  const masses: PointLoad[][] = [];
  const rot = new THREE.Quaternion();
  const pos = new THREE.Vector3();
  for (let j = 0; j < n; j++) {
    const r = segs[j]!;
    pos.add(v1.copy(r.anchor).applyQuaternion(rot));
    above.push(rot.clone());
    rot.multiply(r.restLocal);
    joints.push(pos.clone());
    centres.push(v2.copy(r.c1).add(r.c2).multiplyScalar(0.5).applyQuaternion(rot).add(pos).clone());
    masses.push([{ mass: r.mass, centre: centres[j]!, inertia: r.inertia }, ...(r.loads ?? []).map((l) => ({ mass: l.mass, centre: l.centre.clone().applyQuaternion(rot).add(pos), inertia: l.inertia }))]);
  }
  const out = [];
  for (let j = 0; j < n; j++) {
    let M = 0;
    const com = new THREE.Vector3();
    for (let i = j; i < n; i++) for (const m of masses[i]!) {
      M += m.mass;
      com.addScaledVector(m.centre, m.mass);
    }
    com.multiplyScalar(1 / M);
    let I = 0;
    for (let i = j; i < n; i++) for (const m of masses[i]!) I += m.inertia + m.mass * m.centre.distanceToSquared(joints[j]!);
    const own = segs[j]!.inertia + segs[j]!.mass * centres[j]!.distanceToSquared(joints[j]!);
    const p = params[j]!;
    const lever = Math.max(com.distanceTo(joints[j]!), 0.25 * segs[j]!.length);
    const kFrequency = p.frequency > 0 ? (2 * Math.PI * p.frequency) ** 2 * own ** (1 - p.loadShare) * I ** p.loadShare : 0;
    const kSag = p.sag > 0 ? (M * CHAIN_GRAVITY * lever) / p.sag : 0;
    // Gravity's torque on everything the joint carries, about it, in its parent body's frame.
    const torque = new THREE.Vector3();
    if (gravity) {
      for (let i = j; i < n; i++) for (const m of masses[i]!) torque.add(v1.copy(m.centre).sub(joints[j]!).cross(gravity).multiplyScalar(m.mass));
      torque.applyQuaternion(q3.copy(above[j]!).invert());
    }
    out.push({ kFrequency, kSag, inertiaSub: I, torque });
  }
  return out;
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
  /** Chains in build order (a branch after the chain it hangs from): first link, and the bone of the body it hangs from. */
  private readonly built: Array<{ def: ChainDef; first: number; frame: THREE.Object3D }> = [];
  private readonly drivers: DriverRec[] = [];
  private readonly firstLink: number;
  /** Driver index of the first collider, and the collider count. */
  private readonly firstCollider: number;
  private readonly colliderCount: number;
  private readonly prevDriver: Float32Array;
  private readonly curDriver: Float32Array;
  private readonly stepDriver: Float32Array;
  private readonly nextDriver: Float32Array;
  /** Times (s, rig clock) of the last two samples. */
  private prevTime = 0;
  private curTime = 0;
  private readonly prevLocal: Float32Array;
  private readonly curLocal: Float32Array;
  /** Per link (x y z w): its physical and its drawn rotation relative to the chain's parent (write scratch). */
  private readonly physRel: Float64Array;
  private readonly drawnRel: Float64Array;
  private readonly drives: Float32Array;
  private readonly states: Float32Array;
  private readonly teleport: number;
  private feelNow: ChainFeel;
  private readonly maxHertz: number;
  private readonly maxZeta: number;
  private sampled = false;
  /**
   * Where the rig's bodies stand in the world relative to the bones they follow (m; zero: on them). A figure drawn
   * where her physics should not be (kept at her place on a view that took her under the world's floor) is simulated
   * this far from where she is drawn: sample() and place() read the bones that far off, and write() gives back
   * rotations only, so nothing drawn moves. Changed together with a carry() of the bodies by the same translation.
   */
  readonly shift = new THREE.Vector3();
  awake = 0;
  /** Placements (build and teleports). */
  resets = 0;
  /** Chains placed back on their bones after a joint failed (CHAIN_BREAK_DISTANCE). */
  recoveries = 0;
  private readonly linkRead: Float32Array;
  /** Links placed back this step (recoverBroken). */
  private readonly movedLinks: Uint8Array;
  private readonly driverRead: Float32Array;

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
    // The world matrices everything below reads, each object once (parents first): updating each with its parents
    // per read was most of a large rig's construction.
    refreshWorld([...chains.flatMap((c) => [c.parent, ...c.bones]), ...colliders.map((c) => c.bone)]);
    // A chain whose parent bone hangs from a link of another chain (through bones the rig does not simulate) is jointed
    // to that link; the others hang from drivers. Built parents first.
    const linkAt = new Map<THREE.Object3D, readonly [number, number]>();
    chains.forEach((c, ci) => c.bones.forEach((b, j) => linkAt.set(b, [ci, j])));
    const anchorLink = chains.map((c) => {
      for (let node: THREE.Object3D | null = c.parent; node; node = node.parent) {
        const at = linkAt.get(node);
        if (at) return at;
      }
      return null;
    });
    const order: number[] = [];
    const placed = new Set<number>();
    const visit = (ci: number): void => {
      if (placed.has(ci)) return;
      placed.add(ci);
      const at = anchorLink[ci];
      if (at) visit(at[0]);
      order.push(ci);
    };
    chains.forEach((_, ci) => visit(ci));
    // Drivers: one anchor per distinct chain parent (chains not jointed to a link), then the colliders.
    const anchorOf = new Map<THREE.Object3D, number>();
    for (const [ci, chain] of chains.entries()) {
      if (!anchorLink[ci] && !anchorOf.has(chain.parent)) {
        anchorOf.set(chain.parent, this.drivers.length);
        this.drivers.push({ bone: chain.parent, c1: null, c2: null, radius: 0, category: 0, soft: false });
      }
    }
    this.firstCollider = this.drivers.length;
    this.colliderCount = colliders.length;
    for (const c of colliders) this.drivers.push({ bone: c.bone, c1: c.c1, c2: c.c2, radius: c.radius, category: c.category, soft: c.soft ?? false });
    const linkCount = chains.reduce((n, c) => n + c.bones.length, 0);
    const ignores = chains.reduce((n, c) => n + c.links.reduce((m, l) => m + (l.ignore?.length ?? 0) + (l.ignoreColliders?.length ?? 0), 0), 0);
    const anchorBone = (ci: number) => {
      const at = anchorLink[ci];
      return at ? chains[at[0]]!.bones[at[1]]! : chains[ci]!.parent;
    };
    const geos = chains.map((c, ci) => this.chainGeometry(c, anchorBone(ci), anchorLink[ci] !== null));
    const passed = geos.reduce((n, g) => n + g.reduce((m, l) => m + l.passes.length, 0), 0);
    this.set = new ChainSet(world, this.drivers.length + linkCount, pairs.length + ignores + passed);
    const frame = new Float32Array(FRAME_FLOATS);
    try {
      this.drivers.forEach((d, i) => {
        writeFrame(d.bone, frame, 0);
        const s = worldScale(d.bone);
        const col = i >= anchorOf.size ? colliders[i - anchorOf.size]! : null;
        const capsule = d.c1 && d.c2 ? { c1: [d.c1.x * s, d.c1.y * s, d.c1.z * s], c2: [d.c2.x * s, d.c2.y * s, d.c2.z * s], radius: d.radius } : null;
        this.set.addDriver(frame, capsule, { category: col?.category ?? 0, mask: col?.mask ?? 0 }, col?.friction ?? 0.4, d.soft);
      });
      this.firstLink = this.drivers.length;
      const loads = this.floorAndLoad(chains, geos, anchorLink, order);
      const first = new Array<number>(chains.length).fill(-1);
      for (const ci of order) {
        const at = anchorLink[ci];
        const parentLink = at ? first[at[0]]! + at[1] : -1;
        first[ci] = this.links.length;
        this.addChain(geos[ci]!, loads[ci]!, parentLink >= 0 ? this.firstLink + parentLink : anchorOf.get(chains[ci]!.parent)!, parentLink, frame);
        this.built.push({ def: chains[ci]!, first: first[ci], frame: anchorBone(ci) });
      }
      this.drives = new Float32Array(this.links.length * DRIVE_TUNE_FLOATS);
      this.computeDrives();
      for (const p of pairs) this.addPair(p, chains, first);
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
    this.physRel = new Float64Array(n * 4);
    this.drawnRel = new Float64Array(n * 4);
    this.states = new Float32Array(Math.max(n, this.drivers.length) * BODY_STATE_FLOATS);
    this.linkRead = new Float32Array(n * BODY_STATE_FLOATS);
    this.movedLinks = new Uint8Array(n);
    this.driverRead = new Float32Array(this.drivers.length * BODY_STATE_FLOATS);
    // Before the first step, the shown pose (the bones as they were at build).
    this.links.forEach((l, i) => this.setShown(l, i));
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

  /**
   * A chain's rest geometry and its capsules' own mass, relative to the bone of the body it hangs from: its parent
   * (a driver), or the link of the chain it branches off (`branch`), through the bones in between (held as drawn).
   */
  private chainGeometry(chain: ChainDef, anchorBone: THREE.Object3D, branch: boolean) {
    const n = chain.bones.length;
    if (chain.restLocal.length !== n || chain.links.length !== n) throw new Error("chain rig: bones, rest rotations and link params differ in length");
    const geo = [];
    let parentScale = worldScale(anchorBone);
    for (let j = 0; j < n; j++) {
      const bone = chain.bones[j]!;
      const p = chain.links[j]!;
      const above = j === 0 ? anchorBone : chain.bones[j - 1]!;
      for (let node = bone.parent; node !== above; node = node.parent) {
        if (!node || ((node as THREE.Bone).isBone && !(j === 0 && branch))) throw new Error(`chain rig: ${bone.name} is not linked below the previous chain bone`);
      }
      const s = worldScale(bone);
      // Offsets from world matrices (scale stripped, metres): the same as the local position for a direct child, and
      // through the static nodes otherwise.
      const tail = j + 1 < n ? relativeFrame(bone, chain.bones[j + 1]!).position : chain.tail.clone().multiplyScalar(s);
      const length = tail.length();
      if (!(length > 1e-4) || !(p.radius > 0)) throw new Error(`chain rig: ${bone.name} has no length or radius`);
      const dir = tail.clone().normalize();
      const radius = Math.min(p.radius, 0.5 * length);
      const c1 = dir.clone().multiplyScalar(radius);
      const c2 = dir.clone().multiplyScalar(Math.max(radius, length - radius));
      const own = capsuleMass(c1.distanceTo(c2), radius, p.density);
      const rel = relativeFrame(above, bone);
      const via = bone.parent === above ? null : rel.quaternion.clone().multiply(bone.quaternion.clone().invert());
      const restLocal = via ? via.clone().multiply(chain.restLocal[j]!) : chain.restLocal[j]!.clone();
      geo.push({ bone, p, s, length, dir, ...this.roomAsBuilt(bone, p, c1, c2, radius), c1, c2, anchorPos: bone.parent === above ? bone.position.clone().multiplyScalar(parentScale) : rel.position, via, restLocal, mass: own.mass, inertia: own.inertia });
      parentScale = s;
    }
    return geo;
  }

  /**
   * How thick a link is to the rig's colliders: `radius`, or as much of it as its place as built leaves room for beside
   * those it meets there (a panel lying on a thigh, a lock on a shoulder: part of the styled shape, which a contact at
   * its full radius pushed centimetres away). Colliders that leave it no room it passes through (`passes`).
   */
  private roomAsBuilt(bone: THREE.Object3D, p: ChainLinkParams, c1: THREE.Vector3, c2: THREE.Vector3, radius: number): { radius: number; passes: number[] } {
    const passes: number[] = [];
    bone.matrixWorld.decompose(v3, q2, s1);
    const la = c1.clone().applyQuaternion(q2).add(v3), lb = c2.clone().applyQuaternion(q2).add(v3);
    for (let k = 0; k < this.colliderCount; k++) {
      const d = this.drivers[this.firstCollider + k]!;
      if (!d.c1 || !d.c2 || d.soft || (d.category & p.mask) === 0 || p.ignoreColliders?.includes(k)) continue;
      const sc = worldScale(d.bone);
      d.bone.matrixWorld.decompose(v3, q3, s1);
      const room = segmentDistance(la, lb, v1.copy(d.c1).multiplyScalar(sc).applyQuaternion(q3).add(v3), v2.copy(d.c2).multiplyScalar(sc).applyQuaternion(q3).add(v3)) - d.radius;
      if (room < CHAIN_LEAST_ROOM) passes.push(k);
      else radius = Math.min(radius, room);
    }
    return { radius, passes };
  }

  /**
   * Mass and inertia floors over the whole tree of chains (a branch's root counts as a child of the link it hangs
   * from), and per link the loads it carries from the chains branching off it. `order`: parents first.
   */
  private floorAndLoad(chains: readonly ChainDef[], geos: Array<ReturnType<ChainRig["chainGeometry"]>>, anchorLink: ReadonlyArray<readonly [number, number] | null>, order: readonly number[]): PointLoad[][][] {
    const childrenFirst = [...order].reverse();
    // A link's mass and inertia are floored at its child's / CHAIN_MASS_RATIO (children first: a branch floors its link).
    // A link carrying branches gets that share of all of them together, as seen at their anchors (its own inertia about
    // its centre then holds the branch roots, anchored off its capsule: five strands on a 45 mm link, 12 cm out, tore
    // its joints apart with the plain ratio).
    const branchFloor = geos.map((g) => g.map(() => ({ mass: 0, inertia: 0 })));
    for (const ci of childrenFirst) {
      const geo = geos[ci]!;
      geo.forEach((g, j) => {
        g.mass = Math.max(g.mass, branchFloor[ci]![j]!.mass);
        g.inertia = Math.max(g.inertia, branchFloor[ci]![j]!.inertia);
      });
      for (let j = geo.length - 2; j >= 0; j--) {
        geo[j]!.mass = Math.max(geo[j]!.mass, geo[j + 1]!.mass / CHAIN_MASS_RATIO);
        geo[j]!.inertia = Math.max(geo[j]!.inertia, geo[j + 1]!.inertia / CHAIN_MASS_RATIO);
      }
      const at = anchorLink[ci];
      if (at) {
        const up = geos[at[0]]![at[1]]!;
        const floor = branchFloor[at[0]]![at[1]]!;
        const lever2 = geo[0]!.anchorPos.distanceToSquared(v1.copy(up.c1).add(up.c2).multiplyScalar(0.5));
        floor.mass += geo[0]!.mass / CHAIN_MASS_RATIO;
        floor.inertia += (geo[0]!.inertia + geo[0]!.mass * lever2) / CHAIN_MASS_RATIO;
      }
    }
    // Loads: every link of a branch (and what it carries), in the frame of the link it hangs from.
    const loadsNow = (): PointLoad[][][] => {
      const loads: PointLoad[][][] = geos.map((g) => g.map(() => []));
      for (const ci of childrenFirst) {
        const at = anchorLink[ci];
        if (!at) continue;
        const rot = new THREE.Quaternion();
        const pos = new THREE.Vector3();
        geos[ci]!.forEach((g, j) => {
          pos.add(v1.copy(g.anchorPos).applyQuaternion(rot));
          rot.multiply(g.restLocal);
          const centre = g.c1.clone().add(g.c2).multiplyScalar(0.5).applyQuaternion(rot).add(pos);
          loads[at[0]]![at[1]]!.push({ mass: g.mass, centre, inertia: g.inertia });
          for (const l of loads[ci]![j]!) loads[at[0]]![at[1]]!.push({ mass: l.mass, centre: l.centre.clone().applyQuaternion(rot).add(pos), inertia: l.inertia });
        });
      }
      return loads;
    };
    // A joint's spring acts on the rotational mass of the two links it joins (their own inertias), capped at maxHertz.
    // A millimetre mount carrying a heavy part (a 14 mm root under a bat wing: its own inertia 1/20000 of the wing's
    // about the joint) needs a spring far above the cap to hold the part, so the capped spring let it hang 20-30 deg.
    // Both links of such a joint get the inertia the spring needs at CHAIN_DRIVE_HEADROOM of the cap: a tiny share of
    // what the joint carries, so the swing itself barely changes. Two passes (the carried inertia includes the floors).
    if (Number.isFinite(this.maxHertz)) {
      const omega2 = (2 * Math.PI * this.maxHertz * CHAIN_DRIVE_HEADROOM) ** 2;
      for (let pass = 0; pass < 2; pass++) {
        const loads = loadsNow();
        for (const ci of order) {
          const geo = geos[ci]!;
          const at = anchorLink[ci];
          const k = chainStiffness(geo.map((g, j) => ({ anchor: g.anchorPos, restLocal: g.restLocal, c1: g.c1, c2: g.c2, mass: g.mass, inertia: g.inertia, length: g.length, loads: loads[ci]![j]! })), chains[ci]!.links);
          for (let j = 0; j < geo.length; j++) {
            // rotMass = 1 / (1 / I_j + 1 / I_parent) >= k / omega^2 when both are >= 2 k / omega^2 (a root's parent is
            // kinematic, unless the chain branches off a link).
            const need = (j === 0 && !at ? 1 : 2) * Math.max(k[j]!.kFrequency, k[j]!.kSag) / omega2;
            geo[j]!.inertia = Math.max(geo[j]!.inertia, need);
            const up = j > 0 ? geo[j - 1]! : at ? geos[at[0]]![at[1]]! : null;
            if (up) up.inertia = Math.max(up.inertia, need);
          }
        }
      }
    }
    return loadsNow();
  }

  /** Creates a chain's links (geometry and floors from chainGeometry / floorAndLoad), hung from body `anchor`. */
  private addChain(geo: ReturnType<ChainRig["chainGeometry"]>, loads: PointLoad[][], anchor: number, anchorLink: number, frame: Float32Array): void {
    const n = geo.length;
    let parentBody = anchor;
    for (let j = 0; j < n; j++) {
      const { bone, p, length, dir, radius, passes, c1, c2, anchorPos, via, restLocal, mass, inertia } = geo[j]!;
      const own = capsuleMass(c1.distanceTo(c2), radius, p.density);
      const align = new THREE.Quaternion().setFromUnitVectors(Z, dir);
      const frameA = new THREE.Quaternion().copy(restLocal).multiply(align);
      writeFrame(bone, frame, 0);
      const force = p.acceleration ? [p.acceleration[0] * mass, p.acceleration[1] * mass, p.acceleration[2] * mass] : null;
      const body = this.set.addLink({
        parent: parentBody,
        frame,
        c1: c1.toArray(),
        c2: c2.toArray(),
        radius,
        density: p.density,
        friction: p.slips && geo.slice(j).some((below) => below.passes.length > 0) ? 0 : p.friction,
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
        // Island sleep stays off: anchors that move every frame wake jointed islands anyway.
        sleepThreshold: 0,
        massScale: mass / own.mass,
        inertiaScale: inertia / own.inertia,
        axialInertia: CHAIN_AXIAL_INERTIA,
        category: p.category,
        mask: p.mask
      });
      this.links.push({
        bone,
        restLocal,
        via,
        viaInverse: via ? via.clone().invert() : null,
        body,
        parent: parentBody,
        parentLink: j > 0 ? this.links.length - 1 : anchorLink,
        chainStart: j === 0,
        loads: loads[j]!,
        axis: dir.clone(),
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
        gravityTorque: new THREE.Vector3(),
        frameA,
        align,
        restOffset: new THREE.Quaternion(),
        gravityScale: p.gravityScale
      });
      for (const other of p.ignore ?? []) this.set.ignore(body, other);
      for (const collider of p.ignoreColliders ?? []) {
        if (!(collider >= 0 && collider < this.colliderCount)) throw new Error(`chain rig: ${bone.name} ignores collider ${collider} of ${this.colliderCount}`);
        this.set.ignoreOwn(body, this.firstCollider + collider);
      }
      for (const collider of passes) this.set.ignoreOwn(body, this.firstCollider + collider, true);
      parentBody = body;
    }
  }

  /**
   * Stiffness k = M_sub g r_sub / sag or (2 pi f)^2 I_sub, and damping c = 2 zeta sqrt(k I_sub) per joint, from
   * the rest geometry (subtree mass M_sub, its centre's distance r_sub from the joint, its inertia I_sub about
   * the joint).
   */
  private computeDrives(): void {
    for (const { def: chain, first, frame } of this.built) {
      const n = chain.bones.length;
      const recs = this.links.slice(first, first + n);
      // True gravity in the frame of the body the chain hangs from, as she stands now (at build).
      frame.matrixWorld.decompose(v3, q2, s1);
      const gravity = new THREE.Vector3(0, -CHAIN_GRAVITY, 0).applyQuaternion(q2.normalize().invert());
      const k = chainStiffness(
        recs.map((r) => ({ anchor: r.anchor, restLocal: r.restLocal, c1: r.c1, c2: r.c2, mass: r.mass, inertia: r.inertia, length: r.tail.length(), loads: r.loads })),
        chain.links,
        gravity
      );
      recs.forEach((r, j) => {
        const p = chain.links[j]!;
        r.kFrequency = k[j]!.kFrequency;
        r.kSag = k[j]!.kSag;
        r.drag = p.drag;
        r.angularDrag = p.angularDrag;
        r.inertiaSub = k[j]!.inertiaSub;
        r.gravityTorque.copy(k[j]!.torque).applyQuaternion(q1.copy(r.frameA).invert());
        r.zeta = p.zeta;
        r.rotMass = 1 / (1 / r.inertia + (r.parentLink >= 0 ? 1 / this.links[r.parentLink]!.inertia : 0));
      });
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
      this.drives[d + 2] = Math.min(CHAIN_MAX_DRAG, l.drag * damping);
      this.drives[d + 3] = l.angularDrag * damping;
      const g = l.gravityScale + gravity * (1 - l.gravityScale);
      this.drives[d + 4] = g;
      // Spring target: the rest relation turned against the sag gravity gives it at rest as she stood at build, so the
      // chain rests in its styled shape (as the classic springs hold it) and gravity acts on its motion and when she
      // leans or lies down (the target stays in the parent's frame). Capped at CHAIN_SAG_COMPENSATION.
      v1.copy(l.gravityTorque).multiplyScalar(k > 0 ? -g / k : 0);
      const angle = Math.min(v1.length(), CHAIN_SAG_COMPENSATION);
      if (angle > 1e-9) q1.setFromAxisAngle(v1.normalize(), angle);
      else q1.identity();
      q1.multiply(l.restOffset);
      this.drives[d + 5] = q1.x;
      this.drives[d + 6] = q1.y;
      this.drives[d + 7] = q1.z;
      this.drives[d + 8] = q1.w;
      l.restOffset.toArray(this.drives, d + 9);
    });
    if (this.links.length) this.set.tune(this.firstLink, this.links.length, this.drives);
  }

  /**
   * Turns links' spring targets off their styled rest (a styled pose that lies inside the body): `offsetOf(bone)` gives
   * the turn in the bone's rest frame (applied to the rest direction), null for none, undefined to keep it. Only the
   * target moves (no joint limit): the link swings there on its spring. Callers move offsets gradually.
   */
  setRestOffsets(offsetOf: (bone: THREE.Object3D) => THREE.Quaternion | null | undefined): void {
    for (const l of this.links) {
      const offset = offsetOf(l.bone);
      if (offset === undefined) continue;
      if (offset === null) {
        l.restOffset.identity();
        continue;
      }
      if (!(Math.abs(offset.lengthSq() - 1) < 1e-3)) throw new Error(`chain rig: invalid rest offset for ${l.bone.name}`);
      // In joint frame A (rest local x align): align^-1 offset align.
      l.restOffset.copy(l.align).invert().multiply(offset).multiply(l.align).normalize();
    }
    this.applyFeel();
  }

  /** Live feel multipliers (owner-tunable): stiffness and damping scale every joint's drive. */
  setFeel(feel: ChainFeel): void {
    if (!(feel.stiffness >= 0) || !(feel.damping >= 0) || !(feel.gravity >= 0 && feel.gravity <= 1)) throw new Error(`chain rig: invalid feel ${JSON.stringify(feel)}`);
    this.feelNow = { ...feel };
    this.applyFeel();
  }

  /** Engine drives per link (hertz, damping ratio), for diagnostics. */
  driveTable(): Array<{ bone: string; hertz: number; dampingRatio: number; k: number; mass: number }> {
    return this.links.map((l, i) => ({ bone: l.bone.name, hertz: this.drives[DRIVE_TUNE_FLOATS * i]!, dampingRatio: this.drives[DRIVE_TUNE_FLOATS * i + 1]!, k: ChainRig.stiffness(l, this.feelNow.gravity) * this.feelNow.stiffness, mass: l.mass }));
  }

  private addPair(p: ChainPairDef, chains: readonly ChainDef[], first: readonly number[]): void {
    const linkIndex = ([c, j]: readonly [number, number]) => {
      if (c >= chains.length || j >= chains[c]!.bones.length) throw new Error("chain rig: pair end out of range");
      return first[c]! + j;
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
   * Frame start: reads the driver bones (world matrices must be current for them), timestamped `dt` (s) after the
   * previous sample. A driver jump beyond the teleport distance (or the first sample) places every chain rigidly
   * where the bones are.
   */
  sample(dt = 0): void {
    const next = this.nextDriver;
    for (let i = 0; i < this.drivers.length; i++) this.readFrame(this.drivers[i]!.bone, next, i * FRAME_FLOATS);
    if (!this.sampled) {
      this.curDriver.set(next);
      this.prevDriver.set(next);
      this.prevTime = this.curTime;
      this.sampled = true;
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
  }

  /** A bone's world frame as the rig simulates it: `shift` from where it is drawn. */
  private readFrame(bone: THREE.Object3D, out: Float32Array, at: number): void {
    writeFrame(bone, out, at);
    out[at] = out[at]! + this.shift.x;
    out[at + 1] = out[at + 1]! + this.shift.y;
    out[at + 2] = out[at + 2]! + this.shift.z;
  }

  /** Both interpolation ends of link i at the bone's shown rotation relative to its parent body. */
  private setShown(l: LinkRec, i: number): void {
    const q = l.via ? q1.copy(l.via).multiply(l.bone.quaternion) : q1.copy(l.bone.quaternion);
    for (const buffer of [this.prevLocal, this.curLocal]) buffer.set([q.x, q.y, q.z, q.w, 1], i * LOCAL_FLOATS);
  }

  /** Places drivers and links where the bones are now (`shift` from them), at rest relative to them. */
  place(): void {
    const s = this.states;
    s.fill(0);
    for (let i = 0; i < this.drivers.length; i++) this.readFrame(this.drivers[i]!.bone, s, i * BODY_STATE_FLOATS);
    this.set.set(0, this.drivers.length, s);
    s.fill(0);
    this.links.forEach((l, i) => {
      l.bone.updateWorldMatrix(false, false);
      this.readFrame(l.bone, s, i * BODY_STATE_FLOATS);
    });
    if (this.links.length) this.set.set(this.firstLink, this.links.length, s);
    for (let i = 0; i < this.drivers.length; i++) this.readFrame(this.drivers[i]!.bone, this.curDriver, i * FRAME_FLOATS);
    this.prevDriver.set(this.curDriver);
    this.prevTime = this.curTime;
    this.links.forEach((l, i) => this.setShown(l, i));
    this.sampled = true;
    this.resets++;
  }

  /**
   * The whole figure was carried through the world by the rigid `map` (a rotation and a translation, no scale) with
   * her bones: every driver and link goes along where it is, with its velocity turned likewise, and so do the drivers'
   * samples, so the chains keep their shapes and their motion relative to her and the next sample reads no jump.
   * Nothing is placed back on the bones (place() does that, at rest). Bodies are woken.
   */
  carry(map: THREE.Matrix4): void {
    if (!this.sampled) return;
    map.decompose(v1, q3, v2);
    // A figure kept at her place on a moving view is moved like this every frame and seldom turned. A turn below what the
    // bodies' own numbers hold (a map made of two matrices has some in its last digits) is none.
    const turned = Math.max(Math.abs(q3.x), Math.abs(q3.y), Math.abs(q3.z)) > 1e-9;
    const place = (values: Float32Array, o: number) => {
      if (turned) {
        v2.set(values[o]!, values[o + 1]!, values[o + 2]!).applyMatrix4(map).toArray(values, o);
        q1.set(values[o + 3]!, values[o + 4]!, values[o + 5]!, values[o + 6]!).premultiply(q3).normalize().toArray(values, o + 3);
        return;
      }
      values[o]! += v1.x;
      values[o + 1]! += v1.y;
      values[o + 2]! += v1.z;
    };
    const bodies = (first: number, count: number) => {
      if (!count) return;
      const s = this.states;
      this.set.read(first, count, s);
      for (let i = 0; i < count; i++) {
        const o = i * BODY_STATE_FLOATS;
        place(s, o);
        if (!turned) continue;
        v2.set(s[o + 7]!, s[o + 8]!, s[o + 9]!).applyQuaternion(q3).toArray(s, o + 7);
        v2.set(s[o + 10]!, s[o + 11]!, s[o + 12]!).applyQuaternion(q3).toArray(s, o + 10);
      }
      this.set.set(first, count, s);
    };
    bodies(0, this.drivers.length);
    bodies(this.firstLink, this.links.length);
    for (const frames of [this.prevDriver, this.curDriver]) {
      for (let i = 0; i < this.drivers.length; i++) place(frames, i * FRAME_FLOATS);
    }
  }

  /**
   * Before a world step of dt ending at `end` (s, relative to the last sample's time): drivers move to their pose at
   * that time, interpolated between the last two samples, so their velocities are smooth whatever the phase of the
   * steps against the frames (the world may take 0, 1 or 2 steps in a frame, or one every few frames at high display
   * rates). The caller's fixed-step clock gives `end`: a step ends `accumulator` before the frame time it is taken for,
   * so steps after the frame's sample end at -accumulator (<= 0); steps that run before the frame's sample (a grab
   * stepping at its own stage) end up to one frame after the last sample, and the drivers continue the last sampled
   * motion (at most CHAIN_MAX_EXTRAPOLATION either way). The scene's interpolation alpha then shows the state a step behind the
   * frame time, at the same lag every frame.
   */
  preStep(dt: number, end = 0): void {
    const span = this.curTime - this.prevTime;
    // u: 0 at the previous sample, 1 at the last one; the motion continued linearly before and after (a frame at most).
    const u = span > 0 ? 1 + Math.min(Math.max(end, -CHAIN_MAX_EXTRAPOLATION), CHAIN_MAX_EXTRAPOLATION) / span : 1;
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
      if (u >= 0 && u <= 1) q1.slerp(q2, u);
      else {
        // (q_b q_a^-1)^(u - 1) q_b: the last interval's world-frame rotation continued (shortest arc), either way.
        q3.copy(q1).invert().premultiply(q2);
        if (q3.w < 0) q3.set(-q3.x, -q3.y, -q3.z, -q3.w);
        const angle = 2 * Math.acos(Math.min(1, q3.w));
        const sin = Math.sqrt(Math.max(0, 1 - q3.w * q3.w));
        const k = angle * (u - 1);
        if (sin > 1e-9) q3.set((q3.x / sin) * Math.sin(k / 2), (q3.y / sin) * Math.sin(k / 2), (q3.z / sin) * Math.sin(k / 2), Math.cos(k / 2));
        else q3.identity();
        q1.copy(q3).multiply(q2);
      }
      o[f + 3] = q1.x;
      o[f + 4] = q1.y;
      o[f + 5] = q1.z;
      o[f + 6] = q1.w;
    }
    this.set.track(0, this.drivers.length, o, dt);
  }

  /**
   * After a world step: the links' local rotations are read (one call); chains with a failed joint are placed back in
   * their drawn shape.
   */
  postStep(): void {
    this.prevLocal.set(this.curLocal);
    this.awake = this.links.length ? this.set.readLocal(this.firstLink, this.links.length, this.curLocal) : 0;
    this.recoverBroken();
  }

  /** Places back every chain with a link CHAIN_BREAK_DISTANCE or more off its joint anchor (or a non-finite state). */
  private recoverBroken(): void {
    const n = this.links.length;
    if (!n) return;
    const L = this.linkRead;
    const D = this.driverRead;
    this.set.read(this.firstLink, n, L);
    this.set.read(0, this.drivers.length, D);
    // Chains are contiguous and follow the chain they branch off: a branch of a chain placed back is placed with it.
    const moved = this.movedLinks;
    moved.fill(0);
    let start = 0;
    let broken = false;
    for (let i = 0; i <= n; i++) {
      if (i === n || (i > start && this.links[i]!.chainStart)) {
        if (broken) {
          this.placeChain(start, i);
          moved.fill(1, start, i);
        }
        start = i;
        broken = false;
        if (i === n) break;
        const up = this.links[i]!.parentLink;
        if (up >= 0 && moved[up]) broken = true;
      }
      if (broken) continue;
      const l = this.links[i]!;
      const P = l.parentLink >= 0 ? L : D;
      const p = (l.parentLink >= 0 ? l.parentLink : l.parent) * BODY_STATE_FLOATS;
      const o = i * BODY_STATE_FLOATS;
      // The joint anchor in the world: parent position + parent rotation applied to the anchor (v + 2w(u x v) + 2u x (u x v)).
      const qx = P[p + 3]!, qy = P[p + 4]!, qz = P[p + 5]!, qw = P[p + 6]!;
      const ax = l.anchor.x, ay = l.anchor.y, az = l.anchor.z;
      const tx = 2 * (qy * az - qz * ay), ty = 2 * (qz * ax - qx * az), tz = 2 * (qx * ay - qy * ax);
      const dx = P[p]! + ax + qw * tx + qy * tz - qz * ty - L[o]!;
      const dy = P[p + 1]! + ay + qw * ty + qz * tx - qx * tz - L[o + 1]!;
      const dz = P[p + 2]! + az + qw * tz + qx * ty - qy * tx - L[o + 2]!;
      if (!(dx * dx + dy * dy + dz * dz < CHAIN_BREAK_DISTANCE * CHAIN_BREAK_DISTANCE)) broken = true;
    }
  }

  /**
   * Links [first, end) (one chain) in the shape the bones are drawn in, hung from the anchor body where the physics has it
   * (not at the bones' world matrices: while she is handled the steps run before this frame's pose is placed), moving
   * rigidly with it; shown as drawn, so nothing visibly jumps.
   */
  private placeChain(first: number, end: number): void {
    const up = this.links[first]!.parentLink;
    const D = up >= 0 ? this.linkRead.subarray(up * BODY_STATE_FLOATS) : this.driverRead.subarray(this.links[first]!.parent * BODY_STATE_FLOATS);
    const s = this.states;
    v2.set(D[0]!, D[1]!, D[2]!);
    q2.set(D[3]!, D[4]!, D[5]!, D[6]!);
    const wx = D[10]!, wy = D[11]!, wz = D[12]!;
    for (let i = first; i < end; i++) {
      const l = this.links[i]!;
      const o = (i - first) * BODY_STATE_FLOATS;
      // Joint anchor in the parent body, then the drawn rotation relative to it (as setShown).
      v2.add(v1.copy(l.anchor).applyQuaternion(q2));
      q2.multiply(l.via ? q1.copy(l.via).multiply(l.bone.quaternion) : q1.copy(l.bone.quaternion)).normalize();
      // v = v_anchor + w_anchor x (p - p_anchor), w = w_anchor
      const rx = v2.x - D[0]!, ry = v2.y - D[1]!, rz = v2.z - D[2]!;
      s[o] = v2.x;
      s[o + 1] = v2.y;
      s[o + 2] = v2.z;
      s[o + 3] = q2.x;
      s[o + 4] = q2.y;
      s[o + 5] = q2.z;
      s[o + 6] = q2.w;
      s[o + 7] = D[7]! + wy * rz - wz * ry;
      s[o + 8] = D[8]! + wz * rx - wx * rz;
      s[o + 9] = D[9]! + wx * ry - wy * rx;
      s[o + 10] = wx;
      s[o + 11] = wy;
      s[o + 12] = wz;
      this.setShown(l, i);
    }
    this.set.set(this.firstLink + first, end - first, s);
    // Its branches are placed from these states.
    this.linkRead.set(s.subarray(0, (end - first) * BODY_STATE_FLOATS), first * BODY_STATE_FLOATS);
    this.recoveries++;
  }

  /**
   * Writes the bones' local rotations (and local matrices), interpolated at alpha (0..1) between the last two steps.
   * Each bone is turned from its rest rotation by the swing that points it where its link points (relative to the
   * chain's parent, through the bones above as drawn): the link's roll about its own axis (twist) is not drawn, as a
   * spring bone has none. Capsules are round, so that roll is invisible to the physics too, but a strand card or ribbon
   * skinned to a twisting chain turns into a rope; and twist relative to the parent is what turns the children.
   */
  write(alpha: number): void {
    const a = this.prevLocal;
    const b = this.curLocal;
    const phys = this.physRel;
    const drawn = this.drawnRel;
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
      x *= inv;
      y *= inv;
      z *= inv;
      w *= inv;
      const link = this.links[i]!;
      const p = 4 * link.parentLink;
      const k = 4 * i;
      // R: the link's physical rotation relative to the chain's parent (the parent link's R times the local rotation).
      if (p >= 0) {
        const px = phys[p]!, py = phys[p + 1]!, pz = phys[p + 2]!, pw = phys[p + 3]!;
        const rx = pw * x + px * w + py * z - pz * y;
        const ry = pw * y - px * z + py * w + pz * x;
        const rz = pw * z + px * y - py * x + pz * w;
        w = pw * w - px * x - py * y - pz * z;
        x = rx;
        y = ry;
        z = rz;
      }
      phys[k] = x;
      phys[k + 1] = y;
      phys[k + 2] = z;
      phys[k + 3] = w;
      // M: the bone's rest frame under the bone above as drawn (D of the parent link times the rest rotation).
      const r = link.restLocal;
      let mx = r.x, my = r.y, mz = r.z, mw = r.w;
      if (p >= 0) {
        const dx = drawn[p]!, dy = drawn[p + 1]!, dz = drawn[p + 2]!, dw = drawn[p + 3]!;
        mx = dw * r.x + dx * r.w + dy * r.z - dz * r.y;
        my = dw * r.y - dx * r.z + dy * r.w + dz * r.x;
        mz = dw * r.z + dx * r.y - dy * r.x + dz * r.w;
        mw = dw * r.w - dx * r.x - dy * r.y - dz * r.z;
      }
      // The link's axis R a, expressed in M (rotated by M's conjugate): where the drawn bone must point.
      const ax = link.axis.x, ay = link.axis.y, az = link.axis.z;
      let tx = 2 * (y * az - z * ay), ty = 2 * (z * ax - x * az), tz = 2 * (x * ay - y * ax);
      const vx = ax + w * tx + y * tz - z * ty;
      const vy = ay + w * ty + z * tx - x * tz;
      const vz = az + w * tz + x * ty - y * tx;
      tx = 2 * (-my * vz + mz * vy);
      ty = 2 * (-mz * vx + mx * vz);
      tz = 2 * (-mx * vy + my * vx);
      const ux = vx + mw * tx - my * tz + mz * ty;
      const uy = vy + mw * ty - mz * tx + mx * tz;
      const uz = vz + mw * tz - mx * ty + my * tx;
      // S: the shortest arc from the rest axis to it (a swing, no roll), as THREE.Quaternion.setFromUnitVectors.
      let sw = 1 + ax * ux + ay * uy + az * uz;
      let sx: number, sy: number, sz: number;
      if (sw < 1e-6) {
        // Opposite: a half turn about an axis across the bone.
        sw = 0;
        if (Math.abs(ax) > Math.abs(az)) {
          sx = -ay;
          sy = ax;
          sz = 0;
        } else {
          sx = 0;
          sy = -az;
          sz = ay;
        }
      } else {
        sx = ay * uz - az * uy;
        sy = az * ux - ax * uz;
        sz = ax * uy - ay * ux;
      }
      const sn = 1 / Math.hypot(sx, sy, sz, sw);
      sx *= sn;
      sy *= sn;
      sz *= sn;
      sw *= sn;
      // D = M S (drawn, relative to the chain's parent); the bone's local rotation L = rest S (behind any static nodes).
      drawn[k] = mw * sx + mx * sw + my * sz - mz * sy;
      drawn[k + 1] = mw * sy - mx * sz + my * sw + mz * sx;
      drawn[k + 2] = mw * sz + mx * sy - my * sx + mz * sw;
      drawn[k + 3] = mw * sw - mx * sx - my * sy - mz * sz;
      const bone = link.bone;
      bone.quaternion.set(r.w * sx + r.x * sw + r.y * sz - r.z * sy, r.w * sy - r.x * sz + r.y * sw + r.z * sx, r.w * sz + r.x * sy - r.y * sx + r.z * sw, r.w * sw - r.x * sx - r.y * sy - r.z * sz);
      if (link.viaInverse) bone.quaternion.premultiply(link.viaInverse);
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
    let tailMax = 0;
    let penetration = 0;
    let deviation = 0;
    let finite = true;
    let penetrationAny = 0;
    const worst = { stretch: "", relSpeed: "", tailSpeed: "", penetration: "", shape: "" };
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
      // Only rotation about an axis across the link moves its tail (a spin about its own axis does not).
      v2.set(ls[10]! - ps[10]!, ls[11]! - ps[11]!, ls[12]! - ps[12]!);
      v3.copy(l.tail).normalize().applyQuaternion(lq);
      const tail = v2.cross(v3).length() * l.tail.length();
      if (tail > tailMax) {
        tailMax = tail;
        worst.tailSpeed = l.bone.name;
      }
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
      tailSpeedMax: tailMax,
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

/** World matrices of `objects` and of their ancestors, each updated once, parents first. */
function refreshWorld(objects: Iterable<THREE.Object3D>): void {
  const done = new Set<THREE.Object3D>();
  const visit = (o: THREE.Object3D | null): void => {
    if (!o || done.has(o)) return;
    visit(o.parent);
    o.updateWorldMatrix(false, false);
    done.add(o);
  };
  for (const o of objects) visit(o);
}

/** The frame of `to` relative to `from` from their world matrices (current: refreshWorld), scale stripped (metres). */
function relativeFrame(from: THREE.Object3D, to: THREE.Object3D): { position: THREE.Vector3; quaternion: THREE.Quaternion } {
  const pa = new THREE.Vector3();
  const qa = new THREE.Quaternion();
  const pb = new THREE.Vector3();
  const qb = new THREE.Quaternion();
  from.matrixWorld.decompose(pa, qa, new THREE.Vector3());
  to.matrixWorld.decompose(pb, qb, new THREE.Vector3());
  const qaInv = qa.clone().invert();
  return { position: pb.sub(pa).applyQuaternion(qaInv), quaternion: qaInv.multiply(qb).normalize() };
}

const mScratch = new THREE.Matrix4();
function worldMatrixNoScale(o: THREE.Object3D): THREE.Matrix4 {
  o.matrixWorld.decompose(v3, q2, s1);
  return mScratch.compose(v3, q2, s1.set(1, 1, 1));
}
