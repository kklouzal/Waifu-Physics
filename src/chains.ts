/**
 * Chain sets: the native tables behind articulated secondary-motion chains (hair, skirts, tails) in a
 * PhysicsWorld (native/rd_box3d.c, "Chains" section). A set owns its bodies and an I/O buffer in WASM
 * memory sized for all of them (mirrored in JS), so batches of any size cross the boundary once and
 * never touch the engine's shared scratch region. Bodies are kinematic drivers (bare anchors or capsule colliders,
 * moved by track) or dynamic links (capsules joined to a parent body by a limited spherical joint with
 * a spring toward the rest pose). See ChainRig for the skeleton-facing layer.
 *
 * Lifetime: dispose the set before its world (destroying the world destroys the bodies, after which
 * the set must not be used). Indices are dense in creation order and never reused.
 */
import { BODY_STATE_FLOATS, checkCode, FRAME_FLOATS, PhysicsInputError, type PhysicsEngine, type PhysicsWorld } from "./engine.js";

/** Floats per body in the set's I/O buffer (a full body state). */
export const CHAIN_IO_FLOATS = 13;
/**
 * Floats per link in a tune: spring hertz, spring damping ratio, linear damping, angular damping, gravity scale, and
 * the spring's target rotation (x y z w; joint frame B relative to frame A, identity: the rest pose).
 */
export const DRIVE_TUNE_FLOATS = 9;
/** Floats per link in a local-rotation read: x y z w and an awake flag. */
export const LOCAL_FLOATS = 5;

export interface ChainCapsule {
  /** Segment end points, body-local (m). */
  c1: ArrayLike<number>;
  c2: ArrayLike<number>;
  radius: number;
}

export interface ChainFilter {
  /** Collision category bits of the body's shape (32 bits used). */
  category: number;
  /** Categories it collides with. */
  mask: number;
}

export interface ChainLinkSpec extends ChainCapsule, ChainFilter {
  /** Index of the parent body in this set (a driver or an earlier link). */
  parent: number;
  /** World frame to create the body at (FRAME_FLOATS). */
  frame: ArrayLike<number>;
  density: number;
  friction: number;
  linearDamping: number;
  angularDamping: number;
  gravityScale: number;
  /** Joint frames: A in the parent body, B in this link (FRAME_FLOATS each). The rest pose has them coincide. */
  frameA: ArrayLike<number>;
  frameB: ArrayLike<number>;
  /** Cone half-angle about frame A z and twist range about frame B z (rad). */
  cone: number;
  twistLo: number;
  twistHi: number;
  /** Spring toward the rest pose (hertz 0: no spring). */
  hertz: number;
  dampingRatio: number;
  /** Constant world force (N) applied every step while awake, or null. */
  force: ArrayLike<number> | null;
  /** Island sleep velocity threshold (m/s); 0 keeps the link awake. */
  sleepThreshold: number;
  /** Mass and inertia multipliers (>= 1) over the capsule's own; default 1. */
  massScale?: number;
  inertiaScale?: number;
  /** Axial inertia floor as a fraction of the transverse (0..1); default 0. */
  axialInertia?: number;
}

export interface ChainPairSpec {
  a: number;
  b: number;
  /** Anchor points, body-local (m). */
  localA: ArrayLike<number>;
  localB: ArrayLike<number>;
  length: number;
  minLength: number;
  maxLength: number;
  /** Spring toward `length` within the limits; 0: limits only. */
  hertz: number;
  dampingRatio: number;
}

export class ChainSet {
  private readonly engine: PhysicsEngine;
  private readonly handle: number;
  /** Byte pointer of the native I/O buffer and its JS mirror (capacity * CHAIN_IO_FLOATS floats). */
  private readonly io: number;
  private readonly stage: Float32Array;
  private alive = true;
  private bodies = 0;

  constructor(
    readonly world: PhysicsWorld,
    /** Bodies (drivers and links) the set can hold. */
    readonly capacity: number,
    /** Pair joints the set can hold. */
    readonly pairCapacity = 0,
    /** Its shapes (links and colliders) meet each other, and those of other soft sets, with the world's soft contact tuning (WorldOptions.softContact). */
    readonly softContact = false
  ) {
    const { engine, handle } = world.native();
    this.engine = engine;
    const set = engine.call("rd_chains_create", handle, capacity, pairCapacity, softContact ? 1 : 0);
    if (!set) throw new PhysicsInputError("chains create", -5);
    this.handle = set;
    this.io = engine.call("rd_chains_io", set);
    // The native buffer has at least 4 slots (a link definition spans them); the mirror matches it.
    this.stage = new Float32Array(Math.max(4, capacity) * CHAIN_IO_FLOATS);
  }

  get count(): number {
    return this.bodies;
  }

  get disposed(): boolean {
    return !this.alive || this.world.disposed;
  }

  private live(): PhysicsEngine {
    if (this.disposed) throw new Error("waifu-physics: chain set disposed");
    return this.engine;
  }

  /** Copies count bodies' I/O slots from the staging mirror into WASM memory. */
  private push(first: number, count: number): void {
    this.engine.writeFloats(this.io, this.stage.subarray(first * CHAIN_IO_FLOATS), count * CHAIN_IO_FLOATS, first * CHAIN_IO_FLOATS);
  }

  /** Copies count bodies' I/O slots from WASM memory into the staging mirror. */
  private pull(first: number, count: number): Float32Array {
    const view = this.stage.subarray(first * CHAIN_IO_FLOATS, (first + count) * CHAIN_IO_FLOATS);
    this.engine.readFloats(this.io + first * CHAIN_IO_FLOATS * 4, view, count * CHAIN_IO_FLOATS);
    return view;
  }

  /** A kinematic driver at `frame`: a bare anchor (capsule null) or a capsule collider. */
  addDriver(frame: ArrayLike<number>, capsule: ChainCapsule | null, filter: ChainFilter, friction = 0.4): number {
    const e = this.live();
    const io = this.stage;
    for (let k = 0; k < FRAME_FLOATS; k++) io[k] = frame[k]!;
    if (capsule) {
      for (let k = 0; k < 3; k++) {
        io[7 + k] = capsule.c1[k]!;
        io[10 + k] = capsule.c2[k]!;
      }
      io[13] = capsule.radius;
    } else {
      io.fill(0, 7, 14);
    }
    io[14] = friction;
    this.push(0, 2);
    const index = checkCode("chains addDriver", e.call("rd_chains_add_driver", this.handle, filter.category >>> 0, filter.mask >>> 0));
    this.bodies = index + 1;
    return index;
  }

  addLink(s: ChainLinkSpec): number {
    const e = this.live();
    const io = this.stage;
    for (let k = 0; k < FRAME_FLOATS; k++) {
      io[k] = s.frame[k]!;
      io[19 + k] = s.frameA[k]!;
      io[26 + k] = s.frameB[k]!;
    }
    for (let k = 0; k < 3; k++) {
      io[7 + k] = s.c1[k]!;
      io[10 + k] = s.c2[k]!;
      io[38 + k] = s.force ? s.force[k]! : 0;
    }
    io[13] = s.radius;
    io[14] = s.density;
    io[15] = s.friction;
    io[16] = s.linearDamping;
    io[17] = s.angularDamping;
    io[18] = s.gravityScale;
    io[33] = s.cone;
    io[34] = s.twistLo;
    io[35] = s.twistHi;
    io[36] = s.hertz;
    io[37] = s.dampingRatio;
    io[41] = s.sleepThreshold;
    io[42] = s.massScale ?? 1;
    io[43] = s.inertiaScale ?? 1;
    io[44] = s.axialInertia ?? 0;
    this.push(0, 4);
    const index = checkCode("chains addLink", e.call("rd_chains_add_link", this.handle, s.parent, s.category >>> 0, s.mask >>> 0));
    this.bodies = index + 1;
    return index;
  }

  addPair(p: ChainPairSpec): number {
    const e = this.live();
    const io = this.stage;
    for (let k = 0; k < 3; k++) {
      io[k] = p.localA[k]!;
      io[3 + k] = p.localB[k]!;
    }
    io[6] = p.length;
    io[7] = p.minLength;
    io[8] = p.maxLength;
    io[9] = p.hertz;
    io[10] = p.dampingRatio;
    this.push(0, 1);
    return checkCode("chains addPair", e.call("rd_chains_add_pair", this.handle, p.a, p.b));
  }

  /** Disables collision between link `link` and body `other` of this set, e.g. a collider driver (uses a pair slot). */
  ignoreOwn(link: number, other: number): number {
    return checkCode("chains ignoreOwn", this.live().call("rd_chains_ignore_own", this.handle, link, other));
  }

  /** `project` leaves link `link` and collider driver `other` to the contact (it rested there as built, or pushes softly). */
  softOwn(link: number, other: number): void {
    checkCode("chains softOwn", this.live().call("rd_chains_soft_own", this.handle, link, other));
  }

  /** Disables collision between link `link` and body `body` of the world's own table (uses a pair slot). */
  ignore(link: number, body: number): number {
    return checkCode("chains ignore", this.live().call("rd_chains_ignore", this.handle, link, body));
  }

  /**
   * Drives of links [first, first + count): `drives` holds DRIVE_TUNE_FLOATS per link (spring hertz, spring
   * damping ratio, linear damping, angular damping, gravity scale, spring target rotation x y z w).
   */
  tune(first: number, count: number, drives: Float32Array): void {
    const e = this.live();
    const io = this.stage.subarray(first * CHAIN_IO_FLOATS);
    for (let i = 0; i < count; i++) for (let k = 0; k < DRIVE_TUNE_FLOATS; k++) io[i * CHAIN_IO_FLOATS + k] = drives[DRIVE_TUNE_FLOATS * i + k]!;
    this.push(first, count);
    checkCode("chains tune", e.call("rd_chains_tune", this.handle, first, count));
  }

  /** Moves drivers [first, first + count) toward `frames` (FRAME_FLOATS each) over timeStep; applies link forces. */
  track(first: number, count: number, frames: Float32Array, timeStep: number): void {
    const e = this.live();
    const io = this.stage.subarray(first * CHAIN_IO_FLOATS);
    for (let i = 0; i < count; i++) {
      const o = i * CHAIN_IO_FLOATS;
      const f = i * FRAME_FLOATS;
      for (let k = 0; k < FRAME_FLOATS; k++) io[o + k] = frames[f + k]!;
    }
    this.push(first, count);
    checkCode("chains track", e.call("rd_chains_track", this.handle, first, count, timeStep));
  }

  /** Teleports bodies [first, first + count) to `states` (BODY_STATE_FLOATS each) and wakes them. */
  set(first: number, count: number, states: Float32Array): void {
    const e = this.live();
    this.stage.set(states.subarray(0, count * BODY_STATE_FLOATS), first * CHAIN_IO_FLOATS);
    this.push(first, count);
    checkCode("chains set", e.call("rd_chains_set", this.handle, first, count));
  }

  /** World states (BODY_STATE_FLOATS each) of bodies [first, first + count). */
  read(first: number, count: number, out: Float32Array): void {
    const e = this.live();
    checkCode("chains read", e.call("rd_chains_read", this.handle, first, count));
    out.set(this.pull(first, count));
  }

  /**
   * Rotations of links [first, first + count) relative to their parent bodies (LOCAL_FLOATS each: x y z w,
   * awake 1/0) into `out`. Returns the number of awake links.
   */
  readLocal(first: number, count: number, out: Float32Array): number {
    const e = this.live();
    const awake = checkCode("chains readLocal", e.call("rd_chains_read_local", this.handle, first, count));
    const io = this.pull(first, count);
    for (let i = 0; i < count; i++) {
      const o = i * CHAIN_IO_FLOATS;
      const d = i * LOCAL_FLOATS;
      out[d] = io[o]!;
      out[d + 1] = io[o + 1]!;
      out[d + 2] = io[o + 2]!;
      out[d + 3] = io[o + 3]!;
      out[d + 4] = io[o + 4]!;
    }
    return awake;
  }

  /**
   * After a step: turns each of links [first, first + count) that overlaps a collider of this set it meets out of it
   * about its joint anchor and removes its velocity into it (contacts are soft against the joint springs). Returns the
   * number of links turned.
   */
  project(first: number, count: number): number {
    return checkCode("chains project", this.live().call("rd_chains_project", this.handle, first, count));
  }

  /** Body masses (kg; 0 for drivers). */
  masses(first: number, count: number): Float32Array {
    const e = this.live();
    checkCode("chains masses", e.call("rd_chains_masses", this.handle, first, count));
    const io = this.pull(first, count);
    return Float32Array.from({ length: count }, (_, i) => io[i * CHAIN_IO_FLOATS]!);
  }

  /** Destroys the set's bodies and joints (already gone with a disposed world) and frees its tables. */
  dispose(): void {
    if (!this.alive) return;
    this.alive = false;
    this.engine.call("rd_chains_destroy", this.handle, this.world.disposed ? 0 : 1);
  }
}

/** Box3D's own breakdown of a world's last step (ms), for diagnostics. */
export interface WorldProfile {
  step: number;
  pairs: number;
  collide: number;
  solve: number;
  prepare: number;
  integrateVelocities: number;
  warmStart: number;
  solveImpulses: number;
  relaxImpulses: number;
}

export function worldProfile(world: PhysicsWorld): WorldProfile {
  const { engine, handle } = world.native();
  checkCode("worldProfile", engine.call("rd_world_profile", handle, engine.pointer(0)));
  const out = new Float32Array(9);
  engine.take(0, out, 9);
  return { step: out[0]!, pairs: out[1]!, collide: out[2]!, solve: out[3]!, prepare: out[4]!, integrateVelocities: out[5]!, warmStart: out[6]!, solveImpulses: out[7]!, relaxImpulses: out[8]! };
}
