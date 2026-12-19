/**
 * A humanoid ragdoll in a PhysicsWorld: bodies, joints, masses, load-aware joint drives, the grab
 * ("hand of god"), a pelvis support pin and the per-step guards. The spec is in root units; `scale`
 * (the avatar root's world scale) converts to metres.
 *
 * Engine facts this builds in (Box3D, measured in the design spike):
 * - Springs (joint drives, motor-joint grab and pin) are soft constraints normalised to the two bodies
 *   they join, not to the articulated load behind them. Drive hertz is therefore multiplied by
 *   sqrt(I_subtree / I_child) about the joint anchor (capped), grab and support hertz by
 *   sqrt(M / m_body), and joint friction is 5% of the subtree's gravity moment.
 * - Joint stretch under a whole-body hang depends on the substep count (16 holds it to millimetres).
 */
import * as THREE from "three";
import { BODY_STATE_FLOATS, DRIVE_FLOATS, FRAME_FLOATS, type CollisionFilter, type PhysicsWorld } from "./engine.js";
import { capsuleWorld, overlappingPairs, segmentDistance, type RagdollSpec } from "./humanoid-ragdoll.js";

export const GRAVITY = 9.81;
export const LOAD_FACTOR_CAP = 8;
export const MAX_SPRING_HERTZ = 60;

export interface RagdollOptions {
  /** Avatar root world scale (metres per root unit). */
  scale: number;
  /** Total body mass (kg), distributed by the spec's segment shares. */
  massKg: number;
  /** World frames (FRAME_FLOATS per body) to create the bodies at. */
  frames: Float32Array;
  /** Bodies start kinematic (animation-driven). Default true. */
  kinematic?: boolean;
  /** Friction coefficient of hands and feet (others 0.7). */
  distalFriction?: number;
  /** Joint friction as a share of the subtree's gravity moment. Default 0.05. */
  frictionShare?: number;
  /** Collision filter of every body (default: the native ragdoll category, colliding with everything). */
  filter?: CollisionFilter;
  /**
   * Bodies start in the simulation. Default true. false: the ragdoll is built (bodies, shapes, joints, filters) but out
   * of the simulation (no broad-phase, solver, contacts or ray hits) until enable(); its world is unchanged until then.
   */
  enabled?: boolean;
}

export interface GrabOptions {
  /** Base hertz, scaled by sqrt(M / m_body) and capped at MAX_SPRING_HERTZ. */
  hertz: number;
  damping: number;
  /** Force cap as a multiple of her weight. */
  forceScale: number;
  /** Angular friction of the grabbed body (N m per (m g) per metre of avatar height). */
  angularFriction?: number;
}

/** Soft anatomical hip range (degrees): flexion/extension and abduction/adduction, as an ellipse per quadrant. */
export interface HipRange {
  flexion: number;
  extension: number;
  abduction: number;
  adduction: number;
  /** Hertz multiplier per unit of normalised excess beyond the ellipse. */
  gain: number;
}
export const DEFAULT_HIP_RANGE: HipRange = { flexion: 120, extension: 25, abduction: 50, adduction: 25, gain: 6 };

const TMP_Q = [new THREE.Quaternion(), new THREE.Quaternion(), new THREE.Quaternion(), new THREE.Quaternion()] as const;
const TMP_V = [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()] as const;

export class Ragdoll {
  readonly n: number;
  readonly first: number;
  readonly jointFirst: number;
  readonly jointCount: number;
  readonly masses: Float32Array;
  readonly mass: number;
  /** Drive load factor per joint (scale and mass independent). */
  readonly loadFactor: Float32Array;
  /** Joint friction torque per joint (N m). */
  readonly friction: Float32Array;
  /** Body states (BODY_STATE_FLOATS each), refreshed by read(). */
  readonly state: Float32Array;
  readonly filteredPairs: Array<[number, number]>;
  private readonly drives: Float32Array;
  private readonly parentFrames: THREE.Quaternion[];
  private readonly parentRotation = new Float32Array(4);
  private readonly speedLimits: Float32Array;
  private readonly kinematic: Uint8Array;
  private enabledFlag: boolean;
  private readonly rotation = new THREE.Quaternion();
  private grabbed = -1;
  private grabRamp: { t: number; duration: number; hertz: number; damping: number; maxForce: number; hertzFrom: number; forceFrom: number } | null = null;
  private readonly grabLocal = new THREE.Vector3();
  private supportPin = -1;
  /** Body pairs (i * 64 + j, i < j) whose collision is disabled. */
  private readonly filtered = new Set<number>();

  constructor(
    readonly world: PhysicsWorld,
    readonly spec: RagdollSpec,
    readonly options: RagdollOptions
  ) {
    const { scale, massKg, frames } = options;
    if (!(scale > 0) || !(massKg > 0)) throw new Error(`ragdoll: invalid scale ${scale} or mass ${massKg}`);
    const n = spec.bodies.length;
    if (frames.length < n * FRAME_FLOATS) throw new Error("ragdoll: initial frames too short");
    this.n = n;
    this.parentFrames = spec.joints.map(j => j.frameA.quaternion.clone());
    const distal = options.distalFriction ?? 0.7;
    // Contiguous indices for the batch calls (a world that replaced bodies has free slots scattered).
    world.reserveBodies(n);
    world.reserveJoints(spec.joints.length);
    let first = -1;
    // A rejected value part-way leaves nothing behind in a shared world: the bodies made so far go (with
    // their joints and filters).
    const created: number[] = [];
    try {
      spec.bodies.forEach((b, i) => {
        const r = b.radius * scale;
        const len = b.c1.distanceTo(b.c2) * scale;
        const volume = Math.PI * r * r * len + (4 / 3) * Math.PI * r ** 3;
        const isDistal = b.kind === "hand" || b.kind === "foot";
        const id = world.addCapsule(frames.subarray(i * FRAME_FLOATS, (i + 1) * FRAME_FLOATS), {
          c1: [b.c1.x * scale, b.c1.y * scale, b.c1.z * scale],
          c2: [b.c2.x * scale, b.c2.y * scale, b.c2.z * scale],
          radius: r,
          density: (b.massShare * massKg) / volume,
          friction: isDistal ? distal : 0.7,
          linearDamping: 0.05,
          // Light distal bodies whip at release (89 rad/s hands in the spike): more angular damping there.
          angularDamping: isDistal ? 1.0 : 0.15,
          kinematic: options.kinematic ?? true,
          enabled: options.enabled ?? true
        });
        created.push(id);
        if (first < 0) first = id;
        else if (id !== first + i) throw new Error("ragdoll: body indices are not contiguous");
      });
      this.first = first;
      // Never asleep: the drives, grab and pins act every step (a shared world lets props and chains sleep).
      world.setSleepEnabled(first, n, false);
      if (options.filter) world.setFilter(first, n, options.filter);
      this.kinematic = new Uint8Array(n).fill(options.kinematic === false ? 0 : 1);
      this.enabledFlag = options.enabled ?? true;
      // From the shares (the engine reports 0 for kinematic bodies); the densities above give the same.
      this.masses = Float32Array.from(spec.bodies, (b) => b.massShare * massKg);
      this.mass = this.masses.reduce((a, b) => a + b, 0);

      // Load factors and friction from the rest pose (root units; the factors are scale-free).
      const centre = spec.bodies.map((b) => b.c1.clone().add(b.c2).multiplyScalar(0.5).applyQuaternion(b.quaternion).add(b.position));
      const selfI = spec.bodies.map((b, i) => 0.5 * this.masses[i]! * b.radius * b.radius + (this.masses[i]! * b.c1.distanceToSquared(b.c2)) / 12);
      const inSubtree = (k: number, rootIndex: number) => {
        for (let i = k; i >= 0; i = spec.bodies[i]!.parentIndex) if (i === rootIndex) return true;
        return false;
      };
      const share = options.frictionShare ?? 0.05;
      this.loadFactor = new Float32Array(spec.joints.length);
      this.friction = new Float32Array(spec.joints.length);
      spec.joints.forEach((j, k) => {
        const child = spec.bodies[j.child]!;
        const anchor = j.frameB.position.clone().applyQuaternion(child.quaternion).add(child.position);
        let Isub = 0;
        let moment = 0;
        spec.bodies.forEach((_, m) => {
          if (!inSubtree(m, j.child)) return;
          Isub += this.masses[m]! * centre[m]!.distanceToSquared(anchor) + selfI[m]!;
          moment += this.masses[m]! * GRAVITY * centre[m]!.distanceTo(anchor) * scale;
        });
        const Ichild = this.masses[j.child]! * centre[j.child]!.distanceToSquared(anchor) + selfI[j.child]!;
        this.loadFactor[k] = Math.min(LOAD_FACTOR_CAP, Math.sqrt(Isub / Ichild));
        this.friction[k] = share * moment;
      });
      const frame = (f: { position: THREE.Vector3; quaternion: THREE.Quaternion }) => [f.position.x * scale, f.position.y * scale, f.position.z * scale, f.quaternion.x, f.quaternion.y, f.quaternion.z, f.quaternion.w];
      let jointFirst = -1;
      spec.joints.forEach((j, k) => {
        const frames14 = [...frame(j.frameA), ...frame(j.frameB)];
        const id =
          j.type === "spherical"
            ? world.addSpherical(first + j.parent, first + j.child, frames14, j.cone, -j.twist, j.twist, this.friction[k]!)
            : world.addRevolute(first + j.parent, first + j.child, frames14, j.lower, j.upper, this.friction[k]!);
        if (jointFirst < 0) jointFirst = id;
        else if (id !== jointFirst + k) throw new Error("ragdoll: joint indices are not contiguous");
      });
      this.jointFirst = jointFirst;
      this.jointCount = spec.joints.length;
      this.filteredPairs = overlappingPairs(spec);
      for (const [a, b] of this.filteredPairs) {
        world.disableCollision(first + a, first + b);
        this.filtered.add(Math.min(a, b) * 64 + Math.max(a, b));
      }
    } catch (error) {
      for (const id of created) world.destroyBody(id);
      throw error;
    }
    this.state = new Float32Array(n * BODY_STATE_FLOATS);
    this.drives = new Float32Array(spec.joints.length * DRIVE_FLOATS);
    this.speedLimits = new Float32Array(2 * n);
    this.read();
  }

  /**
   * Removes the ragdoll from its world: its bodies, and with them its joints, filters, support pin and a
   * grab on it (the world frees their slots). The world stays; this object must not be used again.
   */
  dispose(): void {
    if (this.world.disposed) return;
    for (let i = 0; i < this.n; i++) this.world.destroyBody(this.first + i);
    this.grabbed = -1;
    this.grabRamp = null;
    this.supportPin = -1;
  }

  /** The bodies are in the simulation (see RagdollOptions.enabled). */
  get enabled(): boolean {
    return this.enabledFlag;
  }

  /**
   * Puts a ragdoll built with `enabled: false` (or taken out by disable()) into the simulation at world frames
   * (FRAME_FLOATS per body), at rest: the state a ragdoll built enabled at these frames starts in. A no-op when
   * already enabled.
   */
  enable(frames: Float32Array): void {
    if (this.enabledFlag) return;
    if (frames.length < this.n * FRAME_FLOATS) throw new Error("ragdoll: enable frames too short");
    const s = this.state;
    s.fill(0);
    for (let i = 0; i < this.n; i++) s.set(frames.subarray(i * FRAME_FLOATS, (i + 1) * FRAME_FLOATS), i * BODY_STATE_FLOATS);
    this.world.setBodies(this.first, this.n, s);
    this.world.setEnabled(this.first, this.n, true);
    this.enabledFlag = true;
    this.read();
  }

  /**
   * Takes the ragdoll out of the simulation until enable() (kept for later use: its bodies, shapes, joints with their
   * frames and warm-start state, and filters stay, as they would for a kinematic ragdoll left in the world): the grab
   * is released, the support pin removed and every body made kinematic first. A no-op when already out.
   */
  disable(): void {
    if (!this.enabledFlag) return;
    this.release();
    if (this.supportPin >= 0) {
      this.world.unpin(this.supportPin);
      this.supportPin = -1;
    }
    this.setKinematic(true);
    this.world.setEnabled(this.first, this.n, false);
    this.enabledFlag = false;
  }

  /** Metres per root unit. */
  get scale(): number {
    return this.options.scale;
  }

  read(): Float32Array {
    this.world.read(this.first, this.n, this.state);
    return this.state;
  }

  isKinematic(body: number): boolean {
    return this.kinematic[body] === 1;
  }

  /** Sets the listed bodies (or all) kinematic or dynamic; runs of equal state cross the boundary once. */
  setKinematic(kinematic: boolean, bodies: Iterable<number> | null = null): void {
    const want = new Uint8Array(this.kinematic);
    if (bodies === null) want.fill(kinematic ? 1 : 0);
    else for (const b of bodies) want[b] = kinematic ? 1 : 0;
    for (let i = 0; i < this.n; ) {
      if (want[i] === this.kinematic[i]) {
        i++;
        continue;
      }
      let j = i;
      while (j < this.n && want[j] === want[i] && want[j] !== this.kinematic[j]) j++;
      this.world.setKinematic(this.first + i, j - i, want[i] === 1);
      i = j;
    }
    this.kinematic.set(want);
  }

  /** Moves the kinematic bodies toward world frames (FRAME_FLOATS per body) over dt; dynamic bodies are left alone. */
  track(frames: Float32Array, dt: number): void {
    for (let i = 0; i < this.n; ) {
      if (!this.kinematic[i]) {
        i++;
        continue;
      }
      let j = i;
      while (j < this.n && this.kinematic[j]) j++;
      this.world.track(this.first + i, j - i, frames.subarray(i * FRAME_FLOATS, j * FRAME_FLOATS), dt);
      i = j;
    }
  }

  /** Teleports every body to states (BODY_STATE_FLOATS each: pose and velocities). */
  teleport(states: Float32Array): void {
    this.world.setBodies(this.first, this.n, states);
    this.read();
  }

  /** Reorient a spherical joint before drive(). The limit frame and world-space
   * target conversion move together. Pass the original frame A rotation to restore. */
  setSphericalParent(index: number, rotation: THREE.Quaternion): void {
    this.setJointParent(index, rotation, "spherical");
  }

  /** Move a joint's limit and drive frame together, including a hinge's zero bend. */
  setJointParent(index: number, rotation: THREE.Quaternion, type: "spherical" | "revolute"): void {
    if (!Number.isInteger(index) || index < 0 || index >= this.jointCount) throw new RangeError("ragdoll: invalid joint index");
    rotation.toArray(this.parentRotation);
    this.world.setJointParent(this.jointFirst + index, this.parentRotation, type);
    this.parentFrames[index]!.fromArray(this.parentRotation).normalize();
  }

  /**
   * Drives every joint toward the target pose (world frames, FRAME_FLOATS per body) with spring hertz
   * hertz[j] x loadFactor[j] (capped) and damping ratio damping[j]. With `hipRange`, a hip whose current
   * swing leaves the soft anatomical ellipse is stiffened (Box3D's spherical joint has a circular cone only).
   */
  drive(target: Float32Array, hertz: Float32Array, damping: Float32Array, hipRange: HipRange | null = null): void {
    const [qa, qb, qc] = TMP_Q;
    const spec = this.spec;
    for (let k = 0; k < spec.joints.length; k++) {
      const j = spec.joints[k]!;
      const pa = j.parent * FRAME_FLOATS + 3;
      const pb = j.child * FRAME_FLOATS + 3;
      qa.set(target[pa]!, target[pa + 1]!, target[pa + 2]!, target[pa + 3]!).multiply(this.parentFrames[k]!);
      qb.set(target[pb]!, target[pb + 1]!, target[pb + 2]!, target[pb + 3]!).multiply(j.frameB.quaternion);
      qc.copy(qa).invert().multiply(qb).normalize();
      const o = k * DRIVE_FLOATS;
      if (j.type === "spherical") {
        this.drives[o] = qc.x;
        this.drives[o + 1] = qc.y;
        this.drives[o + 2] = qc.z;
        this.drives[o + 3] = qc.w;
      } else {
        // Choose the same hemisphere as Box3D's twist measurement.
        // A near-zero bend must not round to a full turn in Float32.
        const flip = qc.w < 0 || (qc.w === 0 && qc.z < 0);
        this.drives[o] = flip ? 2 * Math.atan2(-qc.z, -qc.w) : 2 * Math.atan2(qc.z, qc.w);
        this.drives[o + 1] = 0;
        this.drives[o + 2] = 0;
        this.drives[o + 3] = 0;
      }
      // After the target is stored: hipExcess uses the shared quaternion scratch.
      let hz = hertz[k]! * this.loadFactor[k]!;
      if (hipRange && j.group === "hip") hz *= 1 + hipRange.gain * this.hipExcess(k, hipRange);
      this.drives[o + 4] = Math.min(MAX_SPRING_HERTZ, hz);
      this.drives[o + 5] = damping[k]!;
    }
    this.world.drive(this.jointFirst, this.jointCount, this.drives);
  }

  /** Normalised excess (0 inside) of hip joint k's current swing beyond the soft anatomical ellipse. */
  hipExcess(k: number, range: HipRange): number {
    const j = this.spec.joints[k]!;
    const s = this.state;
    const [qp, qr] = TMP_Q;
    const [d, f, l] = TMP_V;
    const pp = j.parent * BODY_STATE_FLOATS + 3;
    const pc = j.child * BODY_STATE_FLOATS + 3;
    const parentRest = this.spec.bodies[j.parent]!.quaternion;
    // Thigh direction (frame B z) in the pelvis's rest-aligned frame.
    qp.set(s[pp]!, s[pp + 1]!, s[pp + 2]!, s[pp + 3]!).multiply(qr.copy(this.rotation).multiply(parentRest).invert());
    d.set(0, 0, 1).applyQuaternion(TMP_Q[2].set(s[pc]!, s[pc + 1]!, s[pc + 2]!, s[pc + 3]!).multiply(j.frameB.quaternion)).applyQuaternion(qp.invert());
    // Character axes in world (the spec's axes are root-local).
    f.copy(this.spec.axes.forward).applyQuaternion(this.rotation);
    l.copy(this.spec.axes.left).multiplyScalar(this.spec.bodies[j.child]!.side).applyQuaternion(this.rotation);
    // Preserve the calibrated projected angles in upright lifts. As the
    // thigh approaches horizontal, one projection can shrink to zero or
    // flip by pi. Resolve the swing in the tangent plane about down there.
    const down = -d.y;
    const forward = d.dot(f);
    const lateral = d.dot(l);
    let flex = Math.atan2(forward, down);
    let abd = Math.atan2(lateral, down);
    if (down < 0.5) {
      const span = Math.hypot(forward, lateral);
      if (span > 0) {
        const radians = Math.atan2(span, down);
        const projected = THREE.MathUtils.smoothstep(down, 0, 0.5);
        flex = THREE.MathUtils.lerp(forward / span * radians, flex, projected);
        abd = THREE.MathUtils.lerp(lateral / span * radians, abd, projected);
      }
    }
    flex *= 180 / Math.PI;
    abd *= 180 / Math.PI;
    const fx = flex / (flex >= 0 ? range.flexion : range.extension);
    const ax = abd / (abd >= 0 ? range.abduction : range.adduction);
    return Math.max(0, Math.hypot(fx, ax) - 1);
  }

  /**
   * Heading of the avatar root (world): the spec's axes are root-local, so hip ranges need it.
   * Call when the root turns while physics is active (rare: the root is held while she is touched).
   */
  setRootRotation(q: THREE.Quaternion): void {
    this.rotation.copy(q);
  }

  /** World pose of body i from the current state. */
  bodyPose(i: number, p: THREE.Vector3, q: THREE.Quaternion): void {
    const o = i * BODY_STATE_FLOATS;
    const s = this.state;
    p.set(s[o]!, s[o + 1]!, s[o + 2]!);
    q.set(s[o + 3]!, s[o + 4]!, s[o + 5]!, s[o + 6]!);
  }

  get grabbedBody(): number {
    return this.grabbed;
  }

  /** Grabs body at a world point; the anchor starts there. The grip ramps in over rampS. */
  grab(body: number, worldPoint: THREE.Vector3, o: GrabOptions, rampS = 0.25): void {
    if (this.grabbed >= 0) this.release();
    const p = TMP_V[0];
    const q = TMP_Q[0];
    this.bodyPose(body, p, q);
    this.grabLocal.copy(worldPoint).sub(p).applyQuaternion(q.invert());
    const mg = this.mass * GRAVITY;
    const hertz = Math.min(MAX_SPRING_HERTZ, o.hertz * Math.sqrt(this.mass / this.masses[body]!));
    const maxForce = o.forceScale * mg;
    const height = this.spec.height * this.scale;
    this.world.grab(this.first + body, this.grabLocal.toArray(), worldPoint.toArray(), hertz, o.damping, maxForce, (o.angularFriction ?? 0.05) * mg * (height / 1.6));
    this.grabbed = body;
    this.grabRamp = { t: 0, duration: rampS, hertz, damping: o.damping, maxForce, hertzFrom: 0.25, forceFrom: 0.1 };
    if (rampS > 0) this.world.grabTune(hertz * 0.25, o.damping, maxForce * 0.1);
  }

  /** Grab point in world space (current state). */
  grabPoint(out: THREE.Vector3): THREE.Vector3 | null {
    if (this.grabbed < 0) return null;
    const q = TMP_Q[1];
    this.bodyPose(this.grabbed, out, q);
    return out.add(TMP_V[1].copy(this.grabLocal).applyQuaternion(q));
  }

  /** Moves the grab anchor toward a world target over dt (ramping the grip in). */
  grabMove(target: THREE.Vector3, dt: number): void {
    if (this.grabbed < 0) return;
    const ramp = this.grabRamp;
    if (ramp && ramp.t < ramp.duration) {
      ramp.t += dt;
      const u = Math.min(1, ramp.t / ramp.duration);
      this.world.grabTune(ramp.hertz * (ramp.hertzFrom + (1 - ramp.hertzFrom) * u), ramp.damping, ramp.maxForce * (ramp.forceFrom + (1 - ramp.forceFrom) * u));
    }
    this.world.grabMove(target.x, target.y, target.z, dt);
  }

  /**
   * Retunes the grab (a feel change, a stronger grip once she can be lifted). With rampS > 0 the
   * change ramps from the current strength over rampS, as the grip does when it starts.
   */
  grabRetune(o: GrabOptions, rampS = 0): void {
    const ramp = this.grabRamp;
    if (this.grabbed < 0 || !ramp) return;
    const mg = this.mass * GRAVITY;
    const u = ramp.duration > 0 ? Math.min(1, ramp.t / ramp.duration) : 1;
    const currentHertz = ramp.hertz * (ramp.hertzFrom + (1 - ramp.hertzFrom) * u);
    const currentForce = ramp.maxForce * (ramp.forceFrom + (1 - ramp.forceFrom) * u);
    ramp.hertz = Math.min(MAX_SPRING_HERTZ, o.hertz * Math.sqrt(this.mass / this.masses[this.grabbed]!));
    ramp.damping = o.damping;
    ramp.maxForce = o.forceScale * mg;
    if (rampS > 0) {
      ramp.t = 0;
      ramp.duration = rampS;
      ramp.hertzFrom = ramp.hertz > 0 ? Math.min(1, currentHertz / ramp.hertz) : 1;
      ramp.forceFrom = ramp.maxForce > 0 ? Math.min(1, currentForce / ramp.maxForce) : 1;
    } else if (ramp.t >= ramp.duration) this.world.grabTune(ramp.hertz, o.damping, ramp.maxForce);
  }

  /** Scales the grip's force cap by k (0..1) of its full strength: a gradual release. */
  grabFade(k: number): void {
    const ramp = this.grabRamp;
    if (this.grabbed < 0 || !ramp) return;
    ramp.t = ramp.duration;
    this.world.grabTune(ramp.hertz, ramp.damping, ramp.maxForce * Math.min(1, Math.max(0, k)));
  }

  grabForce(): number {
    return this.grabbed >= 0 ? this.world.grabForce() : 0;
  }

  release(): void {
    if (this.grabbed < 0) return;
    this.world.release();
    this.grabbed = -1;
    this.grabRamp = null;
  }

  /**
   * Pelvis support: a capped spring from a world frame (FRAME_FLOATS) toward which the hips are held,
   * with strength 0..1 of 1.5 x her weight (force) and 0.6 x m g x 1 m (torque). strength 0 disables it.
   */
  support(frame: Float32Array, strength: number, dt: number, hertz = 3): void {
    const mg = this.mass * GRAVITY;
    const hips = this.spec.index.get("hips") ?? 0;
    const k = Math.sqrt(this.mass / this.masses[hips]!);
    if (this.supportPin < 0) {
      if (strength <= 0) return;
      this.supportPin = this.world.pin(this.first + hips, frame, Math.min(MAX_SPRING_HERTZ, hertz * k), Math.min(MAX_SPRING_HERTZ, (hertz + 1) * k), 1, 0, 0);
    }
    this.world.pinUpdate(this.supportPin, frame, dt, strength * 1.5 * mg, strength * 0.6 * mg * this.scale);
  }

  /** Per-body speed limits after a step: hands and feet to maxDistalAng rad/s, every body to maxLin m/s. Returns the count clamped. */
  clampSpeeds(maxLin: number, maxDistalAng: number): number {
    for (let i = 0; i < this.n; i++) {
      const kind = this.spec.bodies[i]!.kind;
      this.speedLimits[2 * i] = maxLin;
      this.speedLimits[2 * i + 1] = kind === "hand" || kind === "foot" ? maxDistalAng : 0;
    }
    return this.world.clampSpeeds(this.first, this.n, this.speedLimits);
  }

  /**
   * Disables collision between non-jointed body pairs whose capsules overlap in the current pose (a
   * hand resting on the lap, a hand on the hip): the rest-pose filter cannot know animated contacts,
   * and two overlapping dynamic bodies are pushed apart violently. Returns the number of new filters.
   */
  filterCurrentOverlaps(margin = 0.005): number {
    const n = this.n;
    const ends: Array<[THREE.Vector3, THREE.Vector3, number]> = [];
    const p = new THREE.Vector3();
    const q = new THREE.Quaternion();
    for (let i = 0; i < n; i++) {
      this.bodyPose(i, p, q);
      ends.push(capsuleWorld(this.spec, i, p, q, this.scale));
    }
    let added = 0;
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const key = i * 64 + j;
        if (this.filtered.has(key)) continue;
        const bi = this.spec.bodies[i]!;
        const bj = this.spec.bodies[j]!;
        if (bi.parentIndex === j || bj.parentIndex === i) continue;
        const [a1, a2, ra] = ends[i]!;
        const [b1, b2, rb] = ends[j]!;
        if (segmentDistance(a1, a2, b1, b2) >= ra + rb + margin * this.scale) continue;
        this.world.disableCollision(this.first + i, this.first + j);
        this.filtered.add(key);
        added++;
      }
    }
    return added;
  }

  /** Joint anchor separation (m) per joint, from the current state. */
  separations(out: Float32Array = new Float32Array(this.spec.joints.length)): Float32Array {
    const [a, b] = TMP_V;
    const [qa, qb] = TMP_Q;
    const joints = this.spec.joints;
    for (let k = 0; k < joints.length; k++) {
      const j = joints[k]!;
      this.bodyPose(j.parent, a, qa);
      this.bodyPose(j.child, b, qb);
      const pa = TMP_V[2].copy(j.frameA.position).multiplyScalar(this.scale).applyQuaternion(qa).add(a);
      const ax = pa.x, ay = pa.y, az = pa.z;
      const pb = TMP_V[2].copy(j.frameB.position).multiplyScalar(this.scale).applyQuaternion(qb).add(b);
      out[k] = Math.hypot(ax - pb.x, ay - pb.y, az - pb.z);
    }
    return out;
  }

  /** Largest linear and angular body speed in the current state, and whether every value is finite. */
  stateHealth(): { maxLinear: number; maxAngular: number; finite: boolean } {
    const s = this.state;
    let maxLinear = 0;
    let maxAngular = 0;
    let finite = true;
    for (let i = 0; i < this.n; i++) {
      const o = i * BODY_STATE_FLOATS;
      for (let k = 0; k < BODY_STATE_FLOATS; k++) if (!Number.isFinite(s[o + k]!)) finite = false;
      maxLinear = Math.max(maxLinear, Math.hypot(s[o + 7]!, s[o + 8]!, s[o + 9]!));
      maxAngular = Math.max(maxAngular, Math.hypot(s[o + 10]!, s[o + 11]!, s[o + 12]!));
    }
    return { maxLinear, maxAngular, finite };
  }
}
