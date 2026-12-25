/**
 * The Box3D WASM module and its worlds. This is the only code that talks to the native API
 * (native/rd_box3d.c); everything above it works with typed arrays and indices.
 *
 * Boundary contract: every value passed in is validated by the native shim (finite numbers, unit
 * quaternions normalised within 1e-2, positive sizes, valid indices) and a rejection throws a
 * PhysicsInputError here. Nothing reaches Box3D unchecked: its release build does not check input.
 *
 * Memory: each engine owns one scratch region in WASM memory (allocated once). Calls copy their
 * inputs into it and results out of it; no call allocates on the JS or WASM heap per frame. The heap
 * view is re-read on every call, because memory growth replaces the buffer.
 */
import createBox3DModule, { type Box3DModule } from "../wasm/box3d.mjs";

export class PhysicsInputError extends Error {
  constructor(
    readonly operation: string,
    readonly code: number
  ) {
    super(`waifu-physics: ${operation} rejected (${ERROR_TEXT[code] ?? `error ${code}`})`);
    this.name = "PhysicsInputError";
  }
}

const ERROR_TEXT: Record<number, string> = {
  [-1]: "table full",
  [-2]: "non-finite value",
  [-3]: "quaternion not unit length",
  [-4]: "invalid body or joint index",
  [-5]: "invalid parameter",
  [-6]: "invalid state"
};

/** @internal A native result: a negative code (a rejection) throws a PhysicsInputError for `operation`. */
export function checkCode(operation: string, code: number): number {
  if (code < 0) throw new PhysicsInputError(operation, code);
  return code;
}

/** Body state layout used by read/setBodies: position (3), rotation x y z w (4), linear (3) and angular (3) velocity. */
export const BODY_STATE_FLOATS = 13;
/** Frame layout used by track/pins: position (3), rotation x y z w (4). */
export const FRAME_FLOATS = 7;
/** Joint drive layout: target (spherical: quaternion x y z w; revolute: angle, 0, 0, 0), hertz, damping ratio. */
export const DRIVE_FLOATS = 6;

const SCRATCH_FLOATS = 4096;

/**
 * Bodies a world holds at once (RD_MAX_BODIES in native/rd_box3d.c). Destroyed bodies free their slots
 * (and their joints', pins' and grab's), which later bodies reuse: an index is valid until its body is
 * destroyed, and must then be forgotten by its owner.
 */
export const MAX_WORLD_BODIES = 512;
/** Joints a world holds at once (RD_MAX_JOINTS). */
export const MAX_WORLD_JOINTS = 1024;
/** Support pins a world holds at once (RD_MAX_PINS). */
export const MAX_WORLD_PINS = 8;
/** Collision categories the native defaults give static boxes and capsules (rd_add_static_box, rd_add_capsule). */
export const DEFAULT_CATEGORY = { static: 1, ragdoll: 2 } as const;

export type WasmSource = BufferSource | Response | PromiseLike<Response | BufferSource>;

export interface LoadPhysicsEngineOptions {
  /** The SIMD module bytes or response (preferred when the runtime supports wasm SIMD). */
  simd: WasmSource | (() => WasmSource);
  /** The scalar module bytes or response (runtimes without wasm SIMD). */
  scalar: WasmSource | (() => WasmSource);
  /** Force a build (tests); default: SIMD when supported. */
  prefer?: "simd" | "scalar";
}

/** True when the runtime validates a wasm SIMD module (v128). */
export function wasmSimdSupported(): boolean {
  // (module (func (result v128) i32.const 0 i8x16.splat i8x16.popcnt))
  const bytes = new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 10, 1, 8, 0, 65, 0, 253, 15, 253, 98, 11]);
  try {
    return WebAssembly.validate(bytes);
  } catch {
    return false;
  }
}

async function instantiate(source: WasmSource, imports: WebAssembly.Imports): Promise<WebAssembly.WebAssemblyInstantiatedSource> {
  const resolved = await source;
  if (typeof Response !== "undefined" && resolved instanceof Response) {
    if (!resolved.ok) throw new Error(`waifu-physics: wasm fetch failed (${resolved.status} ${resolved.url})`);
    if (typeof WebAssembly.instantiateStreaming === "function" && resolved.headers.get("content-type")?.startsWith("application/wasm")) {
      return WebAssembly.instantiateStreaming(resolved, imports);
    }
    return WebAssembly.instantiate(await resolved.arrayBuffer(), imports);
  }
  return WebAssembly.instantiate(resolved as BufferSource, imports);
}

/** Loads and instantiates the module once; worlds are created from the returned engine. */
export async function loadPhysicsEngine(options: LoadPhysicsEngineOptions): Promise<PhysicsEngine> {
  const started = performance.now();
  const build = options.prefer ?? (wasmSimdSupported() ? "simd" : "scalar");
  const chosen = build === "simd" ? options.simd : options.scalar;
  const source = typeof chosen === "function" ? chosen() : chosen;
  // Emscripten can throw in receive() for valid WebAssembly with incompatible exports.
  // Its module promise then stays pending, so forward failures from either stage to the race.
  let rejectLoad: (error: unknown) => void = () => undefined;
  const failed = new Promise<never>((_resolve, reject) => (rejectLoad = reject));
  const created = createBox3DModule({
    instantiateWasm(imports, receive) {
      instantiate(source, imports)
        .then((result) => receive(result.instance, result.module))
        .catch((error: unknown) => rejectLoad(new Error(`waifu-physics: wasm instantiation failed (${build} build): ${error instanceof Error ? error.message : String(error)}`, { cause: error })));
      return {};
    },
    printErr: (text) => console.warn("[box3d]", text)
  });
  const module = await Promise.race([created, failed]);
  // Minified exports are positional. Reject a stale binary before the
  // first allocation can dispatch through a mismatched loader.
  // rd_world_create took 9 parameters before the soft contact tuning, rd_chains_add_driver 3 before soft colliders (an
  // older binary would drop them silently).
  if (typeof module._malloc !== "function" || typeof module._rd_spherical_parent !== "function" || typeof module._rd_revolute_parent !== "function" || module._rd_world_create?.length !== 12 || module._rd_chains_add_driver?.length !== 4) {
    throw new Error("waifu-physics: WASM binary does not match the loader");
  }
  return new PhysicsEngine(module, build, performance.now() - started);
}

export class PhysicsEngine {
  private readonly scratch: number;
  /** Regions from allocFloats still held (freed with the engine). */
  private readonly regions = new Set<number>();
  private disposed = false;
  private readonly worlds = new Set<PhysicsWorld>();

  constructor(
    private readonly module: Box3DModule,
    /** Which module build is running. */
    readonly build: "simd" | "scalar",
    /** Fetch + compile + instantiate time (ms). */
    readonly loadMs: number
  ) {
    this.scratch = module._malloc(SCRATCH_FLOATS * 4);
    if (!this.scratch) throw new Error("waifu-physics: scratch allocation failed");
  }

  /** WASM memory in use (bytes): the high-water mark, since wasm memory never shrinks. */
  get memoryBytes(): number {
    return this.module.HEAPF32.buffer.byteLength;
  }

  get worldCount(): number {
    return this.worlds.size;
  }

  createWorld(options: WorldOptions = {}): PhysicsWorld {
    if (this.disposed) throw new Error("waifu-physics: engine disposed");
    const g = options.gravity ?? [0, -9.81, 0];
    const subSteps = options.subSteps ?? 16;
    const soft = options.softContact;
    const handle = this.call("rd_world_create", g[0], g[1], g[2], subSteps, options.contactHertz ?? 0, options.maxLinearSpeed ?? 0, options.constraintHertz ?? 0, options.constraintDamping ?? 0, options.enableSleep ? 1 : 0, soft?.hertz ?? 0, soft?.dampingRatio ?? 0, soft?.pushSpeed ?? 0);
    // 0: invalid options, or Box3D's world table is full (worlds that were never disposed).
    if (!handle) throw new PhysicsInputError("createWorld", -5);
    const world = new PhysicsWorld(this, handle, () => this.worlds.delete(world));
    this.worlds.add(world);
    return world;
  }

  /** @internal */
  call(name: string, ...args: number[]): number {
    const fn = this.module[`_${name}` as `_rd_${string}`];
    if (!fn) throw new Error(`waifu-physics: the module has no ${name}`);
    return fn(...args);
  }

  /** @internal Copies values into scratch at a float offset; returns the byte pointer. */
  put(offset: number, values: ArrayLike<number>, count = values.length): number {
    if (offset + count > SCRATCH_FLOATS) throw new Error("waifu-physics: scratch overflow");
    if (count > values.length) throw new Error(`waifu-physics: ${values.length} values given, ${count} needed`);
    const heap = this.module.HEAPF32;
    const base = this.scratch / 4 + offset;
    if (values instanceof Float32Array) heap.set(count === values.length ? values : values.subarray(0, count), base);
    else for (let i = 0; i < count; i++) heap[base + i] = values[i]!;
    return this.pointer(offset);
  }

  /** @internal */
  pointer(offset: number): number {
    return this.scratch + offset * 4;
  }

  /** @internal Copies count floats out of scratch at a float offset. */
  take(offset: number, out: Float32Array, count = out.length): void {
    this.readFloats(this.pointer(offset), out, count);
  }

  /**
   * @internal A region of `count` floats in WASM memory for a batch API larger than the scratch region
   * (sphere-query.ts); returns its byte pointer. Released by freeFloats or with the engine.
   */
  allocFloats(count: number): number {
    if (this.disposed) throw new Error("waifu-physics: engine disposed");
    if (!(Number.isInteger(count) && count > 0)) throw new Error(`waifu-physics: invalid region size ${count}`);
    const pointer = this.module._malloc(count * 4);
    if (!pointer) throw new Error("waifu-physics: region allocation failed");
    this.regions.add(pointer);
    return pointer;
  }

  /** @internal */
  freeFloats(pointer: number): void {
    if (this.disposed || !this.regions.delete(pointer)) return;
    this.module._free(pointer);
  }

  /** @internal Copies count floats into a region at its float offset (the heap view is read now: memory may have grown). */
  writeFloats(pointer: number, values: Float32Array, count: number, offset = 0): void {
    this.module.HEAPF32.set(values.subarray(0, count), pointer / 4 + offset);
  }

  /** @internal Copies count floats out of a region. */
  readFloats(pointer: number, out: Float32Array, count: number): void {
    const base = pointer / 4;
    out.set(this.module.HEAPF32.subarray(base, base + count));
  }

  /** Destroys every world and frees the scratch region (the module stays loaded for the page). */
  dispose(): void {
    if (this.disposed) return;
    for (const world of [...this.worlds]) world.dispose();
    for (const pointer of this.regions) this.module._free(pointer);
    this.regions.clear();
    this.module._free(this.scratch);
    this.disposed = true;
  }
}

export interface WorldOptions {
  gravity?: readonly [number, number, number];
  /** Solver substeps per step (default 16). */
  subSteps?: number;
  /** Contact stiffness (Hz); 0 keeps Box3D's default. */
  contactHertz?: number;
  /**
   * Contacts between chain links and `soft` colliders of chain sets (ChainColliderDef.soft; a local Box3D
   * modification, see THIRD_PARTY_NOTICES.md): their own stiffness (Hz), damping ratio and push-out speed (m/s) instead
   * of the regular contact's. Each 0 or absent takes the regular contact's value (Box3D: 30 Hz, ratio 10, 3 m/s).
   */
  softContact?: { hertz?: number; dampingRatio?: number; pushSpeed?: number };
  maxLinearSpeed?: number;
  /** Joint constraint stiffness (Hz); Box3D clamps it at a quarter of the substep rate. 0: Box3D's default. */
  constraintHertz?: number;
  constraintDamping?: number;
  enableSleep?: boolean;
}

export interface CapsuleOptions {
  /** Capsule segment end points in body-local coordinates. */
  c1: ArrayLike<number>;
  c2: ArrayLike<number>;
  radius: number;
  density: number;
  friction?: number;
  linearDamping?: number;
  angularDamping?: number;
  bullet?: boolean;
  kinematic?: boolean;
  /** Default true. false: created out of the simulation (no broad-phase, solver or contacts) until setEnabled. */
  enabled?: boolean;
}

/** Body type of addBody. */
export type BodyType = "static" | "kinematic" | "dynamic";

export interface BodyOptions {
  type: BodyType;
  linearDamping?: number;
  angularDamping?: number;
  gravityScale?: number;
  /** Sleep speed threshold (m/s); default Box3D's (0.05). */
  sleepThreshold?: number;
  /** Continuous collision against dynamic and kinematic bodies too (static ones always): small fast props. */
  bullet?: boolean;
  /** Default true. */
  enableSleep?: boolean;
}

/** A body-local shape for addShape. Hull points: 4..1024 (the hull keeps at most 32 vertices). */
export type ShapeSpec =
  | { kind: "box"; centre?: ArrayLike<number>; rotation?: ArrayLike<number>; half: ArrayLike<number> }
  | { kind: "capsule"; c1: ArrayLike<number>; c2: ArrayLike<number>; radius: number }
  | { kind: "sphere"; centre?: ArrayLike<number>; radius: number }
  | { kind: "hull"; points: ArrayLike<number> };

export interface ShapeMaterial {
  /** kg/m^3; must be > 0 on a dynamic body. */
  density: number;
  friction?: number;
  restitution?: number;
  rollingResistance?: number;
}

/** Collision filter: a shape pair collides when each one's category is in the other's mask. */
export interface CollisionFilter {
  category: number;
  mask: number;
}

export const HULL_MAX_POINTS = 1024;

export interface RayHit {
  body: number;
  point: [number, number, number];
  normal: [number, number, number];
  fraction: number;
}

/** One Box3D world. Indices returned by add* calls address its bodies and joints. */
export class PhysicsWorld {
  private alive = true;
  private readonly hit = new Float32Array(7);

  constructor(
    private readonly engine: PhysicsEngine,
    private readonly handle: number,
    private readonly onDispose: () => void
  ) {}

  get disposed(): boolean {
    return !this.alive;
  }

  /** @internal The engine and native handle, for batch APIs in their own modules (chains.ts, sphere-query.ts). */
  native(): { engine: PhysicsEngine; handle: number } {
    return { engine: this.live(), handle: this.handle };
  }

  private live(): PhysicsEngine {
    if (!this.alive) throw new Error("waifu-physics: world disposed");
    return this.engine;
  }

  addStaticBox(frame: ArrayLike<number>, half: ArrayLike<number>, friction = 0.6): number {
    const e = this.live();
    return checkCode("addStaticBox", e.call("rd_add_static_box", this.handle, e.put(0, frame, 7), e.put(8, half, 3), friction));
  }

  addCapsule(frame: ArrayLike<number>, o: CapsuleOptions): number {
    const e = this.live();
    const params = [o.c1[0]!, o.c1[1]!, o.c1[2]!, o.c2[0]!, o.c2[1]!, o.c2[2]!, o.radius, o.density, o.friction ?? 0.6, o.linearDamping ?? 0.05, o.angularDamping ?? 0.1, o.bullet ? 1 : 0];
    return checkCode("addCapsule", e.call("rd_add_capsule", this.handle, e.put(0, frame, 7), e.put(8, params), o.kinematic ? 1 : 0, o.enabled === false ? 0 : 1));
  }

  destroyBody(body: number): void {
    checkCode("destroyBody", this.live().call("rd_destroy_body", this.handle, body));
  }

  mass(body: number): number {
    const m = this.live().call("rd_body_mass", this.handle, body);
    if (m < 0) throw new PhysicsInputError("mass", -4);
    return m;
  }

  /** frames: frame A then frame B (14 floats, body-local). */
  addSpherical(a: number, b: number, frames: ArrayLike<number>, cone: number, twistLo: number, twistHi: number, friction: number): number {
    const e = this.live();
    return checkCode("addSpherical", e.call("rd_add_spherical", this.handle, a, b, e.put(0, frames, 14), e.put(16, [cone, twistLo, twistHi, friction])));
  }

  /** Parent-local spherical frame orientation (xyzw). Preserves both anchors. */
  setSphericalParent(joint: number, rotation: ArrayLike<number>): void {
    this.setJointParent(joint, rotation, "spherical");
  }

  /** Reorient a joint in the parent frame, retaining the original anchor. */
  setJointParent(joint: number, rotation: ArrayLike<number>, type: "spherical" | "revolute"): void {
    const e = this.live();
    const operation = type === "spherical" ? "setSphericalParent" : "setRevoluteParent";
    if (!Number.isInteger(joint) || joint < 0 || joint >= MAX_WORLD_JOINTS) throw new PhysicsInputError(operation, -4);
    if (type !== "spherical" && type !== "revolute") throw new PhysicsInputError(operation, -5);
    checkCode(operation, e.call(type === "spherical" ? "rd_spherical_parent" : "rd_revolute_parent", this.handle, joint, e.put(0, rotation, 4)));
  }

  addRevolute(a: number, b: number, frames: ArrayLike<number>, lower: number, upper: number, friction: number): number {
    const e = this.live();
    return checkCode("addRevolute", e.call("rd_add_revolute", this.handle, a, b, e.put(0, frames, 14), e.put(16, [lower, upper, friction])));
  }

  disableCollision(a: number, b: number): number {
    return checkCode("disableCollision", this.live().call("rd_disable_collision", this.handle, a, b));
  }

  /** Sets the drives of joints [first, first + count) from DRIVE_FLOATS per joint. */
  drive(first: number, count: number, drives: Float32Array): void {
    const e = this.live();
    checkCode("drive", e.call("rd_drive", this.handle, first, count, e.put(0, drives, count * DRIVE_FLOATS)));
  }

  setKinematic(first: number, count: number, kinematic: boolean): void {
    checkCode("setKinematic", this.live().call("rd_set_kinematic", this.handle, first, count, kinematic ? 1 : 0));
  }

  /** Teleports bodies [first, first + count) to BODY_STATE_FLOATS states (pose and velocities). */
  setBodies(first: number, count: number, states: Float32Array): void {
    const e = this.live();
    checkCode("setBodies", e.call("rd_set_bodies", this.handle, first, count, e.put(0, states, count * BODY_STATE_FLOATS)));
  }

  /** Moves kinematic bodies toward target frames (FRAME_FLOATS each) over timeStep, with matching velocities. */
  track(first: number, count: number, frames: Float32Array, timeStep: number): void {
    const e = this.live();
    checkCode("track", e.call("rd_track", this.handle, first, count, e.put(0, frames, count * FRAME_FLOATS), timeStep));
  }

  /** Reads BODY_STATE_FLOATS per body for bodies [first, first + count) into out. */
  read(first: number, count: number, out: Float32Array): void {
    const e = this.live();
    checkCode("read", e.call("rd_read", this.handle, first, count, e.pointer(0)));
    e.take(0, out, count * BODY_STATE_FLOATS);
  }

  /** Clamps body speeds (2 floats per body: linear m/s, angular rad/s; <= 0 none). Returns the number clamped. */
  clampSpeeds(first: number, count: number, limits: Float32Array): number {
    const e = this.live();
    return checkCode("clampSpeeds", e.call("rd_clamp_speeds", this.handle, first, count, e.put(0, limits, 2 * count)));
  }

  step(timeStep: number): void {
    checkCode("step", this.live().call("rd_step", this.handle, timeStep));
  }

  awakeBodyCount(): number {
    return checkCode("awakeBodyCount", this.live().call("rd_awake_body_count", this.handle));
  }

  /** Attaches the grab ("hand of god") to a body-local point, its anchor at target. */
  grab(body: number, local: ArrayLike<number>, target: ArrayLike<number>, hertz: number, damping: number, maxForce: number, maxTorque: number): void {
    const e = this.live();
    const params = [local[0]!, local[1]!, local[2]!, target[0]!, target[1]!, target[2]!, hertz, damping, maxForce, maxTorque];
    checkCode("grab", e.call("rd_grab", this.handle, body, e.put(0, params)));
  }

  grabMove(x: number, y: number, z: number, timeStep: number): void {
    checkCode("grabMove", this.live().call("rd_grab_move", this.handle, x, y, z, timeStep));
  }

  grabTune(hertz: number, damping: number, maxForce: number): void {
    checkCode("grabTune", this.live().call("rd_grab_tune", this.handle, hertz, damping, maxForce));
  }

  grabForce(): number {
    return this.live().call("rd_grab_force", this.handle);
  }

  release(): void {
    this.live().call("rd_release", this.handle);
  }

  /** A support pin on a body: a kinematic anchor with capped linear/angular springs. Returns its slot. */
  pin(body: number, frame: ArrayLike<number>, linHertz: number, angHertz: number, damping: number, maxForce: number, maxTorque: number): number {
    const e = this.live();
    return checkCode("pin", e.call("rd_pin", this.handle, body, e.put(0, frame, 7), e.put(8, [linHertz, angHertz, damping, maxForce, maxTorque])));
  }

  pinUpdate(pin: number, frame: ArrayLike<number>, timeStep: number, maxForce: number, maxTorque: number): void {
    const e = this.live();
    checkCode("pinUpdate", e.call("rd_pin_update", this.handle, pin, e.put(0, frame, 7), timeStep, maxForce, maxTorque));
  }

  // --- Persistent scenes and rigid bodies (native section "Persistent scenes and rigid bodies") ---

  /** Moves allocation to the first run of n free body slots: the next n bodies get contiguous indices. Returns its first index. */
  reserveBodies(n: number): number {
    return checkCode("reserveBodies", this.live().call("rd_reserve_bodies", this.handle, n));
  }

  /** The same for joints. */
  reserveJoints(n: number): number {
    return checkCode("reserveJoints", this.live().call("rd_reserve_joints", this.handle, n));
  }

  /** A body without shapes at a world frame (FRAME_FLOATS); add shapes with addShape. */
  addBody(frame: ArrayLike<number>, o: BodyOptions): number {
    const e = this.live();
    const params = [o.linearDamping ?? 0, o.angularDamping ?? 0, o.gravityScale ?? 1, o.sleepThreshold ?? 0, o.bullet ? 1 : 0, o.enableSleep === false ? 0 : 1];
    const type = o.type === "static" ? 0 : o.type === "kinematic" ? 1 : 2;
    return checkCode("addBody", e.call("rd_add_body", this.handle, e.put(0, frame, 7), e.put(8, params), type));
  }

  /** Adds a shape (mass from its density on a dynamic body). */
  addShape(body: number, shape: ShapeSpec, material: ShapeMaterial, filter: CollisionFilter): void {
    const e = this.live();
    let geom: ArrayLike<number>;
    let kind: number;
    let count = 1;
    switch (shape.kind) {
      case "box": {
        const c = shape.centre ?? [0, 0, 0];
        const q = shape.rotation ?? [0, 0, 0, 1];
        geom = [c[0]!, c[1]!, c[2]!, q[0]!, q[1]!, q[2]!, q[3]!, shape.half[0]!, shape.half[1]!, shape.half[2]!];
        kind = 1;
        break;
      }
      case "capsule":
        geom = [shape.c1[0]!, shape.c1[1]!, shape.c1[2]!, shape.c2[0]!, shape.c2[1]!, shape.c2[2]!, shape.radius];
        kind = 2;
        break;
      case "sphere": {
        const c = shape.centre ?? [0, 0, 0];
        geom = [c[0]!, c[1]!, c[2]!, shape.radius];
        kind = 3;
        break;
      }
      case "hull":
        if (shape.points.length % 3 !== 0 || shape.points.length > 3 * HULL_MAX_POINTS) throw new PhysicsInputError("addShape", -5);
        geom = shape.points;
        count = shape.points.length / 3;
        kind = 4;
        break;
    }
    const m = [material.density, material.friction ?? 0.6, material.restitution ?? 0, material.rollingResistance ?? 0];
    const material4 = 3 * HULL_MAX_POINTS + 8;
    checkCode("addShape", e.call("rd_add_shape", this.handle, body, kind, e.put(0, geom), count, e.put(material4, m), filter.category | 0, filter.mask | 0));
  }

  /** Collision filter of every shape of bodies [first, first + count). */
  setFilter(first: number, count: number, filter: CollisionFilter): void {
    checkCode("setFilter", this.live().call("rd_set_filter", this.handle, first, count, filter.category | 0, filter.mask | 0));
  }

  /**
   * Puts bodies [first, first + count) into the simulation (their shapes join the broad-phase where they are now; a joint
   * joins the solver once both its bodies are in) or takes them out of it (contacts, proxies and joints go; the bodies
   * keep their pose, shapes and joints).
   */
  setEnabled(first: number, count: number, enabled: boolean): void {
    checkCode("setEnabled", this.live().call("rd_set_enabled", this.handle, first, count, enabled ? 1 : 0));
  }

  /** Whether bodies [first, first + count) may sleep. */
  setSleepEnabled(first: number, count: number, enabled: boolean): void {
    checkCode("setSleepEnabled", this.live().call("rd_set_sleep_enabled", this.handle, first, count, enabled ? 1 : 0));
  }

  /** Wakes a body (and its island), or puts it to sleep. */
  setAwake(body: number, awake: boolean): void {
    checkCode("setAwake", this.live().call("rd_set_awake", this.handle, body, awake ? 1 : 0));
  }

  /** Awake state per body of [first, first + count) into out (1 awake, 0 asleep or static, -1 free slot); returns the number awake. */
  awakeStates(first: number, count: number, out: Float32Array): number {
    const e = this.live();
    const awake = checkCode("awakeStates", e.call("rd_awake_states", this.handle, first, count, e.pointer(0)));
    e.take(0, out, count);
    return awake;
  }

  /** Sets a dynamic body's mass (kg), scaling its inertia with it (a prop's real mass whatever its hull's volume). */
  setMass(body: number, kg: number): void {
    checkCode("setMass", this.live().call("rd_set_mass", this.handle, body, kg));
  }

  /** Removes a support pin; its slot is reused. */
  unpin(pin: number): void {
    checkCode("unpin", this.live().call("rd_unpin", this.handle, pin));
  }

  /** Closest hit of a ray (origin, translation) against ragdoll bodies, or null. */
  raycast(origin: ArrayLike<number>, translation: ArrayLike<number>): RayHit | null {
    const e = this.live();
    e.put(0, origin, 3);
    e.put(3, translation, 3);
    const body = e.call("rd_raycast", this.handle, e.pointer(0), e.pointer(8));
    if (body === -1) return null;
    checkCode("raycast", body);
    e.take(8, this.hit, 7);
    const h = this.hit;
    return { body, point: [h[0]!, h[1]!, h[2]!], normal: [h[3]!, h[4]!, h[5]!], fraction: h[6]! };
  }

  dispose(): void {
    if (!this.alive) return;
    this.engine.call("rd_world_destroy", this.handle);
    this.alive = false;
    this.onDispose();
  }
}
