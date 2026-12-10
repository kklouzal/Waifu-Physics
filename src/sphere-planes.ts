/**
 * Batched sphere contact planes (rd_sphere_planes in native/rd_box3d.c): for many spheres at once, the
 * separating planes of the world shapes near each one. Built for keeping spring-bone tails (hair, skirts)
 * out of a world: one boundary crossing per batch, one broad-phase query over the whole batch.
 *
 * Contract per sphere (centre c, hit radius r, reach R >= r): up to `maxPlanes` planes (unit normal n, offset
 * d) of sphere, capsule and hull shapes whose surface lies within R of c, closest first. The shape is on the
 * far side of its plane (n.x <= d for every point of the shape), so n.x >= d + r keeps the sphere out of it:
 * a conservative half-space, exact for flat faces. A centre outside a shape gets the tangent plane at the
 * closest point; a centre inside a hull gets the face of least penetration (n.c - d < 0). Meshes, height
 * fields and compounds are not reported.
 *
 * Memory: the batch owns two regions in WASM memory sized for `capacity` spheres (allocated once; released
 * by dispose or with the engine). Inputs are staged in JS and copied in with one call, results copied out
 * with one call.
 */
import { PhysicsInputError, type PhysicsEngine, type PhysicsWorld } from "./engine.js";

/** Floats per sphere in the input: centre xyz, hit radius, reach, ignore mask. */
export const SPHERE_QUERY_FLOATS = 6;
/** Bodies an ignore mask can name (bit k: body ignoreFirst + k). */
export const SPHERE_IGNORE_BITS = 24;
/** Most spheres per batch and planes per sphere (RD_SQ_MAX_SPHERES, RD_SQ_MAX_PLANES). */
export const MAX_QUERY_SPHERES = 4096;
export const MAX_SPHERE_PLANES = 8;

export interface SpherePlaneFilter {
  /** Category bits of the query (matched against each shape's mask bits). Default: all. */
  categoryBits?: number;
  /** Shape categories reported (matched against each shape's category bits). Default: all. */
  maskBits?: number;
  /** Body index of ignore-mask bit 0 (default 0). */
  ignoreFirst?: number;
}

export class SpherePlaneBatch {
  /** Staged input, SPHERE_QUERY_FLOATS per sphere (see set). */
  readonly input: Float32Array;
  /** Results of the last run: per sphere the plane count, then nx ny nz d per plane. */
  readonly output: Float32Array;
  readonly stride: number;
  private count = 0;
  private inputRegion = 0;
  private outputRegion = 0;
  /** The engine owning the regions (allocated on the first run). */
  private engine: PhysicsEngine | null = null;

  constructor(
    readonly capacity: number,
    readonly maxPlanes = 4
  ) {
    if (!(Number.isInteger(capacity) && capacity > 0 && capacity <= MAX_QUERY_SPHERES)) throw new RangeError(`SpherePlaneBatch: capacity ${capacity} outside 1..${MAX_QUERY_SPHERES}`);
    if (!(Number.isInteger(maxPlanes) && maxPlanes >= 1 && maxPlanes <= MAX_SPHERE_PLANES)) throw new RangeError(`SpherePlaneBatch: maxPlanes ${maxPlanes} outside 1..${MAX_SPHERE_PLANES}`);
    this.stride = 1 + 4 * maxPlanes;
    this.input = new Float32Array(capacity * SPHERE_QUERY_FLOATS);
    this.output = new Float32Array(capacity * this.stride);
  }

  /** Spheres staged for the next run. */
  get size(): number {
    return this.count;
  }

  clear(): void {
    this.count = 0;
  }

  /** Stages a sphere; returns its index. `ignore`: bit k skips body ignoreFirst + k. */
  add(x: number, y: number, z: number, hitRadius: number, reach: number, ignore = 0): number {
    if (this.count >= this.capacity) throw new RangeError("SpherePlaneBatch: full");
    const o = this.count * SPHERE_QUERY_FLOATS;
    const v = this.input;
    v[o] = x;
    v[o + 1] = y;
    v[o + 2] = z;
    v[o + 3] = hitRadius;
    v[o + 4] = reach;
    v[o + 5] = ignore;
    return this.count++;
  }

  /**
   * Runs the staged spheres against `world` (one native call). Returns the total number of planes; the
   * engine rejecting a value (non-finite input, reach below the hit radius, an invalid mask, too many shapes
   * near the batch) throws a PhysicsInputError and leaves no results.
   */
  run(world: PhysicsWorld, filter: SpherePlaneFilter = {}): number {
    const { engine, handle } = world.native();
    if (this.engine !== engine) {
      // Regions belong to an engine: the first run, or a world of another engine, allocates them.
      this.release();
      this.inputRegion = engine.allocFloats(this.input.length);
      this.outputRegion = engine.allocFloats(this.output.length);
      this.engine = engine;
    }
    if (this.count === 0) return 0;
    engine.writeFloats(this.inputRegion, this.input, this.count * SPHERE_QUERY_FLOATS);
    const total = engine.call("rd_sphere_planes", handle, this.count, this.inputRegion, this.maxPlanes, (filter.categoryBits ?? 0xffffffff) | 0, (filter.maskBits ?? 0xffffffff) | 0, filter.ignoreFirst ?? 0, this.outputRegion);
    if (total < 0) {
      this.output.fill(0, 0, this.count * this.stride);
      throw new PhysicsInputError("spherePlanes", total);
    }
    engine.readFloats(this.outputRegion, this.output, this.count * this.stride);
    return total;
  }

  /** Number of planes found for sphere `i` in the last run. */
  planeCount(i: number): number {
    return this.output[i * this.stride]!;
  }

  /** Frees the WASM regions (the batch allocates again on its next run). */
  dispose(): void {
    this.release();
  }

  private release(): void {
    if (!this.engine) return;
    // A disposed engine freed its regions already; freeFloats ignores them then.
    this.engine.freeFloats(this.inputRegion);
    this.engine.freeFloats(this.outputRegion);
    this.engine = null;
  }
}
