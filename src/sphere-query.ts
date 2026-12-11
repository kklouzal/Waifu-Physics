/**
 * Batched sphere queries (rd_sphere_query in native/rd_box3d.c): for many spheres at once, the world shapes
 * near each one, in a form the caller collides against exactly, many times per frame, without crossing the
 * WASM boundary again. Built for keeping spring-bone tails (hair, skirts) out of a world: one boundary
 * crossing and one broad-phase query per batch.
 *
 * Per sphere (centre c, hit radius r, reach R >= r): up to `maxEntries` entries, closest shape first, for the
 * shapes whose surface lies within R of c:
 * - a shape reference into the batch's shape table (spheres, capsules, boxes: their world pose and geometry),
 *   for which `shapePlane` gives the exact separating plane at any point, with a previous point to pick the
 *   side a deep point entered from;
 * - or, for convex hulls other than boxes, a fixed separating plane (normal n, offset d; the shape lies on its
 *   far side): the tangent plane at the point closest to c, or from inside, the face of least penetration.
 * A sphere at point x is clear of a plane when n.x >= d + r. Meshes, height fields and compounds are not
 * reported.
 *
 * Memory: the batch owns three regions in WASM memory (inputs, entries, shape table) sized for `capacity`
 * spheres, allocated on the first run and released by dispose or with the engine. Inputs are staged in JS and
 * copied in with one call; results are copied out with one call each.
 */
import { PhysicsInputError, type PhysicsEngine, type PhysicsWorld } from "./engine.js";

/** Floats per sphere in the input: centre xyz, hit radius, reach, ignore mask. */
export const SPHERE_QUERY_FLOATS = 6;
/** Floats per entry: kind, then a shape index (kind ENTRY_SHAPE) or a plane's normal and offset (ENTRY_PLANE). */
export const SPHERE_ENTRY_FLOATS = 5;
/** Floats per shape-table record: kind, world position xyz, rotation xyzw, body-local geometry (8). */
export const SPHERE_SHAPE_FLOATS = 16;
export const ENTRY_SHAPE = 1;
export const ENTRY_PLANE = 2;
export const SHAPE_SPHERE = 1;
export const SHAPE_CAPSULE = 2;
export const SHAPE_BOX = 3;
/** Bodies an ignore mask can name (bit k: body ignoreFirst + k). */
export const SPHERE_IGNORE_BITS = 24;
/** Most spheres per batch, entries per sphere and shapes per batch (RD_SQ_MAX_SPHERES, _ENTRIES, _CANDIDATES). */
export const MAX_QUERY_SPHERES = 4096;
export const MAX_SPHERE_ENTRIES = 8;
export const MAX_QUERY_SHAPES = 256;

export interface SphereQueryFilter {
  /** Category bits of the query (matched against each shape's mask bits). Default: all. */
  categoryBits?: number;
  /** Shape categories reported (matched against each shape's category bits). Default: all. */
  maskBits?: number;
  /** Body index of ignore-mask bit 0 (default 0). */
  ignoreFirst?: number;
}

/** A separating plane n.x = d (world), and the signed distance of the point it was computed for. */
export interface ContactPlane {
  nx: number;
  ny: number;
  nz: number;
  d: number;
  /** Signed distance of the point from the surface (negative inside). */
  separation: number;
}

export class SphereQueryBatch {
  /** Staged input, SPHERE_QUERY_FLOATS per sphere (see add). */
  readonly input: Float32Array;
  /** Results of the last run: per sphere the entry count, then SPHERE_ENTRY_FLOATS per entry. */
  readonly entries: Float32Array;
  /** Shape table of the last run (SPHERE_SHAPE_FLOATS per shape); `shapeCount` records are valid. */
  readonly shapes = new Float32Array(MAX_QUERY_SHAPES * SPHERE_SHAPE_FLOATS);
  readonly stride: number;
  shapeCount = 0;
  private count = 0;
  private inputRegion = 0;
  private entryRegion = 0;
  private shapeRegion = 0;
  /** The engine owning the regions (allocated on the first run). */
  private engine: PhysicsEngine | null = null;

  constructor(
    readonly capacity: number,
    readonly maxEntries = 4
  ) {
    if (!(Number.isInteger(capacity) && capacity > 0 && capacity <= MAX_QUERY_SPHERES)) throw new RangeError(`SphereQueryBatch: capacity ${capacity} outside 1..${MAX_QUERY_SPHERES}`);
    if (!(Number.isInteger(maxEntries) && maxEntries >= 1 && maxEntries <= MAX_SPHERE_ENTRIES)) throw new RangeError(`SphereQueryBatch: maxEntries ${maxEntries} outside 1..${MAX_SPHERE_ENTRIES}`);
    this.stride = 1 + SPHERE_ENTRY_FLOATS * maxEntries;
    this.input = new Float32Array(capacity * SPHERE_QUERY_FLOATS);
    this.entries = new Float32Array(capacity * this.stride);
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
    if (this.count >= this.capacity) throw new RangeError("SphereQueryBatch: full");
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
   * Runs the staged spheres against `world` (one native call). The engine rejecting a value (non-finite
   * input, reach below the hit radius, an invalid mask, too many shapes near the batch) throws a
   * PhysicsInputError and leaves no results.
   */
  run(world: PhysicsWorld, filter: SphereQueryFilter = {}): void {
    const { engine, handle } = world.native();
    if (this.engine !== engine) {
      // Regions belong to an engine: the first run, or a world of another engine, allocates them.
      this.release();
      this.inputRegion = engine.allocFloats(this.input.length);
      this.entryRegion = engine.allocFloats(this.entries.length);
      this.shapeRegion = engine.allocFloats(this.shapes.length);
      this.engine = engine;
    }
    this.shapeCount = 0;
    if (this.count === 0) return;
    engine.writeFloats(this.inputRegion, this.input, this.count * SPHERE_QUERY_FLOATS);
    const shapes = engine.call("rd_sphere_query", handle, this.count, this.inputRegion, this.maxEntries, (filter.categoryBits ?? 0xffffffff) | 0, (filter.maskBits ?? 0xffffffff) | 0, filter.ignoreFirst ?? 0, this.entryRegion, this.shapeRegion);
    if (shapes < 0) {
      for (let i = 0; i < this.count; i++) this.entries[i * this.stride] = 0;
      throw new PhysicsInputError("sphereQuery", shapes);
    }
    engine.readFloats(this.entryRegion, this.entries, this.count * this.stride);
    if (shapes > 0) engine.readFloats(this.shapeRegion, this.shapes, shapes * SPHERE_SHAPE_FLOATS);
    this.shapeCount = shapes;
  }

  /** Number of entries for sphere `i` in the last run. */
  entryCount(i: number): number {
    return this.entries[i * this.stride]!;
  }

  /**
   * The separating plane of table shape `shape` for the point (x, y, z): through the closest surface point
   * with the normal toward the point; for a point inside, the exit nearest to it, or when `from` (a point
   * known to be outside, e.g. where it was a frame ago) is given, the face it entered through (no tunnelling
   * through thin boxes). With `from`, a box the straight path from `from` to the point passed right through
   * also gives the face entered (negative separation: the point is behind it). Writes `out` and returns it.
   */
  shapePlane(shape: number, x: number, y: number, z: number, out: ContactPlane, from?: { x: number; y: number; z: number }): ContactPlane {
    const s = this.shapes;
    const o = shape * SPHERE_SHAPE_FLOATS;
    const px = s[o + 1]!, py = s[o + 2]!, pz = s[o + 3]!;
    const qx = s[o + 4]!, qy = s[o + 5]!, qz = s[o + 6]!, qw = s[o + 7]!;
    // Point and `from` in body space (inverse rotation).
    toLocal(qx, qy, qz, qw, x - px, y - py, z - pz, local);
    const haveFrom = from !== undefined;
    if (haveFrom) toLocal(qx, qy, qz, qw, from.x - px, from.y - py, from.z - pz, fromLocal);
    const kind = s[o]!;
    let nx = 0, ny = 1, nz = 0, d: number, sep: number;
    if (kind === SHAPE_BOX) {
      const cx = s[o + 8]!, cy = s[o + 9]!, cz = s[o + 10]!;
      const hx = s[o + 11]!, hy = s[o + 12]!, hz = s[o + 13]!;
      const lx = local[0]! - cx, ly = local[1]! - cy, lz = local[2]! - cz;
      const ex = Math.abs(lx) - hx, ey = Math.abs(ly) - hy, ez = Math.abs(lz) - hz;
      const inside = !(ex > 0 || ey > 0 || ez > 0);
      // The face the segment from `from` (outside) to the point entered the box through, if it did: for a point
      // inside (no tunnelling through a thin box's midplane) and for a point that passed right through it (a
      // thin board crossed in one step). -1: none.
      let axis = -1;
      let sign = 1;
      if (haveFrom) {
        const fx = fromLocal[0]! - cx, fy = fromLocal[1]! - cy, fz = fromLocal[2]! - cz;
        if (Math.abs(fx) > hx || Math.abs(fy) > hy || Math.abs(fz) > hz) {
          // Slab test: the segment is inside the box between the latest entry and the earliest exit.
          slab.enter = -Infinity;
          slab.exit = Infinity;
          slab.axis = -1;
          slabAxis(0, fx, lx, hx);
          slabAxis(1, fy, ly, hy);
          slabAxis(2, fz, lz, hz);
          axis = slab.axis;
          sign = slab.sign;
          const enter = slab.enter, exit = slab.exit;
          if (!(enter <= exit && enter >= 0 && enter <= 1)) axis = -1;
        }
      }
      if (!inside && axis < 0) {
        // Outside: the closest point on the box; the normal from it toward the point.
        const dx = lx - clamp(lx, hx), dy = ly - clamp(ly, hy), dz = lz - clamp(lz, hz);
        sep = Math.hypot(dx, dy, dz);
        nx = dx / sep;
        ny = dy / sep;
        nz = dz / sep;
        d = nx * (lx - dx + cx) + ny * (ly - dy + cy) + nz * (lz - dz + cz);
      } else {
        // Inside, or passed through: the face entered through, else (inside, no history) the least penetration.
        if (axis < 0) {
          axis = ex >= ey && ex >= ez ? 0 : ey >= ez ? 1 : 2;
          sign = axis === 0 ? Math.sign(lx) || 1 : axis === 1 ? Math.sign(ly) || 1 : Math.sign(lz) || 1;
        }
        nx = axis === 0 ? sign : 0;
        ny = axis === 1 ? sign : 0;
        nz = axis === 2 ? sign : 0;
        const half = axis === 0 ? hx : axis === 1 ? hy : hz;
        d = nx * cx + ny * cy + nz * cz + half;
        sep = nx * (lx + cx) + ny * (ly + cy) + nz * (lz + cz) - d;
      }
    } else {
      // Sphere or capsule: the closest core point, the normal from it (from `from`'s side when the point sits
      // on the core or crossed it).
      let ax = s[o + 8]!, ay = s[o + 9]!, az = s[o + 10]!;
      let radius = s[o + 11]!;
      if (kind === SHAPE_CAPSULE) {
        const bx = s[o + 11]!, by = s[o + 12]!, bz = s[o + 13]!;
        radius = s[o + 14]!;
        const ux = bx - ax, uy = by - ay, uz = bz - az;
        const len2 = ux * ux + uy * uy + uz * uz;
        const t = len2 > 0 ? Math.min(1, Math.max(0, ((local[0]! - ax) * ux + (local[1]! - ay) * uy + (local[2]! - az) * uz) / len2)) : 0;
        ax += t * ux;
        ay += t * uy;
        az += t * uz;
      }
      let vx = local[0]! - ax, vy = local[1]! - ay, vz = local[2]! - az;
      const dist = Math.hypot(vx, vy, vz);
      sep = dist - radius;
      if (haveFrom && sep < 0) {
        const wx = fromLocal[0]! - ax, wy = fromLocal[1]! - ay, wz = fromLocal[2]! - az;
        if (vx * wx + vy * wy + vz * wz < 0 || dist < 1e-6) {
          vx = wx;
          vy = wy;
          vz = wz;
        }
      }
      const n = Math.hypot(vx, vy, vz);
      if (n > 1e-9) {
        nx = vx / n;
        ny = vy / n;
        nz = vz / n;
      }
      d = nx * ax + ny * ay + nz * az + radius;
      sep = nx * local[0]! + ny * local[1]! + nz * local[2]! - d;
    }
    // To world: rotate the normal; the offset gains the body position along it.
    rotate(qx, qy, qz, qw, nx, ny, nz, local);
    out.nx = local[0]!;
    out.ny = local[1]!;
    out.nz = local[2]!;
    out.d = d + out.nx * px + out.ny * py + out.nz * pz;
    out.separation = sep;
    return out;
  }

  /** Frees the WASM regions (the batch allocates again on its next run). */
  dispose(): void {
    this.release();
  }

  private release(): void {
    if (!this.engine) return;
    // A disposed engine freed its regions already; freeFloats ignores them then.
    this.engine.freeFloats(this.inputRegion);
    this.engine.freeFloats(this.entryRegion);
    this.engine.freeFloats(this.shapeRegion);
    this.engine = null;
  }
}

const local = new Float64Array(3);
const fromLocal = new Float64Array(3);

function clamp(v: number, h: number): number {
  return v < -h ? -h : v > h ? h : v;
}

/** v rotated by the unit quaternion (x y z w), into out. */
function rotate(x: number, y: number, z: number, w: number, vx: number, vy: number, vz: number, out: Float64Array): void {
  // t = 2 q.v x v; v' = v + w t + q.v x t
  const tx = 2 * (y * vz - z * vy), ty = 2 * (z * vx - x * vz), tz = 2 * (x * vy - y * vx);
  out[0] = vx + w * tx + (y * tz - z * ty);
  out[1] = vy + w * ty + (z * tx - x * tz);
  out[2] = vz + w * tz + (x * ty - y * tx);
}

/** v rotated by the inverse of the unit quaternion (x y z w). */
function toLocal(x: number, y: number, z: number, w: number, vx: number, vy: number, vz: number, out: Float64Array): void {
  rotate(-x, -y, -z, w, vx, vy, vz, out);
}

/** Slab-test state of shapePlane's swept box check (module scratch: no allocation per call). */
const slab = { enter: -Infinity, exit: Infinity, axis: -1, sign: 1 };

/** One axis of the slab test of the segment f -> l (box-centred, one coordinate) against the slab |x| <= h. */
function slabAxis(k: number, f: number, l: number, h: number): void {
  const delta = l - f;
  if (delta === 0) {
    if (Math.abs(f) > h) slab.exit = -Infinity;
    return;
  }
  const a = (-h - f) / delta, b = (h - f) / delta;
  const near = Math.min(a, b);
  if (near > slab.enter) {
    slab.enter = near;
    slab.axis = k;
    slab.sign = Math.sign(f) || 1;
  }
  slab.exit = Math.min(slab.exit, Math.max(a, b));
}
