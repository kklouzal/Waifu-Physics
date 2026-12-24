import { readFile } from "node:fs/promises";
import { loadPhysicsEngine, type PhysicsEngine } from "../src/index.js";

export const wasm = (name: string) => readFile(new URL(`../wasm/${name}`, import.meta.url));
const engines = new Map<string, Promise<PhysicsEngine>>();

/** The engine of one module build, loaded once per test file. */
export function engine(build: "simd" | "scalar" = "simd"): Promise<PhysicsEngine> {
  let e = engines.get(build);
  if (!e) {
    e = loadPhysicsEngine({ simd: () => wasm("box3d.simd.wasm"), scalar: () => wasm("box3d.scalar.wasm"), prefer: build });
    engines.set(build, e);
  }
  return e;
}
