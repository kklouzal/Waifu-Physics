/**
 * World substep control (native/rd_box3d.c, "World substeps" section): a persistent world can step with fewer
 * solver substeps while only light, well-conditioned bodies move and with more while an articulated ragdoll is
 * simulated. Takes effect from the next step.
 */
import { PhysicsInputError, type PhysicsWorld } from "./engine.js";

/** Sets the solver substeps (1..64) of `world`'s following steps. */
export function setWorldSubSteps(world: PhysicsWorld, subSteps: number): void {
  const { engine, handle } = world.native();
  const code = engine.call("rd_world_set_substeps", handle, subSteps);
  if (code < 0) throw new PhysicsInputError("setWorldSubSteps", code);
}
