# waifu-physics

Articulated ragdolls for humanoid three.js avatars (VRM humanoid bone names), on
[Box3D](https://github.com/erincatto/box3d) compiled to WebAssembly.

- **Engine binding** (`loadPhysicsEngine`, `PhysicsWorld`): a flat C shim (`native/rd_box3d.c`) over Box3D,
  compiled single-threaded (no SharedArrayBuffer or cross-origin isolation needed). SIMD and scalar builds.
- **Ragdoll generator** (`buildRagdollSpec`): capsules from the skinned rest-pose vertices of each body
  segment, joints with anatomical limits whose frames come from neutral directions (T-pose and A-pose rigs
  get the same limits), and segment mass shares (de Leva 1996, female fractions). 16 bodies (15 without a
  chest bone): hips, spine, chest, head, and per side upper arm, forearm, hand, thigh, shin and foot.
- **Runtime** (`Ragdoll`): bodies, joints, load-aware joint drives toward a target pose, a grab ("hand of
  god") and a pelvis support pin, per-body speed limits, health checks.
- **Pose binding** (`PoseBinding`): body frames from the animated skeleton, and the physics pose written back
  onto the bones (blended by a weight), in O(mapped bones).

The interaction policy (when she is nudged or picked up, muscle tone, recovery, input) belongs to the
application.

## Usage

```ts
import { loadPhysicsEngine, buildRagdollSpec, PoseBinding, Ragdoll, FRAME_FLOATS } from "waifu-physics";

const engine = await loadPhysicsEngine({
  simd: () => fetch(simdWasmUrl),     // wasm/box3d.simd.wasm, served by your bundler
  scalar: () => fetch(scalarWasmUrl)  // wasm/box3d.scalar.wasm (runtimes without wasm SIMD)
});
// In the rest pose: raw skinning bones + the body's skinned meshes, the avatar root.
const spec = buildRagdollSpec(rawBones, bodyMeshes, avatarRoot);
const binding = new PoseBinding(spec, animatedBones, avatarRoot);

const world = engine.createWorld({ subSteps: 16, constraintHertz: 240, maxLinearSpeed: 40 });
world.addStaticBox([0, -0.5, 0, 0, 0, 0, 1], [20, 0.5, 20], 0.8); // floor
const frames = new Float32Array(spec.bodies.length * FRAME_FLOATS);
binding.readFrames(frames);
const ragdoll = new Ragdoll(world, spec, { scale: avatarRoot.scale.x, massKg: 55, frames });
// Each fixed step: ragdoll.drive(targetFrames, hertzPerJoint, dampingPerJoint); world.step(1 / 60);
// ragdoll.read(); then binding.write(ragdoll.state, weight, scale).
```

The spec is in the avatar root's local units, so it does not change when the root moves, turns about the
vertical or scales; pass the root's world scale to `Ragdoll`.

Helpers for animated characters:

- `withFootSole(spec, ankleToSole)`: the feet are fitted to the bare body's rest pose; shoes or foot shape keys
  move the shown sole. This moves the foot capsules so they touch the floor where the shown soles do.
- `Ragdoll.filterCurrentOverlaps()`: bodies that touch in the current animated pose (a hand on the lap or the
  hip) stop colliding with each other before they become dynamic, so they are not pushed apart.
- `Ragdoll.setJointParent(index, rotation, type)` changes a joint's parent-local orientation.
  Use its spec type (`"spherical"` or `"revolute"`). For a hinge this also changes the zero bend.
  `Ragdoll.setSphericalParent(index, rotation)` is the spherical-only form. Both change the reference
  without moving its anchors. Call before `drive` on each affected step. This keeps the target in world
  space as the limit frame moves. Restore the original `spec.joints[index].frameA.quaternion` before
  reusing the ragdoll. An antipodal swing has no twist axis and is rejected.
- `Ragdoll.setKinematic(kinematic, bodies)` and `Ragdoll.track(frames, dt)`: a partial ragdoll (one limb
  dynamic on kinematic parents that follow the animation).
- `new Ragdoll(world, spec, { enabled: false, ... })` and `Ragdoll.enable(frames)`: build a ragdoll ahead of use
  (bodies, shapes, joints and filters exist but nothing else in the world meets them: no broad-phase, solver,
  contacts or ray hits) and put it in later at the given frames, at rest. It then runs bit-identically to one built
  enabled at those frames, except against shapes created while it waited: Box3D orders new contacts by shape id,
  and its shape ids are older than theirs (`PhysicsWorld.setEnabled` is the per-body form). `Ragdoll.disable()` takes
  it out again (grab released, support pin removed, bodies kinematic) for a later `enable(frames)`, after which it runs
  bit-identically to the same ragdoll left in the world kinematic and placed at those frames: it keeps what that one
  keeps (its joints' solver warm-start state from earlier use, collision filters added since its build, joint frames),
  and nothing more (no contacts, no velocities).
- `Ragdoll.grabRetune(options, rampS)` and `grabFade(k)`: change the grip gradually, and let go gradually.
- `PoseBinding.write`: key bones take the body rotations; bones folded into a body (shoulders, upper chest, a
  head on a neck body, toes) keep their animated local rotation.

Shared scenes (one persistent world for a ragdoll, props and anything else):

- `addBody(frame, { type, linearDamping, angularDamping, gravityScale, sleepThreshold, bullet, enableSleep })` and
  `addShape(body, shape, material, filter)`: generic rigid bodies with box, capsule, sphere and convex-hull shapes
  (hulls of up to 1024 points, kept to at most 32 vertices), a density-based mass (`setMass` sets a real mass and
  scales the inertia with it) and a collision filter (category and mask bits; `setFilter` changes it later).
  `bullet`: continuous collision against dynamic and kinematic bodies too (static ones always), for small fast
  props.
- Sleep: `awakeStates`, `setAwake`, `setSleepEnabled` (a `Ragdoll` never sleeps: its drives act every step).
- Slots are reused: destroying a body frees its index and those of its joints, a pin on it and a grab on it, so
  a world can replace bodies for as long as it lives (512 bodies, 1024 joints, 8 pins at once). An owner forgets
  an index it destroyed. `reserveBodies(n)` / `reserveJoints(n)` make the next n additions contiguous (a
  `Ragdoll` does this); `Ragdoll.dispose()` removes a ragdoll from a world that stays.

Sphere queries (keeping many points out of a world, e.g. spring-bone tails of hair and skirts):

- `SphereQueryBatch(capacity, maxEntries)`: stage spheres with `add(x, y, z, hitRadius, reach, ignoreMask)`, then
  `run(world, { categoryBits, maskBits, ignoreFirst })` crosses the boundary once for the whole batch (one
  broad-phase query over its union). Per sphere it reports the closest shapes within `reach`: spheres, capsules
  and boxes as references into a shape table, and other convex hulls as a fixed separating plane. The ignore
  mask skips up to 24 bodies from `ignoreFirst` (a ragdoll's capsules a chain is rooted in).
- `shapePlane(shape, x, y, z, out, from?)` gives the exact separating plane of a table shape at any point (the
  signed distance included), cheaply and as often as a solver needs it; for a point inside a box, the face it
  entered through when `from` (a point known to be outside) is given, so thin boards are not tunnelled.

### Secondary-motion chains

`ChainRig` turns bone chains (hair strands, skirt panels, tails, ears, ribbons) into Box3D articulated chains in a
world: one dynamic capsule per bone, joined to its parent by a spherical joint (cone and twist limits) with a
spring toward the bone's rest rotation; each chain hangs from a kinematic anchor that follows its parent bone with
velocity, and kinematic capsule colliders follow body bones. Per frame: `sample(dt)` reads the driver bones once,
`preStep(dt, end)` / `postStep()` wrap each world step (drivers interpolated by time between samples; all local rotations
read in one call), `write(alpha)` sets the bones' local rotations interpolated between the last two steps: each
bone swings from its rest rotation to point along its link, without the link's roll about its own axis (a spring
bone has no twist; a strand card or ribbon skinned to a twisting chain turns into a rope).

- Drives from physical quantities (`ChainLinkParams`): stiffness is the larger of a sag limit (the static droop of a
  joint holding its subtree horizontal under true gravity) and a natural frequency of the subtree's swing; damping
  is a ratio of that swing's critical damping. The engine hertz and damping ratio are derived with Box3D's
  effective rotational mass of the joint (springs are normalised to the two bodies they join), capped at
  `maxHertz` (a quarter of the substep rate keeps stiff short chains stable).
- `setFeel({ stiffness, damping, gravity })` re-tunes live; `gravity` blends each link's own gravity scale toward 1
  and makes frequency-stiffened links hold their sag limit by the same share.
- `ChainSet` is the native table behind it (any size: its own body tables and I/O buffer, two boundary crossings
  per step); `ignore(link, body)` filters a link against a body of the world's table (a body capsule it rests in).
- Mass ratio: Box3D joints are soft constraints normalised to the two bodies they join, so a light link cannot hold
  a much heavier child (a millimetre helper bone above a skirt panel). Each link's mass and inertia are floored at
  its child's divided by `CHAIN_MASS_RATIO` (4), and its axial inertia at `CHAIN_AXIAL_INERTIA` (0.25) of its
  transverse inertia (a thin capsule spins about its own axis at almost no cost and rattled inside its twist limit;
  strand cards and skirt panels have width).
- Contacts the solver cannot resolve are skipped for the step (a world pre-solve callback, installed by the first
  chain set): a link's contact while its joint anchor lies inside the other shape (the posed body moved a
  collider over the joint; from 5 mm off for soft colliders, shapes outside the set and links under 3 cm: pushed that near its
  joint a link has no lever), and, against capsules and spheres, while the link's axis is inside the
  shape and the two move at a tunnelling speed relative to each other (a body collider that passed the contact
  margin in one step). The link passes and is pushed out once shallow or slow (a settled overlap is resolved).
- `preStep(dt, end)`: `end` is when the step ends relative to the last sample (s), from the caller's fixed-step
  clock (a step ends `accumulator` before the frame time: `-accumulator` after the frame's sample, up to a frame
  later for steps that run before it, e.g. a grab stepping at its own stage, which continue the last sampled
  motion). Drivers move at their sampled speed whatever the phase of the steps against the frames (0 or 2 steps a
  frame at 60 Hz, one every few frames at 120-165 Hz), and `write(alpha)` with alpha = accumulator / dt then shows
  the state a step behind the frame time every frame.
- Styled shape: each joint's spring target is its rest relation turned against the sag that gravity (at the link's
  gravity scale) would give it at rest as the chain hung at build, so a chain rests in its styled shape, as classic
  spring bones hold it, and gravity acts on its motion and when the parent turns (she leans or lies down); capped at
  `CHAIN_SAG_COMPENSATION` (0.6 rad) and re-aimed with every feel change (`tune` carries the target rotation).
- Drive headroom: a joint's spring acts on the rotational mass of the two links it joins and is capped at `maxHertz`.
  A millimetre mount carrying a heavy part (a wing, a bag) would need a spring far above the cap and hang well off its
  pose; links of such joints get the inertia the spring needs at `CHAIN_DRIVE_HEADROOM` (0.8) of the cap, a tiny share
  of what the joint carries.
- Contacts: a rig's links meet its colliders with Box3D's regular contact, the only thing that keeps them apart: a
  link pressed onto a collider by its joint spring settles where the two are in balance, a little inside it, and lies
  still there. A part that moves among cloth is marked `soft` (`ChainColliderDef.soft`: arms and hands; tuning in
  `WorldOptions.softContact`: hertz, damping ratio, push-out speed). Moved into a link by the animation (a forearm in
  a skirt panel) it then presses it aside gently instead of fighting its stiff joint spring and whipping the links
  below. Box3D itself only distinguishes static from non-static contacts: the soft class is a local modification (see
  Engine notes). What touches a collider as built is part of the styled shape and stays where it is: the link is only as
  thick as its place there leaves room for, and one with its axis inside the collider has no contact with it.
- The springs do not pull a link into a regular collider it has no contact with: no deeper than it was built into one it
  lay in as built (a lock on her back as she looks up), no deeper than its joint is in one that has come over the joint (a
  panel lying on a thigh, which flipped through it as the contact was dropped). Each step the styled shape is laid out from
  the drivers' coming frames, and the link's aim is turned about its joint out of that collider, toward the side it was
  built on. The turn fades where turning does not help (one met end-on, or a joint that lies inside). A link built close to a
  collider's axis is therefore pushed little as the two come nearer.
- Failed joints: under accelerations beyond what the solver resolves at the world's substeps (a fling at about 20 g on
  millimetre links) a chain of short stiff links can run away into a spin that never settles. A chain with a link
  `CHAIN_BREAK_DISTANCE` (5 cm) off its joint anchor (or a non-finite state) is placed back in the shape its bones are
  drawn in, hung from its anchor body and moving rigidly with it, after the step (`recoveries` counts them); loads the
  solver resolves stretch a joint 3 cm at most and are left alone.
- A chain's bones may be linked through static nodes that are not bones (an exported rig's basis nodes between two
  bones): joint anchors and rest relations come from world matrices and the write-back is relative to that node.
- Colliders that follow bones can be excluded per link (`ChainLinkParams.ignoreColliders`, filter pairs inside the
  set): a body collider the link rests in at its rest pose.
- `metrics()` reports stretch, relative angular and tail speed, penetration and deviation; `worldProfile(world)`
  gives Box3D's own breakdown of the last step.

## Engine notes

- Box3D springs (joint drives, the motor-joint grab, the support pin) are soft constraints normalised to the
  two bodies they join, not to the articulated load behind them. `Ragdoll` multiplies drive hertz by
  sqrt(I_subtree / I_child) about each joint anchor (capped at 8), grab and support hertz by
  sqrt(M / m_body), and sets joint friction to 5% of the subtree's gravity moment.
- Joint constraints are soft as well: use 16 substeps and constraint hertz = 0.25 x substep rate (240 Hz at
  60 Hz x 16) for millimetre joint stretch under a whole-body hang.
- The spherical joint has a circular cone and a twist range only. `Ragdoll.drive` takes an optional soft
  anatomical hip range (`DEFAULT_HIP_RANGE`) that stiffens a hip whose swing leaves an elliptical range.
  Upright postures retain the calibrated front and side projections. From 60 to 90 degrees away
  from straight down, the measurement blends into the forward and lateral components of the
  swing itself so that a horizontal forward thigh does not register a sudden sideways turn.

- Box3D is built with one local modification (`third_party/box3d-patches/soft-contact.patch`, applied by
  `scripts/build-wasm.sh` to a copy of the submodule's sources): a soft contact class. Contacts between two
  shapes that both enable soft contact (a chain set's links and its `soft` colliders) use the
  world's soft contact tuning (`WorldOptions.softContact`) in both contact solvers (coloured and overflow) instead
  of the regular or static softness. Without soft shapes, simulations are bit-identical to unmodified Box3D (the
  soft-class blends select the regular values). Box3D snapshot and recording formats carry the new world scalars
  and shape flag and are marked as local formats (versions with the high bit set); neither is used by this library.

## WASM boundary

Box3D's release build does not check its input: a NaN hangs the solver and a non-unit quaternion reads out of
bounds. The shim therefore validates every value it receives: non-finite numbers, quaternions further than
1e-2 from unit length (nearer ones are normalised), non-positive sizes and invalid indices are rejected
before anything changes, and the binding throws `PhysicsInputError`. Batch calls (`track`, `drive`, `read`,
`setBodies`, `clampSpeeds`) cross the boundary once per frame through a scratch region allocated once;
`SphereQueryBatch` allocates its own regions once and reuses them.

Each world owns its Box3D memory until `dispose()`. Box3D holds at most 128 live worlds; `createWorld` throws
`PhysicsInputError` when that table is full rather than returning an unusable world. WASM memory grows to its
high-water mark and does not shrink (`engine.memoryBytes`).

`buildRagdollSpec` throws `RagdollSpecError` for rigs missing a required bone or producing a non-finite or
empty body, so such a spec never reaches the engine.

Building a spec reads thousands of skinned vertices, tens of milliseconds for a dense character.
`buildRagdollSpecSteps` (and `forEachSkinnedVertexSteps`) do the same work as a generator that yields about every
millisecond, so that a page can draw in between; the bones and meshes must stay as they are until it is done.

## Building

Deploy the loader and both binaries together with versioned URLs. Their minified exports are positional.
The committed modules are `wasm/box3d.simd.wasm`, `wasm/box3d.scalar.wasm` and their shared loader
`wasm/box3d.mjs`, with `wasm/SHA256SUMS`. To rebuild them, install emsdk 7.0.4 and run:

```sh
git submodule update --init
EMSDK=/path/to/emsdk npm run build:wasm   # rewrites wasm/ and SHA256SUMS; output is deterministic
npm run build                             # TypeScript -> dist/
npm test                                  # checksums + unit and simulation tests (Node 22+)
```

`DEBUG=1 npm run build:wasm` also writes an assertion build (`wasm/box3d.debug.mjs`, not committed), which is
how invalid input is diagnosed. Build flags: `-O3 -ffp-contract=off` (upstream's determinism flag),
`-msimd128` for the SIMD module, `-DBOX3D_DISABLE_SIMD` for the scalar one. Reruns are bit-identical, and the
SIMD and scalar modules produce identical simulations (tested).

Box3D is pinned as a git submodule (`third_party/box3d`), kept unmodified: the build applies the patches in
`third_party/box3d-patches` to a copy. After an upgrade, refresh the patches against the new sources, rebuild and
rerun the tests and the application's scenario suite; the upstream API is still 0.x.

## Licence

MIT (`LICENSE`). Box3D is MIT, Copyright (c) 2026 Erin Catto; the Emscripten runtime and its musl-based C
library in the WASM modules are MIT as well (`THIRD_PARTY_NOTICES.md`).
