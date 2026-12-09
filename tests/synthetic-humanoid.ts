// Synthetic humanoid rigs for tests: a VRM-named bone hierarchy and one skinned mesh whose vertices are
// rings around each bone segment (each ring skinned to that bone). Nothing here derives from any real
// avatar. Variants: T-pose or A-pose arms, with or without chest/neck/toes/middle fingers, foot vertices.
import * as THREE from "three";

export interface SyntheticOptions {
  pose?: "T" | "A";
  chest?: boolean;
  neck?: boolean;
  toes?: boolean;
  middleFinger?: boolean;
  footVertices?: boolean;
  /** Overall height multiplier (1: about 1.6 m crown). */
  size?: number;
}

export interface SyntheticHumanoid {
  root: THREE.Group;
  bones: Map<string, THREE.Bone>;
  mesh: THREE.SkinnedMesh;
}

type Def = [name: string, parent: string | null, offset: [number, number, number], radius: number];

export function syntheticHumanoid(options: SyntheticOptions = {}): SyntheticHumanoid {
  const k = options.size ?? 1;
  const armDrop = options.pose === "A" ? 0.6 : 0;
  const defs: Def[] = [
    ["hips", null, [0, 0.9, 0], 0.11],
    ["spine", "hips", [0, 0.1, 0], 0.11]
  ];
  const top = options.chest === false ? "spine" : "chest";
  if (options.chest !== false) defs.push(["chest", "spine", [0, 0.15, 0], 0.12]);
  const neckParent = top;
  if (options.neck !== false) defs.push(["neck", neckParent, [0, 0.2, 0], 0.05], ["head", "neck", [0, 0.08, 0], 0.09]);
  else defs.push(["head", neckParent, [0, 0.28, 0], 0.09]);
  for (const [side, s] of [["left", 1], ["right", -1]] as const) {
    const ax = Math.cos(armDrop) * s;
    const ay = -Math.sin(armDrop);
    defs.push(
      [`${side}Shoulder`, top, [0.04 * s, 0.16, 0], 0.05],
      [`${side}UpperArm`, `${side}Shoulder`, [0.1 * s, 0, 0], 0.045],
      [`${side}LowerArm`, `${side}UpperArm`, [0.27 * ax, 0.27 * ay, 0], 0.038],
      [`${side}Hand`, `${side}LowerArm`, [0.25 * ax, 0.25 * ay, 0], 0.03]
    );
    if (options.middleFinger !== false) defs.push([`${side}MiddleProximal`, `${side}Hand`, [0.09 * ax, 0.09 * ay, 0], 0.01]);
    defs.push(
      [`${side}UpperLeg`, "hips", [0.09 * s, -0.05, 0], 0.075],
      [`${side}LowerLeg`, `${side}UpperLeg`, [0, -0.4, 0], 0.055],
      [`${side}Foot`, `${side}LowerLeg`, [0, -0.38, 0], 0.04]
    );
    if (options.toes !== false) defs.push([`${side}Toes`, `${side}Foot`, [0, -0.04, 0.12], 0.025]);
  }
  const bones = new Map<string, THREE.Bone>();
  const list: THREE.Bone[] = [];
  for (const [name, parent, offset] of defs) {
    const bone = new THREE.Bone();
    bone.name = name;
    bone.position.set(offset[0] * k, offset[1] * k, offset[2] * k);
    (parent ? bones.get(parent)! : null)?.add(bone);
    bones.set(name, bone);
    list.push(bone);
  }
  const root = new THREE.Group();
  root.add(bones.get("hips")!);
  root.updateMatrixWorld(true);

  // Rings of vertices around each bone's segment toward its first child (or a short stub), skinned to it.
  const positions: number[] = [];
  const skinIndex: number[] = [];
  const skinWeight: number[] = [];
  const world = (b: THREE.Object3D) => b.getWorldPosition(new THREE.Vector3());
  defs.forEach(([name, , , radius], index) => {
    const bone = bones.get(name)!;
    const isFoot = name.endsWith("Foot");
    if (isFoot && options.footVertices === false) return;
    const child = bone.children.find((c) => c instanceof THREE.Bone);
    const a = world(bone);
    let b = child ? world(child) : a.clone().add(new THREE.Vector3(0, 0.12 * k, 0));
    if (name === "head") b = a.clone().add(new THREE.Vector3(0, 0.2 * k, 0));
    if (isFoot) b = a.clone().add(new THREE.Vector3(0, -0.06 * k, 0.16 * k));
    const axis = b.clone().sub(a);
    const len = axis.length();
    axis.normalize();
    const u = new THREE.Vector3(1, 0, 0);
    if (Math.abs(u.dot(axis)) > 0.9) u.set(0, 0, 1);
    u.addScaledVector(axis, -u.dot(axis)).normalize();
    const w = new THREE.Vector3().crossVectors(axis, u);
    const rings = 8;
    const around = 12;
    for (let r = 0; r <= rings; r++) {
      const t = r / rings;
      for (let j = 0; j < around; j++) {
        const phi = (j / around) * Math.PI * 2;
        const p = a.clone().addScaledVector(axis, t * len).addScaledVector(u, Math.cos(phi) * radius * k).addScaledVector(w, Math.sin(phi) * radius * k);
        positions.push(p.x, p.y, p.z);
        skinIndex.push(index, 0, 0, 0);
        skinWeight.push(1, 0, 0, 0);
      }
    }
  });
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute("skinIndex", new THREE.Uint16BufferAttribute(skinIndex, 4));
  geometry.setAttribute("skinWeight", new THREE.Float32BufferAttribute(skinWeight, 4));
  const mesh = new THREE.SkinnedMesh(geometry, new THREE.MeshBasicMaterial());
  root.add(mesh);
  mesh.bind(new THREE.Skeleton(list));
  root.updateMatrixWorld(true);
  return { root, bones, mesh };
}
