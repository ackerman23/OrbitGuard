import * as THREE from "three";
import type { CatalogObject } from "../types";

export type ObjectClass = "station" | "debris" | "payload";

export function classifyObject(obj: CatalogObject): ObjectClass {
  const name = obj.OBJECT_NAME.toUpperCase();
  if (
    name.includes("R/B") ||
    name.includes(" DEB") ||
    name.endsWith("DEB") ||
    name.includes("DEBRIS")
  ) {
    return "debris";
  }
  if (
    obj.GROUPS.includes("stations") &&
    (name.includes("ISS") ||
      name.includes("ZARYA") ||
      name.includes("CSS") ||
      name.includes("TIANHE") ||
      name.includes("TIANGONG"))
  ) {
    return "station";
  }
  return "payload";
}

/** Generate a crisp 128x128 white-on-transparent aerospace reticle texture for fleet sprites. */
export function createMarkerTexture(kind: ObjectClass): THREE.CanvasTexture {
  const size = 128;
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d");

  if (ctx) {
    const c = size / 2;
    ctx.clearRect(0, 0, size, size);
    ctx.strokeStyle = "#ffffff";
    ctx.fillStyle = "#ffffff";
    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    if (kind === "payload") {
      // Crisp hollow diamond telemetry marker + pinpoint center
      ctx.lineWidth = 8;
      ctx.beginPath();
      ctx.moveTo(c, 22);
      ctx.lineTo(size - 22, c);
      ctx.lineTo(c, size - 22);
      ctx.lineTo(22, c);
      ctx.closePath();
      ctx.stroke();

      ctx.beginPath();
      ctx.arc(c, c, 9, 0, Math.PI * 2);
      ctx.fill();
    } else if (kind === "debris") {
      // Compact diagonal cross reticle for rocket bodies & debris
      ctx.lineWidth = 9;
      ctx.beginPath();
      ctx.moveTo(30, 30);
      ctx.lineTo(size - 30, size - 30);
      ctx.moveTo(size - 30, 30);
      ctx.lineTo(30, size - 30);
      ctx.stroke();
    } else {
      // Distinct double-ring crosshair for space stations (ISS, Tiangong)
      ctx.lineWidth = 7;
      ctx.beginPath();
      ctx.arc(c, c, 36, 0, Math.PI * 2);
      ctx.stroke();

      ctx.lineWidth = 6;
      ctx.beginPath();
      ctx.moveTo(c, 8);
      ctx.lineTo(c, 24);
      ctx.moveTo(c, size - 24);
      ctx.lineTo(c, size - 8);
      ctx.moveTo(8, c);
      ctx.lineTo(24, c);
      ctx.moveTo(size - 24, c);
      ctx.lineTo(size - 8, c);
      ctx.stroke();

      ctx.beginPath();
      ctx.arc(c, c, 11, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Build a procedural 3D miniature spacecraft (gold-foil bus + twin solar arrays)
 * or metallic cylindrical rocket body for selected / active conjunction objects.
 */
export function createSpacecraftModel(kind: ObjectClass, beaconHex: string): THREE.Group {
  const group = new THREE.Group();

  if (kind === "debris") {
    // Cylindrical metallic upper-stage rocket body + dark engine nozzle
    const bodyGeo = new THREE.CylinderGeometry(0.28, 0.28, 1.35, 16);
    bodyGeo.rotateX(Math.PI / 2);
    const bodyMat = new THREE.MeshStandardMaterial({
      color: "#cbd5e1",
      metalness: 0.72,
      roughness: 0.35,
    });
    group.add(new THREE.Mesh(bodyGeo, bodyMat));

    const nozzleGeo = new THREE.ConeGeometry(0.22, 0.34, 14);
    nozzleGeo.rotateX(-Math.PI / 2);
    const nozzleMat = new THREE.MeshStandardMaterial({
      color: "#334155",
      metalness: 0.65,
      roughness: 0.45,
    });
    const nozzle = new THREE.Mesh(nozzleGeo, nozzleMat);
    nozzle.position.z = -0.78;
    group.add(nozzle);
  } else {
    // Gold MLI thermal-foil spacecraft bus
    const busGeo = new THREE.BoxGeometry(0.46, 0.42, 0.56);
    const busMat = new THREE.MeshStandardMaterial({
      color: "#e2b857",
      metalness: 0.75,
      roughness: 0.3,
    });
    group.add(new THREE.Mesh(busGeo, busMat));

    // Twin photovoltaic solar array wings extending along +/- X
    const wingSpan = kind === "station" ? 1.55 : 1.15;
    const wingDepth = kind === "station" ? 0.5 : 0.38;
    const panelGeo = new THREE.BoxGeometry(wingSpan, 0.03, wingDepth);
    const panelMat = new THREE.MeshStandardMaterial({
      color: "#1e40af",
      emissive: "#0f2454",
      emissiveIntensity: 0.45,
      metalness: 0.4,
      roughness: 0.28,
    });

    const leftWing = new THREE.Mesh(panelGeo, panelMat);
    leftWing.position.x = -(0.28 + wingSpan / 2);
    group.add(leftWing);

    const rightWing = new THREE.Mesh(panelGeo, panelMat);
    rightWing.position.x = 0.28 + wingSpan / 2;
    group.add(rightWing);

    // Connecting truss spar
    const strutGeo = new THREE.CylinderGeometry(0.035, 0.035, 0.7, 8);
    strutGeo.rotateZ(Math.PI / 2);
    const strutMat = new THREE.MeshStandardMaterial({
      color: "#e2e8f0",
      metalness: 0.8,
      roughness: 0.25,
    });
    group.add(new THREE.Mesh(strutGeo, strutMat));

    // Nadir dish antenna
    const dishGeo = new THREE.CylinderGeometry(0.18, 0.06, 0.1, 14);
    const dishMat = new THREE.MeshStandardMaterial({
      color: "#f1f5f9",
      metalness: 0.4,
      roughness: 0.4,
    });
    const dish = new THREE.Mesh(dishGeo, dishMat);
    dish.position.y = -0.26;
    group.add(dish);
  }

  // Subtle orbital beacon ring so the 3D craft remains easy to locate from global view
  const ringGeo = new THREE.RingGeometry(1.45, 1.62, 32);
  const ringMat = new THREE.MeshBasicMaterial({
    color: beaconHex,
    side: THREE.DoubleSide,
    transparent: true,
    opacity: 0.72,
    depthWrite: false,
  });
  const beaconRing = new THREE.Mesh(ringGeo, ringMat);
  beaconRing.name = "beaconRing";
  group.add(beaconRing);

  return group;
}

export function disposeGroup(group: THREE.Group): void {
  group.traverse((obj) => {
    if (obj instanceof THREE.Mesh) {
      obj.geometry.dispose();
      if (Array.isArray(obj.material)) {
        for (const m of obj.material) m.dispose();
      } else {
        obj.material.dispose();
      }
    }
  });
}
