/**
 * 24-bit RGB Color-ID encoding/decoding for O(1) GPU FBO satellite picking (up to 16,777,215 objects).
 * ID 0 (black #000000) is reserved for background (no hit); satellite at globalIdx encodes as globalIdx + 1.
 */

export const MAX_PICKABLE_OBJECTS = 0xffffff - 1;

export function encodePickIdRgb(globalIdx: number): [number, number, number] {
  const id = (globalIdx + 1) & 0xffffff;
  return [((id >> 16) & 0xff) / 255, ((id >> 8) & 0xff) / 255, (id & 0xff) / 255];
}

export function decodePickIdRgb(r: number, g: number, b: number): number {
  const id = ((r & 0xff) << 16) | ((g & 0xff) << 8) | (b & 0xff);
  return id === 0 ? -1 : id - 1;
}

/**
 * Search a square RGBA pixel buffer (size x size) from center outward for the nearest non-zero pick ID.
 */
export function findNearestPickIdInPatch(rgba: Uint8Array, patchSize: number): number {
  const half = Math.floor(patchSize / 2);
  let bestIdx = -1;
  let bestDistSq = Infinity;
  for (let py = 0; py < patchSize; py++) {
    for (let px = 0; px < patchSize; px++) {
      const off = (py * patchSize + px) * 4;
      const idx = decodePickIdRgb(rgba[off], rgba[off + 1], rgba[off + 2]);
      if (idx < 0) continue;
      const dx = px - half;
      const dy = py - half;
      const d2 = dx * dx + dy * dy;
      if (d2 < bestDistSq) {
        bestDistSq = d2;
        bestIdx = idx;
        if (d2 === 0) return bestIdx;
      }
    }
  }
  return bestIdx;
}
