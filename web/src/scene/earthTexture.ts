import * as THREE from "three";

/**
 * Generate a self-contained dark observatory Earth texture (zero external image requests).
 */
export function createEarthTexture(): THREE.CanvasTexture {
  const width = 1024;
  const height = 512;
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");

  if (ctx) {
    // Deep ocean gradient from poles to equator
    const ocean = ctx.createLinearGradient(0, 0, 0, height);
    ocean.addColorStop(0, "#0b192f");
    ocean.addColorStop(0.5, "#081426");
    ocean.addColorStop(1, "#0b192f");
    ctx.fillStyle = ocean;
    ctx.fillRect(0, 0, width, height);

    // Subtle continental silhouettes (simplified equirectangular polygons)
    ctx.fillStyle = "#12263f";
    ctx.strokeStyle = "rgba(76, 201, 240, 0.22)";
    ctx.lineWidth = 1.25;

    const continents: Array<Array<[number, number]>> = [
      // North America
      [
        [-165, 65], [-135, 70], [-95, 70], [-60, 52], [-75, 35], [-82, 24],
        [-97, 20], [-105, 20], [-118, 32], [-125, 48], [-150, 60],
      ],
      // South America
      [
        [-80, 10], [-62, 10], [-35, -6], [-40, -23], [-55, -36],
        [-68, -54], [-75, -45], [-72, -18], [-81, -4],
      ],
      // Europe
      [
        [-10, 36], [5, 43], [15, 38], [28, 41], [42, 46], [55, 62],
        [28, 70], [8, 62], [-8, 52],
      ],
      // Africa
      [
        [-17, 15], [-6, 36], [11, 37], [33, 31], [43, 12], [51, 11],
        [40, -11], [32, -28], [18, -35], [12, -16], [9, 4], [-8, 5],
      ],
      // Asia
      [
        [42, 46], [60, 68], [105, 73], [168, 66], [142, 46], [122, 32],
        [108, 12], [98, 6], [80, 8], [67, 24], [48, 30], [36, 36],
      ],
      // Australia
      [
        [114, -22], [130, -12], [142, -12], [153, -27], [148, -38],
        [130, -33], [115, -34],
      ],
      // Greenland
      [
        [-52, 60], [-20, 70], [-18, 82], [-58, 81], [-62, 68],
      ],
      // Antarctica band
      [
        [-180, -72], [-120, -74], [-60, -68], [0, -71], [60, -70],
        [120, -68], [180, -72], [180, -90], [-180, -90],
      ],
    ];

    const toXY = (lon: number, lat: number): [number, number] => [
      ((lon + 180) / 360) * width,
      ((90 - lat) / 180) * height,
    ];

    for (const poly of continents) {
      ctx.beginPath();
      poly.forEach(([lon, lat], idx) => {
        const [x, y] = toXY(lon, lat);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
    }

    // Crisp latitude / longitude graticule (every 30 deg)
    ctx.strokeStyle = "rgba(148, 174, 214, 0.12)";
    ctx.lineWidth = 1;
    for (let lon = -150; lon <= 150; lon += 30) {
      const [x] = toXY(lon, 0);
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, height);
      ctx.stroke();
    }
    for (let lat = -60; lat <= 60; lat += 30) {
      const [, y] = toXY(0, lat);
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(width, y);
      ctx.stroke();
    }

    // Slightly brighter equator reference
    ctx.strokeStyle = "rgba(76, 201, 240, 0.2)";
    const [, eqY] = toXY(0, 0);
    ctx.beginPath();
    ctx.moveTo(0, eqY);
    ctx.lineTo(width, eqY);
    ctx.stroke();
  }

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 4;
  return texture;
}
