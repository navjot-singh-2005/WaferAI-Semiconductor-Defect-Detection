import { ClassProbability, DefectCategory, DefectRegion, DefectSeverity } from '@/types/wafer';
import { DEFECT_CATALOG, DEFECT_CATEGORIES } from '@/data/waferCatalog';

/**
 * Generates a realistic synthetic silicon wafer-map PNG data URL on an offscreen canvas.
 * Used for interactive demonstration presets and seeded demo history.
 */
export function generateSyntheticWaferImage(
  category: Exclude<DefectCategory, 'Unclassified' | 'Normal' | 'Uncalibrated'>,
  size = 512,
  seed = 42
): string {
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (!ctx) return '';

  // Deterministic PRNG
  let s = seed + category.split('').reduce((acc, c) => acc + c.charCodeAt(0) * 17, 0);
  const rand = () => {
    s = (s * 1664525 + 1013904223) % 4294967296;
    return s / 4294967296;
  };

  // Dark optical wafer stage background
  ctx.fillStyle = '#0F172A';
  ctx.fillRect(0, 0, size, size);

  const cx = size / 2;
  const cy = size / 2;
  const radius = size * 0.43;

  // Subtle stage ring ticks
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.16)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.arc(cx, cy, radius + 14, 0, Math.PI * 2);
  ctx.stroke();

  // Silicon substrate gradient
  const grad = ctx.createRadialGradient(cx - radius * 0.25, cy - radius * 0.25, radius * 0.1, cx, cy, radius);
  grad.addColorStop(0, '#334155');
  grad.addColorStop(0.7, '#1E293B');
  grad.addColorStop(1, '#0F172A');

  ctx.save();
  ctx.beginPath();
  ctx.arc(cx, cy, radius, 0, Math.PI * 2);
  ctx.clip();

  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);

  // Die grid (e.g. 28x28 grid across wafer)
  const gridCount = 28;
  const step = (radius * 2) / gridCount;
  const startX = cx - radius;
  const startY = cy - radius;

  for (let gx = 0; gx < gridCount; gx++) {
    for (let gy = 0; gy < gridCount; gy++) {
      const dx = startX + (gx + 0.5) * step;
      const dy = startY + (gy + 0.5) * step;
      const dist = Math.hypot(dx - cx, dy - cy) / radius;
      if (dist > 0.96) continue;

      const angle = Math.atan2(dy - cy, dx - cx);
      let isDefect = false;
      let intensity = 0.7;

      switch (category) {
        case 'Center':
          isDefect = dist < 0.28 + (rand() - 0.5) * 0.08 && rand() > 0.14;
          intensity = 0.85;
          break;
        case 'Donut':
          isDefect = dist > 0.34 && dist < 0.62 && rand() > 0.18;
          intensity = 0.82;
          break;
        case 'Edge-Ring':
          isDefect = dist > 0.8 && rand() > 0.12;
          intensity = 0.92;
          break;
        case 'Edge-Loc':
          isDefect = dist > 0.66 && angle > -0.7 && angle < 0.55 && rand() > 0.18;
          intensity = 0.8;
          break;
        case 'Loc': {
          const lx = cx + radius * 0.32;
          const ly = cy - radius * 0.24;
          const lDist = Math.hypot(dx - lx, dy - ly) / radius;
          isDefect = lDist < 0.22 && rand() > 0.16;
          intensity = 0.84;
          break;
        }
        case 'Scratch': {
          // Curved diagonal scratch across wafer
          const nx = (dx - cx) / radius;
          const ny = (dy - cy) / radius;
          const lineDist = Math.abs(ny - (0.55 * nx - 0.12 + 0.12 * Math.sin(nx * 2.5)));
          isDefect = lineDist < 0.075 && nx > -0.78 && nx < 0.72 && rand() > 0.12;
          intensity = 0.94;
          break;
        }
        case 'Random':
          isDefect = rand() > 0.88;
          intensity = 0.65 + rand() * 0.3;
          break;
        case 'Near-Full':
          isDefect = rand() > 0.14;
          intensity = 0.9;
          break;
        case 'None':
          isDefect = rand() > 0.988; // sparse benign noise die
          intensity = 0.45;
          break;
      }

      // Draw nominal die
      ctx.fillStyle = isDefect
        ? `rgba(239, 68, 68, ${intensity})`
        : `rgba(56, 189, 248, ${0.14 + rand() * 0.08})`;
      ctx.fillRect(dx - step * 0.42, dy - step * 0.42, step * 0.84, step * 0.84);

      if (isDefect) {
        ctx.strokeStyle = 'rgba(254, 202, 202, 0.75)';
        ctx.lineWidth = 0.8;
        ctx.strokeRect(dx - step * 0.42, dy - step * 0.42, step * 0.84, step * 0.84);
      }
    }
  }

  // Subtle wafer grid lines
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.12)';
  ctx.lineWidth = 0.6;
  for (let i = 0; i <= gridCount; i++) {
    const p = startX + i * step;
    ctx.beginPath();
    ctx.moveTo(p, startY);
    ctx.lineTo(p, startY + radius * 2);
    ctx.stroke();
    const q = startY + i * step;
    ctx.beginPath();
    ctx.moveTo(startX, q);
    ctx.lineTo(startX + radius * 2, q);
    ctx.stroke();
  }

  ctx.restore();

  // Outer wafer bevel rim
  ctx.strokeStyle = '#64748B';
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  ctx.arc(cx, cy, radius, 0, Math.PI * 2);
  ctx.stroke();

  // Bottom wafer alignment notch
  ctx.fillStyle = '#0F172A';
  ctx.beginPath();
  ctx.arc(cx, cy + radius, 7, Math.PI, 0, false);
  ctx.fill();
  ctx.strokeStyle = '#94A3B8';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.arc(cx, cy + radius, 7, Math.PI, 0, false);
  ctx.stroke();

  return canvas.toDataURL('image/png');
}

/** Create a compact thumbnail (128x128) suitable for localStorage persistence */
export function createThumbnailFromDataUrl(dataUrl: string, targetSize = 128): Promise<string> {
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => {
      const canvas = document.createElement('canvas');
      canvas.width = targetSize;
      canvas.height = targetSize;
      const ctx = canvas.getContext('2d');
      if (!ctx) {
        resolve(dataUrl);
        return;
      }
      ctx.drawImage(img, 0, 0, targetSize, targetSize);
      resolve(canvas.toDataURL('image/jpeg', 0.72));
    };
    img.onerror = () => resolve(dataUrl);
    img.src = dataUrl;
  });
}

/**
 * Generates clearly labeled illustrative demo regions & heatmap overlay
 * for a given category (never presented as real localization on arbitrary uploads).
 */
export function buildIllustrativeDemoAnalysis(
  category: Exclude<DefectCategory, 'Unclassified' | 'Normal' | 'Uncalibrated'>
): {
  confidence: number;
  severity: DefectSeverity;
  anomalyScore: number;
  regions: DefectRegion[];
  classProbabilities: ClassProbability[];
} {
  const info = DEFECT_CATALOG[category];
  const baseConf = category === 'None' ? 0.976 : Math.min(0.982, info.avgConfidence + 0.014);
  const anomalyScore =
    category === 'None'
      ? 0.09
      : category === 'Near-Full'
      ? 0.96
      : category === 'Edge-Ring' || category === 'Scratch'
      ? 0.84
      : category === 'Center' || category === 'Donut'
      ? 0.78
      : 0.64;

  const regionTemplates: Record<
    Exclude<DefectCategory, 'Unclassified' | 'Normal' | 'Uncalibrated'>,
    Array<{ x: number; y: number; w: number; h: number; label: string }>
  > = {
    Center: [{ x: 0.37, y: 0.37, w: 0.26, h: 0.26, label: 'Illustrative Center Cluster' }],
    Donut: [
      { x: 0.25, y: 0.25, w: 0.5, h: 0.16, label: 'Illustrative Upper Annulus' },
      { x: 0.25, y: 0.59, w: 0.5, h: 0.16, label: 'Illustrative Lower Annulus' },
    ],
    'Edge-Ring': [
      { x: 0.1, y: 0.1, w: 0.8, h: 0.14, label: 'Illustrative Perimeter Band (Top)' },
      { x: 0.1, y: 0.76, w: 0.8, h: 0.14, label: 'Illustrative Perimeter Band (Bottom)' },
    ],
    'Edge-Loc': [{ x: 0.72, y: 0.32, w: 0.2, h: 0.34, label: 'Illustrative Edge Sector' }],
    Loc: [{ x: 0.52, y: 0.28, w: 0.22, h: 0.22, label: 'Illustrative Interior Cluster' }],
    Scratch: [
      { x: 0.22, y: 0.34, w: 0.32, h: 0.18, label: 'Illustrative Linear Trace A' },
      { x: 0.46, y: 0.48, w: 0.32, h: 0.18, label: 'Illustrative Linear Trace B' },
    ],
    Random: [
      { x: 0.28, y: 0.3, w: 0.12, h: 0.12, label: 'Illustrative Scattered Die 1' },
      { x: 0.62, y: 0.45, w: 0.12, h: 0.12, label: 'Illustrative Scattered Die 2' },
      { x: 0.42, y: 0.66, w: 0.12, h: 0.12, label: 'Illustrative Scattered Die 3' },
    ],
    'Near-Full': [{ x: 0.14, y: 0.14, w: 0.72, h: 0.72, label: 'Illustrative Wafer-Wide Saturation' }],
    None: [],
  };

  const regions: DefectRegion[] = regionTemplates[category].map((tpl, idx) => ({
    id: `demo-reg-${idx + 1}`,
    x: tpl.x,
    y: tpl.y,
    width: tpl.w,
    height: tpl.h,
    label: tpl.label,
    confidence: Number((baseConf - idx * 0.024).toFixed(3)),
    severity: info.defaultSeverity,
    isIllustrative: true,
  }));

  // Distribute remaining probability cleanly
  const remaining = 1 - baseConf;
  const others = DEFECT_CATEGORIES.filter((c) => c !== category);
  const weights = others.map((_, i) => Math.max(0.05, 1 / (i + 1.5)));
  const totalW = weights.reduce((a, b) => a + b, 0);

  const classProbabilities: ClassProbability[] = DEFECT_CATEGORIES.map((c) => {
    if (c === category) {
      return { category: c, probability: Number(baseConf.toFixed(4)) };
    }
    const idx = others.indexOf(c);
    return {
      category: c,
      probability: Number(((weights[idx] / totalW) * remaining).toFixed(4)),
    };
  }).sort((a, b) => b.probability - a.probability);

  return {
    confidence: Number(baseConf.toFixed(4)),
    severity: info.defaultSeverity,
    anomalyScore,
    regions,
    classProbabilities,
  };
}

/**
 * Generates an illustrative thermal heatmap data URL matching regions for visualization.
 */
export function generateIllustrativeHeatmapUrl(
  regions: DefectRegion[],
  category: DefectCategory,
  size = 512
): string {
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (!ctx) return '';

  ctx.clearRect(0, 0, size, size);

  if (category === 'Normal' || (category === 'None' && regions.length === 0)) {
    // Soft cool baseline thermal map inside wafer circle
    const grad = ctx.createRadialGradient(size / 2, size / 2, 10, size / 2, size / 2, size * 0.43);
    grad.addColorStop(0, 'rgba(13, 148, 136, 0.16)');
    grad.addColorStop(1, 'rgba(37, 99, 235, 0.04)');
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(size / 2, size / 2, size * 0.43, 0, Math.PI * 2);
    ctx.fill();
    return canvas.toDataURL('image/png');
  }

  // Clip to wafer boundary
  ctx.save();
  ctx.beginPath();
  ctx.arc(size / 2, size / 2, size * 0.44, 0, Math.PI * 2);
  ctx.clip();

  for (const r of regions) {
    const rx = (r.x + r.width / 2) * size;
    const ry = (r.y + r.height / 2) * size;
    const rad = Math.max(r.width, r.height) * size * 0.72;
    const grad = ctx.createRadialGradient(rx, ry, rad * 0.08, rx, ry, rad);
    grad.addColorStop(0, 'rgba(220, 38, 38, 0.78)');
    grad.addColorStop(0.4, 'rgba(245, 158, 11, 0.52)');
    grad.addColorStop(0.75, 'rgba(37, 99, 235, 0.24)');
    grad.addColorStop(1, 'rgba(37, 99, 235, 0)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, size, size);
  }

  ctx.restore();
  return canvas.toDataURL('image/png');
}

/**
 * Generates an Autoencoder / PatchCore style visual comparison (reconstructed + diff map)
 * by processing two canvas images in browser for Anomaly Detection demo mode.
 */
export async function computeIllustrativeAnomalyMaps(
  referenceUrl: string,
  testUrl: string,
  size = 384
): Promise<{
  reconstructedUrl: string;
  differenceUrl: string;
  heatmapUrl: string;
  anomalyScore: number;
}> {
  const loadImg = (src: string) =>
    new Promise<HTMLImageElement>((resolve, reject) => {
      const img = new Image();
      img.crossOrigin = 'anonymous';
      img.onload = () => resolve(img);
      img.onerror = reject;
      img.src = src;
    });

  const [refImg, testImg] = await Promise.all([loadImg(referenceUrl), loadImg(testUrl)]);

  const cRef = document.createElement('canvas');
  const cTest = document.createElement('canvas');
  const cRecon = document.createElement('canvas');
  const cDiff = document.createElement('canvas');
  const cHeat = document.createElement('canvas');

  for (const c of [cRef, cTest, cRecon, cDiff, cHeat]) {
    c.width = size;
    c.height = size;
  }

  const ctxRef = cRef.getContext('2d')!;
  const ctxTest = cTest.getContext('2d')!;
  const ctxRecon = cRecon.getContext('2d')!;
  const ctxDiff = cDiff.getContext('2d')!;
  const ctxHeat = cHeat.getContext('2d')!;

  ctxRef.drawImage(refImg, 0, 0, size, size);
  ctxTest.drawImage(testImg, 0, 0, size, size);

  // Reconstructed simulation: smoothed golden baseline blended slightly with test structure
  ctxRecon.filter = 'blur(1.4px)';
  ctxRecon.drawImage(refImg, 0, 0, size, size);
  ctxRecon.filter = 'none';
  ctxRecon.globalAlpha = 0.14;
  ctxRecon.drawImage(testImg, 0, 0, size, size);
  ctxRecon.globalAlpha = 1;

  const refData = ctxRef.getImageData(0, 0, size, size);
  const testData = ctxTest.getImageData(0, 0, size, size);
  const diffImg = ctxDiff.createImageData(size, size);
  const heatImg = ctxHeat.createImageData(size, size);

  let totalDiff = 0;
  let highDiffPixels = 0;
  const cx = size / 2;
  const cy = size / 2;
  const rLimit = size * 0.44;
  let activePixels = 0;

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const idx = (y * size + x) * 4;
      const inWafer = Math.hypot(x - cx, y - cy) <= rLimit;
      const dr = Math.abs(testData.data[idx] - refData.data[idx]);
      const dg = Math.abs(testData.data[idx + 1] - refData.data[idx + 1]);
      const db = Math.abs(testData.data[idx + 2] - refData.data[idx + 2]);
      const mag = (dr + dg + db) / 3;

      if (inWafer) {
        activePixels++;
        totalDiff += mag;
        if (mag > 28) highDiffPixels++;
      }

      const norm = Math.min(255, mag * 2.6);
      diffImg.data[idx] = norm;
      diffImg.data[idx + 1] = norm;
      diffImg.data[idx + 2] = norm;
      diffImg.data[idx + 3] = 255;

      if (mag > 22 && inWafer) {
        const t = Math.min(1, (mag - 22) / 90);
        heatImg.data[idx] = Math.round(245 - (245 - 220) * t);
        heatImg.data[idx + 1] = Math.round(158 * (1 - t));
        heatImg.data[idx + 2] = Math.round(11 + 27 * t);
        heatImg.data[idx + 3] = Math.round(90 + 135 * t);
      } else {
        heatImg.data[idx + 3] = 0;
      }
    }
  }

  ctxDiff.putImageData(diffImg, 0, 0);
  ctxHeat.putImageData(heatImg, 0, 0);

  const ratio = activePixels > 0 ? highDiffPixels / activePixels : 0;
  const meanMag = activePixels > 0 ? totalDiff / activePixels : 0;
  const anomalyScore = Number(Math.min(0.99, Math.max(0.04, ratio * 3.8 + meanMag / 160)).toFixed(3));

  return {
    reconstructedUrl: cRecon.toDataURL('image/png'),
    differenceUrl: cDiff.toDataURL('image/png'),
    heatmapUrl: cHeat.toDataURL('image/png'),
    anomalyScore,
  };
}
