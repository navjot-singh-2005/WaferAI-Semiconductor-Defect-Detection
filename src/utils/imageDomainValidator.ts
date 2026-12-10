export type SupportedDomain =
  | 'wm811k_wafer_map'
  | 'semiconductor_microscopy'
  | 'optical_wafer_macro'
  | 'unsupported';

export interface DomainValidationResult {
  supported: boolean;
  domain: SupportedDomain;
  title?: string;
  message: string;
}

export const MAX_IMAGE_FILE_SIZE_BYTES = 20 * 1024 * 1024;
export const SUPPORTED_IMAGE_EXTENSIONS = [
  '.png',
  '.jpg',
  '.jpeg',
  '.webp',
  '.bmp',
  '.tif',
  '.tiff',
];

export const UNSUPPORTED_IMAGE_TITLE = 'Unsupported Image';
export const UNSUPPORTED_IMAGE_MESSAGE =
  'This image is not recognized as a supported semiconductor wafer or microscopy image. Please upload a valid wafer map or semiconductor microscopy image.';

export const ACCEPTED_DROPZONE_TYPES = {
  'image/png': ['.png'],
  'image/jpeg': ['.jpg', '.jpeg'],
  'image/webp': ['.webp'],
  'image/bmp': ['.bmp'],
  'image/tiff': ['.tif', '.tiff'],
};

type MagicFormat = 'PNG' | 'JPEG' | 'WEBP' | 'BMP' | 'TIFF' | 'PDF' | 'UNKNOWN';

async function inspectMagicHeader(file: File): Promise<MagicFormat> {
  const buf = new Uint8Array(await file.slice(0, 16).arrayBuffer());
  if (buf.length < 4) return 'UNKNOWN';
  // PDF: %PDF
  if (buf[0] === 0x25 && buf[1] === 0x50 && buf[2] === 0x44 && buf[3] === 0x46) return 'PDF';
  // PNG: 89 50 4E 47 0D 0A 1A 0A
  if (
    buf.length >= 8 &&
    buf[0] === 0x89 &&
    buf[1] === 0x50 &&
    buf[2] === 0x4e &&
    buf[3] === 0x47 &&
    buf[4] === 0x0d &&
    buf[5] === 0x0a &&
    buf[6] === 0x1a &&
    buf[7] === 0x0a
  ) {
    return 'PNG';
  }
  // JPEG: FF D8 FF
  if (buf[0] === 0xff && buf[1] === 0xd8 && buf[2] === 0xff) return 'JPEG';
  // WEBP: RIFF....WEBP
  if (
    buf.length >= 12 &&
    buf[0] === 0x52 &&
    buf[1] === 0x49 &&
    buf[2] === 0x46 &&
    buf[3] === 0x46 &&
    buf[8] === 0x57 &&
    buf[9] === 0x45 &&
    buf[10] === 0x42 &&
    buf[11] === 0x50
  ) {
    return 'WEBP';
  }
  // BMP: BM
  if (buf[0] === 0x42 && buf[1] === 0x4d) return 'BMP';
  // TIFF: II*\0 or MM\0*
  if (
    (buf[0] === 0x49 && buf[1] === 0x49 && buf[2] === 0x2a && buf[3] === 0x00) ||
    (buf[0] === 0x4d && buf[1] === 0x4d && buf[2] === 0x00 && buf[3] === 0x2a)
  ) {
    return 'TIFF';
  }
  return 'UNKNOWN';
}

async function decodeFileToRgba(file: File): Promise<{
  data: Uint8ClampedArray;
  width: number;
  height: number;
} | null> {
  try {
    if (typeof createImageBitmap === 'function') {
      const bitmap = await createImageBitmap(file);
      try {
        const w = bitmap.width;
        const h = bitmap.height;
        if (w < 16 || h < 16) return null;
        const canvas = document.createElement('canvas');
        canvas.width = w;
        canvas.height = h;
        const ctx = canvas.getContext('2d', { willReadFrequently: true });
        if (!ctx) return null;
        // Composite transparent RGBA PNG/WEBP onto white canvas instead of dark zero-alpha pixels
        ctx.fillStyle = '#FFFFFF';
        ctx.fillRect(0, 0, w, h);
        ctx.drawImage(bitmap, 0, 0, w, h);
        const imgData = ctx.getImageData(0, 0, w, h);
        return { data: imgData.data, width: w, height: h };
      } finally {
        bitmap.close();
      }
    }
  } catch {
    // Fallback to HTMLImageElement below
  }

  return new Promise((resolve) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      try {
        const w = img.naturalWidth;
        const h = img.naturalHeight;
        if (w < 16 || h < 16) {
          resolve(null);
          return;
        }
        const canvas = document.createElement('canvas');
        canvas.width = w;
        canvas.height = h;
        const ctx = canvas.getContext('2d', { willReadFrequently: true });
        if (!ctx) {
          resolve(null);
          return;
        }
        ctx.fillStyle = '#FFFFFF';
        ctx.fillRect(0, 0, w, h);
        ctx.drawImage(img, 0, 0, w, h);
        const imgData = ctx.getImageData(0, 0, w, h);
        resolve({ data: imgData.data, width: w, height: h });
      } finally {
        URL.revokeObjectURL(url);
      }
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      resolve(null);
    };
    img.src = url;
  });
}

function sampleGrayNearest(
  gray: Uint8Array,
  srcW: number,
  srcH: number,
  dstW: number,
  dstH: number
): Uint8Array {
  const out = new Uint8Array(dstW * dstH);
  for (let y = 0; y < dstH; y++) {
    const sy = Math.min(srcH - 1, Math.floor((y * srcH) / dstH));
    const rowOffset = sy * srcW;
    const dstOffset = y * dstW;
    for (let x = 0; x < dstW; x++) {
      const sx = Math.min(srcW - 1, Math.floor((x * srcW) / dstW));
      out[dstOffset + x] = gray[rowOffset + sx];
    }
  }
  return out;
}

function isDiscreteWaferMap(
  gray: Uint8Array,
  meanChroma: number,
  w: number,
  h: number
): boolean {
  const s64 = sampleGrayNearest(gray, w, h, 64, 64);
  const n = s64.length;

  let maxVal = 0;
  let sum = 0;
  for (let i = 0; i < n; i++) {
    if (s64[i] > maxVal) maxVal = s64[i];
    sum += s64[i];
  }
  const mean = sum / n;
  let sq = 0;
  for (let i = 0; i < n; i++) {
    const d = s64[i] - mean;
    sq += d * d;
  }
  const std = Math.sqrt(sq / n);

  if (maxVal <= 2) {
    if (std < 0.15) return false;
    for (let i = 0; i < n; i++) {
      s64[i] = Math.min(255, s64[i] * 127);
    }
  } else if (std < 8.0) {
    return false;
  }

  const uniqueVals = new Set<number>();
  const hist32 = new Int32Array(32);
  for (let i = 0; i < n; i++) {
    uniqueVals.add(s64[i]);
    hist32[Math.min(31, s64[i] >> 3)]++;
  }
  const top4Count = Array.from(hist32)
    .sort((a, b) => b - a)
    .slice(0, 4)
    .reduce((a, b) => a + b, 0);
  const isQuantized = uniqueVals.size <= 24 || (top4Count / n >= 0.96 && uniqueVals.size <= 64);
  if (!isQuantized) return false;

  const cornerVals: number[] = [];
  for (let y = 0; y < 6; y++) {
    for (let x = 0; x < 6; x++) {
      cornerVals.push(s64[y * 64 + x]);
      cornerVals.push(s64[y * 64 + (63 - x)]);
      cornerVals.push(s64[(63 - y) * 64 + x]);
      cornerVals.push(s64[(63 - y) * 64 + (63 - x)]);
    }
  }
  const sortedCorners = [...cornerVals].sort((a, b) => a - b);
  const bgVal = sortedCorners[Math.floor(sortedCorners.length / 2)];
  const cMean = cornerVals.reduce((a, b) => a + b, 0) / cornerVals.length;
  const cStd = Math.sqrt(
    cornerVals.reduce((acc, v) => acc + (v - cMean) ** 2, 0) / cornerVals.length
  );

  if (cStd <= 18.0) {
    const cx = 31.5;
    const cy = 31.5;
    const r = 64 * 0.48;
    let inTotal = 0;
    let inFg = 0;
    let outTotal = 0;
    let outFg = 0;

    for (let y = 0; y < 64; y++) {
      for (let x = 0; x < 64; x++) {
        const fg = Math.abs(s64[y * 64 + x] - bgVal) > 15.0;
        const dist = Math.hypot(x - cx, y - cy);
        if (dist <= r * 0.9) {
          inTotal++;
          if (fg) inFg++;
        } else if (dist >= 64 * 0.56) {
          outTotal++;
          if (fg) outFg++;
        }
      }
    }
    const inFill = inTotal > 0 ? inFg / inTotal : 0;
    const outFill = outTotal > 0 ? outFg / outTotal : 0;
    if (inFill >= 0.55 && outFill <= 0.12 && meanChroma <= 18.0) {
      return true;
    }
  }

  return false;
}

function isOpticalMacroWafer(
  rgba: Uint8ClampedArray,
  gray: Uint8Array,
  chDiff: Uint8Array,
  w: number,
  h: number
): boolean {
  const aspect = w / h;
  if (aspect < 0.7 || aspect > 1.45) return false;

  const S = 256;
  const g256 = sampleGrayNearest(gray, w, h, S, S);

  const cornerSamples: number[] = [];
  for (let y = 0; y < 12; y++) {
    for (let x = 0; x < 12; x++) {
      cornerSamples.push(g256[y * S + x]);
      cornerSamples.push(g256[y * S + (S - 1 - x)]);
      cornerSamples.push(g256[(S - 1 - y) * S + x]);
      cornerSamples.push(g256[(S - 1 - y) * S + (S - 1 - x)]);
    }
  }
  cornerSamples.sort((a, b) => a - b);
  const bg = cornerSamples[Math.floor(cornerSamples.length / 2)];

  let fgCount = 0;
  let sumX = 0;
  let sumY = 0;
  const fg = new Uint8Array(S * S);
  for (let y = 0; y < S; y++) {
    for (let x = 0; x < S; x++) {
      const diff = Math.abs(g256[y * S + x] - bg);
      if (diff > 18) {
        fg[y * S + x] = 1;
        fgCount++;
        sumX += x;
        sumY += y;
      }
    }
  }
  const areaRatio = fgCount / (S * S);
  if (areaRatio < 0.22 || areaRatio > 0.88) return false;

  const cx = sumX / fgCount;
  const cy = sumY / fgCount;
  if (Math.abs(cx - S / 2) > 0.16 * S || Math.abs(cy - S / 2) > 0.16 * S) {
    return false;
  }

  const radius = Math.sqrt(fgCount / Math.PI);
  if (radius < 0.25 * S || radius > 0.65 * S) return false;

  let insideTotal = 0;
  let insideFg = 0;
  let outsideFg = 0;
  for (let y = 0; y < S; y++) {
    for (let x = 0; x < S; x++) {
      const dist = Math.hypot(x - cx, y - cy);
      if (dist <= radius * 0.9) {
        insideTotal++;
        if (fg[y * S + x]) insideFg++;
      } else if (dist > radius * 1.15 && fg[y * S + x]) {
        outsideFg++;
      }
    }
  }
  const fillFraction = insideTotal > 0 ? insideFg / insideTotal : 0;
  const spillFraction = outsideFg / (S * S);
  if (fillFraction < 0.78 || spillFraction > 0.14) return false;

  let dxHigh = 0;
  let dyHigh = 0;
  const diffCount = S * (S - 1);
  for (let y = 0; y < S; y++) {
    for (let x = 0; x < S - 1; x++) {
      if (Math.abs(g256[y * S + x + 1] - g256[y * S + x]) > 15) dxHigh++;
    }
  }
  for (let y = 0; y < S - 1; y++) {
    for (let x = 0; x < S; x++) {
      if (Math.abs(g256[(y + 1) * S + x] - g256[y * S + x]) > 15) dyHigh++;
    }
  }
  const crisp = dxHigh / diffCount + dyHigh / diffCount;
  if (crisp < 0.28) return false;

  let diskPixels = 0;
  let diskChromaSum = 0;
  let diskSatSum = 0;
  const rOrig = (radius / S) * Math.min(w, h) * 0.9;
  const cxOrig = (cx / S) * w;
  const cyOrig = (cy / S) * h;

  const step = Math.max(1, Math.floor(Math.min(w, h) / 256));
  for (let y = 0; y < h; y += step) {
    for (let x = 0; x < w; x += step) {
      if (Math.hypot(x - cxOrig, y - cyOrig) <= rOrig) {
        const idx = y * w + x;
        const p = idx * 4;
        const r = rgba[p];
        const g = rgba[p + 1];
        const b = rgba[p + 2];
        const maxC = Math.max(r, g, b);
        const minC = Math.min(r, g, b);
        const sat = maxC > 0 ? (maxC - minC) / maxC : 0;
        diskSatSum += sat;
        diskChromaSum += chDiff[idx];
        diskPixels++;
      }
    }
  }
  if (diskPixels === 0) return false;
  const diskSat = diskSatSum / diskPixels;
  const diskChroma = diskChromaSum / diskPixels;
  if (diskSat > 0.38 || diskChroma > 42.0) return false;

  return true;
}

function lag1Autocorrelation1D(arr: Uint8Array, w: number, h: number, horizontal: boolean): number {
  let sumX = 0;
  let sumY = 0;
  let sumXY = 0;
  let sumX2 = 0;
  let sumY2 = 0;
  let pairs = 0;

  if (horizontal) {
    for (let y = 0; y < h; y++) {
      const row = y * w;
      for (let x = 0; x < w - 1; x++) {
        const v = arr[row + x];
        const vn = arr[row + x + 1];
        sumX += v;
        sumY += vn;
        sumXY += v * vn;
        sumX2 += v * v;
        sumY2 += vn * vn;
        pairs++;
      }
    }
  } else {
    for (let y = 0; y < h - 1; y++) {
      const row = y * w;
      const nextRow = (y + 1) * w;
      for (let x = 0; x < w; x++) {
        const v = arr[row + x];
        const vn = arr[nextRow + x];
        sumX += v;
        sumY += vn;
        sumXY += v * vn;
        sumX2 += v * v;
        sumY2 += vn * vn;
        pairs++;
      }
    }
  }
  if (pairs === 0) return 0;
  const cov = sumXY / pairs - (sumX / pairs) * (sumY / pairs);
  const varX = sumX2 / pairs - (sumX / pairs) ** 2;
  const varY = sumY2 / pairs - (sumY / pairs) ** 2;
  const denom = Math.sqrt(Math.max(0, varX * varY));
  return denom > 1e-6 ? cov / denom : 0;
}

function isSemiconductorMicroscopy(
  rgba: Uint8ClampedArray,
  gray: Uint8Array,
  chDiff: Uint8Array,
  meanChroma: number,
  w: number,
  h: number
): boolean {
  if (Math.min(w, h) < 16) return false;

  const n = w * h;
  let sumG = 0;
  let satCount = 0;
  const chromaHist = new Int32Array(256);

  const step = Math.max(1, Math.floor(n / 131072));
  let sampled = 0;
  for (let i = 0; i < n; i += step) {
    const gVal = gray[i];
    sumG += gVal;
    const cd = chDiff[i];
    chromaHist[cd]++;
    const p = i * 4;
    const r = rgba[p];
    const g = rgba[p + 1];
    const b = rgba[p + 2];
    const maxC = Math.max(r, g, b);
    const minC = Math.min(r, g, b);
    const sat = maxC > 0 ? (maxC - minC) / maxC : 0;
    if (sat > 0.37 && maxC > 45) satCount++;
    sampled++;
  }

  const meanG = sumG / sampled;
  let sq = 0;
  for (let i = 0; i < n; i += step) {
    const d = gray[i] - meanG;
    sq += d * d;
  }
  const stdG = Math.sqrt(sq / sampled);
  if (stdG < 1.5) return false;

  // Reject saturated multi-hue natural photos (fruits, cars, flowers, outdoor scenery)
  let p95Chroma = 0;
  let cum = 0;
  const p95Target = sampled * 0.95;
  for (let c = 0; c < 256; c++) {
    cum += chromaHist[c];
    if (cum >= p95Target) {
      p95Chroma = c;
      break;
    }
  }
  const satFrac = satCount / sampled;
  if (meanChroma > 22.0 || p95Chroma > 45.0 || satFrac > 0.12) {
    return false;
  }

  // Aspect-ratio-preserving downsample to inspect spatial autocorrelation (rejects white noise)
  const maxDim = Math.max(w, h);
  const scale = maxDim > 256 ? 256 / maxDim : 1;
  const dw = Math.max(8, Math.round(w * scale));
  const dh = Math.max(8, Math.round(h * scale));
  const gSmall = sampleGrayNearest(gray, w, h, dw, dh);
  const corrH = lag1Autocorrelation1D(gSmall, dw, dh, true);
  const corrV = lag1Autocorrelation1D(gSmall, dw, dh, false);
  if (Math.max(corrH, corrV) < 0.15) {
    return false;
  }

  return true;
}

export async function validateImageDomainFile(
  file: File
): Promise<DomainValidationResult> {
  if (!file || file.size === 0) {
    return {
      supported: false,
      domain: 'unsupported',
      title: 'Empty File',
      message: 'The selected file is empty. Please choose a valid wafer or microscopy image.',
    };
  }

  if (file.size > MAX_IMAGE_FILE_SIZE_BYTES) {
    return {
      supported: false,
      domain: 'unsupported',
      title: 'File Too Large',
      message: 'Image exceeds the 20 MB maximum upload limit. Please compress or resize the file.',
    };
  }

  const magic = await inspectMagicHeader(file);
  if (magic === 'PDF') {
    return {
      supported: false,
      domain: 'unsupported',
      title: 'Unsupported Document',
      message: 'PDF documents are not valid images. Upload a PNG, JPG, JPEG, WEBP, BMP, or TIFF image.',
    };
  }
  if (magic === 'UNKNOWN') {
    return {
      supported: false,
      domain: 'unsupported',
      title: 'Corrupted or Unsupported File',
      message: 'File signature does not match a valid PNG, JPG, JPEG, WEBP, BMP, or TIFF image.',
    };
  }

  const decoded = await decodeFileToRgba(file);
  if (!decoded) {
    // Most browsers cannot natively decode TIFF/16-bit SEM images into Canvas 2D; allow genuine TIFF headers through to Pillow backend
    if (magic === 'TIFF') {
      return {
        supported: true,
        domain: 'semiconductor_microscopy',
        message: 'TIFF microscopy capture validated by header — ready for backend decoding.',
      };
    }
    return {
      supported: false,
      domain: 'unsupported',
      title: 'Corrupted Image',
      message: 'Image file appears corrupted or could not be decoded by the browser.',
    };
  }

  const { data, width, height } = decoded;
  const n = width * height;
  const gray = new Uint8Array(n);
  const chDiff = new Uint8Array(n);

  let chromaSum = 0;

  for (let i = 0; i < n; i++) {
    const p = i * 4;
    const r = data[p];
    const g = data[p + 1];
    const b = data[p + 2];
    gray[i] = Math.round(0.299 * r + 0.587 * g + 0.114 * b);
    const cd = Math.max(Math.abs(r - g), Math.abs(g - b), Math.abs(r - b));
    chDiff[i] = cd;
    chromaSum += cd;
  }

  const meanChroma = chromaSum / n;

  if (isDiscreteWaferMap(gray, meanChroma, width, height)) {
    return {
      supported: true,
      domain: 'wm811k_wafer_map',
      message: `Valid WM-811K wafer map (${width}×${height}px) — routed to ResNet18 classifier.`,
    };
  }

  if (isOpticalMacroWafer(data, gray, chDiff, width, height)) {
    return {
      supported: true,
      domain: 'optical_wafer_macro',
      message: `Optical circular wafer capture (${width}×${height}px) — cautious domain-shift warning will apply.`,
    };
  }

  if (isSemiconductorMicroscopy(data, gray, chDiff, meanChroma, width, height)) {
    return {
      supported: true,
      domain: 'semiconductor_microscopy',
      message: `Valid semiconductor microscopy image (${width}×${height}px) — ready for inspection.`,
    };
  }

  return {
    supported: false,
    domain: 'unsupported',
    title: UNSUPPORTED_IMAGE_TITLE,
    message: UNSUPPORTED_IMAGE_MESSAGE,
  };
}
