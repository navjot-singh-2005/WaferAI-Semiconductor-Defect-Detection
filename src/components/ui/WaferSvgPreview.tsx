import { DefectCategory } from '@/types/wafer';

/**
 * Crisp vector wafer-map illustration showing canonical defect spatial signatures
 * for documentation and classification cards.
 */
export function WaferSvgPreview({
  category,
  size = 76,
}: {
  category: DefectCategory;
  size?: number;
}) {
  const dots: Array<{ cx: number; cy: number; r?: number }> = [];

  // Deterministic die pattern for each canonical wafer-map class
  if (category === 'Center') {
    for (let x = -2; x <= 2; x++) {
      for (let y = -2; y <= 2; y++) {
        if (Math.hypot(x, y) <= 2.1) dots.push({ cx: 50 + x * 6, cy: 50 + y * 6 });
      }
    }
  } else if (category === 'Donut') {
    for (let a = 0; a < 16; a++) {
      const ang = (a / 16) * Math.PI * 2;
      dots.push({ cx: 50 + Math.cos(ang) * 21, cy: 50 + Math.sin(ang) * 21 });
    }
  } else if (category === 'Edge-Ring') {
    for (let a = 0; a < 24; a++) {
      const ang = (a / 24) * Math.PI * 2;
      dots.push({ cx: 50 + Math.cos(ang) * 37, cy: 50 + Math.sin(ang) * 37 });
    }
  } else if (category === 'Edge-Loc') {
    for (let a = -3; a <= 3; a++) {
      const ang = (a / 18) * Math.PI * 2;
      dots.push({ cx: 50 + Math.cos(ang) * 36, cy: 50 + Math.sin(ang) * 36 });
      if (Math.abs(a) <= 2) {
        dots.push({ cx: 50 + Math.cos(ang) * 30, cy: 50 + Math.sin(ang) * 30 });
      }
    }
  } else if (category === 'Loc') {
    const offsets = [
      [14, -12],
      [20, -12],
      [14, -6],
      [20, -6],
      [17, -17],
      [25, -9],
    ];
    offsets.forEach(([ox, oy]) => dots.push({ cx: 50 + ox, cy: 50 + oy }));
  } else if (category === 'Scratch') {
    for (let i = -5; i <= 5; i++) {
      dots.push({ cx: 50 + i * 5.2, cy: 50 + i * 3.1 - Math.sin(i * 0.4) * 3 });
    }
  } else if (category === 'Random') {
    const pts = [
      [30, 32],
      [64, 28],
      [42, 68],
      [70, 56],
      [26, 58],
      [54, 42],
      [59, 73],
      [36, 44],
    ];
    pts.forEach(([cx, cy]) => dots.push({ cx, cy }));
  } else if (category === 'Near-Full') {
    for (let gx = -5; gx <= 5; gx++) {
      for (let gy = -5; gy <= 5; gy++) {
        if (Math.hypot(gx, gy) <= 5.2 && (gx + gy) % 7 !== 0) {
          dots.push({ cx: 50 + gx * 6.5, cy: 50 + gy * 6.5, r: 2.1 });
        }
      }
    }
  } else {
    // Normal: minimal pass indicator dots
    dots.push({ cx: 34, cy: 38, r: 1.4 });
  }

  const defectFill =
    category === 'Normal' || category === 'None'
      ? '#0D9488'
      : category === 'Random'
      ? '#6366F1'
      : '#DC2626';

  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 100 100"
      className="shrink-0 select-none"
      aria-label={`${category} wafer map schematic`}
    >
      <circle cx="50" cy="50" r="44" fill="#0F172A" stroke="#64748B" strokeWidth="2" />
      <circle cx="50" cy="50" r="39" fill="none" stroke="#334155" strokeWidth="0.6" strokeDasharray="2 2" />
      <line x1="10" y1="50" x2="90" y2="50" stroke="#1E293B" strokeWidth="0.7" />
      <line x1="50" y1="10" x2="50" y2="90" stroke="#1E293B" strokeWidth="0.7" />
      {dots.map((d, idx) => (
        <circle key={idx} cx={d.cx} cy={d.cy} r={d.r ?? 2.3} fill={defectFill} opacity="0.92" />
      ))}
      <path d="M 46 94 A 4 4 0 0 1 54 94" fill="#F4F7FC" stroke="#64748B" strokeWidth="1" />
    </svg>
  );
}
