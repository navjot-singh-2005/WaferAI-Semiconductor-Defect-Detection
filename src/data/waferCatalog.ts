import { DefectCategory, DefectCategoryInfo } from '@/types/wafer';

export type CanonicalDefectCategory = Exclude<DefectCategory, 'Unclassified' | 'Normal' | 'Uncalibrated'>;

export const DEFECT_CATEGORIES: CanonicalDefectCategory[] = [
  'Center',
  'Donut',
  'Edge-Loc',
  'Edge-Ring',
  'Loc',
  'Near-Full',
  'Random',
  'Scratch',
  'None',
];

export function isNominalWaferClass(category: string | null | undefined): boolean {
  return category === 'None' || category === 'Normal';
}

export function getDefectCatalogInfo(category: string): DefectCategoryInfo | null {
  if (category === 'Normal') return DEFECT_CATALOG.None;
  if (category in DEFECT_CATALOG) {
    return DEFECT_CATALOG[category as CanonicalDefectCategory];
  }
  return null;
}

export const DEFECT_CATALOG: Record<CanonicalDefectCategory, DefectCategoryInfo> = {
  Center: {
    id: 'Center',
    name: 'Center',
    shortCode: 'CTR',
    description:
      'Concentrated cluster of failing dies situated near the wafer center axis, forming a radial focal spot.',
    typicalRootCause:
      'Plasma etch non-uniformity, chuck center thermal hotspot, or spin-coat dispense puddle anomaly.',
    defaultSeverity: 'High',
    recommendedAction: 'Inspect RF center-to-edge power ratio and ESC helium backside cooling.',
    color: '#DC2626',
    demoSharePercent: 11.4,
    demoCount: 142,
    avgConfidence: 0.946,
  },
  Donut: {
    id: 'Donut',
    name: 'Donut',
    shortCode: 'DNT',
    description:
      'Annular ring of defective dies surrounding a functional central region with clean outer perimeter.',
    typicalRootCause:
      'CMP pad conditioning zone wear, uneven photoresist bake ring, or gas showerhead flow imbalance.',
    defaultSeverity: 'High',
    recommendedAction: 'Audit CMP slurry flow profile and multi-zone hotplate calibration.',
    color: '#EA580C',
    demoSharePercent: 6.2,
    demoCount: 77,
    avgConfidence: 0.921,
  },
  'Edge-Ring': {
    id: 'Edge-Ring',
    name: 'Edge-Ring',
    shortCode: 'ERG',
    description:
      'Continuous or near-continuous band of die failures tracking the outer wafer bevel perimeter.',
    typicalRootCause:
      'Edge bead removal (EBR) drift, focus ring erosion in plasma chamber, or edge-roll-off in CMP.',
    defaultSeverity: 'Critical',
    recommendedAction: 'Schedule plasma focus ring replacement and verify EBR nozzle alignment.',
    color: '#B91C1C',
    demoSharePercent: 14.8,
    demoCount: 184,
    avgConfidence: 0.961,
  },
  'Edge-Loc': {
    id: 'Edge-Loc',
    name: 'Edge-Loc',
    shortCode: 'ELC',
    description:
      'Localized arc or sector cluster touching the wafer edge without forming a complete perimeter ring.',
    typicalRootCause:
      'Robot end-effector edge contact, localized clamp shadow, or localized chemical splash at edge.',
    defaultSeverity: 'Medium',
    recommendedAction: 'Check wafer handler alignment and edge-exclusion clamp pins.',
    color: '#F59E0B',
    demoSharePercent: 12.6,
    demoCount: 157,
    avgConfidence: 0.912,
  },
  Loc: {
    id: 'Loc',
    name: 'Loc',
    shortCode: 'LOC',
    description:
      'Isolated, compact cluster of defective dies located within the interior wafer area away from the edge.',
    typicalRootCause:
      'Localized reticle pellicle particle, micro-bubble in resist dispense, or isolated chamber flake.',
    defaultSeverity: 'Medium',
    recommendedAction: 'Cross-check stepper reticle inspection log and clean chamber upper electrode.',
    color: '#D97706',
    demoSharePercent: 13.5,
    demoCount: 168,
    avgConfidence: 0.908,
  },
  Scratch: {
    id: 'Scratch',
    name: 'Scratch',
    shortCode: 'SCR',
    description:
      'Linear, curved, or micro-arc trace of consecutive die defects spanning across multiple die rows.',
    typicalRootCause:
      'CMP abrasive micro-scratch, robotic wafer transfer abrasion, or particle dragged during polish.',
    defaultSeverity: 'High',
    recommendedAction: 'Quarantine lot for inline optical review and inspect CMP pad conditioner diamond disk.',
    color: '#2563EB',
    demoSharePercent: 9.3,
    demoCount: 116,
    avgConfidence: 0.958,
  },
  Random: {
    id: 'Random',
    name: 'Random',
    shortCode: 'RND',
    description:
      'Spatially uncorrelated, scattered single-die defects distributed across the active wafer surface.',
    typicalRootCause:
      'Ambient cleanroom airborne particulates, slurry filtration breakthrough, or chemical impurity.',
    defaultSeverity: 'Low',
    recommendedAction: 'Review cleanroom particle counter telemetry and wet-bench point-of-use filters.',
    color: '#6366F1',
    demoSharePercent: 8.1,
    demoCount: 101,
    avgConfidence: 0.884,
  },
  'Near-Full': {
    id: 'Near-Full',
    name: 'Near-Full',
    shortCode: 'NFL',
    description:
      'Catastrophic wafer-wide defect saturation covering >75% of functional die sites.',
    typicalRootCause:
      'Severe lithography dose/focus miscalibration, wrong recipe execution, or gross film delamination.',
    defaultSeverity: 'Critical',
    recommendedAction: 'Immediate tool halt, engineering hold on lot, and recipe/interlock verification.',
    color: '#991B1B',
    demoSharePercent: 3.4,
    demoCount: 42,
    avgConfidence: 0.985,
  },
  None: {
    id: 'None',
    name: 'None',
    shortCode: 'NON',
    description:
      'Nominal silicon wafer within baseline yield tolerances with no systematic spatial defect signature.',
    typicalRootCause: 'Nominal tool performance across etch, deposition, lithography, and CMP modules.',
    defaultSeverity: 'Low',
    recommendedAction: 'Release wafer to downstream fab routing.',
    color: '#0D9488',
    demoSharePercent: 20.7,
    demoCount: 258,
    avgConfidence: 0.974,
  },
};

export const DEMO_DAILY_TREND = [
  { date: 'Nov 25', total: 142, defective: 34, normal: 108, avgConfidence: 94.1 },
  { date: 'Nov 26', total: 158, defective: 41, normal: 117, avgConfidence: 94.5 },
  { date: 'Nov 27', total: 136, defective: 29, normal: 107, avgConfidence: 95.0 },
  { date: 'Nov 28', total: 171, defective: 46, normal: 125, avgConfidence: 93.8 },
  { date: 'Nov 29', total: 164, defective: 38, normal: 126, avgConfidence: 94.9 },
  { date: 'Nov 30', total: 149, defective: 31, normal: 118, avgConfidence: 95.4 },
  { date: 'Dec 01', total: 182, defective: 49, normal: 133, avgConfidence: 94.2 },
  { date: 'Dec 02', total: 194, defective: 44, normal: 150, avgConfidence: 95.1 },
  { date: 'Dec 03', total: 176, defective: 37, normal: 139, avgConfidence: 95.6 },
  { date: 'Dec 04', total: 205, defective: 52, normal: 153, avgConfidence: 94.4 },
  { date: 'Dec 05', total: 189, defective: 40, normal: 149, avgConfidence: 95.8 },
  { date: 'Dec 06', total: 168, defective: 35, normal: 133, avgConfidence: 96.1 },
  { date: 'Dec 07', total: 198, defective: 43, normal: 155, avgConfidence: 95.3 },
  { date: 'Dec 08', total: 214, defective: 47, normal: 167, avgConfidence: 95.7 },
];

export const DEMO_MONTHLY_TREND = [
  { month: 'Jul', total: 3840, defective: 912, normal: 2928, yieldRate: 76.3 },
  { month: 'Aug', total: 4120, defective: 945, normal: 3175, yieldRate: 77.1 },
  { month: 'Sep', total: 4390, defective: 968, normal: 3422, yieldRate: 77.9 },
  { month: 'Oct', total: 4610, defective: 974, normal: 3636, yieldRate: 78.9 },
  { month: 'Nov', total: 4880, defective: 992, normal: 3888, yieldRate: 79.7 },
  { month: 'Dec (MTD)', total: 1526, defective: 307, normal: 1219, yieldRate: 79.9 },
];

export const DEMO_CONFIDENCE_HISTOGRAM = [
  { bucket: '60-70%', count: 18 },
  { bucket: '70-80%', count: 47 },
  { bucket: '80-85%', count: 84 },
  { bucket: '85-90%', count: 168 },
  { bucket: '90-95%', count: 412 },
  { bucket: '95-100%', count: 516 },
];
