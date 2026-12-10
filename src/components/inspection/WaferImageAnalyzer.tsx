import React, { useRef, useState } from 'react';
import {
  ZoomIn,
  ZoomOut,
  RotateCcw,
  Download,
  Eye,
  Flame,
  Columns2,
  SquareDashedBottom,
  Info,
  Move,
  Maximize2,
  Minimize2,
  SlidersHorizontal,
  Target,
} from 'lucide-react';
import { DefectCategory, DefectRegion } from '@/types/wafer';
import { Button } from '@/components/ui/Button';
import { cn } from '@/utils/cn';

export type AnalyzerViewMode =
  | 'original'
  | 'gradcam'
  | 'anomaly_heatmap'
  | 'anomaly_overlay'
  | 'split'
  | 'compare';

interface WaferImageAnalyzerProps {
  imageUrl: string;
  gradcamHeatmapUrl?: string;
  gradcamOverlayUrl?: string;
  anomalyHeatmapUrl?: string;
  anomalyOverlayUrl?: string;
  waferId: string;
  predictedClass?: DefectCategory;
  confidence?: number | null;
  regions: DefectRegion[];
  hasAnalysis: boolean;
  explainabilityNote?: string;
  localizationNote?: string;
  hideUnsupportedTabs?: boolean;
  onDownloadSuccess?: () => void;
}

export function WaferImageAnalyzer({
  imageUrl,
  gradcamHeatmapUrl,
  gradcamOverlayUrl,
  anomalyHeatmapUrl,
  anomalyOverlayUrl,
  waferId,
  predictedClass,
  confidence,
  regions,
  hasAnalysis,
  explainabilityNote,
  localizationNote,
  hideUnsupportedTabs = false,
  onDownloadSuccess,
}: WaferImageAnalyzerProps) {
  const hasGradcam = Boolean(gradcamOverlayUrl || gradcamHeatmapUrl);
  const hasAnomaly = Boolean(anomalyOverlayUrl || anomalyHeatmapUrl);

  const [viewMode, setViewMode] = useState<AnalyzerViewMode>('original');
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [isDragging, setIsDragging] = useState(false);
  const dragStartRef = useRef({ x: 0, y: 0, panX: 0, panY: 0 });

  const [imageOpacity, setImageOpacity] = useState(100);
  const [showHeatmap, setShowHeatmap] = useState(true);
  const [heatmapOpacity, setHeatmapOpacity] = useState(74);
  const [showRegions, setShowRegions] = useState(true);
  const [cursorCoord, setCursorCoord] = useState<{ x: number; y: number } | null>(null);
  const [activeRegionId, setActiveRegionId] = useState<string | null>(null);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [splitPercent, setSplitPercent] = useState(50);

  const containerRef = useRef<HTMLDivElement>(null);
  const viewportRef = useRef<HTMLDivElement>(null);
  const splitStageRef = useRef<HTMLDivElement>(null);
  const draggingSplitRef = useRef(false);

  React.useEffect(() => {
    if (!hasAnalysis) {
      setViewMode('original');
    } else if (hasGradcam) {
      setViewMode('gradcam');
    } else if (hasAnomaly) {
      setViewMode('anomaly_overlay');
    }
  }, [hasAnalysis, hasGradcam, hasAnomaly]);

  React.useEffect(() => {
    const onFsChange = () => {
      setIsFullscreen(Boolean(document.fullscreenElement));
    };
    document.addEventListener('fullscreenchange', onFsChange);
    return () => document.removeEventListener('fullscreenchange', onFsChange);
  }, []);

  const toggleFullscreen = async () => {
    if (!containerRef.current) return;
    try {
      if (!document.fullscreenElement) {
        await containerRef.current.requestFullscreen();
      } else {
        await document.exitFullscreen();
      }
    } catch {
      // ignore if fullscreen blocked by browser
    }
  };

  const handleZoomIn = () => setZoom((z) => Math.min(4, Number((z + 0.25).toFixed(2))));
  const handleZoomOut = () => setZoom((z) => Math.max(0.5, Number((z - 0.25).toFixed(2))));
  const handleResetView = () => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
  };

  const handleWheel = (e: React.WheelEvent) => {
    e.preventDefault();
    const delta = e.deltaY < 0 ? 0.15 : -0.15;
    setZoom((z) => Math.min(4, Math.max(0.5, Number((z + delta).toFixed(2)))));
  };

  const handleMouseDown = (e: React.MouseEvent) => {
    if (e.button !== 0) return;
    setIsDragging(true);
    dragStartRef.current = { x: e.clientX, y: e.clientY, panX: pan.x, panY: pan.y };
  };

  const handleMouseMove = (e: React.MouseEvent) => {
    if (viewportRef.current) {
      const rect = viewportRef.current.getBoundingClientRect();
      const nx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      const ny = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
      setCursorCoord({ x: Number(nx.toFixed(2)), y: Number(ny.toFixed(2)) });
    }
    if (!isDragging) return;
    setPan({
      x: dragStartRef.current.panX + (e.clientX - dragStartRef.current.x),
      y: dragStartRef.current.panY + (e.clientY - dragStartRef.current.y),
    });
  };

  const handleMouseUp = () => setIsDragging(false);

  const handleDownloadAnnotated = async () => {
    const loadImg = (src: string) =>
      new Promise<HTMLImageElement>((resolve, reject) => {
        const img = new Image();
        img.crossOrigin = 'anonymous';
        img.onload = () => resolve(img);
        img.onerror = reject;
        img.src = src;
      });

    try {
      const baseSrc =
        viewMode === 'anomaly_overlay' && anomalyOverlayUrl && showHeatmap
          ? anomalyOverlayUrl
          : viewMode === 'gradcam' && gradcamOverlayUrl && showHeatmap
          ? gradcamOverlayUrl
          : imageUrl;

      const baseImg = await loadImg(baseSrc);
      const canvas = document.createElement('canvas');
      const w = baseImg.naturalWidth || 512;
      const h = baseImg.naturalHeight || 512;
      const footerH = 44;
      canvas.width = w;
      canvas.height = h + footerH;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      ctx.fillStyle = '#0F172A';
      ctx.fillRect(0, 0, canvas.width, canvas.height);

      ctx.globalAlpha = imageOpacity / 100;
      ctx.drawImage(baseImg, 0, 0, w, h);
      ctx.globalAlpha = 1;

      if (hasAnalysis && showHeatmap && viewMode === 'anomaly_heatmap' && anomalyHeatmapUrl) {
        try {
          const hmImg = await loadImg(anomalyHeatmapUrl);
          ctx.globalAlpha = heatmapOpacity / 100;
          ctx.drawImage(hmImg, 0, 0, w, h);
          ctx.globalAlpha = 1;
        } catch {
          // ignore
        }
      }

      ctx.fillStyle = '#1E293B';
      ctx.fillRect(0, h, w, footerH);
      ctx.fillStyle = '#F8FAFC';
      ctx.font = '600 13px Inter, sans-serif';
      const confLabel =
        confidence != null && Number.isFinite(confidence)
          ? ` (${Math.round(confidence * 100)}%)`
          : '';
      const summaryText = hasAnalysis
        ? `WaferAI | ${waferId} | ${predictedClass ?? 'Anomaly'}${confLabel} | ${viewMode.toUpperCase()}`
        : `WaferAI | ${waferId} | Raw Wafer Capture`;
      ctx.fillText(summaryText, 14, h + 27);

      const url = canvas.toDataURL('image/png');
      const link = document.createElement('a');
      link.href = url;
      link.download = `${waferId || 'wafer'}_${viewMode}.png`;
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
      onDownloadSuccess?.();
    } catch {
      const link = document.createElement('a');
      link.href = anomalyOverlayUrl || gradcamOverlayUrl || imageUrl;
      link.download = `${waferId || 'wafer'}_visual.png`;
      link.click();
    }
  };

  const renderLayerOverlays = (mode: AnalyzerViewMode) => {
    let displaySrc = imageUrl;
    let dynamicHeatmapSrc: string | undefined;
    let drawRegionBoxes = false;

    if (mode === 'gradcam' && showHeatmap) {
      if (gradcamOverlayUrl) {
        displaySrc = gradcamOverlayUrl;
      } else if (gradcamHeatmapUrl) {
        dynamicHeatmapSrc = gradcamHeatmapUrl;
      }
    } else if (mode === 'anomaly_heatmap' && showHeatmap) {
      dynamicHeatmapSrc = anomalyHeatmapUrl;
      drawRegionBoxes = showRegions;
    } else if (mode === 'anomaly_overlay') {
      if (anomalyOverlayUrl && showHeatmap) {
        displaySrc = anomalyOverlayUrl;
      } else {
        if (showHeatmap && anomalyHeatmapUrl) dynamicHeatmapSrc = anomalyHeatmapUrl;
        drawRegionBoxes = showRegions;
      }
    }

    return (
      <div className="relative flex h-full w-full items-center justify-center">
        <div
          className="relative max-h-full max-w-full transition-transform duration-75 ease-out"
          style={{
            transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
          }}
        >
          <img
            src={displaySrc}
            alt={`Wafer ${waferId}`}
            draggable={false}
            className="block max-h-[420px] w-auto select-none rounded-md object-contain shadow-sm"
            style={{ opacity: imageOpacity / 100 }}
          />

          {dynamicHeatmapSrc && (
            <img
              src={dynamicHeatmapSrc}
              alt="Spatial heatmap layer"
              draggable={false}
              className="pointer-events-none absolute inset-0 h-full w-full select-none rounded-md object-contain"
              style={{ opacity: heatmapOpacity / 100 }}
            />
          )}

          {drawRegionBoxes && regions.length > 0 && (
            <div className="pointer-events-none absolute inset-0">
              {regions.map((region) => {
                const isCritical = region.severity === 'Critical' || region.severity === 'High';
                const isActive = activeRegionId === region.id;
                return (
                  <div
                    key={region.id}
                    onMouseEnter={() => setActiveRegionId(region.id)}
                    onMouseLeave={() => setActiveRegionId(null)}
                    className={cn(
                      'pointer-events-auto absolute rounded border-2 transition-all',
                      isCritical
                        ? 'border-[#DC2626] bg-red-500/10'
                        : 'border-[#F59E0B] bg-amber-500/10',
                      isActive && 'ring-2 ring-white/85'
                    )}
                    style={{
                      left: `${region.x * 100}%`,
                      top: `${region.y * 100}%`,
                      width: `${region.width * 100}%`,
                      height: `${region.height * 100}%`,
                    }}
                  >
                    <span
                      className={cn(
                        'absolute -top-5 left-0 whitespace-nowrap rounded px-1.5 py-0.5 font-mono text-[10px] font-semibold text-white shadow-sm',
                        isCritical ? 'bg-[#DC2626]' : 'bg-[#D97706]'
                      )}
                    >
                      {region.id} · {Math.round(region.confidence * 100)}%
                    </span>
                  </div>
                );
              })}
            </div>
          )}

        </div>
      </div>
    );
  };

  const activeDisclosure =
    viewMode === 'anomaly_heatmap' || viewMode === 'anomaly_overlay'
      ? localizationNote ??
        'PatchCore spatial anomaly map & contour localization — highlights regions deviating from normal wafers, not a supervised pixel segmentation mask.'
      : viewMode === 'split'
      ? 'Interactive Split Wipe comparison — drag the divider left/right to compare Original Capture against the active AI inspection layer.'
      : explainabilityNote ??
        'Grad-CAM model attention visualization — highlights regions influencing classifier prediction, not verified physical defect segmentation.';

  const primaryAiMode: AnalyzerViewMode = hasAnomaly
    ? 'anomaly_overlay'
    : hasGradcam
    ? 'gradcam'
    : 'original';

  const primaryAiLabel =
    primaryAiMode === 'anomaly_overlay'
      ? 'PatchCore Anomaly'
      : primaryAiMode === 'gradcam'
      ? 'Grad-CAM Attention'
      : 'AI Layer';

  const updateSplitFromPointer = (clientX: number) => {
    if (!splitStageRef.current) return;
    const rect = splitStageRef.current.getBoundingClientRect();
    if (rect.width <= 0) return;
    const pct = Math.max(5, Math.min(95, ((clientX - rect.left) / rect.width) * 100));
    setSplitPercent(Number(pct.toFixed(1)));
  };

  return (
    <div
      ref={containerRef}
      className={cn(
        'flex flex-col rounded-xl border border-[#D5DCE4] bg-[#F7F8FA] shadow-card',
        isFullscreen && 'h-screen w-screen rounded-none'
      )}
    >
      {/* Toolbar Header */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#D5DCE4] px-4 py-3">
        <div className="flex flex-wrap items-center gap-1 rounded-lg border border-[#D5DCE4] bg-[#E9EDF2]/80 p-1">
          {[
            { id: 'original' as const, label: 'Original', icon: Eye, disabled: false },
            { id: 'gradcam' as const, label: 'Grad-CAM', icon: Flame, disabled: !hasGradcam },
            {
              id: 'anomaly_heatmap' as const,
              label: 'Anomaly Heatmap',
              icon: Target,
              disabled: !hasAnomaly,
            },
            {
              id: 'anomaly_overlay' as const,
              label: 'Anomaly Overlay',
              icon: SquareDashedBottom,
              disabled: !hasAnomaly,
            },
            {
              id: 'split' as const,
              label: 'Split Wipe',
              icon: SlidersHorizontal,
              disabled: !hasAnalysis,
            },
            {
              id: 'compare' as const,
              label: 'Side-by-Side',
              icon: Columns2,
              disabled: !hasAnalysis,
            },
          ]
            .filter((tab) => !hideUnsupportedTabs || !tab.disabled)
            .map((tab) => {
            const Icon = tab.icon;
            const active = viewMode === tab.id;
            return (
              <button
                key={tab.id}
                disabled={tab.disabled}
                onClick={() => setViewMode(tab.id)}
                className={cn(
                  'inline-flex items-center gap-1.5 rounded-md px-2.5 py-1.5 text-xs font-medium transition-all',
                  active
                    ? 'bg-white text-[#5279C7] shadow-sm'
                    : 'text-[#5A6779] hover:text-[#202B3C]',
                  tab.disabled && 'cursor-not-allowed opacity-40'
                )}
              >
                <Icon className="h-3.5 w-3.5" />
                {tab.label}
              </button>
            );
          })}
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <div className="flex items-center rounded-lg border border-[#D5DCE4] bg-[#E9EDF2]/65">
            <button
              onClick={handleZoomOut}
              className="p-1.5 text-[#5A6779] hover:text-[#202B3C]"
              title="Zoom out"
              aria-label="Zoom out"
            >
              <ZoomOut className="h-3.5 w-3.5" />
            </button>
            <span className="min-w-[46px] text-center font-mono text-xs font-medium text-[#202B3C]">
              {Math.round(zoom * 100)}%
            </span>
            <button
              onClick={handleZoomIn}
              className="p-1.5 text-[#5A6779] hover:text-[#202B3C]"
              title="Zoom in"
              aria-label="Zoom in"
            >
              <ZoomIn className="h-3.5 w-3.5" />
            </button>
          </div>

          <div className="hidden items-center rounded-lg border border-[#D5DCE4] bg-[#E9EDF2]/65 p-0.5 text-[11px] font-mono sm:flex">
            {[1, 1.5, 2].map((preset) => (
              <button
                key={preset}
                type="button"
                onClick={() => setZoom(preset)}
                className={cn(
                  'rounded px-1.5 py-0.5 transition-colors',
                  Math.abs(zoom - preset) < 0.01
                    ? 'bg-white font-semibold text-[#5279C7] shadow-sm'
                    : 'text-[#5A6779] hover:text-[#202B3C]'
                )}
              >
                {preset}x
              </button>
            ))}
          </div>

          <Button variant="outline" size="sm" onClick={handleResetView} title="Reset zoom & pan">
            <RotateCcw className="h-3.5 w-3.5" />
          </Button>

          <Button
            variant="outline"
            size="sm"
            onClick={() => void toggleFullscreen()}
            title={isFullscreen ? 'Exit fullscreen' : 'Fullscreen viewer'}
          >
            {isFullscreen ? (
              <Minimize2 className="h-3.5 w-3.5" />
            ) : (
              <Maximize2 className="h-3.5 w-3.5" />
            )}
          </Button>

          <Button
            variant="primary"
            size="sm"
            onClick={() => void handleDownloadAnnotated()}
            title="Download visualization PNG"
          >
            <Download className="h-3.5 w-3.5" />
            Export
          </Button>
        </div>
      </div>

      {/* Disclosure Banner */}
      {hasAnalysis && viewMode !== 'original' && (
        <div className="flex items-center justify-between gap-2 border-b border-[#C9D7EE] bg-[#EEF3FA] px-4 py-1.5 text-[11px] text-[#202B3C]">
          <div className="flex items-center gap-1.5">
            <Info className="h-3.5 w-3.5 shrink-0 text-[#5279C7]" />
            <span>{activeDisclosure}</span>
          </div>
        </div>
      )}

      {/* Viewport Stage */}
      <div
        ref={viewportRef}
        onWheel={handleWheel}
        onMouseDown={handleMouseDown}
        onMouseMove={handleMouseMove}
        onMouseUp={handleMouseUp}
        onMouseLeave={() => {
          handleMouseUp();
          setCursorCoord(null);
        }}
        className={cn(
          'relative min-h-[460px] flex-1 overflow-hidden bg-[#202B3C] p-4 select-none',
          isDragging ? 'cursor-grabbing' : 'cursor-grab'
        )}
      >
        <div
          className="pointer-events-none absolute inset-0 opacity-20"
          style={{
            backgroundImage:
              'linear-gradient(to right, #303E52 1px, transparent 1px), linear-gradient(to bottom, #303E52 1px, transparent 1px)',
            backgroundSize: '32px 32px',
          }}
        />

        {viewMode === 'compare' && hasAnalysis ? (
          <div
            className={cn(
              'relative z-10 grid h-full min-h-[400px] grid-cols-1 gap-3',
              hasGradcam && hasAnomaly
                ? 'md:grid-cols-3'
                : 'md:grid-cols-2'
            )}
          >
            <div className="relative flex flex-col items-center justify-center overflow-hidden rounded-lg border border-slate-700/80 bg-slate-950/60 p-3">
              <span className="absolute left-2.5 top-2.5 z-20 rounded bg-slate-800/90 px-2 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-slate-200">
                Original Capture
              </span>
              {renderLayerOverlays('original')}
            </div>

            {hasGradcam && (
              <div className="relative flex flex-col items-center justify-center overflow-hidden rounded-lg border border-slate-700/80 bg-slate-950/60 p-3">
                <span className="absolute left-2.5 top-2.5 z-20 rounded bg-blue-600/90 px-2 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-white">
                  Classification Grad-CAM
                </span>
                {renderLayerOverlays('gradcam')}
              </div>
            )}

            {hasAnomaly && (
              <div className="relative flex flex-col items-center justify-center overflow-hidden rounded-lg border border-slate-700/80 bg-slate-950/60 p-3">
                <span className="absolute left-2.5 top-2.5 z-20 rounded bg-amber-600/90 px-2 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-white">
                  PatchCore Anomaly Overlay
                </span>
                {renderLayerOverlays('anomaly_overlay')}
              </div>
            )}
          </div>
        ) : viewMode === 'split' && hasAnalysis ? (
          <div
            ref={splitStageRef}
            onPointerMove={(e) => {
              if (draggingSplitRef.current) updateSplitFromPointer(e.clientX);
            }}
            onPointerUp={() => {
              draggingSplitRef.current = false;
            }}
            onPointerLeave={() => {
              draggingSplitRef.current = false;
            }}
            className="relative z-10 flex min-h-[410px] items-center justify-center overflow-hidden rounded-lg border border-slate-700/80 bg-slate-950/60 p-3"
          >
            {/* Left label & Right label */}
            <span className="pointer-events-none absolute left-3 top-3 z-30 rounded bg-slate-800/90 px-2 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-slate-200">
              Original
            </span>
            <span className="pointer-events-none absolute right-3 top-3 z-30 rounded bg-blue-600/90 px-2 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-white">
              {primaryAiLabel}
            </span>

            {/* Base AI layer */}
            <div className="relative h-full w-full">
              {renderLayerOverlays(primaryAiMode)}
            </div>

            {/* Clipped Original layer on Left */}
            <div
              className="pointer-events-none absolute inset-3 overflow-hidden"
              style={{ clipPath: `inset(0 ${100 - splitPercent}% 0 0)` }}
            >
              {renderLayerOverlays('original')}
            </div>

            {/* Interactive Curtain Handle */}
            <div
              role="slider"
              aria-label="Comparison split position"
              aria-valuemin={5}
              aria-valuemax={95}
              aria-valuenow={Math.round(splitPercent)}
              tabIndex={0}
              onPointerDown={(e) => {
                e.stopPropagation();
                draggingSplitRef.current = true;
                updateSplitFromPointer(e.clientX);
              }}
              className="absolute inset-y-0 z-30 w-6 -translate-x-1/2 cursor-ew-resize"
              style={{ left: `${splitPercent}%` }}
            >
              <div className="mx-auto h-full w-0.5 bg-white shadow-[0_0_8px_rgba(0,0,0,0.65)]" />
              <div className="absolute left-1/2 top-1/2 flex h-8 w-8 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border border-slate-200 bg-white text-[#1E293B] shadow-md">
                <SlidersHorizontal className="h-3.5 w-3.5" />
              </div>
            </div>
          </div>
        ) : (
          <div className="relative z-10 flex min-h-[400px] items-center justify-center">
            {renderLayerOverlays(viewMode)}
          </div>
        )}

        <div className="pointer-events-none absolute bottom-3 left-3 right-3 z-20 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 rounded-md bg-slate-900/85 px-2.5 py-1 font-mono text-[11px] text-slate-300 backdrop-blur-sm">
            <Move className="h-3 w-3 text-slate-400" />
            <span>Drag to pan · Scroll to zoom</span>
          </div>
          <div className="flex items-center gap-3 rounded-md bg-slate-900/85 px-2.5 py-1 font-mono text-[11px] text-slate-300 backdrop-blur-sm">
            <span>
              Pos:{' '}
              {cursorCoord ? `(${cursorCoord.x.toFixed(2)}, ${cursorCoord.y.toFixed(2)})` : '—'}
            </span>
            <span>Zoom: {Math.round(zoom * 100)}%</span>
          </div>
        </div>
      </div>

      {/* Controls Footer */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-t border-[#E2E8F0] bg-[#F8FAFC] px-4 py-3 text-xs">
        <div className="flex flex-wrap items-center gap-5">
          <label className="flex items-center gap-2.5 text-[#64748B]">
            <span className="font-medium text-[#1E293B]">Image Opacity</span>
            <input
              type="range"
              min={20}
              max={100}
              value={imageOpacity}
              onChange={(e) => setImageOpacity(Number(e.target.value))}
              className="h-1.5 w-24 cursor-pointer accent-[#2563EB]"
            />
            <span className="w-8 font-mono text-[11px] text-[#1E293B]">{imageOpacity}%</span>
          </label>

          <div className="flex items-center gap-2.5">
            <button
              type="button"
              disabled={!hasAnalysis}
              onClick={() => setShowHeatmap((v) => !v)}
              className={cn(
                'inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 font-medium transition-colors',
                showHeatmap && hasAnalysis
                  ? 'border-blue-200 bg-blue-50 text-[#2563EB]'
                  : 'border-[#E2E8F0] bg-white text-[#64748B]',
                !hasAnalysis && 'cursor-not-allowed opacity-50'
              )}
            >
              <Flame className="h-3.5 w-3.5" />
              Heatmap {showHeatmap ? 'On' : 'Off'}
            </button>
            {showHeatmap && hasAnalysis && (
              <input
                type="range"
                min={15}
                max={100}
                value={heatmapOpacity}
                onChange={(e) => setHeatmapOpacity(Number(e.target.value))}
                className="h-1.5 w-20 cursor-pointer accent-[#2563EB]"
                aria-label="Heatmap opacity"
              />
            )}
          </div>

          {regions.length > 0 && (
            <button
              type="button"
              disabled={!hasAnalysis}
              onClick={() => setShowRegions((v) => !v)}
              className={cn(
                'inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 font-medium transition-colors',
                showRegions && hasAnalysis
                  ? 'border-teal-200 bg-teal-50 text-[#0D9488]'
                  : 'border-[#E2E8F0] bg-white text-[#64748B]',
                !hasAnalysis && 'cursor-not-allowed opacity-50'
              )}
            >
              <SquareDashedBottom className="h-3.5 w-3.5" />
              Regions ({regions.length})
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
