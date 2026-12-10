import { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { ArrowRight, CheckCircle2, Layers, ShieldAlert } from 'lucide-react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Cell,
} from 'recharts';
import { CanonicalDefectCategory, DEFECT_CATALOG, DEFECT_CATEGORIES } from '@/data/waferCatalog';
import { Card, CardContent, CardHeader } from '@/components/ui/Card';
import { Button } from '@/components/ui/Button';
import { Badge, SeverityBadge } from '@/components/ui/Badge';
import { WaferSvgPreview } from '@/components/ui/WaferSvgPreview';
import { DemoBanner } from '@/components/ui/DemoBanner';
import { PageHeader } from '@/components/ui/PageHeader';
import { cn } from '@/utils/cn';

export function DefectClassificationPage() {
  const navigate = useNavigate();
  const [selected, setSelected] = useState<CanonicalDefectCategory>('Edge-Ring');

  const selectedInfo = DEFECT_CATALOG[selected];

  const classStats = DEFECT_CATEGORIES.map((cat) => ({
    name: cat,
    count: DEFECT_CATALOG[cat].demoCount,
    avgConfidence: Number((DEFECT_CATALOG[cat].avgConfidence * 100).toFixed(1)),
    color: DEFECT_CATALOG[cat].color,
  }));

  return (
    <div className="space-y-5">
      <PageHeader
        title="Defect Classification Taxonomy"
        description="Spatial wafer defect signatures, class-wise confidence profiles, and fab root-cause diagnostics."
        badge={<Badge variant="primary">9 Wafer-Map Classes</Badge>}
        actions={
          <Button variant="primary" size="sm" onClick={() => navigate('/inspection')}>
            Test in Inspection Workspace
            <ArrowRight className="h-3.5 w-3.5" />
          </Button>
        }
      />

      <DemoBanner context="Class-wise counts and confidence summaries reflect illustrative demonstration catalog data" />

      {/* 9 Category Cards Grid */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
        {DEFECT_CATEGORIES.map((cat) => {
          const info = DEFECT_CATALOG[cat];
          const isSelected = selected === cat;
          return (
            <button
              key={cat}
              onClick={() => setSelected(cat)}
              className={cn(
                'flex items-start gap-4 rounded-xl border bg-[#F7F8FA] p-4 text-left shadow-card transition-all hover:bg-white hover:shadow-card-hover',
                isSelected
                  ? 'border-[#5279C7] bg-[#EEF3FA] ring-2 ring-[#5279C7]/20'
                  : 'border-[#D5DCE4]'
              )}
            >
              <WaferSvgPreview category={cat} size={74} />
              <div className="min-w-0 flex-1">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-1.5">
                    <h3 className="text-sm font-bold text-[#1E293B]">{info.name}</h3>
                    <span className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[10px] text-[#64748B]">
                      {info.shortCode}
                    </span>
                  </div>
                  <SeverityBadge severity={info.defaultSeverity} />
                </div>
                <p className="mt-1.5 line-clamp-2 text-xs leading-relaxed text-[#64748B]">
                  {info.description}
                </p>
                <div className="mt-3 flex items-center gap-4 border-t border-[#D5DCE4] pt-2 font-mono text-[11px]">
                  <span className="text-[#202B3C]">
                    <strong>{info.demoCount}</strong> wafers
                  </span>
                  <span className="text-[#5279C7]">
                    {(info.avgConfidence * 100).toFixed(1)}% conf
                  </span>
                  <span className="ml-auto text-[#5A6779]">{info.demoSharePercent}%</span>
                </div>
              </div>
            </button>
          );
        })}
      </div>

      {/* Selected Classification Details + Charts */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        <Card className="lg:col-span-5">
          <CardHeader
            title={`Selected Signature: ${selectedInfo.name}`}
            subtitle={`Taxonomy code ${selectedInfo.shortCode} · Default severity ${selectedInfo.defaultSeverity}`}
            action={<SeverityBadge severity={selectedInfo.defaultSeverity} />}
          />
          <CardContent className="space-y-4">
            <div className="flex items-center gap-4 rounded-xl border border-[#D5DCE4] bg-[#202B3C] p-4 text-white">
              <WaferSvgPreview category={selectedInfo.id} size={96} />
              <div className="space-y-1.5 text-xs">
                <p className="font-mono text-[11px] uppercase tracking-wider text-[#96A4B8]">
                  Spatial Signature Profile
                </p>
                <p className="text-base font-bold text-white">{selectedInfo.name}</p>
                <div className="flex gap-4 font-mono text-xs text-[#CBD5E1]">
                  <span>Code: {selectedInfo.shortCode}</span>
                  <span>Severity: {selectedInfo.defaultSeverity}</span>
                </div>
                <p className="font-mono text-xs text-[#8CD1C7]">
                  Typical Confidence: {(selectedInfo.avgConfidence * 100).toFixed(1)}%
                </p>
              </div>
            </div>

            <div className="space-y-2.5 text-xs">
              <div className="rounded-lg border border-[#D5DCE4] bg-white p-3">
                <p className="font-semibold text-[#202B3C]">Morphology Description</p>
                <p className="mt-1 leading-relaxed text-[#5A6779]">{selectedInfo.description}</p>
              </div>
              <div className="rounded-lg border border-[#D5DCE4] bg-white p-3">
                <p className="font-semibold text-[#202B3C]">Primary Fab Root Causes</p>
                <p className="mt-1 leading-relaxed text-[#5A6779]">
                  {selectedInfo.typicalRootCause}
                </p>
              </div>
              <div className="flex items-start gap-2 rounded-lg border border-[#C9D7EE] bg-[#EEF3FA] p-3">
                {selectedInfo.id === 'None' ? (
                  <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-[#54A69A]" />
                ) : (
                  <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-[#5279C7]" />
                )}
                <div>
                  <p className="font-semibold text-[#202B3C]">Recommended Mitigation</p>
                  <p className="mt-0.5 text-[#5A6779]">{selectedInfo.recommendedAction}</p>
                </div>
              </div>
            </div>
          </CardContent>
        </Card>

        <Card className="lg:col-span-7">
          <CardHeader
            title="Class-Wise Confidence & Volume Statistics"
            subtitle="Mean classifier confidence (%) and sample wafer volume across all 9 categories · Demo Data"
            action={
              <span className="inline-flex items-center gap-1 text-xs text-[#64748B]">
                <Layers className="h-3.5 w-3.5" /> 9 Classes
              </span>
            }
          />
          <CardContent className="space-y-5">
            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={classStats} margin={{ top: 8, right: 12, left: -12, bottom: 16 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#D5DCE4" vertical={false} />
                  <XAxis
                    dataKey="name"
                    angle={-25}
                    textAnchor="end"
                    interval={0}
                    tick={{ fontSize: 11, fill: '#5A6779' }}
                  />
                  <YAxis domain={[75, 100]} unit="%" tick={{ fontSize: 11, fill: '#5A6779' }} />
                  <Tooltip
                    formatter={(val: number) => [`${val}%`, 'Avg Confidence']}
                    contentStyle={{
                      borderRadius: '10px',
                      border: '1px solid #D5DCE4',
                      backgroundColor: '#F7F8FA',
                      fontSize: '12px',
                    }}
                  />
                  <Bar dataKey="avgConfidence" name="avgConfidence" radius={[4, 4, 0, 0]}>
                    {classStats.map((entry) => (
                      <Cell
                        key={entry.name}
                        fill={entry.name === selected ? '#5279C7' : '#94A3B8'}
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>

            <div className="overflow-x-auto rounded-lg border border-[#D5DCE4] bg-white">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-[#D5DCE4] bg-[#E9EDF2]/65 text-[11px] font-semibold uppercase text-[#5A6779]">
                  <tr>
                    <th className="px-3 py-2">Category</th>
                    <th className="px-3 py-2">Count</th>
                    <th className="px-3 py-2">Share</th>
                    <th className="px-3 py-2">Avg Conf</th>
                    <th className="px-3 py-2">Severity</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#D5DCE4]">
                  {classStats.map((row) => {
                    const info = DEFECT_CATALOG[row.name];
                    return (
                      <tr
                        key={row.name}
                        onClick={() => setSelected(row.name)}
                        className={cn(
                          'cursor-pointer transition-colors hover:bg-[#E9EDF2]/40',
                          row.name === selected && 'bg-[#EEF3FA]'
                        )}
                      >
                        <td className="px-3 py-2 font-medium text-[#202B3C]">{row.name}</td>
                        <td className="px-3 py-2 font-mono">{row.count}</td>
                        <td className="px-3 py-2 font-mono">{info.demoSharePercent}%</td>
                        <td className="px-3 py-2 font-mono text-[#5279C7]">{row.avgConfidence}%</td>
                        <td className="px-3 py-2">
                          <SeverityBadge severity={info.defaultSeverity} />
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
