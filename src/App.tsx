import { useEffect } from 'react';
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { MotionConfig } from 'framer-motion';
import { AppShell } from '@/layouts/AppShell';
import { OverviewPage } from '@/pages/OverviewPage';
import { WaferInspectionPage } from '@/pages/WaferInspectionPage';
import { DefectClassificationPage } from '@/pages/DefectClassificationPage';
import { AnomalyDetectionPage } from '@/pages/AnomalyDetectionPage';
import { DefectAnalyticsPage } from '@/pages/DefectAnalyticsPage';
import { InspectionHistoryPage } from '@/pages/InspectionHistoryPage';
import { ModelPerformancePage } from '@/pages/ModelPerformancePage';
import { QualityReportsPage } from '@/pages/QualityReportsPage';
import { SettingsPage } from '@/pages/SettingsPage';
import { useWaferStore } from '@/store/useWaferStore';

export function App() {
  const refreshBackendStatus = useWaferStore((s) => s.refreshBackendStatus);

  useEffect(() => {
    void refreshBackendStatus();
  }, [refreshBackendStatus]);

  return (
    <MotionConfig reducedMotion="user">
      <BrowserRouter>
        <Routes>
          <Route element={<AppShell />}>
            <Route path="/" element={<OverviewPage />} />
            <Route path="/inspection" element={<WaferInspectionPage />} />
            <Route path="/classification" element={<DefectClassificationPage />} />
            <Route path="/anomaly" element={<AnomalyDetectionPage />} />
            <Route path="/analytics" element={<DefectAnalyticsPage />} />
            <Route path="/models" element={<ModelPerformancePage />} />
            <Route path="/history" element={<InspectionHistoryPage />} />
            <Route path="/reports" element={<QualityReportsPage />} />
            <Route path="/settings" element={<SettingsPage />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Route>
        </Routes>
      </BrowserRouter>
    </MotionConfig>
  );
}

export default App;
