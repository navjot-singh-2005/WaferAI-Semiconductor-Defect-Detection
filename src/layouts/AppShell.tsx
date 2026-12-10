import React, { useMemo, useState, useRef, useEffect } from 'react';
import { NavLink, Outlet, useLocation, useNavigate } from 'react-router-dom';
import { AnimatePresence, motion } from 'framer-motion';
import {
  LayoutDashboard,
  ScanSearch,
  Layers,
  Activity,
  BarChart3,
  History,
  FileSpreadsheet,
  Settings,
  PanelLeftClose,
  PanelLeftOpen,
  Search,
  Bell,
  ChevronRight,
  Menu,
  X,
  Cpu,
  User,
  LogOut,
  CheckCircle2,
  AlertTriangle,
} from 'lucide-react';
import { cn } from '@/utils/cn';
import { formatConfidencePercent } from '@/utils/formatters';
import { useWaferStore } from '@/store/useWaferStore';
import { DEFECT_CATEGORIES } from '@/data/waferCatalog';
import { ToastContainer } from '@/components/ui/ToastContainer';

export interface NavItem {
  label: string;
  path: string;
  icon: React.ComponentType<{ className?: string }>;
  badge?: string;
}

export interface NavGroup {
  section: string;
  items: NavItem[];
}

export const NAV_GROUPS: NavGroup[] = [
  {
    section: 'WORKSPACE',
    items: [
      { label: 'Overview', path: '/', icon: LayoutDashboard },
      { label: 'Wafer Inspection', path: '/inspection', icon: ScanSearch, badge: '2 Models' },
      { label: 'Anomaly Detection', path: '/anomaly', icon: Activity },
      { label: 'Inspection History', path: '/history', icon: History },
    ],
  },
  {
    section: 'INTELLIGENCE',
    items: [
      { label: 'Defect Analytics', path: '/analytics', icon: BarChart3 },
      { label: 'Model Registry', path: '/models', icon: Cpu },
      { label: 'Defect Classification', path: '/classification', icon: Layers },
    ],
  },
  {
    section: 'REPORTING',
    items: [{ label: 'Quality Reports', path: '/reports', icon: FileSpreadsheet }],
  },
  {
    section: 'SYSTEM',
    items: [{ label: 'Settings', path: '/settings', icon: Settings }],
  },
];

export const NAV_ITEMS: NavItem[] = NAV_GROUPS.flatMap((g) => g.items);

export function AppShell() {
  const location = useLocation();
  const navigate = useNavigate();

  const sidebarCollapsed = useWaferStore((s) => s.sidebarCollapsed);
  const toggleSidebar = useWaferStore((s) => s.toggleSidebar);
  const settings = useWaferStore((s) => s.settings);
  const backendStatus = useWaferStore((s) => s.backendStatus);
  const modelLoaded = useWaferStore((s) => s.modelLoaded);
  const anomalyModelLoaded = useWaferStore((s) => s.anomalyModelLoaded);
  const modelArchitecture = useWaferStore((s) => s.modelArchitecture);
  const history = useWaferStore((s) => s.history);
  const setReopenedInspection = useWaferStore((s) => s.setReopenedInspection);
  const pushToast = useWaferStore((s) => s.pushToast);

  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [searchQuery, setSearchQuery] = useState('');
  const [searchFocused, setSearchFocused] = useState(false);
  const [notifOpen, setNotifOpen] = useState(false);
  const [profileOpen, setProfileOpen] = useState(false);
  const [unreadCount, setUnreadCount] = useState(0);

  const searchRef = useRef<HTMLDivElement>(null);
  const searchInputRef = useRef<HTMLInputElement>(null);
  const notifRef = useRef<HTMLDivElement>(null);
  const profileRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const handleClickOutside = (e: MouseEvent) => {
      if (searchRef.current && !searchRef.current.contains(e.target as Node)) {
        setSearchFocused(false);
      }
      if (notifRef.current && !notifRef.current.contains(e.target as Node)) {
        setNotifOpen(false);
      }
      if (profileRef.current && !profileRef.current.contains(e.target as Node)) {
        setProfileOpen(false);
      }
    };
    const handleKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        searchInputRef.current?.focus();
        setSearchFocused(true);
      } else if (e.key === 'Escape') {
        setSearchFocused(false);
        setNotifOpen(false);
        setProfileOpen(false);
        searchInputRef.current?.blur();
      }
    };
    document.addEventListener('mousedown', handleClickOutside);
    document.addEventListener('keydown', handleKeyDown);
    return () => {
      document.removeEventListener('mousedown', handleClickOutside);
      document.removeEventListener('keydown', handleKeyDown);
    };
  }, []);

  useEffect(() => {
    setMobileMenuOpen(false);
  }, [location.pathname]);

  useEffect(() => {
    setUnreadCount(history.slice(0, 4).length);
  }, [history.length]);

  const currentMeta = useMemo(() => {
    for (const group of NAV_GROUPS) {
      const found = group.items.find((item) => item.path === location.pathname);
      if (found) return { section: group.section, item: found };
    }
    return { section: NAV_GROUPS[0].section, item: NAV_ITEMS[0] };
  }, [location.pathname]);
  const currentNav = currentMeta.item;

  const searchResults = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) return { pages: [], wafers: [], categories: [] };

    const pages = NAV_ITEMS.filter((n) => n.label.toLowerCase().includes(q)).slice(0, 4);
    const wafers = history
      .filter(
        (h) =>
          h.waferId.toLowerCase().includes(q) ||
          h.lotId.toLowerCase().includes(q) ||
          h.predictedClass.toLowerCase().includes(q)
      )
      .slice(0, 5);
    const categories = DEFECT_CATEGORIES.filter((c) => c.toLowerCase().includes(q)).slice(0, 4);

    return { pages, wafers, categories };
  }, [searchQuery, history]);

  const hasResults =
    searchResults.pages.length > 0 ||
    searchResults.wafers.length > 0 ||
    searchResults.categories.length > 0;

  const recentAlerts = useMemo(() => {
    return history.slice(0, 4).map((h) => ({
      id: h.id,
      title: `${h.waferId} — ${h.predictedClass}`,
      detail:
        h.inspectionMode === 'anomaly' || h.confidence == null
          ? `Anomaly score ${h.anomalyScore.toFixed(3)} · Confidence ${formatConfidencePercent(h.confidence, h.confidenceAvailable)} · ${h.severity} severity`
          : `${formatConfidencePercent(h.confidence, h.confidenceAvailable)} confidence · ${h.severity} severity`,
      isAlert: h.status === 'Failed' || h.severity === 'Critical',
    }));
  }, [history]);

  const statusMeta = useMemo(() => {
    if (backendStatus === 'connected') {
      return {
        label: 'Live Model Ready',
        pillClass: 'border-[#54A69A]/35 bg-[#EEF7F5] text-[#2F6E65]',
        dotClass: 'bg-[#54A69A]',
      };
    }
    if (backendStatus === 'untrained') {
      return {
        label: 'API Online · Untrained',
        pillClass: 'border-[#D6A45D]/40 bg-[#FBF5EA] text-[#8E652A] hover:bg-[#F7ECD8]',
        dotClass: 'bg-[#D6A45D]',
      };
    }
    if (backendStatus === 'checking') {
      return {
        label: 'Checking API...',
        pillClass: 'border-[#D5DCE4] bg-[#F7F8FA] text-[#5A6779]',
        dotClass: 'bg-[#8A97A8]',
      };
    }
    return {
      label: 'Backend Offline',
      pillClass: 'border-[#D46F78]/40 bg-[#FBEFF0] text-[#A2464F] hover:bg-[#F7DFE2]',
      dotClass: 'bg-[#D46F78]',
    };
  }, [backendStatus]);

  const loadedCount = [modelLoaded, anomalyModelLoaded].filter(Boolean).length;

  const renderSidebarLinks = (isMobile = false) => (
    <nav className="flex-1 space-y-4 overflow-y-auto px-3 py-4" aria-label="Main navigation">
      {NAV_GROUPS.map((group) => {
        const collapsed = !isMobile && sidebarCollapsed;
        return (
          <div key={group.section} className="space-y-1">
            {!collapsed && (
              <p className="px-3 pb-1 text-[10px] font-semibold uppercase tracking-[0.09em] text-[#7D8CA1]">
                {group.section}
              </p>
            )}
            {group.items.map((item) => {
              const Icon = item.icon;
              return (
                <NavLink
                  key={item.path}
                  to={item.path}
                  end={item.path === '/'}
                  title={collapsed ? item.label : undefined}
                  onClick={isMobile ? () => setMobileMenuOpen(false) : undefined}
                  className={({ isActive }) =>
                    cn(
                      'group flex items-center gap-3 rounded-lg px-3 py-2 text-[13px] font-medium transition-colors',
                      isActive
                        ? 'bg-[#303E52] text-white shadow-[inset_3px_0_0_0_#5279C7]'
                        : 'text-[#B5C0CF] hover:bg-[#2A374B] hover:text-white',
                      collapsed && 'justify-center px-2'
                    )
                  }
                >
                  {({ isActive }) => (
                    <>
                      <Icon
                        className={cn(
                          'h-[17px] w-[17px] shrink-0 transition-colors',
                          isActive ? 'text-[#84A5E5]' : 'text-[#8C9AB0] group-hover:text-white'
                        )}
                      />
                      {!collapsed && <span className="flex-1 truncate">{item.label}</span>}
                      {!collapsed && item.badge && (
                        <span className="rounded-md bg-[#303E52] px-1.5 py-0.5 text-[10px] font-semibold text-[#A7BFE8]">
                          {item.badge}
                        </span>
                      )}
                    </>
                  )}
                </NavLink>
              );
            })}
          </div>
        );
      })}
    </nav>
  );

  return (
    <div className="flex min-h-screen bg-[#E9EDF2] text-[#202B3C]">
      {/* Desktop Sidebar — Deep Navy */}
      <aside
        className={cn(
          'no-print sticky top-0 hidden h-screen shrink-0 flex-col border-r border-[#303E52] bg-[#202B3C] text-white transition-all duration-200 lg:flex',
          sidebarCollapsed ? 'w-[72px]' : 'w-64'
        )}
      >
        <div
          className={cn(
            'flex h-16 items-center border-b border-[#303E52] px-4',
            sidebarCollapsed ? 'justify-center' : 'justify-between'
          )}
        >
          <div className="flex items-center gap-2.5 overflow-hidden">
            <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-[#5279C7] text-white shadow-sm">
              <Cpu className="h-5 w-5" />
            </div>
            {!sidebarCollapsed && (
              <div className="min-w-0">
                <div className="flex items-center gap-1.5">
                  <span className="text-sm font-bold tracking-tight text-white">WaferAI</span>
                  <span className="rounded bg-[#303E52] px-1.5 py-0.5 font-mono text-[10px] font-semibold text-[#A7BFE8]">
                    v2.4
                  </span>
                </div>
                <p className="truncate text-[11px] text-[#96A4B8]">Semiconductor Defect Detection</p>
              </div>
            )}
          </div>
          {!sidebarCollapsed && (
            <button
              onClick={toggleSidebar}
              className="rounded-md p-1.5 text-[#96A4B8] hover:bg-[#303E52] hover:text-white"
              aria-label="Collapse sidebar"
            >
              <PanelLeftClose className="h-4 w-4" />
            </button>
          )}
        </div>

        {renderSidebarLinks(false)}

        {/* Sidebar Footer */}
        <div className="border-t border-[#303E52] p-3">
          {sidebarCollapsed ? (
            <button
              onClick={toggleSidebar}
              className="mx-auto flex h-9 w-9 items-center justify-center rounded-lg text-[#96A4B8] hover:bg-[#303E52] hover:text-white"
              aria-label="Expand sidebar"
            >
              <PanelLeftOpen className="h-4 w-4" />
            </button>
          ) : (
            <div className="rounded-lg border border-[#3C4C63] bg-[#303E52]/75 p-2.5">
              <div className="flex items-center justify-between">
                <span className="text-[10px] font-semibold uppercase tracking-wider text-[#A7B3C5]">
                  Inference State
                </span>
                <span className="inline-flex items-center gap-1 text-[11px] font-semibold text-white">
                  <span className={cn('h-1.5 w-1.5 rounded-full', statusMeta.dotClass)} />
                  {backendStatus === 'connected'
                    ? 'Live'
                    : backendStatus === 'untrained'
                    ? 'Untrained'
                    : backendStatus === 'checking'
                    ? 'Syncing'
                    : 'Offline'}
                </span>
              </div>
              <p className="mt-1 truncate font-mono text-[11px] text-[#E2E8F0]">
                {loadedCount}/2 Engines Active
              </p>
              <div className="mt-2 flex items-center gap-1.5 font-mono text-[10px]">
                {[
                  { label: 'R18', on: modelLoaded },
                  { label: 'PC', on: anomalyModelLoaded },
                ].map((eng) => (
                  <span
                    key={eng.label}
                    className={cn(
                      'inline-flex items-center gap-1 rounded px-1.5 py-0.5',
                      eng.on
                        ? 'bg-[#202B3C] text-[#8CD1C7]'
                        : 'bg-[#202B3C]/60 text-[#8C9AB0]'
                    )}
                  >
                    <span
                      className={cn(
                        'h-1.5 w-1.5 rounded-full',
                        eng.on ? 'bg-[#54A69A]' : 'bg-[#6D7D94]'
                      )}
                    />
                    {eng.label}
                  </span>
                ))}
              </div>
              <p className="mt-1.5 truncate text-[10px] text-[#96A4B8]">
                {modelLoaded && anomalyModelLoaded
                  ? 'ResNet18 · PatchCore'
                  : modelLoaded
                  ? modelArchitecture ?? 'ResNet18 Ready'
                  : anomalyModelLoaded
                  ? 'PatchCore Ready'
                  : 'Awaiting backend sync'}
              </p>
            </div>
          )}
        </div>
      </aside>

      {/* Mobile Drawer */}
      <AnimatePresence>
        {mobileMenuOpen && (
          <div className="fixed inset-0 z-50 lg:hidden">
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              onClick={() => setMobileMenuOpen(false)}
              className="fixed inset-0 bg-[#202B3C]/60 backdrop-blur-[1px]"
            />
            <motion.aside
              initial={{ x: -260 }}
              animate={{ x: 0 }}
              exit={{ x: -260 }}
              transition={{ type: 'spring', damping: 26, stiffness: 280 }}
              className="fixed inset-y-0 left-0 flex w-64 flex-col border-r border-[#303E52] bg-[#202B3C] text-white shadow-xl"
            >
              <div className="flex h-16 items-center justify-between border-b border-[#303E52] px-4">
                <div className="flex items-center gap-2.5">
                  <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-[#5279C7] text-white">
                    <Cpu className="h-4 w-4" />
                  </div>
                  <span className="text-sm font-bold text-white">WaferAI</span>
                </div>
                <button
                  onClick={() => setMobileMenuOpen(false)}
                  className="rounded-md p-1.5 text-[#96A4B8] hover:bg-[#303E52] hover:text-white"
                  aria-label="Close navigation menu"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
              {renderSidebarLinks(true)}
              <div className="border-t border-[#303E52] p-3">
                <div className="flex items-center justify-between rounded-lg border border-[#3C4C63] bg-[#303E52]/75 px-3 py-2 text-[11px]">
                  <span className="font-mono text-[#E2E8F0]">{loadedCount}/2 Engines</span>
                  <div className="flex items-center gap-1.5 font-mono text-[10px]">
                    <span className={modelLoaded ? 'text-[#8CD1C7]' : 'text-[#8C9AB0]'}>R18</span>
                    <span className="text-[#5A6779]">·</span>
                    <span className={anomalyModelLoaded ? 'text-[#8CD1C7]' : 'text-[#8C9AB0]'}>PC</span>
                  </div>
                </div>
              </div>
            </motion.aside>
          </div>
        )}
      </AnimatePresence>

      {/* Main Content Area */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="no-print sticky top-0 z-30 flex h-16 items-center justify-between gap-4 border-b border-[#D5DCE4] bg-[#F7F8FA]/95 px-4 backdrop-blur sm:px-6">
          <div className="flex min-w-0 items-center gap-3">
            <button
              onClick={() => setMobileMenuOpen(true)}
              className="rounded-lg border border-[#D5DCE4] bg-white p-2 text-[#5A6779] hover:bg-[#E9EDF2] lg:hidden"
              aria-label="Open menu"
            >
              <Menu className="h-4 w-4" />
            </button>

            <nav aria-label="Breadcrumb" className="flex min-w-0 items-center gap-1.5 text-xs">
              <NavLink
                to="/"
                className="font-medium text-[#5A6779] transition-colors hover:text-[#202B3C]"
              >
                WaferAI
              </NavLink>
              <ChevronRight className="h-3.5 w-3.5 shrink-0 text-[#8A97A8]" />
              <span className="hidden text-[11px] font-medium uppercase tracking-wider text-[#7A889B] sm:inline">
                {currentMeta.section}
              </span>
              <ChevronRight className="hidden h-3.5 w-3.5 shrink-0 text-[#8A97A8] sm:inline" />
              <span className="truncate font-semibold text-[#202B3C]">{currentNav.label}</span>
            </nav>
          </div>

          <div className="flex items-center gap-2.5 sm:gap-3">
            {/* Global Search */}
            <div ref={searchRef} className="relative hidden sm:block">
              <div className="relative">
                <Search className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[#5A6779]" />
                <input
                  ref={searchInputRef}
                  type="text"
                  value={searchQuery}
                  onFocus={() => setSearchFocused(true)}
                  onChange={(e) => {
                    setSearchQuery(e.target.value);
                    setSearchFocused(true);
                  }}
                  placeholder="Search wafer ID, lot, defect class..."
                  className="h-9 w-60 rounded-lg border border-[#D5DCE4] bg-[#E9EDF2]/65 pl-8 pr-12 text-xs text-[#202B3C] placeholder-[#6B798B] transition-all focus:w-76 focus:border-[#5279C7] focus:bg-white focus:outline-none focus:ring-2 focus:ring-[#5279C7]/20"
                />
                <kbd className="pointer-events-none absolute right-2 top-1/2 hidden -translate-y-1/2 rounded border border-[#D5DCE4] bg-[#F7F8FA] px-1.5 py-0.5 font-mono text-[10px] font-medium text-[#5A6779] sm:inline-block">
                  Ctrl+K
                </kbd>
              </div>

              {searchFocused && searchQuery.trim().length > 0 && (
                <div className="absolute right-0 mt-1.5 w-80 rounded-xl border border-[#E2E8F0] bg-white p-2 shadow-xl">
                  {!hasResults ? (
                    <p className="px-3 py-4 text-center text-xs text-[#64748B]">
                      No matching pages, wafer IDs, or defect classes.
                    </p>
                  ) : (
                    <div className="space-y-2">
                      {searchResults.pages.length > 0 && (
                        <div>
                          <p className="px-2 py-1 text-[10px] font-semibold uppercase tracking-wider text-[#64748B]">
                            Pages
                          </p>
                          {searchResults.pages.map((p) => (
                            <button
                              key={p.path}
                              onClick={() => {
                                navigate(p.path);
                                setSearchFocused(false);
                                setSearchQuery('');
                              }}
                              className="flex w-full items-center gap-2 rounded-lg px-2.5 py-1.5 text-left text-xs text-[#1E293B] hover:bg-slate-50"
                            >
                              <p.icon className="h-3.5 w-3.5 text-[#2563EB]" />
                              <span>{p.label}</span>
                            </button>
                          ))}
                        </div>
                      )}
                      {searchResults.wafers.length > 0 && (
                        <div>
                          <p className="px-2 py-1 text-[10px] font-semibold uppercase tracking-wider text-[#64748B]">
                            Wafer Inspections
                          </p>
                          {searchResults.wafers.map((w) => (
                            <button
                              key={w.id}
                              onClick={() => {
                                setReopenedInspection(w);
                                navigate('/inspection');
                                setSearchFocused(false);
                                setSearchQuery('');
                              }}
                              className="flex w-full items-center justify-between rounded-lg px-2.5 py-1.5 text-left text-xs hover:bg-slate-50"
                            >
                              <div>
                                <span className="font-mono font-medium text-[#1E293B]">
                                  {w.waferId}
                                </span>
                                <span className="ml-2 text-[#64748B]">{w.predictedClass}</span>
                              </div>
                              <span className="text-[11px] text-[#2563EB]">Open</span>
                            </button>
                          ))}
                        </div>
                      )}
                      {searchResults.categories.length > 0 && (
                        <div>
                          <p className="px-2 py-1 text-[10px] font-semibold uppercase tracking-wider text-[#64748B]">
                            Defect Categories
                          </p>
                          {searchResults.categories.map((cat) => (
                            <button
                              key={cat}
                              onClick={() => {
                                navigate('/classification');
                                setSearchFocused(false);
                                setSearchQuery('');
                              }}
                              className="flex w-full items-center justify-between rounded-lg px-2.5 py-1.5 text-left text-xs text-[#1E293B] hover:bg-slate-50"
                            >
                              <span>{cat}</span>
                              <span className="text-[11px] text-[#64748B]">Catalog</span>
                            </button>
                          ))}
                        </div>
                      )}
                    </div>
                  )}
                </div>
              )}
            </div>

            {/* Backend Connection Indicator */}
            <NavLink
              to="/settings"
              className={cn(
                'hidden items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-medium transition-colors md:inline-flex',
                statusMeta.pillClass
              )}
            >
              <span className={cn('h-1.5 w-1.5 rounded-full', statusMeta.dotClass)} />
              {statusMeta.label}
            </NavLink>

            {/* Notifications */}
            <div ref={notifRef} className="relative">
              <button
                onClick={() => {
                  setNotifOpen((o) => !o);
                  setUnreadCount(0);
                }}
                className="relative flex h-9 w-9 items-center justify-center rounded-lg border border-[#E2E8F0] bg-white text-[#64748B] hover:bg-slate-50 hover:text-[#1E293B]"
                aria-label="Notifications"
              >
                <Bell className="h-4 w-4" />
                {unreadCount > 0 && (
                  <span className="absolute right-1.5 top-1.5 h-2 w-2 rounded-full bg-[#DC2626]" />
                )}
              </button>

              {notifOpen && (
                <div className="absolute right-0 mt-2 w-80 rounded-xl border border-[#E2E8F0] bg-white shadow-xl">
                  <div className="flex items-center justify-between border-b border-[#E2E8F0] px-4 py-2.5">
                    <span className="text-xs font-semibold text-[#1E293B]">
                      Inspection Notifications
                    </span>
                    <span className="text-[11px] text-[#64748B]">
                      {recentAlerts.length} recent
                    </span>
                  </div>
                  {recentAlerts.length === 0 ? (
                    <p className="px-4 py-6 text-center text-xs text-[#64748B]">
                      No inspection notifications recorded yet.
                    </p>
                  ) : (
                    <div className="divide-y divide-[#E2E8F0]">
                      {recentAlerts.map((alert) => (
                        <button
                          key={alert.id}
                          onClick={() => {
                            setNotifOpen(false);
                            navigate('/history');
                          }}
                          className="flex w-full items-start gap-2.5 px-4 py-3 text-left hover:bg-slate-50"
                        >
                          {alert.isAlert ? (
                            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-[#DC2626]" />
                          ) : (
                            <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-[#0D9488]" />
                          )}
                          <div className="min-w-0">
                            <p className="truncate text-xs font-medium text-[#1E293B]">
                              {alert.title}
                            </p>
                            <p className="text-[11px] text-[#64748B]">{alert.detail}</p>
                          </div>
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>

            {/* User Profile Menu */}
            <div ref={profileRef} className="relative">
              <button
                onClick={() => setProfileOpen((o) => !o)}
                className="flex items-center gap-2 rounded-lg border border-[#E2E8F0] bg-white py-1 pl-1.5 pr-2.5 hover:bg-slate-50"
                aria-label="User menu"
              >
                <div className="flex h-7 w-7 items-center justify-center rounded-md bg-blue-50 text-xs font-semibold text-[#2563EB]">
                  {settings.userName
                    .split(' ')
                    .map((p) => p[0])
                    .slice(0, 2)
                    .join('')}
                </div>
                <div className="hidden text-left md:block">
                  <p className="text-xs font-semibold leading-none text-[#1E293B]">
                    {settings.userName}
                  </p>
                  <p className="mt-0.5 text-[10px] leading-none text-[#64748B]">
                    {settings.userRole}
                  </p>
                </div>
              </button>

              {profileOpen && (
                <div className="absolute right-0 mt-2 w-56 rounded-xl border border-[#E2E8F0] bg-white p-1.5 shadow-xl">
                  <div className="border-b border-[#E2E8F0] px-3 py-2">
                    <p className="text-xs font-semibold text-[#1E293B]">{settings.userName}</p>
                    <p className="truncate text-[11px] text-[#64748B]">{settings.userEmail}</p>
                  </div>
                  <button
                    onClick={() => {
                      setProfileOpen(false);
                      navigate('/settings');
                    }}
                    className="mt-1 flex w-full items-center gap-2 rounded-lg px-3 py-2 text-left text-xs text-[#1E293B] hover:bg-slate-50"
                  >
                    <User className="h-3.5 w-3.5 text-[#64748B]" />
                    Profile & API Settings
                  </button>
                  <button
                    onClick={() => {
                      setProfileOpen(false);
                      navigate('/reports');
                    }}
                    className="flex w-full items-center gap-2 rounded-lg px-3 py-2 text-left text-xs text-[#1E293B] hover:bg-slate-50"
                  >
                    <FileSpreadsheet className="h-3.5 w-3.5 text-[#64748B]" />
                    Quality Reports
                  </button>
                  <button
                    onClick={() => {
                      setProfileOpen(false);
                      pushToast({
                        title: 'Operator Session Active',
                        description: 'Connected to local WaferAI workspace.',
                        variant: 'info',
                      });
                    }}
                    className="flex w-full items-center gap-2 rounded-lg px-3 py-2 text-left text-xs text-[#64748B] hover:bg-slate-50 hover:text-[#DC2626]"
                  >
                    <LogOut className="h-3.5 w-3.5" />
                    End Operator Shift
                  </button>
                </div>
              )}
            </div>
          </div>
        </header>

        <main className="flex-1 p-4 sm:p-6">
          <div className="mx-auto max-w-[1440px]">
            <AnimatePresence mode="wait">
              <motion.div
                key={location.pathname}
                initial={{ opacity: 0, y: 6 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -4 }}
                transition={{ duration: 0.16 }}
              >
                <Outlet />
              </motion.div>
            </AnimatePresence>
          </div>
        </main>
      </div>

      <ToastContainer />
    </div>
  );
}
