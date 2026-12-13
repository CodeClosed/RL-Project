/* Delhi NCR Ambulance Dispatcher — Dual-Map Nearest First Simulation UI */

const MAP_STYLES = {
  light: "https://tiles.openfreemap.org/styles/positron",
  dark: "https://tiles.openfreemap.org/styles/dark",
};

const ENGINE_LABELS = {
  nearest_free: "Nearest First",
  ppo_A: "RL Dispatch (Version A)",
  ppo_B: "RL Deep Score (Version B)",
};

const ENGINE_DESCRIPTIONS = {
  nearest_free: "Nearest First dispatches the closest idle unit greedily.",
  ppo_A: "RL Dispatch (Version A) chooses which free unit to assign to protect future coverage.",
  ppo_B: "RL Deep Score (Version B) jointly optimizes dispatch, proactive repositioning, and critical-first queueing.",
};

const REASON_LABELS = {
  greedy: "Nearest",
  nearest_free: "Nearest",
  rl_dispatch: "RL Dispatch",
  rl_reposition: "RL Reposition",
  rl_queue: "RL Queue",
  critical_first: "Critical First",
  reposition: "Reposition",
};

function formatReasonLabel(raw) {
  if (!raw) return "";
  const key = String(raw).trim();
  return REASON_LABELS[key] || key.replace(/_/g, " ");
}

const SCENARIO_LABELS = {
  normal: "Normal Operations",
  rush_hour: "Heavy Load & Congestion",
  local_surge: "Major Incident (Local Surge)",
  shifted: "Shifted Hotspots",
};

const STATUS_LABELS = {
  idle: "Idle",
  to_call: "En Route",
  on_scene: "On Scene",
  to_hospital: "Transporting",
  reposition: "Repositioning",
};

const LAYER_GROUPS = {
  hospitals: ["hospitals-dots-layer", "hospitals-layer"],
  stations: ["stations-layer"],
  zones: ["zones-fill-layer", "zones-outline-layer", "zones-label-layer"],
  ambulances: ["ambulances-layer", "ambulance-highlight-layer"],
  calls: ["calls-ring-layer", "calls-core-layer", "calls-selected-layer"],
  routes: ["routes-layer", "trails-layer"],
};

const state = {
  mode: "replay", // "replay" | "live"
  playing: false,
  speed: 60,
  simTimeMin: 0,
  durationMin: 270,
  startHour: 17,
  targetMin: 8,
  standardTargetMin: 15,
  trafficCurve: null,
  trafficScale: 1.0,
  savedSurgeZone: "auto",
  runs: {
    left: null, // { meta, zones, hospitals, stations, initial_units, events, label }
    right: null,
  },
  ws: null,
  liveQueue: [],
  activeLiveTarget: null,
  liveRunning: false,
  liveProgressText: "",
  liveTimeoutId: null,
  hasLoadedLiveRun: false,
  pausedByVisibility: false,
  lastFrameTs: null,
  rafId: null,
  panes: {},
  splitPct: 50,
  viewMode: "split", // "split" | "single"
  singlePane: "left", // "left" | "right"
  mobilePane: "left", // "left" | "right"
  syncMaps: true,
  syncingCamera: false,
  isolatedUnitId: null,
  followIsolatedUnit: false,
  fleetFilter: "all",
  fleetSourcePane: "left",
  configuredFleetSize: 20,
  hasSavedFleetSize: false,
  fleetDirty: false,
  liveConfigDirty: true,
  pendingLiveAction: null, // null | "play" | "step"
  activeTabId: "tab-controls",
  sidebarCollapsed: false,
  emergenciesCollapsed: false,
  legendOpen: false,
  debriefDismissed: false,
  lastAlertRetryFn: null,
  lastAlertSecondaryFn: null,
  lastFeedSignature: "",
  lastChartsSignature: "",
  lastPostLoadErrorAt: 0,
  lastAnnouncedWinner: null,
  lastAnnouncedFinished: false,
  lastSnapshots: { left: null, right: null },
  serverAvailable: false,
  soloLayer: null,
  layersBeforeSolo: null,
  restoringSettings: false,
  engines: {
    left: "nearest_free",
    right: "nearest_free",
  },
  selectedCallId: null,
  bottomTab: "emergencies", // "emergencies" | "log"
  bottomPane: "both",
  layers: {
    hospitals: true,
    stations: false,
    zones: false,
    ambulances: true,
    calls: true,
    routes: true,
  },
  nearestHospitalByPane: {
    left: new Map(),
    right: new Map(),
  },
};

const SETTINGS_STORAGE_KEY = "delhi_ncr_dispatcher_settings_v1";

function loadSavedSettings() {
  try {
    const raw = localStorage.getItem(SETTINGS_STORAGE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === "object" ? parsed : {};
  } catch (_) {
    return {};
  }
}

function saveSettings() {
  if (state.restoringSettings) return;
  try {
    const payload = {
      mode: state.mode,
      activeTabId: state.activeTabId,
      sidebarCollapsed: state.sidebarCollapsed,
      emergenciesCollapsed: state.emergenciesCollapsed,
      speed: state.speed,
      viewMode: state.viewMode,
      singlePane: state.singlePane,
      mobilePane: state.mobilePane,
      syncMaps: state.syncMaps,
      splitPct: state.splitPct,
      layers: { ...state.layers },
      replayFile: document.getElementById("select-replay-file")?.value || "",
      live: {
        scenario: document.getElementById("live-scenario")?.value || "normal",
        startHour: document.getElementById("live-start-hour")?.value || "17",
        fleetSize: state.configuredFleetSize,
        seed: Number(document.getElementById("live-seed")?.value ?? 2000),
        surgeZone: document.getElementById("live-surge-zone")?.value || "auto",
      },
      engines: { ...state.engines },
      fleetFilter: state.fleetFilter,
      fleetSourcePane: state.fleetSourcePane,
      bottomTab: state.bottomTab,
      bottomPane: state.bottomPane,
    };
    localStorage.setItem(SETTINGS_STORAGE_KEY, JSON.stringify(payload));
  } catch (_) {}
}

function applySavedSettings(saved) {
  if (!saved || typeof saved !== "object") return;
  state.restoringSettings = true;
  try {
    if (saved.layers && typeof saved.layers === "object") {
      for (const key of Object.keys(state.layers)) {
        if (typeof saved.layers[key] === "boolean") {
          state.layers[key] = saved.layers[key];
        }
      }
      syncLayerSwitchesUI();
    }

    if (typeof saved.speed === "number" && Number.isFinite(saved.speed)) {
      syncSpeedUI(saved.speed);
    } else {
      syncSpeedUI(state.speed);
    }

    if (typeof saved.syncMaps === "boolean") {
      state.syncMaps = saved.syncMaps;
      document.getElementById("chk-sync-maps").checked = saved.syncMaps;
    }

    if (saved.viewMode === "split" || saved.viewMode === "single") {
      state.viewMode = saved.viewMode;
    }
    if (saved.singlePane === "left" || saved.singlePane === "right") {
      state.singlePane = saved.singlePane;
    }
    if (saved.mobilePane === "left" || saved.mobilePane === "right") {
      state.mobilePane = saved.mobilePane;
    }

    if (typeof saved.splitPct === "number" && Number.isFinite(saved.splitPct)) {
      setSplitRatio(saved.splitPct);
    }

    if (saved.mode === "replay" || saved.mode === "live") {
      setMode(saved.mode);
    }

    if (saved.engines && typeof saved.engines === "object") {
      for (const side of ["left", "right"]) {
        if (typeof saved.engines[side] === "string" && Object.hasOwn(ENGINE_LABELS, saved.engines[side])) {
          state.engines[side] = saved.engines[side];
        }
      }
      populateEngineSelects(Object.keys(ENGINE_LABELS));
    }

    if (saved.live && typeof saved.live === "object") {
      const scenEl = document.getElementById("live-scenario");
      if (typeof saved.live.scenario === "string" && [...scenEl.options].some((o) => o.value === saved.live.scenario)) {
        scenEl.value = saved.live.scenario;
      }
      document.getElementById("live-surge-zone-wrap").hidden = scenEl.value !== "local_surge";
      const hourEl = document.getElementById("live-start-hour");
      if (saved.live.startHour !== undefined && [...hourEl.options].some((o) => o.value === String(saved.live.startHour))) {
        hourEl.value = String(saved.live.startHour);
      }
      if (typeof saved.live.fleetSize === "number" && Number.isFinite(saved.live.fleetSize)) {
        const fs = clamp(saved.live.fleetSize, 1, 20);
        state.configuredFleetSize = fs;
        state.hasSavedFleetSize = true;
        document.getElementById("live-fleet-size").value = String(fs);
        document.getElementById("live-fleet-size-label").textContent = String(fs);
      }
      if (typeof saved.live.seed === "number" && Number.isFinite(saved.live.seed)) {
        document.getElementById("live-seed").value = String(clamp(saved.live.seed, 0, 999999));
      }
      if (typeof saved.live.surgeZone === "string") {
        state.savedSurgeZone = saved.live.surgeZone;
      }
    }

    if (typeof saved.fleetFilter === "string") {
      state.fleetFilter = saved.fleetFilter;
      document.querySelectorAll("[data-fleet-filter]").forEach((c) => {
        const active = c.dataset.fleetFilter === saved.fleetFilter;
        c.classList.toggle("active", active);
        c.setAttribute("aria-pressed", String(active));
      });
    }

    if (saved.fleetSourcePane === "left" || saved.fleetSourcePane === "right") {
      state.fleetSourcePane = saved.fleetSourcePane;
      document.getElementById("fleet-pane-source").value = saved.fleetSourcePane;
    }

    if (saved.bottomPane === "left" || saved.bottomPane === "right" || saved.bottomPane === "both") {
      state.bottomPane = saved.bottomPane;
      document.getElementById("emergencies-pane-select").value = saved.bottomPane;
    }

    if (saved.bottomTab === "emergencies" || saved.bottomTab === "log" || saved.bottomTab === "charts") {
      state.bottomTab = saved.bottomTab;
      const isEmerg = saved.bottomTab === "emergencies";
      const isLog = saved.bottomTab === "log";
      const isCharts = saved.bottomTab === "charts";
      const emergBtn = document.getElementById("btn-bottom-emergencies");
      const logBtn = document.getElementById("btn-bottom-log");
      const chartsBtn = document.getElementById("btn-bottom-charts");
      emergBtn?.classList.toggle("active", isEmerg);
      logBtn?.classList.toggle("active", isLog);
      chartsBtn?.classList.toggle("active", isCharts);
      emergBtn?.setAttribute("aria-selected", String(isEmerg));
      logBtn?.setAttribute("aria-selected", String(isLog));
      chartsBtn?.setAttribute("aria-selected", String(isCharts));
      if (emergBtn) emergBtn.tabIndex = isEmerg ? 0 : -1;
      if (logBtn) logBtn.tabIndex = isLog ? 0 : -1;
      if (chartsBtn) chartsBtn.tabIndex = isCharts ? 0 : -1;
      document.getElementById("emergencies-list").hidden = !isEmerg;
      document.getElementById("event-feed").hidden = !isLog;
      document.getElementById("charts-panel").hidden = !isCharts;
      document.getElementById("emergencies-bar")?.classList.toggle("is-charts", isCharts);
    }

    const isMobile = window.matchMedia("(max-width: 980px)").matches;
    const sidebarPref = typeof saved.sidebarCollapsed === "boolean" ? saved.sidebarCollapsed : isMobile;
    state.sidebarCollapsed = sidebarPref;
    document.getElementById("workspace").classList.toggle("sidebar-collapsed", sidebarPref);
    document.getElementById("btn-toggle-sidebar").setAttribute("aria-expanded", String(!sidebarPref));

    const emergPref = typeof saved.emergenciesCollapsed === "boolean" ? saved.emergenciesCollapsed : isMobile;
    state.emergenciesCollapsed = emergPref;
    const bar = document.getElementById("emergencies-bar");
    bar.classList.toggle("collapsed", emergPref);
    const toggleBtn = document.getElementById("btn-toggle-emergencies");
    toggleBtn.textContent = emergPref ? "Expand" : "Collapse";
    toggleBtn.setAttribute("aria-expanded", String(!emergPref));

    if (typeof saved.activeTabId === "string") {
      const tabEl = document.getElementById(saved.activeTabId);
      if (tabEl && tabEl.getAttribute("role") === "tab") {
        tabEl.click();
      }
    }
  } finally {
    state.restoringSettings = false;
  }
}

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function emptyFC() {
  return { type: "FeatureCollection", features: [] };
}

function formatReplayLabel(filename) {
  const base = String(filename || "").split("/").pop().replace(/\.json$/i, "");
  const m = base.match(/^(.+?)_seed(\d+)$/i);
  if (m) {
    const region = m[1]
      .split("_")
      .map((w) => (w.toLowerCase() === "ncr" ? "NCR" : w.charAt(0).toUpperCase() + w.slice(1)))
      .join(" ");
    return `${region} · Seed ${m[2]}`;
  }
  return base || "Saved Replay";
}

function getMotionDuration(ms) {
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches ? 0 : ms;
}

function announceStatus(message) {
  const el = document.getElementById("sr-status");
  if (!el) return;
  el.textContent = "";
  requestAnimationFrame(() => {
    el.textContent = message;
  });
}

function syncSpeedUI(speedVal) {
  const num = Number(speedVal);
  state.speed = Math.round(clamp(Number.isFinite(num) ? num : 60, 0, 1000));
  const slider = document.getElementById("speed-slider");
  const label = document.getElementById("speed-label");
  if (slider) {
    slider.value = String(state.speed);
    slider.setAttribute("aria-valuetext", state.speed === 0 ? "0x (Paused)" : `${state.speed}x`);
  }
  if (label) label.textContent = `${state.speed}x`;
  if (typeof updatePlaybackStatusUI === "function" && document.getElementById("sim-status-pill")) {
    updatePlaybackStatusUI();
  }
}

function showGlobalAlert(message, { retryFn = null, secondaryLabel = "", secondaryFn = null, tone = "error" } = {}) {
  const alertEl = document.getElementById("global-alert");
  const textEl = document.getElementById("global-alert-text");
  const retryBtn = document.getElementById("btn-alert-retry");
  const secondaryBtn = document.getElementById("btn-alert-secondary");
  if (!alertEl || !textEl || !retryBtn || !secondaryBtn) return;
  alertEl.setAttribute("role", tone === "info" ? "status" : "alert");
  textEl.textContent = message;
  alertEl.classList.toggle("is-info", tone === "info");
  state.lastAlertRetryFn = typeof retryFn === "function" ? retryFn : null;
  retryBtn.hidden = !state.lastAlertRetryFn;
  state.lastAlertSecondaryFn = typeof secondaryFn === "function" ? secondaryFn : null;
  secondaryBtn.textContent = secondaryLabel || "";
  secondaryBtn.hidden = !(state.lastAlertSecondaryFn && secondaryLabel);
  alertEl.hidden = false;
}

function hideGlobalAlert() {
  const alertEl = document.getElementById("global-alert");
  if (alertEl) {
    alertEl.hidden = true;
    alertEl.classList.remove("is-info");
  }
  state.lastAlertRetryFn = null;
  state.lastAlertSecondaryFn = null;
}

function setMapOverlay(sideKey, mode, message = "") {
  const overlay = document.getElementById(`map-overlay-${sideKey}`);
  const textEl = document.getElementById(`map-overlay-text-${sideKey}`);
  const retryBtn = document.getElementById(`btn-map-retry-${sideKey}`);
  if (!overlay || !textEl || !retryBtn) return;
  if (mode === "hidden") {
    overlay.hidden = true;
    overlay.classList.remove("is-error");
    retryBtn.hidden = true;
    return;
  }
  overlay.hidden = false;
  overlay.classList.toggle("is-error", mode === "error");
  textEl.textContent = message;
  retryBtn.hidden = mode !== "error";
}

function formatZoneLabel(zoneId, paneSide = "left") {
  if (zoneId === undefined || zoneId === null) return "--";
  const near = state.nearestHospitalByPane[paneSide]?.get(zoneId) || state.nearestHospitalByPane.left?.get(zoneId);
  if (!near) return `Z${zoneId}`;
  const shortName = near.length > 18 ? `${near.slice(0, 17).trimEnd()}…` : near;
  return `Z${zoneId} · ${shortName}`;
}

function syncViewModeUI() {
  const isSingle = state.viewMode === "single";
  const shellEl = document.querySelector(".app-shell");
  const splitEl = document.getElementById("map-split");
  const splitBtn = document.getElementById("btn-view-split");
  const singleBtn = document.getElementById("btn-view-single");
  const singleSwitcher = document.getElementById("single-pane-switcher");
  const singleLeftBtn = document.getElementById("btn-single-pane-left");
  const singleRightBtn = document.getElementById("btn-single-pane-right");
  const metricsSingleLabel = document.getElementById("metrics-single-label");
  const syncWrap = document.getElementById("sync-toggle-wrap");

  if (shellEl) {
    shellEl.classList.toggle("single-view", isSingle);
    shellEl.dataset.singlePane = state.singlePane;
  }
  if (isSingle) {
    state.fleetSourcePane = state.singlePane;
    const fleetSrc = document.getElementById("fleet-pane-source");
    if (fleetSrc) fleetSrc.value = state.singlePane;
  }
  if (metricsSingleLabel) {
    metricsSingleLabel.textContent = state.singlePane === "right" ? "Map B metrics" : "Map A metrics";
  }

  if (splitBtn && singleBtn) {
    splitBtn.classList.toggle("active", !isSingle);
    singleBtn.classList.toggle("active", isSingle);
    splitBtn.setAttribute("aria-pressed", String(!isSingle));
    singleBtn.setAttribute("aria-pressed", String(isSingle));
  }
  if (singleSwitcher) {
    singleSwitcher.hidden = !isSingle;
  }
  if (singleLeftBtn && singleRightBtn) {
    const leftActive = state.singlePane === "left";
    singleLeftBtn.classList.toggle("active", leftActive);
    singleRightBtn.classList.toggle("active", !leftActive);
    singleLeftBtn.setAttribute("aria-pressed", String(leftActive));
    singleRightBtn.setAttribute("aria-pressed", String(!leftActive));
  }
  if (splitEl) {
    splitEl.classList.toggle("single-pane", isSingle);
    splitEl.dataset.singlePane = state.singlePane;
    splitEl.dataset.synced = String(state.syncMaps);
    splitEl.dataset.mobilePane = state.mobilePane;
  }
  if (syncWrap) {
    syncWrap.hidden = isSingle;
  }
  const mobLeft = document.getElementById("btn-mobile-pane-left");
  const mobRight = document.getElementById("btn-mobile-pane-right");
  if (mobLeft && mobRight) {
    const leftActive = state.mobilePane === "left";
    mobLeft.classList.toggle("active", leftActive);
    mobRight.classList.toggle("active", !leftActive);
    mobLeft.setAttribute("aria-pressed", String(leftActive));
    mobRight.setAttribute("aria-pressed", String(!leftActive));
  }
  const rightToolbar = document.querySelector('[data-toolbar-pane="right"]');
  if (rightToolbar) {
    rightToolbar.setAttribute("aria-label", state.syncMaps ? "Synchronized map zoom controls" : "Map B zoom controls");
  }
  const zoomLabels = state.syncMaps
    ? { in: "Zoom in", out: "Zoom out", reset: "Reset Delhi NCR view" }
    : { in: "Zoom in Map B", out: "Zoom out Map B", reset: "Reset Map B view" };
  for (const [act, lbl] of Object.entries(zoomLabels)) {
    const zBtn = document.getElementById(`btn-zoom-${act}-right`);
    if (zBtn) {
      zBtn.title = lbl;
      zBtn.setAttribute("aria-label", lbl);
    }
  }
  setTimeout(() => {
    state.panes.left?.map?.resize();
    state.panes.right?.map?.resize();
  }, 20);
}

function syncFollowUI() {
  const chk = document.getElementById("chk-follow-unit");
  const btn = document.getElementById("btn-banner-follow");
  if (chk) chk.checked = state.followIsolatedUnit;
  if (btn) {
    btn.classList.toggle("active", state.followIsolatedUnit);
    btn.setAttribute("aria-pressed", String(state.followIsolatedUnit));
    btn.textContent = state.followIsolatedUnit ? "Following" : "Follow";
  }
}

function syncSameEngineNote() {
  const note = document.getElementById("same-engine-note");
  if (note) {
    note.hidden = state.engines.left !== state.engines.right;
  }
  const labelA = ENGINE_LABELS[state.engines.left] || state.engines.left;
  const labelB = ENGINE_LABELS[state.engines.right] || state.engines.right;
  const subtitle = document.getElementById("brand-subtitle");
  if (subtitle) {
    subtitle.textContent =
      state.engines.left === state.engines.right
        ? `${labelA} Dispatch Simulation · Delhi NCR Telemetry`
        : `${labelA} vs ${labelB} · Delhi NCR Telemetry`;
  }
  const guide = document.getElementById("engine-guide-note");
  if (guide) {
    const descA = ENGINE_DESCRIPTIONS[state.engines.left] || "";
    const descB = ENGINE_DESCRIPTIONS[state.engines.right] || "";
    guide.textContent =
      state.engines.left === state.engines.right ? descA : `${descA} ${descB}`.trim();
  }
}

function getEffectiveTheme() {
  const meta = document.querySelector('meta[name="color-scheme"]');
  const content = meta?.content || "light";
  if (content === "dark") return "dark";
  if (content === "light") return "light";
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

function applyTheme(theme, { persist = true } = {}) {
  const meta = document.querySelector('meta[name="color-scheme"]');
  if (meta) meta.content = theme;
  if (persist) {
    try {
      localStorage.setItem("color-scheme", theme);
    } catch (_) {}
  }

  for (const [sideKey, pane] of Object.entries(state.panes)) {
    if (!pane || !pane.map) continue;
    pane.ready = false;
    setMapOverlay(sideKey, "loading", "Updating map theme…");
    pane.map.once("style.load", () => setupMapStyleLayers(pane));
    pane.map.setStyle(MAP_STYLES[theme], { diff: false });
  }
}

function interpolatePolyline(poly, fraction) {
  if (!poly || poly.length === 0) return [77.209, 28.6139];
  if (poly.length === 1 || fraction <= 0) return [poly[0][0], poly[0][1]];
  if (fraction >= 1) return [poly[poly.length - 1][0], poly[poly.length - 1][1]];

  const meanLat = poly.reduce((acc, p) => acc + p[1], 0) / poly.length;
  const cosLat = Math.cos((meanLat * Math.PI) / 180);

  let total = 0;
  const segs = [];
  for (let i = 0; i < poly.length - 1; i++) {
    const dx = (poly[i + 1][0] - poly[i][0]) * cosLat;
    const dy = poly[i + 1][1] - poly[i][1];
    const len = Math.hypot(dx, dy);
    segs.push(len);
    total += len;
  }
  if (total <= 1e-12) return [poly[0][0], poly[0][1]];

  const target = fraction * total;
  let accum = 0;
  for (let i = 0; i < segs.length; i++) {
    if (accum + segs[i] >= target && segs[i] > 1e-12) {
      const f = (target - accum) / segs[i];
      return [
        poly[i][0] + f * (poly[i + 1][0] - poly[i][0]),
        poly[i][1] + f * (poly[i + 1][1] - poly[i][1]),
      ];
    }
    accum += segs[i];
  }
  return [poly[poly.length - 1][0], poly[poly.length - 1][1]];
}

function polylineTrail(poly, endFrac, trailSpan = 0.22) {
  if (!poly || poly.length < 2 || endFrac <= 0) return null;
  const startFrac = Math.max(0, endFrac - trailSpan);
  const steps = 6;
  const pts = [];
  for (let i = 0; i <= steps; i++) {
    const f = startFrac + (i / steps) * (endFrac - startFrac);
    pts.push(interpolatePolyline(poly, f));
  }
  return pts;
}

function computeBearing(p0, p1) {
  const dx = p1[0] - p0[0];
  const dy = p1[1] - p0[1];
  if (Math.hypot(dx, dy) < 1e-9) return 0;
  return (Math.atan2(dx, dy) * 180) / Math.PI;
}

function formatClock(startHour, simTimeMin) {
  const totalSec = Math.floor(startHour * 3600 + simTimeMin * 60);
  const hh = Math.floor(totalSec / 3600) % 24;
  const mm = Math.floor((totalSec % 3600) / 60);
  const ss = totalSec % 60;
  return [hh, mm, ss].map((n) => String(n).padStart(2, "0")).join(":");
}

function percentile(values, q) {
  if (!values || values.length === 0) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const pos = (sorted.length - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  if (lo === hi) return sorted[lo];
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

function registerArrowIcon(map) {
  if (map.hasImage("ambulance-arrow")) return;
  const size = 34;
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#ffffff";
  ctx.beginPath();
  ctx.moveTo(size / 2, 3);
  ctx.lineTo(size - 5, size - 5);
  ctx.lineTo(size / 2, size - 10);
  ctx.lineTo(5, size - 5);
  ctx.closePath();
  ctx.fill();
  map.addImage("ambulance-arrow", ctx.getImageData(0, 0, size, size), { sdf: true });
}

function registerIdleCircleIcon(map) {
  if (map.hasImage("ambulance-idle")) return;
  const size = 30;
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#ffffff";
  ctx.beginPath();
  ctx.arc(size / 2, size / 2, 10, 0, Math.PI * 2);
  ctx.fill();
  ctx.globalCompositeOperation = "destination-out";
  ctx.beginPath();
  ctx.arc(size / 2, size / 2, 4, 0, Math.PI * 2);
  ctx.fill();
  ctx.globalCompositeOperation = "source-over";
  map.addImage("ambulance-idle", ctx.getImageData(0, 0, size, size), { sdf: true });
}

function registerHospitalIcon(map, isDark = false) {
  if (map.hasImage("hospital-marker")) return;
  const size = 40;
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d");
  const x = 3;
  const y = 3;
  const w = 34;
  const h = 34;
  const r = 8;

  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();

  ctx.fillStyle = isDark ? "#0f172a" : "#f8fafc";
  ctx.fill();
  ctx.lineWidth = 2.2;
  ctx.strokeStyle = "#0369a1";
  ctx.stroke();

  ctx.fillStyle = "#0369a1";
  ctx.fillRect(16.5, 9, 7, 22);
  ctx.fillRect(9, 16.5, 22, 7);

  map.addImage("hospital-marker", ctx.getImageData(0, 0, size, size), { pixelRatio: 2 });
}

function setupMapStyleLayers(pane) {
  const { map } = pane;
  pane.hoveredZoneId = null;
  const isDark = getEffectiveTheme() === "dark";
  registerArrowIcon(map);
  registerIdleCircleIcon(map);
  registerHospitalIcon(map, isDark);

  if (!map.getSource("zones-polygons")) {
    map.addSource("zones-polygons", { type: "geojson", data: emptyFC(), promoteId: "zone_id" });
  }
  if (!map.getSource("zones-labels")) {
    map.addSource("zones-labels", { type: "geojson", data: emptyFC() });
  }

  const sources = [
    "surge-zone",
    "stations",
    "hospitals",
    "routes",
    "trails",
    "calls",
    "calls-selected",
    "ambulance-highlight",
    "ambulances",
  ];
  for (const srcId of sources) {
    if (!map.getSource(srcId)) {
      map.addSource(srcId, { type: "geojson", data: emptyFC() });
    }
  }

  const addLayerSafe = (def) => {
    if (!map.getLayer(def.id)) {
      map.addLayer(def);
    }
  };

  addLayerSafe({
    id: "zones-fill-layer",
    type: "fill",
    source: "zones-polygons",
    paint: {
      "fill-color": isDark ? "#2dd4bf" : "#0f766e",
      "fill-opacity": [
        "case",
        ["boolean", ["feature-state", "hover"], false],
        isDark ? 0.22 : 0.18,
        isDark ? 0.09 : 0.08,
      ],
    },
  });

  addLayerSafe({
    id: "zones-outline-layer",
    type: "line",
    source: "zones-polygons",
    paint: {
      "line-color": isDark ? "#5eead4" : "#0f766e",
      "line-width": [
        "case",
        ["boolean", ["feature-state", "hover"], false],
        2.5,
        1.4,
      ],
      "line-opacity": [
        "case",
        ["boolean", ["feature-state", "hover"], false],
        0.95,
        0.55,
      ],
    },
  });

  addLayerSafe({
    id: "zones-label-layer",
    type: "symbol",
    source: "zones-labels",
    layout: {
      "text-field": ["get", "label"],
      "text-font": ["Noto Sans Regular"],
      "text-size": ["interpolate", ["linear"], ["zoom"], 8.5, 9.5, 11, 11.5, 13, 13],
      "text-allow-overlap": false,
      "text-padding": 2,
    },
    paint: {
      "text-color": isDark ? "#e2e8f0" : "#0f172a",
      "text-halo-color": isDark ? "#0b1120" : "#ffffff",
      "text-halo-width": 1.6,
    },
  });

  addLayerSafe({
    id: "surge-zone-fill",
    type: "fill",
    source: "surge-zone",
    paint: {
      "fill-color": "#dc2626",
      "fill-opacity": isDark ? 0.22 : 0.16,
    },
  });

  addLayerSafe({
    id: "surge-zone-outline",
    type: "line",
    source: "surge-zone",
    paint: {
      "line-color": "#dc2626",
      "line-width": 2.5,
      "line-dasharray": [3, 2],
    },
  });

  addLayerSafe({
    id: "stations-layer",
    type: "circle",
    source: "stations",
    paint: {
      "circle-radius": ["interpolate", ["linear"], ["zoom"], 8, 4, 12, 7],
      "circle-color": "#0284c7",
      "circle-stroke-color": "#ffffff",
      "circle-stroke-width": 1.5,
    },
  });

  addLayerSafe({
    id: "hospitals-dots-layer",
    type: "circle",
    source: "hospitals",
    paint: {
      "circle-radius": ["interpolate", ["linear"], ["zoom"], 8, 2.2, 12, 3.2],
      "circle-color": isDark ? "#1e293b" : "#f8fafc",
      "circle-stroke-color": isDark ? "#64748b" : "#475569",
      "circle-stroke-width": 1.2,
      "circle-opacity": ["interpolate", ["linear"], ["zoom"], 8, 0.55, 11.5, 0.65, 13, 0],
      "circle-stroke-opacity": ["interpolate", ["linear"], ["zoom"], 8, 0.65, 11.5, 0.72, 13, 0],
    },
  });

  addLayerSafe({
    id: "hospitals-layer",
    type: "symbol",
    source: "hospitals",
    layout: {
      "icon-image": "hospital-marker",
      "icon-size": ["interpolate", ["linear"], ["zoom"], 8, 0.68, 11, 0.88, 14, 1.08],
      "icon-allow-overlap": false,
      "icon-padding": 3,
      "text-field": ["get", "name"],
      "text-font": ["Noto Sans Regular"],
      "text-size": 11,
      "text-offset": [0, 1.35],
      "text-anchor": "top",
      "text-max-width": 12,
      "text-optional": true,
    },
    paint: {
      "text-color": isDark ? "#f8fafc" : "#0f172a",
      "text-halo-color": isDark ? "#0b1120" : "#ffffff",
      "text-halo-width": 1.6,
      "text-opacity": ["interpolate", ["linear"], ["zoom"], 10.2, 0, 11.2, 1],
    },
  });

  addLayerSafe({
    id: "routes-layer",
    type: "line",
    source: "routes",
    paint: {
      "line-color": [
        "match",
        ["get", "mode"],
        "to_call", "#dc2626",
        "to_hospital", "#7c3aed",
        "#0284c7",
      ],
      "line-width": ["case", ["boolean", ["get", "isolated"], false], 3.8, 2.2],
      "line-opacity": ["case", ["boolean", ["get", "isolated"], false], 0.85, 0.55],
    },
  });

  addLayerSafe({
    id: "trails-layer",
    type: "line",
    source: "trails",
    paint: {
      "line-color": [
        "match",
        ["get", "mode"],
        "to_call", "#ef4444",
        "to_hospital", "#a855f7",
        "#38bdf8",
      ],
      "line-width": 4.2,
      "line-opacity": 0.92,
    },
  });

  addLayerSafe({
    id: "calls-ring-layer",
    type: "circle",
    source: "calls",
    paint: {
      "circle-radius": ["interpolate", ["linear"], ["get", "wait_min"], 0, 7, 15, 22],
      "circle-color": [
        "match",
        ["get", "priority"],
        1, "rgba(220, 38, 38, 0.20)",
        "rgba(217, 119, 6, 0.20)",
      ],
      "circle-stroke-color": [
        "match",
        ["get", "priority"],
        1, "#dc2626",
        "#d97706",
      ],
      "circle-stroke-width": 2,
    },
  });

  addLayerSafe({
    id: "calls-core-layer",
    type: "circle",
    source: "calls",
    paint: {
      "circle-radius": 4.5,
      "circle-color": [
        "match",
        ["get", "priority"],
        1, "#dc2626",
        "#d97706",
      ],
    },
  });

  addLayerSafe({
    id: "calls-selected-layer",
    type: "circle",
    source: "calls-selected",
    paint: {
      "circle-radius": 18,
      "circle-color": "rgba(220, 38, 38, 0.14)",
      "circle-stroke-color": "#dc2626",
      "circle-stroke-width": 3,
    },
  });

  addLayerSafe({
    id: "ambulance-highlight-layer",
    type: "circle",
    source: "ambulance-highlight",
    paint: {
      "circle-radius": 16,
      "circle-color": "rgba(15, 118, 110, 0.18)",
      "circle-stroke-color": isDark ? "#2dd4bf" : "#0f766e",
      "circle-stroke-width": 2.5,
    },
  });

  addLayerSafe({
    id: "ambulances-layer",
    type: "symbol",
    source: "ambulances",
    layout: {
      "icon-image": ["match", ["get", "status"], "idle", "ambulance-idle", "ambulance-arrow"],
      "icon-size": ["case", ["boolean", ["get", "isolated"], false], 0.95, 0.78],
      "icon-rotate": ["case", ["==", ["get", "status"], "idle"], 0, ["get", "bearing"]],
      "icon-rotation-alignment": "map",
      "icon-allow-overlap": true,
      "icon-ignore-placement": true,
    },
    paint: {
      "icon-color": [
        "match",
        ["get", "status"],
        "idle", "#16a34a",
        "to_call", "#dc2626",
        "on_scene", "#d97706",
        "to_hospital", "#7c3aed",
        "#0284c7",
      ],
      "icon-halo-color": isDark ? "#0b1120" : "#ffffff",
      "icon-halo-width": 1.4,
    },
  });

  pane.ready = true;
  setMapOverlay(pane.sideKey, "hidden");
  applyLayerVisibility(pane);
  syncStaticLayers();
  renderFrame();
}

function createMapPane(containerId, sideKey) {
  const theme = getEffectiveTheme();
  setMapOverlay(sideKey, "loading", "Loading Delhi NCR map…");

  let map = null;
  try {
    map = new maplibregl.Map({
      container: containerId,
      style: MAP_STYLES[theme],
      center: [77.209, 28.6139],
      zoom: 9.8,
      attributionControl: false,
    });
  } catch (_) {
    setMapOverlay(sideKey, "error", "Map renderer could not initialize. Check WebGL support and retry.");
    return { map: null, sideKey, ready: false, hospitalsLoaded: false, hoveredZoneId: null };
  }

  const pane = { map, sideKey, ready: false, hospitalsLoaded: false, hoveredZoneId: null };

  map.on("error", () => {
    if (!pane.ready) {
      setMapOverlay(sideKey, "error", "Map tiles failed to load. Check your network connection and retry.");
      return;
    }
    const now = Date.now();
    if (now - state.lastPostLoadErrorAt > 8000) {
      state.lastPostLoadErrorAt = now;
      showGlobalAlert("Map tile network error occurred. Some map labels or roads may be incomplete.", {
        retryFn: () => {
          setMapOverlay(sideKey, "loading", "Reloading map tiles…");
          pane.ready = false;
          pane.map.once("style.load", () => setupMapStyleLayers(pane));
          pane.map.setStyle(MAP_STYLES[getEffectiveTheme()], { diff: false });
        },
      });
    }
  });

  map.on("load", () => {
    setupMapStyleLayers(pane);

    map.on("mousemove", "zones-fill-layer", (e) => {
      const feature = e.features?.[0];
      const zid = feature?.properties?.zone_id;
      if (zid === undefined || zid === null || zid === pane.hoveredZoneId) return;
      if (pane.hoveredZoneId !== null && map.getSource("zones-polygons")) {
        map.setFeatureState({ source: "zones-polygons", id: pane.hoveredZoneId }, { hover: false });
      }
      pane.hoveredZoneId = zid;
      if (map.getSource("zones-polygons")) {
        map.setFeatureState({ source: "zones-polygons", id: zid }, { hover: true });
      }
    });

    map.on("mouseleave", "zones-fill-layer", () => {
      if (pane.hoveredZoneId !== null && map.getSource("zones-polygons")) {
        map.setFeatureState({ source: "zones-polygons", id: pane.hoveredZoneId }, { hover: false });
      }
      pane.hoveredZoneId = null;
    });

    const isCoarsePointer = window.matchMedia("(pointer: coarse)").matches;
    const hospitalPopup = new maplibregl.Popup({
      closeButton: isCoarsePointer,
      closeOnClick: isCoarsePointer,
      offset: 14,
      className: "hospital-popup",
    });

    const hoverPopup = new maplibregl.Popup({
      closeButton: false,
      closeOnClick: false,
      offset: 12,
      className: "hospital-popup",
    });

    const showHospitalPopup = (e) => {
      const feature = e.features?.[0];
      if (!feature) return;
      map.getCanvas().style.cursor = "pointer";

      const wrapper = document.createElement("div");
      const nameEl = document.createElement("div");
      nameEl.className = "hospital-popup-name";
      nameEl.textContent = feature.properties?.name || "Hospital";
      wrapper.appendChild(nameEl);

      const zoneId = feature.properties?.zone_id;
      if (zoneId !== undefined && zoneId !== null) {
        const metaEl = document.createElement("div");
        metaEl.className = "hospital-popup-meta";
        metaEl.textContent = `Zone Z${zoneId}`;
        wrapper.appendChild(metaEl);
      }

      hospitalPopup.setLngLat(feature.geometry.coordinates.slice()).setDOMContent(wrapper).addTo(map);
    };

    const hideHospitalPopup = () => {
      map.getCanvas().style.cursor = "";
      hospitalPopup.remove();
    };

    for (const layerId of ["hospitals-layer", "hospitals-dots-layer"]) {
      map.on("mouseenter", layerId, showHospitalPopup);
      map.on("mousemove", layerId, showHospitalPopup);
      map.on("click", layerId, showHospitalPopup);
      map.on("mouseleave", layerId, hideHospitalPopup);
    }

    const showAmbulanceHover = (e) => {
      const feature = e.features?.[0];
      if (!feature) return;
      map.getCanvas().style.cursor = "pointer";
      const props = feature.properties || {};
      const statusText = STATUS_LABELS[props.status] || props.status || "Unit";
      const etaNum = Number(props.eta_min);
      const etaPart = Number.isFinite(etaNum) && etaNum > 0 ? ` · ETA ${etaNum.toFixed(1)}m` : "";
      const wrapper = document.createElement("div");
      const titleEl = document.createElement("div");
      titleEl.className = "hospital-popup-name";
      titleEl.textContent = `Unit #${props.unit_id} · ${statusText}`;
      const metaEl = document.createElement("div");
      metaEl.className = "hospital-popup-meta";
      metaEl.textContent = `Click to isolate${etaPart}`;
      wrapper.appendChild(titleEl);
      wrapper.appendChild(metaEl);
      hoverPopup.setLngLat(feature.geometry.coordinates.slice()).setDOMContent(wrapper).addTo(map);
    };
    const hideHoverPopup = () => {
      map.getCanvas().style.cursor = "";
      hoverPopup.remove();
    };
    map.on("mouseenter", "ambulances-layer", showAmbulanceHover);
    map.on("mousemove", "ambulances-layer", showAmbulanceHover);
    map.on("mouseleave", "ambulances-layer", hideHoverPopup);
    map.on("click", "ambulances-layer", (e) => {
      const feature = e.features?.[0];
      if (!feature) return;
      const unitId = Number(feature.properties?.unit_id);
      if (Number.isFinite(unitId)) {
        toggleIsolateUnit(unitId);
      }
    });

    const showCallHover = (e) => {
      const feature = e.features?.[0];
      if (!feature) return;
      map.getCanvas().style.cursor = "pointer";
      const props = feature.properties || {};
      const prioLabel = Number(props.priority) === 1 ? "Critical" : "Standard";
      const waitNum = Number(props.wait_min);
      const waitText = Number.isFinite(waitNum) ? `${waitNum.toFixed(1)}m wait` : "";
      const wrapper = document.createElement("div");
      const titleEl = document.createElement("div");
      titleEl.className = "hospital-popup-name";
      titleEl.textContent = `${prioLabel} #${props.call_id}`;
      const metaEl = document.createElement("div");
      metaEl.className = "hospital-popup-meta";
      metaEl.textContent = waitText ? `${waitText} · Click to focus` : "Click to focus";
      wrapper.appendChild(titleEl);
      wrapper.appendChild(metaEl);
      hoverPopup.setLngLat(feature.geometry.coordinates.slice()).setDOMContent(wrapper).addTo(map);
    };
    const onCallMarkerClick = (e) => {
      const feature = e.features?.[0];
      if (!feature) return;
      const callId = Number(feature.properties?.call_id);
      if (!Number.isFinite(callId)) return;
      state.selectedCallId = state.selectedCallId === callId ? null : callId;
      if (state.selectedCallId !== null && state.emergenciesCollapsed) {
        document.getElementById("btn-toggle-emergencies")?.click();
      }
      renderFrame();
      announceStatus(
        state.selectedCallId === null
          ? `Cleared selection for Emergency #${callId}.`
          : `Selected Emergency #${callId}.`
      );
    };
    for (const layerId of ["calls-core-layer", "calls-ring-layer"]) {
      map.on("mouseenter", layerId, showCallHover);
      map.on("mousemove", layerId, showCallHover);
      map.on("mouseleave", layerId, hideHoverPopup);
      map.on("click", layerId, onCallMarkerClick);
    }
  });

  // Synchronize camera views between Map A and Map B when enabled
  map.on("move", () => {
    if (!state.syncMaps || state.syncingCamera) return;
    const otherKey = sideKey === "left" ? "right" : "left";
    const other = state.panes[otherKey];
    if (!other || !other.ready) return;
    state.syncingCamera = true;
    try {
      other.map.jumpTo({
        center: map.getCenter(),
        zoom: map.getZoom(),
        bearing: map.getBearing(),
        pitch: map.getPitch(),
      });
    } finally {
      state.syncingCamera = false;
    }
  });

  return pane;
}

function applyLayerVisibility(pane) {
  if (!pane || !pane.ready) return;
  for (const [groupKey, layerIds] of Object.entries(LAYER_GROUPS)) {
    const vis = state.layers[groupKey] ? "visible" : "none";
    for (const layerId of layerIds) {
      if (pane.map.getLayer(layerId)) {
        pane.map.setLayoutProperty(layerId, "visibility", vis);
      }
    }
  }
}

function syncLayerSwitchesUI() {
  for (const input of document.querySelectorAll(".layer-toggle")) {
    const key = input.dataset.layer;
    input.checked = Boolean(state.layers[key]);
  }
  for (const btn of document.querySelectorAll(".only-btn")) {
    btn.setAttribute("aria-pressed", String(state.soloLayer === btn.dataset.onlyLayer));
  }
  for (const pane of Object.values(state.panes)) {
    applyLayerVisibility(pane);
  }
}

function buildNearestHospitalLookup(runData) {
  const map = new Map();
  if (!runData || !runData.zones || !runData.hospitals || runData.hospitals.length === 0) return map;
  for (const z of runData.zones) {
    let bestName = null;
    let bestDist = Infinity;
    for (const h of runData.hospitals) {
      const dx = h.lon - z.lon;
      const dy = h.lat - z.lat;
      const d = dx * dx + dy * dy;
      if (d < bestDist) {
        bestDist = d;
        bestName = h.name;
      }
    }
    if (bestName) map.set(z.zone_id, bestName);
  }
  return map;
}

function computeSnapshotAtTime(runData, simTimeMin, targetMin) {
  const zoneMap = new Map(runData.zones.map((z) => [z.zone_id, z]));
  const units = new Map();
  let sourceUnits = runData.initial_units;
  if (state.mode === "live" && state.fleetDirty && simTimeMin === 0) {
    const cap = clamp(Number(state.configuredFleetSize) || 1, 1, 20);
    if (sourceUnits.length >= cap) {
      sourceUnits = sourceUnits.slice(0, cap);
    } else {
      const stations = runData.stations || [];
      const zones = runData.zones || [];
      const padded = [...sourceUnits];
      for (let i = sourceUnits.length; i < cap; i++) {
        const st = stations.length > 0 ? stations[i % stations.length] : zones[i % Math.max(1, zones.length)];
        padded.push({
          unit_id: i,
          zone_id: st ? st.zone_id : i,
          lon: st ? st.lon : 77.209,
          lat: st ? st.lat : 28.6139,
        });
      }
      sourceUnits = padded;
    }
  }
  for (const u of sourceUnits) {
    units.set(u.unit_id, {
      unit_id: u.unit_id,
      home_zone: u.zone_id,
      zone_id: u.zone_id,
      status: "idle",
      lon: u.lon,
      lat: u.lat,
      bearing: 0,
      trip: null,
      assignedCallId: null,
    });
  }

  const activeCalls = new Map();
  const servedOutcomes = [];
  const responseTimes = [];
  const queueWaits = [];
  const driveTimes = [];
  let totalCallsSoFar = 0;
  let numRepositions = 0;
  let repositionMin = 0;
  let numRedirects = 0;

  for (const ev of runData.events) {
    if (ev.time_min > simTimeMin) break;
    if (ev.type === "call_created") {
      totalCallsSoFar += 1;
      const z = zoneMap.get(ev.zone_id);
      if (z) {
        activeCalls.set(ev.call_id, {
          call_id: ev.call_id,
          zone_id: ev.zone_id,
          priority: ev.priority ?? 1,
          lon: z.lon,
          lat: z.lat,
          createdAt: ev.time_min,
          assignedUnitId: null,
          tripEndTime: null,
          travelMin: null,
          queueWait: 0,
        });
      }
    } else if (ev.type === "trip_started") {
      const u = units.get(ev.unit_id);
      if (u) {
        u.status = ev.mode;
        u.trip = ev;
        u.assignedCallId = ev.call_id ?? null;
      }
      if (ev.mode === "to_call" && ev.call_id !== null && ev.call_id !== undefined) {
        if (ev.redirected === true) {
          numRedirects += 1;
        }
        const call = activeCalls.get(ev.call_id);
        if (call) {
          const wait = Math.max(0, ev.time_min - call.createdAt);
          call.assignedUnitId = ev.unit_id;
          call.tripEndTime = ev.end_time;
          call.queueWait = wait;
          if (typeof ev.end_time === "number" && typeof ev.start_time === "number") {
            call.travelMin = Math.max(0, ev.end_time - ev.start_time);
          } else if (typeof ev.end_time === "number") {
            call.travelMin = Math.max(0, ev.end_time - ev.time_min);
          }
          queueWaits.push(wait);
        }
      } else if (ev.mode === "reposition") {
        numRepositions += 1;
        const startT = typeof ev.start_time === "number" ? ev.start_time : ev.time_min;
        const endT = typeof ev.end_time === "number" ? ev.end_time : ev.time_min;
        repositionMin += Math.max(0, Math.min(simTimeMin, endT) - startT);
      }
    } else if (ev.type === "call_served") {
      const prior = activeCalls.get(ev.call_id);
      const priority = ev.priority ?? prior?.priority ?? 1;
      activeCalls.delete(ev.call_id);
      if (typeof ev.response_time_min === "number") {
        responseTimes.push(ev.response_time_min);
        servedOutcomes.push({ rt: ev.response_time_min, priority });
      }
      if (prior && typeof prior.travelMin === "number") {
        driveTimes.push(prior.travelMin);
      } else if (typeof ev.response_time_min === "number") {
        driveTimes.push(Math.max(0, ev.response_time_min - (prior?.queueWait ?? 0)));
      }
      const u = units.get(ev.unit_id);
      if (u) {
        u.status = "on_scene";
        u.trip = null;
        u.zone_id = ev.zone_id;
        u.assignedCallId = ev.call_id;
        const z = zoneMap.get(ev.zone_id);
        if (z) {
          u.lon = z.lon;
          u.lat = z.lat;
        }
      }
    } else if (ev.type === "unit_idle") {
      const u = units.get(ev.unit_id);
      if (u) {
        u.status = "idle";
        u.trip = null;
        u.zone_id = ev.zone_id;
        u.assignedCallId = null;
        if (typeof ev.lon === "number" && Number.isFinite(ev.lon) && typeof ev.lat === "number" && Number.isFinite(ev.lat)) {
          u.lon = ev.lon;
          u.lat = ev.lat;
        } else {
          const z = zoneMap.get(ev.zone_id);
          if (z) {
            u.lon = z.lon;
            u.lat = z.lat;
          }
        }
      }
    }
  }

  const ambulanceFeatures = [];
  const highlightFeatures = [];
  const routeFeatures = [];
  const trailFeatures = [];
  const unitList = [];
  let busyUnits = 0;

  for (const u of units.values()) {
    u.etaMin = null;
    if (u.trip) {
      const dur = u.trip.end_time - u.trip.start_time;
      const frac = dur <= 1e-9 ? 1 : clamp((simTimeMin - u.trip.start_time) / dur, 0, 1);
      const pos = interpolatePolyline(u.trip.polyline, frac);
      const prevPos = interpolatePolyline(u.trip.polyline, Math.max(0, frac - 0.03));
      u.lon = pos[0];
      u.lat = pos[1];
      u.bearing = computeBearing(prevPos, pos);
      u.zone_id = u.trip.dst_zone;
      u.etaMin = Math.max(0, u.trip.end_time - simTimeMin);

      const isIsolated = state.isolatedUnitId !== null && u.unit_id === state.isolatedUnitId;
      const includeRoute = state.isolatedUnitId === null || isIsolated;

      if (includeRoute && (frac < 1 || u.trip.mode === "to_hospital")) {
        routeFeatures.push({
          type: "Feature",
          properties: { mode: u.trip.mode, unit_id: u.unit_id, isolated: isIsolated },
          geometry: { type: "LineString", coordinates: u.trip.polyline },
        });
        const span = u.trip.mode === "to_hospital" ? 1.0 : 0.22;
        const trail = polylineTrail(u.trip.polyline, frac, span);
        if (trail) {
          trailFeatures.push({
            type: "Feature",
            properties: { mode: u.trip.mode, unit_id: u.unit_id },
            geometry: { type: "LineString", coordinates: trail },
          });
        }
      }
    }
  }

  // Spread stationary units sharing identical station/zone coordinates so every ambulance is clearly visible
  const stationaryGroups = new Map();
  for (const u of units.values()) {
    if (u.trip) continue;
    const key = `${u.lon.toFixed(5)}_${u.lat.toFixed(5)}`;
    if (!stationaryGroups.has(key)) stationaryGroups.set(key, []);
    stationaryGroups.get(key).push(u);
  }
  for (const group of stationaryGroups.values()) {
    if (group.length <= 1) continue;
    const rLon = 0.0042;
    const rLat = 0.0036;
    for (let idx = 0; idx < group.length; idx++) {
      const angle = (2 * Math.PI * idx) / group.length;
      group[idx].lon += rLon * Math.cos(angle);
      group[idx].lat += rLat * Math.sin(angle);
    }
  }

  for (const u of units.values()) {
    if (u.status !== "idle") busyUnits += 1;
    const isIsolated = state.isolatedUnitId !== null && u.unit_id === state.isolatedUnitId;
    unitList.push({
      unit_id: u.unit_id,
      home_zone: u.home_zone,
      zone_id: u.zone_id,
      status: u.status,
      lon: u.lon,
      lat: u.lat,
      assignedCallId: u.assignedCallId,
      etaMin: u.etaMin,
    });

    if (state.isolatedUnitId === null || isIsolated) {
      ambulanceFeatures.push({
        type: "Feature",
        properties: {
          unit_id: u.unit_id,
          status: u.status,
          bearing: u.bearing,
          isolated: isIsolated,
          eta_min: u.etaMin ?? 0,
        },
        geometry: { type: "Point", coordinates: [u.lon, u.lat] },
      });
    }
    if (isIsolated) {
      highlightFeatures.push({
        type: "Feature",
        properties: { unit_id: u.unit_id },
        geometry: { type: "Point", coordinates: [u.lon, u.lat] },
      });
    }
  }

  const callFeatures = [];
  const selectedCallFeatures = [];
  const emergencies = [];
  for (const c of activeCalls.values()) {
    const waitMin = Math.max(0, simTimeMin - c.createdAt);
    callFeatures.push({
      type: "Feature",
      properties: { call_id: c.call_id, wait_min: waitMin, priority: c.priority },
      geometry: { type: "Point", coordinates: [c.lon, c.lat] },
    });
    if (state.selectedCallId === c.call_id) {
      selectedCallFeatures.push({
        type: "Feature",
        properties: { call_id: c.call_id },
        geometry: { type: "Point", coordinates: [c.lon, c.lat] },
      });
    }
    emergencies.push({
      ...c,
      waitMin,
      etaMin: c.tripEndTime !== null ? Math.max(0, c.tripEndTime - simTimeMin) : null,
    });
  }
  emergencies.sort((a, b) => a.priority - b.priority || b.waitMin - a.waitMin);

  const avgResp = responseTimes.length
    ? responseTimes.reduce((a, b) => a + b, 0) / responseTimes.length
    : null;
  const p50Resp = percentile(responseTimes, 0.5);
  const p90Resp = percentile(responseTimes, 0.9);
  const maxResp = responseTimes.length ? Math.max(...responseTimes) : null;
  const stdTarget = state.standardTargetMin || 15;
  const critOutcomes = servedOutcomes.filter((o) => o.priority === 1);
  const stdOutcomes = servedOutcomes.filter((o) => o.priority !== 1);
  const critAvgResp = critOutcomes.length
    ? critOutcomes.reduce((a, o) => a + o.rt, 0) / critOutcomes.length
    : null;
  const stdAvgResp = stdOutcomes.length
    ? stdOutcomes.reduce((a, o) => a + o.rt, 0) / stdOutcomes.length
    : null;
  const critOnTimePct = critOutcomes.length
    ? (critOutcomes.filter((o) => o.rt <= targetMin).length / critOutcomes.length) * 100
    : null;
  const stdOnTimePct = stdOutcomes.length
    ? (stdOutcomes.filter((o) => o.rt <= stdTarget).length / stdOutcomes.length) * 100
    : null;
  const onTimePct = servedOutcomes.length
    ? (servedOutcomes.filter((o) => o.rt <= (o.priority === 1 ? targetMin : stdTarget)).length /
        servedOutcomes.length) *
      100
    : null;
  const avgQueueWait = queueWaits.length
    ? queueWaits.reduce((a, b) => a + b, 0) / queueWaits.length
    : null;
  const maxQueueWait = queueWaits.length ? Math.max(...queueWaits) : null;
  const avgDriveTime = driveTimes.length
    ? driveTimes.reduce((a, b) => a + b, 0) / driveTimes.length
    : null;
  const totalUnits = unitList.length;
  const utilPct = totalUnits > 0 ? (busyUnits / totalUnits) * 100 : null;

  return {
    ambulances: { type: "FeatureCollection", features: ambulanceFeatures },
    ambulanceHighlight: { type: "FeatureCollection", features: highlightFeatures },
    routes: { type: "FeatureCollection", features: routeFeatures },
    trails: { type: "FeatureCollection", features: trailFeatures },
    calls: { type: "FeatureCollection", features: callFeatures },
    callsSelected: { type: "FeatureCollection", features: selectedCallFeatures },
    unitList,
    emergencies,
    kpis: {
      avgResp,
      p50Resp,
      p90Resp,
      maxResp,
      critAvgResp,
      stdAvgResp,
      onTimePct,
      critOnTimePct,
      stdOnTimePct,
      served: responseTimes.length,
      totalCallsSoFar,
      waiting: activeCalls.size,
      avgQueueWait,
      maxQueueWait,
      avgDriveTime,
      busyUnits,
      totalUnits,
      utilPct,
      numRepositions,
      repositionMin,
      numRedirects,
    },
  };
}

function updatePaneMap(pane, runData, prefix) {
  if (!pane || !pane.ready || !runData) return null;
  const snap = computeSnapshotAtTime(runData, state.simTimeMin, state.targetMin);

  pane.map.getSource("ambulances").setData(snap.ambulances);
  pane.map.getSource("ambulance-highlight").setData(snap.ambulanceHighlight);
  pane.map.getSource("routes").setData(snap.routes);
  pane.map.getSource("trails").setData(snap.trails);
  pane.map.getSource("calls").setData(snap.calls);
  pane.map.getSource("calls-selected").setData(snap.callsSelected);

  document.getElementById(`kpi-${prefix}-mean`).textContent =
    snap.kpis.avgResp === null ? "--" : `${snap.kpis.avgResp.toFixed(1)}m`;
  document.getElementById(`kpi-${prefix}-target`).textContent =
    snap.kpis.critOnTimePct === null ? "--" : `${snap.kpis.critOnTimePct.toFixed(0)}%`;
  document.getElementById(`kpi-${prefix}-waiting`).textContent = String(snap.kpis.waiting);

  if (state.isolatedUnitId !== null && state.followIsolatedUnit) {
    if (!state.syncMaps || prefix === "left") {
      const unit = snap.unitList.find((u) => u.unit_id === state.isolatedUnitId);
      if (unit) {
        pane.map.easeTo({ center: [unit.lon, unit.lat], duration: getMotionDuration(120) });
      }
    }
  }
  return snap;
}

function formatDelta(leftVal, rightVal, unit, { lowerIsBetter = true, digits = 1, neutral = false } = {}) {
  if (leftVal === null || rightVal === null) return { text: "--", cls: "", winner: null, tag: "" };
  const absDiff = Math.abs(rightVal - leftVal);
  if (absDiff < (digits === 0 ? 0.5 : 0.05)) return { text: "0" + unit, cls: "", winner: null, tag: "" };
  const text = `${absDiff.toFixed(digits)}${unit}`;
  if (neutral) {
    return { text, cls: "", winner: null, tag: "" };
  }
  const bWins = lowerIsBetter ? rightVal < leftVal : rightVal > leftVal;
  return {
    text,
    cls: bWins ? "win-b" : "win-a",
    winner: bWins ? "Map B" : "Map A",
    tag: bWins ? "B" : "A",
  };
}

function setDeltaEl(id, delta) {
  const el = document.getElementById(id);
  if (!el) return;
  el.className = `metric-delta map-b-only${delta.cls ? ` ${delta.cls}` : ""}`;
  if (delta.winner) {
    el.innerHTML = `<span class="delta-cue" aria-hidden="true">${delta.tag}</span><span>${delta.text}</span><span class="sr-only"> (${delta.winner} wins)</span>`;
  } else {
    el.textContent = delta.text;
  }
}

const SCORECARD_SPECS = [
  { key: "avgResp", lowerIsBetter: true, tol: 0.05 },
  { key: "p50Resp", lowerIsBetter: true, tol: 0.05 },
  { key: "p90Resp", lowerIsBetter: true, tol: 0.05 },
  { key: "maxResp", lowerIsBetter: true, tol: 0.05 },
  { key: "critAvgResp", lowerIsBetter: true, tol: 0.05 },
  { key: "stdAvgResp", lowerIsBetter: true, tol: 0.05 },
  { key: "critOnTimePct", lowerIsBetter: false, tol: 0.5 },
  { key: "stdOnTimePct", lowerIsBetter: false, tol: 0.5 },
  { key: "onTimePct", lowerIsBetter: false, tol: 0.5 },
  { key: "waiting", lowerIsBetter: true, tol: 0.5 },
  { key: "avgQueueWait", lowerIsBetter: true, tol: 0.05 },
  { key: "maxQueueWait", lowerIsBetter: true, tol: 0.05 },
  { key: "avgDriveTime", lowerIsBetter: true, tol: 0.05 },
  { key: "utilPct", lowerIsBetter: true, tol: 0.5 },
];

function computeComparisonVerdict(kL, kR) {
  if (!kL || !kR || !kL.served || !kR.served || kL.avgResp == null || kR.avgResp == null) {
    return { status: "pending" };
  }

  let winner = "tie";
  const avgDiff = kR.avgResp - kL.avgResp;
  if (Math.abs(avgDiff) >= 0.05) {
    winner = avgDiff < 0 ? "right" : "left";
  } else if (kL.critAvgResp != null && kR.critAvgResp != null && Math.abs(kR.critAvgResp - kL.critAvgResp) >= 0.05) {
    winner = kR.critAvgResp < kL.critAvgResp ? "right" : "left";
  } else if (kL.onTimePct != null && kR.onTimePct != null && Math.abs(kR.onTimePct - kL.onTimePct) >= 0.5) {
    winner = kR.onTimePct > kL.onTimePct ? "right" : "left";
  } else if (kL.p90Resp != null && kR.p90Resp != null && Math.abs(kR.p90Resp - kL.p90Resp) >= 0.05) {
    winner = kR.p90Resp < kL.p90Resp ? "right" : "left";
  }

  let winsA = 0;
  let winsB = 0;
  let ties = 0;
  for (const spec of SCORECARD_SPECS) {
    const vL = kL[spec.key];
    const vR = kR[spec.key];
    if (vL == null || vR == null) continue;
    const diff = vR - vL;
    if (Math.abs(diff) < spec.tol) {
      ties += 1;
    } else {
      const rightBetter = spec.lowerIsBetter ? diff < 0 : diff > 0;
      if (rightBetter) winsB += 1;
      else winsA += 1;
    }
  }

  const avgDiffMin = Math.abs(avgDiff);
  const loserAvg = Math.max(kL.avgResp, kR.avgResp);
  const pctFaster = loserAvg > 1e-6 ? (avgDiffMin / loserAvg) * 100 : 0;

  const formatWinMargin = (label, vL, vR, unit, lowerIsBetter, digits = 1) => {
    if (vL == null || vR == null) return null;
    const rawDiff = winner === "left" ? vL - vR : vR - vL;
    const tol = digits === 0 ? 0.5 : 0.05;
    if (Math.abs(rawDiff) < tol) return `${label}: tied`;
    if (winner === "tie") {
      const sign = rawDiff > 0 ? "+" : "";
      return `${label}: ${sign}${rawDiff.toFixed(digits)}${unit}`;
    }
    const improvement = lowerIsBetter ? -rawDiff : rawDiff;
    const verb = lowerIsBetter
      ? (improvement > 0 ? "faster" : "slower")
      : (improvement > 0 ? "higher" : "lower");
    const prefix = improvement > 0 ? (lowerIsBetter ? "-" : "+") : (lowerIsBetter ? "+" : "-");
    return `${label}: ${prefix}${Math.abs(improvement).toFixed(digits)}${unit} ${verb}`;
  };

  const highlights = [
    formatWinMargin("P90", kL.p90Resp, kR.p90Resp, "m", true, 1),
    formatWinMargin("Crit Avg", kL.critAvgResp, kR.critAvgResp, "m", true, 1),
    formatWinMargin("SLA", kL.onTimePct, kR.onTimePct, " pts", false, 0),
    formatWinMargin("Queue", kL.avgQueueWait, kR.avgQueueWait, "m", true, 1),
  ].filter(Boolean);

  return {
    status: "ready",
    winner,
    winsA,
    winsB,
    ties,
    avgDiffMin,
    pctFaster,
    avgA: kL.avgResp,
    avgB: kR.avgResp,
    highlights,
  };
}

function updateVerdictCard(snapLeft, snapRight) {
  const card = document.getElementById("metrics-verdict");
  const badge = document.getElementById("verdict-status-badge");
  const scorecard = document.getElementById("verdict-scorecard");
  const headline = document.getElementById("verdict-headline");
  const margin = document.getElementById("verdict-margin");
  const highlightsEl = document.getElementById("verdict-highlights");
  if (!card || !badge || !scorecard || !headline || !margin || !highlightsEl) return;

  if (state.viewMode === "single" || !snapRight) {
    card.className = "verdict-card winner-pending map-b-only";
    state.lastAnnouncedWinner = null;
    state.lastAnnouncedFinished = false;
    return;
  }

  const verdict = computeComparisonVerdict(snapLeft?.kpis, snapRight?.kpis);
  if (verdict.status === "pending") {
    card.className = "verdict-card winner-pending map-b-only";
    badge.textContent = "Waiting";
    scorecard.textContent = "Scorecard: --";
    headline.textContent = "Waiting for served emergencies…";
    margin.textContent = "Start playback or scrub the timeline to compare Map A and Map B.";
    highlightsEl.innerHTML = "";
    state.lastAnnouncedWinner = null;
    state.lastAnnouncedFinished = false;
    return;
  }

  const finished = state.simTimeMin >= state.durationMin;
  scorecard.textContent = `Scorecard: A ${verdict.winsA} · B ${verdict.winsB}${verdict.ties ? ` · ${verdict.ties} tied` : ""}`;

  if (verdict.winner === "tie") {
    card.className = "verdict-card winner-tie map-b-only";
    badge.textContent = finished ? "Tie" : "Dead Heat";
    headline.textContent = "Map A and Map B are tied";
    margin.textContent = `Both average ${verdict.avgA.toFixed(1)}m response (${verdict.avgB.toFixed(1)}m on Map B).`;
  } else {
    const isLeft = verdict.winner === "left";
    const mapLabel = isLeft ? "Map A" : "Map B";
    const tagCls = isLeft ? "tag-a" : "tag-b";
    const engineName = ENGINE_LABELS[state.engines[verdict.winner]] || state.engines[verdict.winner];
    const winAvg = isLeft ? verdict.avgA : verdict.avgB;
    const loseAvg = isLeft ? verdict.avgB : verdict.avgA;

    card.className = `verdict-card ${isLeft ? "winner-a" : "winner-b"} map-b-only`;
    badge.textContent = finished ? "Winner" : "Leading";
    headline.innerHTML = `<span class="pane-tag ${tagCls}">${mapLabel}</span><span>${engineName} ${finished ? "Wins" : "Leads"}</span>`;
    if (verdict.avgDiffMin >= 0.05) {
      margin.textContent = `Faster by ${verdict.avgDiffMin.toFixed(1)}m avg response (${verdict.pctFaster.toFixed(1)}% reduction: ${loseAvg.toFixed(1)}m → ${winAvg.toFixed(1)}m)`;
    } else {
      margin.textContent = `Essentially tied on avg response (${winAvg.toFixed(1)}m vs ${loseAvg.toFixed(1)}m); ahead on tie-breakers.`;
    }
  }

  highlightsEl.innerHTML = verdict.highlights
    .map((txt) => `<span class="verdict-chip">${txt}</span>`)
    .join("");

  const winnerChanged = state.lastAnnouncedWinner !== null && state.lastAnnouncedWinner !== verdict.winner;
  const justFinished = finished && !state.lastAnnouncedFinished;
  if (winnerChanged || justFinished) {
    if (verdict.winner === "tie") {
      announceStatus(justFinished ? "Simulation complete: Map A and Map B tied." : "Map A and Map B are now tied.");
    } else {
      const mapLabel = verdict.winner === "left" ? "Map A" : "Map B";
      const engineName = ENGINE_LABELS[state.engines[verdict.winner]] || state.engines[verdict.winner];
      announceStatus(
        justFinished
          ? `Simulation complete: ${mapLabel} (${engineName}) wins by ${verdict.avgDiffMin.toFixed(1)} minutes.`
          : `${mapLabel} (${engineName}) now leads by ${verdict.avgDiffMin.toFixed(1)} minutes.`
      );
    }
  }
  state.lastAnnouncedWinner = verdict.winner;
  state.lastAnnouncedFinished = finished;
}

function updateMetricsPanel(snapLeft, snapRight) {
  const kL = snapLeft?.kpis || null;
  const kR = snapRight?.kpis || null;

  updateVerdictCard(snapLeft, snapRight);

  document.getElementById("metric-target-min").textContent = String(state.targetMin);
  document.getElementById("metric-std-target-min").textContent = String(state.standardTargetMin);

  document.getElementById("m-left-avg-resp").textContent = kL?.avgResp != null ? `${kL.avgResp.toFixed(1)}m` : "--";
  document.getElementById("m-right-avg-resp").textContent = kR?.avgResp != null ? `${kR.avgResp.toFixed(1)}m` : "--";
  setDeltaEl("m-delta-avg-resp", formatDelta(kL?.avgResp ?? null, kR?.avgResp ?? null, "m", { lowerIsBetter: true }));

  document.getElementById("m-left-p50").textContent = kL?.p50Resp != null ? `${kL.p50Resp.toFixed(1)}m` : "--";
  document.getElementById("m-right-p50").textContent = kR?.p50Resp != null ? `${kR.p50Resp.toFixed(1)}m` : "--";
  setDeltaEl("m-delta-p50", formatDelta(kL?.p50Resp ?? null, kR?.p50Resp ?? null, "m", { lowerIsBetter: true }));

  document.getElementById("m-left-p90").textContent = kL?.p90Resp != null ? `${kL.p90Resp.toFixed(1)}m` : "--";
  document.getElementById("m-right-p90").textContent = kR?.p90Resp != null ? `${kR.p90Resp.toFixed(1)}m` : "--";
  setDeltaEl("m-delta-p90", formatDelta(kL?.p90Resp ?? null, kR?.p90Resp ?? null, "m", { lowerIsBetter: true }));

  document.getElementById("m-left-max-resp").textContent = kL?.maxResp != null ? `${kL.maxResp.toFixed(1)}m` : "--";
  document.getElementById("m-right-max-resp").textContent = kR?.maxResp != null ? `${kR.maxResp.toFixed(1)}m` : "--";
  setDeltaEl("m-delta-max-resp", formatDelta(kL?.maxResp ?? null, kR?.maxResp ?? null, "m", { lowerIsBetter: true }));

  document.getElementById("m-left-crit-avg").textContent = kL?.critAvgResp != null ? `${kL.critAvgResp.toFixed(1)}m` : "--";
  document.getElementById("m-right-crit-avg").textContent = kR?.critAvgResp != null ? `${kR.critAvgResp.toFixed(1)}m` : "--";
  setDeltaEl("m-delta-crit-avg", formatDelta(kL?.critAvgResp ?? null, kR?.critAvgResp ?? null, "m", { lowerIsBetter: true }));

  document.getElementById("m-left-std-avg").textContent = kL?.stdAvgResp != null ? `${kL.stdAvgResp.toFixed(1)}m` : "--";
  document.getElementById("m-right-std-avg").textContent = kR?.stdAvgResp != null ? `${kR.stdAvgResp.toFixed(1)}m` : "--";
  setDeltaEl("m-delta-std-avg", formatDelta(kL?.stdAvgResp ?? null, kR?.stdAvgResp ?? null, "m", { lowerIsBetter: true }));

  document.getElementById("m-left-crit-ontime").textContent = kL?.critOnTimePct != null ? `${kL.critOnTimePct.toFixed(0)}%` : "--";
  document.getElementById("m-right-crit-ontime").textContent = kR?.critOnTimePct != null ? `${kR.critOnTimePct.toFixed(0)}%` : "--";
  setDeltaEl("m-delta-crit-ontime", formatDelta(kL?.critOnTimePct ?? null, kR?.critOnTimePct ?? null, "%", { lowerIsBetter: false, digits: 0 }));
  document.getElementById("bar-left-crit-ontime").style.width = `${kL?.critOnTimePct ?? 0}%`;
  document.getElementById("bar-right-crit-ontime").style.width = `${kR?.critOnTimePct ?? 0}%`;

  document.getElementById("m-left-std-ontime").textContent = kL?.stdOnTimePct != null ? `${kL.stdOnTimePct.toFixed(0)}%` : "--";
  document.getElementById("m-right-std-ontime").textContent = kR?.stdOnTimePct != null ? `${kR.stdOnTimePct.toFixed(0)}%` : "--";
  setDeltaEl("m-delta-std-ontime", formatDelta(kL?.stdOnTimePct ?? null, kR?.stdOnTimePct ?? null, "%", { lowerIsBetter: false, digits: 0 }));
  document.getElementById("bar-left-std-ontime").style.width = `${kL?.stdOnTimePct ?? 0}%`;
  document.getElementById("bar-right-std-ontime").style.width = `${kR?.stdOnTimePct ?? 0}%`;

  document.getElementById("m-left-overall-ontime").textContent = kL?.onTimePct != null ? `${kL.onTimePct.toFixed(0)}%` : "--";
  document.getElementById("m-right-overall-ontime").textContent = kR?.onTimePct != null ? `${kR.onTimePct.toFixed(0)}%` : "--";
  setDeltaEl("m-delta-overall-ontime", formatDelta(kL?.onTimePct ?? null, kR?.onTimePct ?? null, "%", { lowerIsBetter: false, digits: 0 }));
  document.getElementById("bar-left-overall-ontime").style.width = `${kL?.onTimePct ?? 0}%`;
  document.getElementById("bar-right-overall-ontime").style.width = `${kR?.onTimePct ?? 0}%`;

  document.getElementById("m-left-served").textContent = kL ? `${kL.served}/${kL.totalCallsSoFar}` : "0";
  document.getElementById("m-right-served").textContent = kR ? `${kR.served}/${kR.totalCallsSoFar}` : "0";
  setDeltaEl("m-delta-served", formatDelta(kL?.served ?? null, kR?.served ?? null, "", { lowerIsBetter: false, digits: 0 }));

  document.getElementById("m-left-waiting").textContent = kL ? String(kL.waiting) : "0";
  document.getElementById("m-right-waiting").textContent = kR ? String(kR.waiting) : "0";
  setDeltaEl("m-delta-waiting", formatDelta(kL?.waiting ?? null, kR?.waiting ?? null, "", { lowerIsBetter: true, digits: 0 }));

  document.getElementById("m-left-queue").textContent = kL?.avgQueueWait != null ? `${kL.avgQueueWait.toFixed(1)}m` : "--";
  document.getElementById("m-right-queue").textContent = kR?.avgQueueWait != null ? `${kR.avgQueueWait.toFixed(1)}m` : "--";
  setDeltaEl("m-delta-queue", formatDelta(kL?.avgQueueWait ?? null, kR?.avgQueueWait ?? null, "m", { lowerIsBetter: true }));

  document.getElementById("m-left-max-queue").textContent = kL?.maxQueueWait != null ? `${kL.maxQueueWait.toFixed(1)}m` : "--";
  document.getElementById("m-right-max-queue").textContent = kR?.maxQueueWait != null ? `${kR.maxQueueWait.toFixed(1)}m` : "--";
  setDeltaEl("m-delta-max-queue", formatDelta(kL?.maxQueueWait ?? null, kR?.maxQueueWait ?? null, "m", { lowerIsBetter: true }));

  document.getElementById("m-left-avg-drive").textContent = kL?.avgDriveTime != null ? `${kL.avgDriveTime.toFixed(1)}m` : "--";
  document.getElementById("m-right-avg-drive").textContent = kR?.avgDriveTime != null ? `${kR.avgDriveTime.toFixed(1)}m` : "--";
  setDeltaEl("m-delta-avg-drive", formatDelta(kL?.avgDriveTime ?? null, kR?.avgDriveTime ?? null, "m", { lowerIsBetter: true }));

  document.getElementById("m-left-util").textContent = kL ? `${kL.busyUnits}/${kL.totalUnits}` : "--";
  document.getElementById("m-right-util").textContent = kR ? `${kR.busyUnits}/${kR.totalUnits}` : "--";
  setDeltaEl("m-delta-util", formatDelta(kL?.utilPct ?? null, kR?.utilPct ?? null, "%", { lowerIsBetter: true, digits: 0 }));
  document.getElementById("bar-left-util").style.width = `${kL?.utilPct ?? 0}%`;
  document.getElementById("bar-right-util").style.width = `${kR?.utilPct ?? 0}%`;

  document.getElementById("m-left-repositions").textContent = kL ? String(kL.numRepositions) : "0";
  document.getElementById("m-right-repositions").textContent = kR ? String(kR.numRepositions) : "0";
  setDeltaEl("m-delta-repositions", formatDelta(kL?.numRepositions ?? null, kR?.numRepositions ?? null, "", { digits: 0, neutral: true }));

  document.getElementById("m-left-reposition-min").textContent = kL ? `${kL.repositionMin.toFixed(1)}m` : "0.0m";
  document.getElementById("m-right-reposition-min").textContent = kR ? `${kR.repositionMin.toFixed(1)}m` : "0.0m";
  setDeltaEl("m-delta-reposition-min", formatDelta(kL?.repositionMin ?? null, kR?.repositionMin ?? null, "m", { digits: 1, neutral: true }));

  document.getElementById("m-left-redirects").textContent = kL ? String(kL.numRedirects) : "0";
  document.getElementById("m-right-redirects").textContent = kR ? String(kR.numRedirects) : "0";
  setDeltaEl("m-delta-redirects", formatDelta(kL?.numRedirects ?? null, kR?.numRedirects ?? null, "", { digits: 0, neutral: true }));
}

function renderUnitInspectorDetails(dlEl, snap, paneSide) {
  if (!snap || state.isolatedUnitId === null) {
    dlEl.innerHTML = "<dt>State</dt><dd>Not loaded</dd>";
    return null;
  }
  const u = snap.unitList.find((item) => item.unit_id === state.isolatedUnitId);
  if (!u) {
    dlEl.innerHTML = "<dt>State</dt><dd>Unavailable</dd>";
    return null;
  }
  const callText = u.assignedCallId !== null ? `Call #${u.assignedCallId}` : "None";
  const etaText = u.etaMin !== null ? `${u.etaMin.toFixed(1)}m` : "--";
  dlEl.innerHTML = `
    <dt>Status</dt><dd>${STATUS_LABELS[u.status] || u.status}</dd>
    <dt>Zone</dt><dd>${formatZoneLabel(u.zone_id, paneSide)}</dd>
    <dt>Home</dt><dd>${formatZoneLabel(u.home_zone, paneSide)}</dd>
    <dt>Call</dt><dd>${callText}</dd>
    <dt>ETA</dt><dd>${etaText}</dd>
  `;
  return u;
}

function getPreviewFleetList(activeSnap) {
  return activeSnap?.unitList || [];
}

function updateFleetAndInspector(snapLeft, snapRight) {
  const inspector = document.getElementById("unit-inspector");
  const banner = document.getElementById("isolation-banner");

  if (state.isolatedUnitId !== null) {
    inspector.hidden = false;
    banner.hidden = false;
    document.getElementById("inspector-title").textContent = `Unit #${state.isolatedUnitId} — Isolated`;
    const uL = renderUnitInspectorDetails(document.getElementById("inspector-details-left"), snapLeft, "left");
    renderUnitInspectorDetails(document.getElementById("inspector-details-right"), snapRight, "right");
    const statusText = uL ? STATUS_LABELS[uL.status] || uL.status : "Isolated";
    document.getElementById("isolation-banner-text").textContent = `Isolating Unit #${state.isolatedUnitId} (${statusText})`;
    syncFollowUI();
  } else {
    inspector.hidden = true;
    banner.hidden = true;
  }

  const activeSnap = state.fleetSourcePane === "right" && snapRight ? snapRight : snapLeft;
  const listEl = document.getElementById("fleet-list");
  const badgeEl = document.getElementById("fleet-count-badge");
  const previewUnits = getPreviewFleetList(activeSnap);
  if (badgeEl) badgeEl.textContent = String(previewUnits.length);

  const pendingNote = document.getElementById("fleet-pending-note");
  if (pendingNote) {
    const showPending = state.mode === "live" && state.fleetDirty;
    pendingNote.hidden = !showPending;
    if (showPending) {
      pendingNote.textContent = `Pending live run: configured for ${state.configuredFleetSize} units (map currently displays ${previewUnits.length}).`;
    }
  }

  const repoChip = document.getElementById("chip-filter-reposition");
  if (repoChip) {
    const hasRepo = previewUnits.some((u) => u.status === "reposition");
    repoChip.hidden = !hasRepo && state.fleetFilter !== "reposition";
  }

  const filterBaseLabels = {
    all: "All",
    idle: "Idle",
    to_call: "En Route",
    on_scene: "On Scene",
    to_hospital: "Transporting",
    reposition: "Repositioning",
  };
  const statusCounts = { all: previewUnits.length, idle: 0, to_call: 0, on_scene: 0, to_hospital: 0, reposition: 0 };
  for (const u of previewUnits) {
    if (Object.hasOwn(statusCounts, u.status)) statusCounts[u.status] += 1;
  }
  for (const chip of document.querySelectorAll("[data-fleet-filter]")) {
    const f = chip.dataset.fleetFilter;
    const base = filterBaseLabels[f] || f;
    chip.textContent = previewUnits.length > 0 ? `${base} (${statusCounts[f] ?? 0})` : base;
  }

  if (previewUnits.length === 0) {
    const emptyMsg = "Load or run a simulation to view units.";
    if (listEl.dataset.emptyMsg !== emptyMsg) {
      listEl.dataset.emptyMsg = emptyMsg;
      listEl.innerHTML = `<li class="hint">${emptyMsg}</li>`;
    }
    return;
  }

  const filtered = previewUnits.filter(
    (u) => state.fleetFilter === "all" || u.status === state.fleetFilter
  );

  if (filtered.length === 0) {
    const emptyMsg = "No ambulances match this status right now.";
    if (listEl.dataset.emptyMsg !== emptyMsg) {
      listEl.dataset.emptyMsg = emptyMsg;
      listEl.innerHTML = `<li class="hint">${emptyMsg}</li>`;
    }
    return;
  }

  if (listEl.dataset.emptyMsg) {
    delete listEl.dataset.emptyMsg;
    listEl.innerHTML = "";
  }

  const existingById = new Map();
  for (const li of listEl.children) {
    if (li.dataset?.unitId !== undefined) {
      existingById.set(Number(li.dataset.unitId), li);
    }
  }
  const desiredIds = new Set(filtered.map((u) => u.unit_id));
  for (const [id, li] of existingById.entries()) {
    if (!desiredIds.has(id)) {
      li.remove();
      existingById.delete(id);
    }
  }

  filtered.forEach((u, idx) => {
    const isIso = u.unit_id === state.isolatedUnitId;
    const swatchCls = u.status === "idle" ? "idle" : u.status === "to_call" ? "to-call" : u.status === "on_scene" ? "on-scene" : u.status === "reposition" ? "reposition" : "to-hospital";
    const label = STATUS_LABELS[u.status] || u.status;
    const extra = u.assignedCallId !== null ? ` · Call #${u.assignedCallId}` : "";
    const zoneText = formatZoneLabel(u.zone_id, state.fleetSourcePane);
    const metaText = `${label}${extra}`;

    let li = existingById.get(u.unit_id);
    if (!li) {
      li = document.createElement("li");
      li.dataset.unitId = String(u.unit_id);
      li.innerHTML = `
        <button type="button" class="fleet-item" data-unit-id="${u.unit_id}">
          <span class="fleet-item-left">
            <span class="swatch"></span>
            <strong>Unit #${u.unit_id}</strong>
            <span class="fleet-zone-label"></span>
          </span>
          <span class="fleet-item-meta"></span>
        </button>
      `;
    }
    const btn = li.firstElementChild;
    btn.classList.toggle("isolated", isIso);
    btn.setAttribute("aria-pressed", String(isIso));
    const swatchEl = btn.querySelector(".swatch");
    const targetSwatch = `swatch ${swatchCls}`;
    if (swatchEl.className !== targetSwatch) swatchEl.className = targetSwatch;
    const zoneEl = btn.querySelector(".fleet-zone-label");
    if (zoneEl.textContent !== zoneText) zoneEl.textContent = zoneText;
    const metaEl = btn.querySelector(".fleet-item-meta");
    if (metaEl.textContent !== metaText) metaEl.textContent = metaText;

    const currentAtIdx = listEl.children[idx];
    if (currentAtIdx !== li) {
      listEl.insertBefore(li, currentAtIdx || null);
    }
  });
}

function toggleIsolateUnit(unitId) {
  if (state.isolatedUnitId === unitId) {
    state.isolatedUnitId = null;
    announceStatus(`Exited isolation for Unit #${unitId}.`);
  } else {
    state.isolatedUnitId = unitId;
    announceStatus(`Isolated Unit #${unitId}.`);
  }
  renderFrame();
}

function getRecentDispatchEvents(runData) {
  if (!runData) return [];
  const recent = [];
  for (let i = runData.events.length - 1; i >= 0 && recent.length < 24; i--) {
    const ev = runData.events[i];
    if (ev.time_min <= state.simTimeMin && (ev.type === "trip_started" || ev.type === "call_served")) {
      recent.push(ev);
    }
  }
  return recent;
}

function renderFeedItems(recent, nearestLookup) {
  if (recent.length === 0) {
    return '<li class="event-empty">No dispatch events yet. Press Play or +1m to begin.</li>';
  }
  return recent
    .map((ev) => {
      const t = formatClock(state.startHour, ev.time_min);
      const cleanReason = formatReasonLabel(ev.reason);
      const reasonTag = cleanReason ? ` <span class="event-reason">${cleanReason}</span>` : "";
      if (ev.type === "call_served") {
        return `<li class="served">${t} · Emergency #${ev.call_id} reached by Unit #${ev.unit_id} (${ev.response_time_min.toFixed(1)}m)</li>`;
      }
      if (ev.mode === "to_call") {
        return `<li class="dispatch">${t} · Emergency #${ev.call_id}: Unit #${ev.unit_id} dispatched (ETA ${(ev.end_time - ev.start_time).toFixed(1)}m)${reasonTag}</li>`;
      }
      if (ev.mode === "reposition") {
        return `<li class="reposition">${t} · Unit #${ev.unit_id} repositioning Z${ev.src_zone} → Z${ev.dst_zone} (${(ev.end_time - ev.start_time).toFixed(1)}m)${reasonTag}</li>`;
      }
      const hospName = nearestLookup.get(ev.dst_zone);
      const hospTarget = hospName ? `${hospName} (Z${ev.dst_zone})` : `hospital Z${ev.dst_zone}`;
      return `<li class="hospital">${t} · Unit #${ev.unit_id} transporting to ${hospTarget}</li>`;
    })
    .join("");
}

function renderSinglePaneEmergencies(emergencies, nearestLookup, runData, paneSide = "left") {
  if (emergencies.length === 0) {
    if (state.simTimeMin === 0) {
      const fleetCount = runData?.initial_units?.length ?? state.configuredFleetSize;
      const durMin = Math.round(state.durationMin || 270);
      const startH = String(state.startHour ?? 17).padStart(2, "0");
      return `<div class="emergency-empty">Ready at ${startH}:00 &middot; ${fleetCount} units &middot; ${durMin} min window.</div>`;
    }
    return '<div class="emergency-empty">No active waiting emergencies.</div>';
  }

  return `<div class="emergencies-col-grid">${emergencies
    .map((em) => {
      const isCrit = em.priority === 1;
      const callTarget = isCrit ? state.targetMin : state.standardTargetMin;
      const waitCls = em.waitMin >= callTarget ? "late" : em.waitMin >= callTarget * 0.65 ? "warn" : "ok";
      const nearHosp = nearestLookup.get(em.zone_id);
      const locLabel = nearHosp ? `Zone Z${em.zone_id} · near ${nearHosp}` : `Zone Z${em.zone_id}`;
      const isSel = state.selectedCallId === em.call_id;
      const prioBadge = isCrit
        ? '<span class="priority-pill critical">Critical</span>'
        : '<span class="priority-pill standard">Standard</span>';
      const statusText =
        em.assignedUnitId !== null
          ? `Unit #${em.assignedUnitId} En Route · ETA ${(em.etaMin ?? 0).toFixed(1)}m`
          : "Queued — waiting for free unit";
      return `<button type="button" class="emergency-card${isSel ? " selected" : ""}" data-call-id="${em.call_id}" data-pane="${paneSide}" data-lon="${em.lon}" data-lat="${em.lat}" aria-pressed="${isSel}">
        <div class="emergency-top">
          <span>${prioBadge} #${em.call_id}</span>
          <span class="wait-pill ${waitCls}">${em.waitMin.toFixed(1)}m wait</span>
        </div>
        <div class="emergency-loc" title="${locLabel}">${locLabel}</div>
        <div class="emergency-status">${statusText}</div>
      </button>`;
    })
    .join("")}</div>`;
}

function updateEmergenciesAndFeed(snapLeft, snapRight) {
  const effectivePane =
    state.viewMode === "single"
      ? state.singlePane === "right" && snapRight
        ? "right"
        : "left"
      : !snapRight
        ? "left"
        : state.bottomPane;
  const isBoth = effectivePane === "both";
  const useRight = effectivePane === "right";
  const snap = useRight ? snapRight : snapLeft;
  const runData = useRight ? state.runs.right : state.runs.left;
  const nearestLookup = useRight ? state.nearestHospitalByPane.right : state.nearestHospitalByPane.left;

  const listEl = document.getElementById("emergencies-list");
  const countEl = document.getElementById("emergencies-count");
  const barEl = document.getElementById("emergencies-bar");

  const leftList = snapLeft ? snapLeft.emergencies : [];
  const rightList = snapRight ? snapRight.emergencies : [];

  if (isBoth) {
    const anyActive = leftList.length > 0 || rightList.length > 0;
    countEl.textContent = anyActive ? `${leftList.length} · ${rightList.length}` : "0";
    countEl.classList.toggle("has-active", anyActive);
    if (barEl) barEl.classList.toggle("is-empty", !anyActive);

    listEl.classList.add("is-split");
    delete listEl.dataset.emptyKey;
    const itemSig = (em) =>
      `${em.call_id}:${em.assignedUnitId ?? "q"}:${em.waitMin.toFixed(1)}:${em.etaMin != null ? em.etaMin.toFixed(1) : "-"}`;
    const splitSig = [
      state.simTimeMin === 0 ? "t0" : "run",
      state.selectedCallId ?? "none",
      state.engines.left,
      state.engines.right,
      leftList.map(itemSig).join(","),
      rightList.map(itemSig).join(","),
    ].join("|");

    if (listEl.dataset.splitSig !== splitSig) {
      listEl.dataset.splitSig = splitSig;
      if (state.simTimeMin === 0 && !anyActive) {
        const fleetCount = state.runs.left?.initial_units?.length ?? state.configuredFleetSize;
        const durMin = Math.round(state.durationMin || 270);
        const startH = String(state.startHour ?? 17).padStart(2, "0");
        const labelA = ENGINE_LABELS[state.engines.left] || state.engines.left;
        const labelB = ENGINE_LABELS[state.engines.right] || state.engines.right;
        listEl.innerHTML = `<div class="emergency-empty">Ready at ${startH}:00 &middot; ${fleetCount} units &middot; ${durMin} min window &middot; Comparing Map A (${labelA}) vs Map B (${labelB}).</div>`;
      } else {
        const labelA = ENGINE_LABELS[state.engines.left] || state.engines.left;
        const labelB = ENGINE_LABELS[state.engines.right] || state.engines.right;
        listEl.innerHTML = `
          <div class="bottom-compare-split">
            <div class="bottom-compare-col">
              <div class="bottom-compare-col-head">
                <span class="bottom-compare-col-title"><span class="pane-tag tag-a">Map A</span><span>${labelA}</span></span>
                <span class="count-badge${leftList.length > 0 ? " has-active" : ""}">${leftList.length}</span>
              </div>
              ${renderSinglePaneEmergencies(leftList, state.nearestHospitalByPane.left, state.runs.left, "left")}
            </div>
            <div class="bottom-compare-col">
              <div class="bottom-compare-col-head">
                <span class="bottom-compare-col-title"><span class="pane-tag tag-b">Map B</span><span>${labelB}</span></span>
                <span class="count-badge${rightList.length > 0 ? " has-active" : ""}">${rightList.length}</span>
              </div>
              ${renderSinglePaneEmergencies(rightList, state.nearestHospitalByPane.right, state.runs.right, "right")}
            </div>
          </div>
        `;
      }
    }
  } else {
    listEl.classList.remove("is-split");
    if (listEl.dataset.splitSig) {
      delete listEl.dataset.splitSig;
      listEl.innerHTML = "";
    }

    const emergencies = snap ? snap.emergencies : [];
    countEl.textContent = String(emergencies.length);
    countEl.classList.toggle("has-active", emergencies.length > 0);
    if (barEl) barEl.classList.toggle("is-empty", emergencies.length === 0);

    if (emergencies.length === 0) {
      const fleetCount = runData?.initial_units?.length ?? state.configuredFleetSize;
      const durMin = Math.round(state.durationMin || 270);
      const startH = String(state.startHour ?? 17).padStart(2, "0");
      const emptyKey = state.simTimeMin === 0 ? `start-${startH}-${fleetCount}-${durMin}` : "mid";
      if (listEl.dataset.emptyKey !== emptyKey) {
        listEl.dataset.emptyKey = emptyKey;
        if (state.simTimeMin === 0) {
          listEl.innerHTML = `<div class="emergency-empty">Ready at ${startH}:00 &middot; ${fleetCount} units &middot; ${durMin} min window.</div>`;
        } else {
          listEl.innerHTML = '<div class="emergency-empty">No active waiting emergencies at this timestamp.</div>';
        }
      }
    } else {
      if (listEl.dataset.emptyKey) {
        delete listEl.dataset.emptyKey;
        listEl.innerHTML = "";
      }
      const formatAssign = (item) =>
        item && item.assignedUnitId !== null
          ? `Unit #${item.assignedUnitId} En Route · ETA ${(item.etaMin ?? 0).toFixed(1)}m`
          : "Queued — waiting for free unit";

      const existingCards = new Map();
      for (const card of listEl.children) {
        if (card.dataset?.callId !== undefined) {
          existingCards.set(Number(card.dataset.callId), card);
        }
      }
      const activeIds = new Set(emergencies.map((em) => em.call_id));
      for (const [cid, card] of existingCards.entries()) {
        if (!activeIds.has(cid)) {
          card.remove();
          existingCards.delete(cid);
        }
      }

      emergencies.forEach((em, idx) => {
        const isCrit = em.priority === 1;
        const callTarget = isCrit ? state.targetMin : state.standardTargetMin;
        const waitCls = em.waitMin >= callTarget ? "late" : em.waitMin >= callTarget * 0.65 ? "warn" : "ok";
        const nearHosp = nearestLookup.get(em.zone_id);
        const locLabel = nearHosp ? `Zone Z${em.zone_id} · near ${nearHosp}` : `Zone Z${em.zone_id}`;
        const isSel = state.selectedCallId === em.call_id;
        const waitText = `${em.waitMin.toFixed(1)}m wait`;

        let card = existingCards.get(em.call_id);
        if (!card) {
          card = document.createElement("button");
          card.type = "button";
          card.className = "emergency-card";
          card.dataset.callId = String(em.call_id);
          card.dataset.pane = effectivePane;
          card.dataset.lon = String(em.lon);
          card.dataset.lat = String(em.lat);
          const prioBadge = isCrit
            ? '<span class="priority-pill critical">Critical</span>'
            : '<span class="priority-pill standard">Standard</span>';
          card.innerHTML = `
            <div class="emergency-top">
              <span>${prioBadge} #${em.call_id}</span>
              <span class="wait-pill"></span>
            </div>
            <div class="emergency-loc"></div>
            <div class="emergency-status-slot"></div>
          `;
        }
        card.classList.toggle("selected", isSel);
        card.setAttribute("aria-pressed", String(isSel));
        const waitEl = card.querySelector(".wait-pill");
        const targetWaitCls = `wait-pill ${waitCls}`;
        if (waitEl.className !== targetWaitCls) waitEl.className = targetWaitCls;
        if (waitEl.textContent !== waitText) waitEl.textContent = waitText;
        const locEl = card.querySelector(".emergency-loc");
        if (locEl.textContent !== locLabel) {
          locEl.textContent = locLabel;
          locEl.title = locLabel;
        }

        const slot = card.querySelector(".emergency-status-slot");
        const sText = formatAssign(em);
        const statusSig = `one|${sText}`;
        if (slot.dataset.sig !== statusSig) {
          slot.dataset.sig = statusSig;
          slot.innerHTML = `<div class="emergency-status">${sText}</div>`;
        }

        const currentAtIdx = listEl.children[idx];
        if (currentAtIdx !== card) {
          listEl.insertBefore(card, currentAtIdx || null);
        }
      });
    }
  }

  const feedEl = document.getElementById("event-feed");
  if (isBoth && state.runs.left && state.runs.right) {
    const recentL = getRecentDispatchEvents(state.runs.left);
    const recentR = getRecentDispatchEvents(state.runs.right);
    const sigL = recentL.length ? `${recentL.length}|${recentL[0].time_min}|${recentL[0].call_id}|${recentL[0].type}` : "empty";
    const sigR = recentR.length ? `${recentR.length}|${recentR[0].time_min}|${recentR[0].call_id}|${recentR[0].type}` : "empty";
    const sig = `both|${state.engines.left}|${state.engines.right}|${sigL}|${sigR}`;
    if (state.lastFeedSignature === sig) return;
    state.lastFeedSignature = sig;
    const labelA = ENGINE_LABELS[state.engines.left] || state.engines.left;
    const labelB = ENGINE_LABELS[state.engines.right] || state.engines.right;
    feedEl.innerHTML = `
      <div class="bottom-compare-split">
        <div class="bottom-compare-col">
          <div class="bottom-compare-col-head">
            <span class="bottom-compare-col-title"><span class="pane-tag tag-a">Map A</span><span>${labelA}</span></span>
            <span class="count-badge">${recentL.length}</span>
          </div>
          <ul class="event-feed">${renderFeedItems(recentL, state.nearestHospitalByPane.left)}</ul>
        </div>
        <div class="bottom-compare-col">
          <div class="bottom-compare-col-head">
            <span class="bottom-compare-col-title"><span class="pane-tag tag-b">Map B</span><span>${labelB}</span></span>
            <span class="count-badge">${recentR.length}</span>
          </div>
          <ul class="event-feed">${renderFeedItems(recentR, state.nearestHospitalByPane.right)}</ul>
        </div>
      </div>
    `;
    return;
  }

  if (!runData) {
    const sig = "loading";
    if (state.lastFeedSignature !== sig) {
      state.lastFeedSignature = sig;
      feedEl.innerHTML = '<ul class="event-feed"><li class="event-empty">Loading simulation events&hellip;</li></ul>';
    }
    return;
  }
  const recent = getRecentDispatchEvents(runData);
  const sig = recent.length
    ? `${effectivePane}|${recent.length}|${recent[0].time_min}|${recent[0].call_id}|${recent[0].type}`
    : `${effectivePane}|empty`;
  if (state.lastFeedSignature === sig) return;
  state.lastFeedSignature = sig;
  feedEl.innerHTML = `<ul class="event-feed">${renderFeedItems(recent, nearestLookup)}</ul>`;
}

function syncStaticLayers() {
  for (const [sideKey, pane] of Object.entries(state.panes)) {
    const runData = state.runs[sideKey] || state.runs.left;
    if (!pane || !pane.ready || !runData) continue;

    const hospFC = {
      type: "FeatureCollection",
      features: (runData.hospitals || []).map((h) => ({
        type: "Feature",
        properties: { name: h.name, zone_id: h.zone_id },
        geometry: { type: "Point", coordinates: [h.lon, h.lat] },
      })),
    };
    const zonesPolyFC = {
      type: "FeatureCollection",
      features: (runData.zones || [])
        .filter((z) => Array.isArray(z.polygon_coords) && z.polygon_coords.length >= 4)
        .map((z) => ({
          type: "Feature",
          properties: { zone_id: z.zone_id, area_km2: z.area_km2 ?? null },
          geometry: { type: "Polygon", coordinates: [z.polygon_coords] },
        })),
    };
    const zonesLabelFC = {
      type: "FeatureCollection",
      features: (runData.zones || []).map((z) => ({
        type: "Feature",
        properties: { zone_id: z.zone_id, label: `Z${z.zone_id}` },
        geometry: { type: "Point", coordinates: [z.lon, z.lat] },
      })),
    };
    const stationsFC = {
      type: "FeatureCollection",
      features: (runData.stations || []).map((s) => ({
        type: "Feature",
        properties: { zone_id: s.zone_id },
        geometry: { type: "Point", coordinates: [s.lon, s.lat] },
      })),
    };

    const surgeFeatures = [];
    if (runData.meta?.scenario === "local_surge" && runData.meta?.surge_zone !== null && runData.meta?.surge_zone !== undefined) {
      const sz = (runData.zones || []).find((z) => z.zone_id === Number(runData.meta.surge_zone));
      if (sz && Array.isArray(sz.polygon_coords) && sz.polygon_coords.length >= 4) {
        surgeFeatures.push({
          type: "Feature",
          properties: { zone_id: sz.zone_id },
          geometry: { type: "Polygon", coordinates: [sz.polygon_coords] },
        });
      }
    }

    pane.map.getSource("hospitals").setData(hospFC);
    pane.map.getSource("zones-polygons").setData(zonesPolyFC);
    pane.map.getSource("zones-labels").setData(zonesLabelFC);
    pane.map.getSource("surge-zone").setData({ type: "FeatureCollection", features: surgeFeatures });
    pane.map.getSource("stations").setData(stationsFC);

    if (!pane.hospitalsLoaded && runData.meta?.bounds) {
      const [w, s, e, n] = runData.meta.bounds;
      pane.map.fitBounds([[w, s], [e, n]], { padding: 36, duration: 0 });
      pane.hospitalsLoaded = true;
    }
  }
}

function updatePlaybackStatusUI() {
  const pill = document.getElementById("sim-status-pill");
  const playBtn = document.getElementById("btn-play-pause");
  const playLabel = document.getElementById("btn-play-pause-label") || playBtn;
  const runLiveBtn = document.getElementById("btn-run-live");
  const cancelLiveBtn = document.getElementById("btn-cancel-live");
  if (state.liveRunning) {
    pill.textContent = state.liveProgressText || "Simulating…";
    pill.className = "status-pill simulating";
    playLabel.textContent = "Simulating…";
    playBtn.classList.remove("is-playing");
    playBtn.disabled = true;
    if (runLiveBtn) runLiveBtn.disabled = true;
    if (cancelLiveBtn) cancelLiveBtn.hidden = false;
    return;
  }
  playBtn.disabled = false;
  if (runLiveBtn) {
    runLiveBtn.disabled = !state.serverAvailable;
    const promoteRun = state.mode === "live" && state.liveConfigDirty && state.serverAvailable;
    runLiveBtn.className = promoteRun ? "primary-btn full-width" : "secondary-btn full-width";
    runLiveBtn.textContent = promoteRun ? "Run Live Simulation (Apply Changes)" : "Run Live Simulation";
  }
  if (cancelLiveBtn) cancelLiveBtn.hidden = true;

  if (state.playing) {
    if (state.speed === 0) {
      pill.textContent = "0× Paused";
      pill.className = "status-pill paused";
    } else {
      pill.textContent = "Running";
      pill.className = "status-pill running";
    }
    playLabel.textContent = "Pause";
    playBtn.classList.add("is-playing");
  } else if (state.simTimeMin >= state.durationMin) {
    pill.textContent = "Finished";
    pill.className = "status-pill finished";
    playLabel.textContent = "Replay";
    playBtn.classList.remove("is-playing");
  } else if (state.simTimeMin > 0) {
    pill.textContent = "Paused";
    pill.className = "status-pill paused";
    playLabel.textContent = "Play";
    playBtn.classList.remove("is-playing");
  } else {
    pill.textContent = "Ready";
    pill.className = "status-pill ready";
    playLabel.textContent = "Play";
    playBtn.classList.remove("is-playing");
  }
}

function updateDebriefBanner(snapLeft, snapRight) {
  const banner = document.getElementById("debrief-banner");
  const titleEl = document.getElementById("debrief-title");
  const summaryEl = document.getElementById("debrief-summary");
  if (!banner || !summaryEl) return;

  const finished = state.simTimeMin >= state.durationMin && (snapLeft || snapRight);
  if (!finished || state.debriefDismissed) {
    banner.hidden = true;
    return;
  }
  const kL = snapLeft?.kpis;
  const kR = snapRight?.kpis;
  if (state.viewMode === "single" || !kR) {
    const useRight = state.viewMode === "single" && state.singlePane === "right" && Boolean(kR);
    const activeK = useRight ? kR : kL;
    const mapLabel = useRight ? "Map B" : "Map A";
    if (titleEl) titleEl.textContent = "Simulation Complete";
    const avg = activeK?.avgResp != null ? `${activeK.avgResp.toFixed(1)}m avg` : "--";
    const crit = activeK?.critOnTimePct != null ? `${activeK.critOnTimePct.toFixed(0)}% critical ≤${state.targetMin}m` : "--";
    summaryEl.textContent = `${mapLabel}: ${avg}, ${crit}, ${activeK?.served ?? 0}/${activeK?.totalCallsSoFar ?? 0} served.`;
  } else {
    const verdict = computeComparisonVerdict(kL, kR);
    if (verdict.status === "ready") {
      if (verdict.winner === "tie") {
        if (titleEl) titleEl.textContent = "Simulation Complete — Tie";
        summaryEl.textContent = `Both maps averaged ${verdict.avgA.toFixed(1)}m response · Scorecard A ${verdict.winsA} – B ${verdict.winsB} (${verdict.ties} tied).`;
      } else {
        const isLeft = verdict.winner === "left";
        const mapLabel = isLeft ? "Map A" : "Map B";
        const engineName = ENGINE_LABELS[state.engines[verdict.winner]] || state.engines[verdict.winner];
        if (titleEl) titleEl.textContent = `Simulation Complete — ${mapLabel} Wins`;
        const extra = verdict.highlights.slice(0, 2).join(" · ");
        const marginText = verdict.avgDiffMin >= 0.05
          ? `${verdict.avgDiffMin.toFixed(1)}m faster avg (${verdict.pctFaster.toFixed(1)}% reduction)`
          : "ahead on tie-breakers";
        summaryEl.textContent = `${engineName} won by ${marginText}${extra ? ` · ${extra}` : ""} · Scorecard ${verdict.winsA}–${verdict.winsB}.`;
      }
    } else {
      if (titleEl) titleEl.textContent = "Simulation Complete";
      const avgA = kL?.avgResp != null ? `${kL.avgResp.toFixed(1)}m` : "--";
      const avgB = kR?.avgResp != null ? `${kR.avgResp.toFixed(1)}m` : "--";
      const critA = kL?.critOnTimePct != null ? `${kL.critOnTimePct.toFixed(0)}%` : "--";
      const critB = kR?.critOnTimePct != null ? `${kR.critOnTimePct.toFixed(0)}%` : "--";
      summaryEl.textContent = `Avg ${avgA} vs ${avgB} · Critical ≤${state.targetMin}m: ${critA} vs ${critB} · ${kL?.served ?? 0} calls served.`;
    }
  }
  banner.hidden = false;
}

function updateTrafficPill() {
  const pill = document.getElementById("traffic-pill");
  if (!pill) return;
  let mult = 1.0;
  if (Array.isArray(state.trafficCurve) && state.trafficCurve.length === 24) {
    const hourIdx = Math.floor((state.startHour + state.simTimeMin / 60) % 24);
    mult = Number(state.trafficCurve[hourIdx] ?? 1.0) * (state.trafficScale || 1.0);
  }
  pill.textContent = `Traffic ${mult.toFixed(2)}×`;
  const cls = mult >= 1.45 ? "heavy" : mult >= 1.2 ? "moderate" : mult < 0.95 ? "fast" : "normal";
  pill.className = `traffic-pill ${cls}`;
}

function populateHospitalLookup(hospitals) {
  const sel = document.getElementById("hospital-lookup");
  if (!sel || !Array.isArray(hospitals)) return;
  const unique = new Map();
  for (const h of hospitals) {
    if (h?.name && !unique.has(h.name)) {
      unique.set(h.name, h);
    }
  }
  const sorted = [...unique.values()].sort((a, b) => a.name.localeCompare(b.name));
  sel.innerHTML = ['<option value="">Jump to a hospital…</option>']
    .concat(sorted.map((h) => `<option value="${h.lon},${h.lat},${h.zone_id ?? ""}">${h.name}</option>`))
    .join("");
}

function syncTimelineGuard() {
  const scrubber = document.getElementById("timeline-scrubber");
  if (!scrubber) return;
  const blocked = state.mode === "live" && state.liveConfigDirty && !state.hasLoadedLiveRun;
  scrubber.disabled = blocked;
  scrubber.title = blocked ? "Run Live Simulation first to scrub live results" : "";
  const unsynced = state.mode === "live" && state.liveConfigDirty;
  for (const side of ["left", "right"]) {
    const el = document.getElementById(`pane-${side}-context`);
    if (!el) continue;
    const base = el.textContent.replace(/ \(unsynced\)$/, "");
    el.textContent = unsynced && base ? `${base} (unsynced)` : base;
  }
  updatePlaybackStatusUI();
}

function populateSurgeZoneSelect(zones) {
  const sel = document.getElementById("live-surge-zone");
  if (!sel || !Array.isArray(zones)) return;
  const opts = ['<option value="auto">Auto (Busiest Zone)</option>'].concat(
    zones.map((z) => `<option value="${z.zone_id}">${formatZoneLabel(z.zone_id, "left")}</option>`)
  );
  sel.innerHTML = opts.join("");
  if (state.savedSurgeZone && [...sel.options].some((o) => o.value === state.savedSurgeZone)) {
    sel.value = state.savedSurgeZone;
  }
}

function renderFrame() {
  document.getElementById("sim-clock").textContent = formatClock(state.startHour, state.simTimeMin);
  const scrubber = document.getElementById("timeline-scrubber");
  scrubber.max = String(state.durationMin);
  scrubber.value = String(state.simTimeMin);
  document.getElementById("timeline-meta").textContent =
    `${state.simTimeMin.toFixed(1)} / ${state.durationMin.toFixed(0)} min`;
  updateTrafficPill();

  const snapLeft = updatePaneMap(state.panes.left, state.runs.left, "left");
  const snapRight = updatePaneMap(state.panes.right, state.runs.right, "right");

  if (state.selectedCallId !== null) {
    const stillActiveL = snapLeft?.emergencies?.some((em) => em.call_id === state.selectedCallId);
    const stillActiveR = snapRight?.emergencies?.some((em) => em.call_id === state.selectedCallId);
    if (!stillActiveL && !stillActiveR) {
      state.selectedCallId = null;
      if (state.panes.left?.ready) state.panes.left.map.getSource("calls-selected")?.setData(emptyFC());
      if (state.panes.right?.ready) state.panes.right.map.getSource("calls-selected")?.setData(emptyFC());
    }
  }
  state.lastSnapshots = { left: snapLeft, right: snapRight };

  updateMetricsPanel(snapLeft, snapRight);
  updateFleetAndInspector(snapLeft, snapRight);
  updateEmergenciesAndFeed(snapLeft, snapRight);
  updateChartsPanel(snapLeft, snapRight);
  updateDebriefBanner(snapLeft, snapRight);
  updatePlaybackStatusUI();
}

function getRunTimeSeries(runData, durationMin) {
  if (!runData || !Array.isArray(runData.events)) {
    return { points: [], servedEvents: [], totalUnits: 0 };
  }
  const evCount = runData.events.length;
  const dur = Math.max(1, durationMin || 270);
  if (runData._series && runData._series.evCount === evCount && runData._series.dur === dur) {
    return runData._series;
  }

  const totalUnits = (runData.initial_units || []).length;
  const unitBusy = new Map();
  for (const u of runData.initial_units || []) {
    unitBusy.set(u.unit_id, false);
  }
  const activeCalls = new Set();
  const servedEvents = [];
  let respSum = 0;
  let respCount = 0;
  let busyCount = 0;
  let evIdx = 0;
  const step = Math.max(1, Math.ceil(dur / 110));
  const points = [];

  for (let t = 0; t <= dur + 1e-6; t += step) {
    const sampleT = Math.min(dur, t);
    while (evIdx < evCount && runData.events[evIdx].time_min <= sampleT) {
      const ev = runData.events[evIdx];
      evIdx += 1;
      if (ev.type === "call_created") {
        activeCalls.add(ev.call_id);
      } else if (ev.type === "trip_started") {
        if (unitBusy.get(ev.unit_id) === false) {
          unitBusy.set(ev.unit_id, true);
          busyCount += 1;
        }
      } else if (ev.type === "call_served") {
        activeCalls.delete(ev.call_id);
        if (typeof ev.response_time_min === "number") {
          respSum += ev.response_time_min;
          respCount += 1;
          servedEvents.push({ time_min: ev.time_min, rt: ev.response_time_min });
        }
      } else if (ev.type === "unit_idle") {
        if (unitBusy.get(ev.unit_id) === true) {
          unitBusy.set(ev.unit_id, false);
          busyCount = Math.max(0, busyCount - 1);
        }
      }
    }
    points.push({
      t: sampleT,
      cumAvgResp: respCount > 0 ? respSum / respCount : null,
      waiting: activeCalls.size,
      utilPct: totalUnits > 0 ? (busyCount / totalUnits) * 100 : 0,
    });
    if (sampleT >= dur) break;
  }

  while (evIdx < evCount) {
    const ev = runData.events[evIdx++];
    if (ev.type === "call_served" && typeof ev.response_time_min === "number") {
      servedEvents.push({ time_min: ev.time_min, rt: ev.response_time_min });
    }
  }

  const cached = { evCount, dur, points, servedEvents, totalUnits };
  runData._series = cached;
  return cached;
}

function svgLinePath(pts, getX, getY) {
  let d = "";
  let penDown = false;
  for (const p of pts) {
    const yVal = getY(p);
    if (yVal === null || yVal === undefined || !Number.isFinite(yVal)) {
      penDown = false;
      continue;
    }
    const x = getX(p).toFixed(1);
    const y = yVal.toFixed(1);
    d += penDown ? ` L${x},${y}` : `M${x},${y}`;
    penDown = true;
  }
  return d;
}

function renderChartReadout(el, showA, valA, showB, valB) {
  if (!el) return;
  const parts = [];
  if (showA) parts.push(`<span class="chart-legend-dot dot-a" aria-hidden="true"></span><span>${valA}</span>`);
  if (showB) parts.push(`<span class="chart-legend-dot dot-b" aria-hidden="true"></span><span>${valB}</span>`);
  el.innerHTML = parts.join(" ");
}

function renderResponseOverTimeChart(seriesL, seriesR, snapLeft, snapRight, showA, showB) {
  const container = document.getElementById("chart-resp-over-time");
  const readout = document.getElementById("chart-readout-resp");
  if (!container) return;

  const avgA = snapLeft?.kpis?.avgResp != null ? `${snapLeft.kpis.avgResp.toFixed(1)}m` : "--";
  const avgB = snapRight?.kpis?.avgResp != null ? `${snapRight.kpis.avgResp.toFixed(1)}m` : "--";
  renderChartReadout(readout, showA, avgA, showB, avgB);

  const vals = [];
  if (showA) for (const p of seriesL.points) if (p.cumAvgResp !== null) vals.push(p.cumAvgResp);
  if (showB) for (const p of seriesR.points) if (p.cumAvgResp !== null) vals.push(p.cumAvgResp);
  const maxY = Math.max(10, Math.ceil((vals.length ? Math.max(...vals) : 30) / 5) * 5);

  const W = 360;
  const H = 152;
  const pad = { l: 34, r: 10, t: 10, b: 22 };
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;
  const dur = Math.max(1, state.durationMin || 270);
  const xForT = (t) => pad.l + (clamp(t, 0, dur) / dur) * pw;
  const yForV = (v) => pad.t + ph - (clamp(v, 0, maxY) / maxY) * ph;

  const gridLines = [0, 0.5, 1]
    .map((f) => {
      const val = Math.round(maxY * f);
      const y = yForV(val).toFixed(1);
      return `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="var(--border)" stroke-width="1"/>
        <text x="${pad.l - 5}" y="${y}" text-anchor="end" dominant-baseline="middle" fill="var(--text-muted)" font-size="10" font-family="var(--font-mono)">${val}m</text>`;
    })
    .join("");

  const xLabels = [0, 0.5, 1]
    .map((f) => {
      const t = dur * f;
      const x = xForT(t).toFixed(1);
      const anchor = f === 0 ? "start" : f === 1 ? "end" : "middle";
      return `<text x="${x}" y="${H - 5}" text-anchor="${anchor}" fill="var(--text-muted)" font-size="10" font-family="var(--font-mono)">${formatClock(state.startHour, t).slice(0, 5)}</text>`;
    })
    .join("");

  const pathA = showA ? svgLinePath(seriesL.points, (p) => xForT(p.t), (p) => (p.cumAvgResp === null ? null : yForV(p.cumAvgResp))) : "";
  const pathB = showB ? svgLinePath(seriesR.points, (p) => xForT(p.t), (p) => (p.cumAvgResp === null ? null : yForV(p.cumAvgResp))) : "";
  const playX = xForT(state.simTimeMin).toFixed(1);
  const dotA = showA && snapLeft?.kpis?.avgResp != null ? `<circle cx="${playX}" cy="${yForV(snapLeft.kpis.avgResp).toFixed(1)}" r="3.5" fill="var(--info)" stroke="var(--surface)" stroke-width="1.5"/>` : "";
  const dotB = showB && snapRight?.kpis?.avgResp != null ? `<circle cx="${playX}" cy="${yForV(snapRight.kpis.avgResp).toFixed(1)}" r="3.5" fill="var(--warning)" stroke="var(--surface)" stroke-width="1.5"/>` : "";

  container.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Cumulative average response time over shift">
    ${gridLines}
    ${xLabels}
    ${pathA ? `<path d="${pathA}" fill="none" stroke="var(--info)" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>` : ""}
    ${pathB ? `<path d="${pathB}" fill="none" stroke="var(--warning)" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>` : ""}
    <line x1="${playX}" y1="${pad.t}" x2="${playX}" y2="${pad.t + ph}" stroke="var(--accent-strong)" stroke-width="1.5" stroke-dasharray="3 2"/>
    ${dotA}${dotB}
  </svg>`;
}

function renderResponseCdfChart(seriesL, seriesR, snapLeft, snapRight, showA, showB) {
  const container = document.getElementById("chart-resp-cdf");
  const readout = document.getElementById("chart-readout-cdf");
  if (!container) return;

  const slaA = snapLeft?.kpis?.onTimePct != null ? `${snapLeft.kpis.onTimePct.toFixed(0)}%` : "--";
  const slaB = snapRight?.kpis?.onTimePct != null ? `${snapRight.kpis.onTimePct.toFixed(0)}%` : "--";
  renderChartReadout(readout, showA, `${slaA} SLA`, showB, `${slaB} SLA`);

  const rtsA = showA ? seriesL.servedEvents.filter((e) => e.time_min <= state.simTimeMin).map((e) => e.rt).sort((a, b) => a - b) : [];
  const rtsB = showB ? seriesR.servedEvents.filter((e) => e.time_min <= state.simTimeMin).map((e) => e.rt).sort((a, b) => a - b) : [];

  const W = 360;
  const H = 152;
  const pad = { l: 34, r: 10, t: 10, b: 22 };
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;

  if (rtsA.length === 0 && rtsB.length === 0) {
    container.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Response time cumulative distribution">
      <rect x="${pad.l}" y="${pad.t}" width="${pw}" height="${ph}" fill="none" stroke="var(--border)" stroke-dasharray="3 3" rx="4"/>
      <text x="${W / 2}" y="${H / 2}" text-anchor="middle" dominant-baseline="middle" fill="var(--text-muted)" font-size="11">No emergencies served yet — press Play or scrub.</text>
    </svg>`;
    return;
  }

  const allRts = [...rtsA, ...rtsB];
  const maxRt = Math.max(20, Math.ceil((Math.max(...allRts) || 30) / 10) * 10);
  const xForRt = (rt) => pad.l + (clamp(rt, 0, maxRt) / maxRt) * pw;
  const yForPct = (pct) => pad.t + ph - (clamp(pct, 0, 100) / 100) * ph;

  const gridLines = [0, 50, 100]
    .map((pct) => {
      const y = yForPct(pct).toFixed(1);
      return `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="var(--border)" stroke-width="1"/>
        <text x="${pad.l - 5}" y="${y}" text-anchor="end" dominant-baseline="middle" fill="var(--text-muted)" font-size="10" font-family="var(--font-mono)">${pct}%</text>`;
    })
    .join("");

  const xLabels = [0, Math.round(maxRt / 2), maxRt]
    .map((rt, idx) => {
      const x = xForRt(rt).toFixed(1);
      const anchor = idx === 0 ? "start" : idx === 2 ? "end" : "middle";
      return `<text x="${x}" y="${H - 5}" text-anchor="${anchor}" fill="var(--text-muted)" font-size="10" font-family="var(--font-mono)">${rt}m</text>`;
    })
    .join("");

  const buildCdfPts = (arr) => {
    if (arr.length === 0) return [];
    const pts = [{ rt: 0, pct: 0 }];
    const step = Math.max(1, Math.floor(arr.length / 80));
    for (let i = 0; i < arr.length; i += step) {
      pts.push({ rt: arr[i], pct: ((i + 1) / arr.length) * 100 });
    }
    const last = arr[arr.length - 1];
    if (pts[pts.length - 1].rt !== last) {
      pts.push({ rt: last, pct: 100 });
    }
    return pts;
  };

  const pathA = showA ? svgLinePath(buildCdfPts(rtsA), (p) => xForRt(p.rt), (p) => yForPct(p.pct)) : "";
  const pathB = showB ? svgLinePath(buildCdfPts(rtsB), (p) => xForRt(p.rt), (p) => yForPct(p.pct)) : "";

  const critX = xForRt(state.targetMin).toFixed(1);
  const stdX = xForRt(state.standardTargetMin).toFixed(1);
  const slaMarkers = `
    <line x1="${critX}" y1="${pad.t}" x2="${critX}" y2="${pad.t + ph}" stroke="var(--danger)" stroke-width="1.2" stroke-dasharray="3 2"/>
    <text x="${Number(critX) + 3}" y="${pad.t + 9}" fill="var(--danger)" font-size="10" font-family="var(--font-mono)">${state.targetMin}m</text>
    <line x1="${stdX}" y1="${pad.t}" x2="${stdX}" y2="${pad.t + ph}" stroke="var(--text-muted)" stroke-width="1.2" stroke-dasharray="3 2"/>
    <text x="${Number(stdX) + 3}" y="${pad.t + 9}" fill="var(--text-muted)" font-size="10" font-family="var(--font-mono)">${state.standardTargetMin}m</text>
  `;

  container.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Response time CDF with SLA targets">
    ${gridLines}
    ${xLabels}
    ${slaMarkers}
    ${pathA ? `<path d="${pathA}" fill="none" stroke="var(--info)" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>` : ""}
    ${pathB ? `<path d="${pathB}" fill="none" stroke="var(--warning)" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>` : ""}
  </svg>`;
}

function renderQueueAndUtilChart(seriesL, seriesR, snapLeft, snapRight, showA, showB) {
  const container = document.getElementById("chart-queue-util");
  const readout = document.getElementById("chart-readout-queue");
  if (!container) return;

  const qA = snapLeft ? `${snapLeft.kpis.waiting}w (${Math.round(snapLeft.kpis.utilPct ?? 0)}%)` : "--";
  const qB = snapRight ? `${snapRight.kpis.waiting}w (${Math.round(snapRight.kpis.utilPct ?? 0)}%)` : "--";
  renderChartReadout(readout, showA, qA, showB, qB);

  const waits = [];
  if (showA) for (const p of seriesL.points) waits.push(p.waiting);
  if (showB) for (const p of seriesR.points) waits.push(p.waiting);
  const maxQ = Math.max(4, Math.ceil((waits.length ? Math.max(...waits) : 4) / 2) * 2);

  const W = 360;
  const H = 152;
  const pad = { l: 28, r: 28, t: 10, b: 22 };
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;
  const dur = Math.max(1, state.durationMin || 270);
  const xForT = (t) => pad.l + (clamp(t, 0, dur) / dur) * pw;
  const yForQ = (q) => pad.t + ph - (clamp(q, 0, maxQ) / maxQ) * ph;
  const yForU = (u) => pad.t + ph - (clamp(u, 0, 100) / 100) * ph;

  const gridLines = [0, 0.5, 1]
    .map((f) => {
      const val = Math.round(maxQ * f);
      const pct = Math.round(100 * f);
      const y = yForQ(val).toFixed(1);
      return `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="var(--border)" stroke-width="1"/>
        <text x="${pad.l - 4}" y="${y}" text-anchor="end" dominant-baseline="middle" fill="var(--text-muted)" font-size="10" font-family="var(--font-mono)">${val}</text>
        <text x="${W - pad.r + 4}" y="${y}" text-anchor="start" dominant-baseline="middle" fill="var(--text-muted)" font-size="10" font-family="var(--font-mono)">${pct}%</text>`;
    })
    .join("");

  const xLabels = [0, 0.5, 1]
    .map((f) => {
      const t = dur * f;
      const x = xForT(t).toFixed(1);
      const anchor = f === 0 ? "start" : f === 1 ? "end" : "middle";
      return `<text x="${x}" y="${H - 5}" text-anchor="${anchor}" fill="var(--text-muted)" font-size="10" font-family="var(--font-mono)">${formatClock(state.startHour, t).slice(0, 5)}</text>`;
    })
    .join("");

  const qPathA = showA ? svgLinePath(seriesL.points, (p) => xForT(p.t), (p) => yForQ(p.waiting)) : "";
  const qPathB = showB ? svgLinePath(seriesR.points, (p) => xForT(p.t), (p) => yForQ(p.waiting)) : "";
  const uPathA = showA ? svgLinePath(seriesL.points, (p) => xForT(p.t), (p) => yForU(p.utilPct)) : "";
  const uPathB = showB ? svgLinePath(seriesR.points, (p) => xForT(p.t), (p) => yForU(p.utilPct)) : "";
  const playX = xForT(state.simTimeMin).toFixed(1);

  container.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Waiting queue depth (solid) and fleet utilization percentage (dashed)">
    ${gridLines}
    ${xLabels}
    ${uPathA ? `<path d="${uPathA}" fill="none" stroke="var(--info)" stroke-opacity="0.42" stroke-width="1.4" stroke-dasharray="3 2"/>` : ""}
    ${uPathB ? `<path d="${uPathB}" fill="none" stroke="var(--warning)" stroke-opacity="0.42" stroke-width="1.4" stroke-dasharray="3 2"/>` : ""}
    ${qPathA ? `<path d="${qPathA}" fill="none" stroke="var(--info)" stroke-width="2" stroke-linejoin="round"/>` : ""}
    ${qPathB ? `<path d="${qPathB}" fill="none" stroke="var(--warning)" stroke-width="2" stroke-linejoin="round"/>` : ""}
    <line x1="${playX}" y1="${pad.t}" x2="${playX}" y2="${pad.t + ph}" stroke="var(--accent-strong)" stroke-width="1.5" stroke-dasharray="3 2"/>
  </svg>`;
}

function updateChartsPanel(snapLeft, snapRight) {
  if (state.bottomTab !== "charts" || state.emergenciesCollapsed) return;
  if (!state.runs.left && !state.runs.right) return;

  const isSingle = state.viewMode === "single";
  const showA = !isSingle || state.singlePane !== "right";
  const showB = Boolean(state.runs.right) && (!isSingle || state.singlePane === "right");
  const sig = [
    Math.round(state.simTimeMin * 2),
    state.durationMin,
    state.viewMode,
    state.singlePane,
    state.engines.left,
    state.engines.right,
    state.runs.left?.events?.length ?? 0,
    state.runs.right?.events?.length ?? 0,
  ].join("|");
  if (state.lastChartsSignature === sig) return;
  state.lastChartsSignature = sig;

  const seriesL = getRunTimeSeries(state.runs.left, state.durationMin);
  const seriesR = getRunTimeSeries(state.runs.right, state.durationMin);
  renderResponseOverTimeChart(seriesL, seriesR, snapLeft, snapRight, showA, showB);
  renderResponseCdfChart(seriesL, seriesR, snapLeft, snapRight, showA, showB);
  renderQueueAndUtilChart(seriesL, seriesR, snapLeft, snapRight, showA, showB);
}

function exportMetricsCsv() {
  const kL = state.lastSnapshots.left?.kpis;
  const kR = state.lastSnapshots.right?.kpis;
  if (!kL && !kR) return;
  const engA = ENGINE_LABELS[state.engines.left] || state.engines.left;
  const engB = ENGINE_LABELS[state.engines.right] || state.engines.right;
  const fmt = (v, suffix = "", digits = 1) => (v == null ? "--" : `${v.toFixed(digits)}${suffix}`);
  const rows = [
    ["Metric", `Map A (${engA})`, `Map B (${engB})`, "|A - B|"],
    ["Average Response Time", fmt(kL?.avgResp, "m"), fmt(kR?.avgResp, "m"), formatDelta(kL?.avgResp ?? null, kR?.avgResp ?? null, "m").text],
    ["Median Response Time (P50)", fmt(kL?.p50Resp, "m"), fmt(kR?.p50Resp, "m"), formatDelta(kL?.p50Resp ?? null, kR?.p50Resp ?? null, "m").text],
    ["90th Percentile Response (P90)", fmt(kL?.p90Resp, "m"), fmt(kR?.p90Resp, "m"), formatDelta(kL?.p90Resp ?? null, kR?.p90Resp ?? null, "m").text],
    ["Worst-Case Response (Max)", fmt(kL?.maxResp, "m"), fmt(kR?.maxResp, "m"), formatDelta(kL?.maxResp ?? null, kR?.maxResp ?? null, "m").text],
    ["Critical Avg Response", fmt(kL?.critAvgResp, "m"), fmt(kR?.critAvgResp, "m"), formatDelta(kL?.critAvgResp ?? null, kR?.critAvgResp ?? null, "m").text],
    ["Standard Avg Response", fmt(kL?.stdAvgResp, "m"), fmt(kR?.stdAvgResp, "m"), formatDelta(kL?.stdAvgResp ?? null, kR?.stdAvgResp ?? null, "m").text],
    ["Critical On-Time (%)", fmt(kL?.critOnTimePct, "%", 0), fmt(kR?.critOnTimePct, "%", 0), formatDelta(kL?.critOnTimePct ?? null, kR?.critOnTimePct ?? null, "%", { lowerIsBetter: false, digits: 0 }).text],
    ["Standard On-Time (%)", fmt(kL?.stdOnTimePct, "%", 0), fmt(kR?.stdOnTimePct, "%", 0), formatDelta(kL?.stdOnTimePct ?? null, kR?.stdOnTimePct ?? null, "%", { lowerIsBetter: false, digits: 0 }).text],
    ["Overall On-Time SLA (%)", fmt(kL?.onTimePct, "%", 0), fmt(kR?.onTimePct, "%", 0), formatDelta(kL?.onTimePct ?? null, kR?.onTimePct ?? null, "%", { lowerIsBetter: false, digits: 0 }).text],
    ["Emergencies Served", kL ? `${kL.served}/${kL.totalCallsSoFar}` : "--", kR ? `${kR.served}/${kR.totalCallsSoFar}` : "--", formatDelta(kL?.served ?? null, kR?.served ?? null, "", { lowerIsBetter: false, digits: 0 }).text],
    ["Currently Waiting", kL ? String(kL.waiting) : "--", kR ? String(kR.waiting) : "--", formatDelta(kL?.waiting ?? null, kR?.waiting ?? null, "", { digits: 0 }).text],
    ["Average Queue Wait", fmt(kL?.avgQueueWait, "m"), fmt(kR?.avgQueueWait, "m"), formatDelta(kL?.avgQueueWait ?? null, kR?.avgQueueWait ?? null, "m").text],
    ["Max Queue Wait", fmt(kL?.maxQueueWait, "m"), fmt(kR?.maxQueueWait, "m"), formatDelta(kL?.maxQueueWait ?? null, kR?.maxQueueWait ?? null, "m").text],
    ["Average Drive Time", fmt(kL?.avgDriveTime, "m"), fmt(kR?.avgDriveTime, "m"), formatDelta(kL?.avgDriveTime ?? null, kR?.avgDriveTime ?? null, "m").text],
    ["Fleet Utilization (%)", fmt(kL?.utilPct, "%", 0), fmt(kR?.utilPct, "%", 0), formatDelta(kL?.utilPct ?? null, kR?.utilPct ?? null, "%", { digits: 0 }).text],
    ["Reposition Moves", kL ? String(kL.numRepositions) : "--", kR ? String(kR.numRepositions) : "--", formatDelta(kL?.numRepositions ?? null, kR?.numRepositions ?? null, "", { digits: 0, neutral: true }).text],
    ["Reposition Travel Time", kL ? `${kL.repositionMin.toFixed(1)}m` : "--", kR ? `${kR.repositionMin.toFixed(1)}m` : "--", formatDelta(kL?.repositionMin ?? null, kR?.repositionMin ?? null, "m", { neutral: true }).text],
    ["Mid-Reposition Redirects", kL ? String(kL.numRedirects) : "--", kR ? String(kR.numRedirects) : "--", formatDelta(kL?.numRedirects ?? null, kR?.numRedirects ?? null, "", { digits: 0, neutral: true }).text],
  ];
  const esc = (v) => `"${String(v).replace(/"/g, '""')}"`;
  const csv = rows.map((r) => r.map(esc).join(",")).join("\n");
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `delhi_ncr_metrics_${Math.round(state.simTimeMin)}m.csv`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
  announceStatus("Exported comparison metrics CSV.");
}

function animationTick(ts) {
  if (!state.playing || state.pausedByVisibility) {
    state.lastFrameTs = null;
    state.rafId = null;
    return;
  }
  if (state.lastFrameTs !== null) {
    const dtSec = Math.min(0.1, (ts - state.lastFrameTs) / 1000);
    state.simTimeMin = Math.min(state.durationMin, state.simTimeMin + (dtSec * state.speed) / 60);
    if (state.simTimeMin >= state.durationMin) {
      state.playing = false;
      state.debriefDismissed = false;
      announceStatus("Simulation complete.");
    }
  }
  state.lastFrameTs = ts;
  renderFrame();
  if (state.playing && !state.pausedByVisibility) {
    state.rafId = requestAnimationFrame(animationTick);
  } else {
    state.rafId = null;
  }
}

function startLoop() {
  if (state.rafId === null && state.playing && !state.pausedByVisibility) {
    state.lastFrameTs = null;
    state.rafId = requestAnimationFrame(animationTick);
  }
}

function stopLoop() {
  if (state.rafId !== null) {
    cancelAnimationFrame(state.rafId);
    state.rafId = null;
  }
  state.lastFrameTs = null;
}

function normalizeReplayRun(data, engineKey) {
  const polKey = data.runs[engineKey] ? engineKey : data.runs.nearest_free ? "nearest_free" : Object.keys(data.runs)[0];
  const run = data.runs[polKey];
  return {
    resolvedPolicy: polKey,
    meta: data.meta,
    zones: data.zones,
    hospitals: data.hospitals,
    stations: data.stations,
    initial_units: run.initial_units,
    events: run.events,
    metrics: run.metrics,
  };
}

async function loadReplayDataset(url) {
  stopLoop();
  state.playing = false;

  const res = await fetch(url);
  if (!res.ok) throw new Error(`Failed to load replay: ${res.status}`);
  const data = await res.json();

  const reqLeft = state.engines.left;
  const reqRight = state.engines.right;
  state.runs.left = normalizeReplayRun(data, reqLeft);
  state.runs.right = normalizeReplayRun(data, reqRight);
  const fallbacks = [];
  if (state.runs.left.resolvedPolicy !== reqLeft) {
    state.engines.left = state.runs.left.resolvedPolicy;
    const selL = document.getElementById("select-engine-left");
    if (selL) selL.value = state.engines.left;
    fallbacks.push(`Map A fell back to ${ENGINE_LABELS[state.engines.left] || state.engines.left}`);
  }
  if (state.runs.right.resolvedPolicy !== reqRight) {
    state.engines.right = state.runs.right.resolvedPolicy;
    const selR = document.getElementById("select-engine-right");
    if (selR) selR.value = state.engines.right;
    fallbacks.push(`Map B fell back to ${ENGINE_LABELS[state.engines.right] || state.engines.right}`);
  }
  if (fallbacks.length > 0) {
    syncSameEngineNote();
  }
  state.nearestHospitalByPane.left = buildNearestHospitalLookup(state.runs.left);
  state.nearestHospitalByPane.right = buildNearestHospitalLookup(state.runs.right);

  state.durationMin = data.meta.duration_min || 270;
  state.startHour = data.meta.start_hour ?? 17;
  state.targetMin = data.meta.target_response_minutes ?? 8;
  state.standardTargetMin = data.meta.standard_target_response_minutes ?? 15;
  state.trafficCurve = Array.isArray(data.meta.traffic_curve) ? data.meta.traffic_curve : null;
  state.trafficScale = data.meta.traffic_scale ?? 1.0;
  populateSurgeZoneSelect(data.zones);
  populateHospitalLookup(data.hospitals);
  const replayFleet = data.meta.fleet_size ?? state.runs.left.initial_units.length;
  if (!state.hasSavedFleetSize) {
    state.configuredFleetSize = replayFleet;
    document.getElementById("live-fleet-size").value = String(replayFleet);
    document.getElementById("live-fleet-size-label").textContent = String(replayFleet);
    state.fleetDirty = false;
  } else {
    state.fleetDirty = state.configuredFleetSize !== replayFleet;
  }
  state.simTimeMin = 0;
  state.hasLoadedLiveRun = false;
  state.debriefDismissed = false;
  if (fallbacks.length > 0) {
    showGlobalAlert(`Saved replay did not contain a requested policy (${fallbacks.join("; ")}).`, { tone: "info" });
  } else {
    hideGlobalAlert();
  }
  syncTimelineGuard();

  const label = formatReplayLabel(url);
  document.getElementById("pane-left-context").textContent = label;
  document.getElementById("pane-right-context").textContent = label;
  for (const side of ["left", "right"]) {
    const el = document.getElementById(`pane-${side}-engine-label`);
    if (el) el.textContent = ENGINE_LABELS[state.engines[side]] || state.engines[side];
  }

  for (const pane of Object.values(state.panes)) {
    pane.hospitalsLoaded = false;
  }
  syncStaticLayers();
  renderFrame();
}

function buildLiveRequest(sideKey) {
  const surgeRaw = document.getElementById("live-surge-zone")?.value || "auto";
  const scenario = document.getElementById("live-scenario").value || "normal";
  const rawSeed = Number(document.getElementById("live-seed").value);
  const seed = Number.isFinite(rawSeed) ? Math.round(clamp(rawSeed, 0, 999999)) : 2000;
  return {
    sideKey,
    payload: {
      policy: state.engines[sideKey] || "nearest_free",
      scenario,
      start_hour: Number(document.getElementById("live-start-hour").value || 17),
      fleet_size: clamp(Number(document.getElementById("live-fleet-size").value || state.configuredFleetSize || 20), 1, 20),
      seed,
      surge_zone: scenario === "local_surge" && surgeRaw !== "auto" ? Number(surgeRaw) : null,
    },
  };
}

function clearLiveTimeout() {
  if (state.liveTimeoutId !== null) {
    clearTimeout(state.liveTimeoutId);
    state.liveTimeoutId = null;
  }
}

function cancelLiveRun() {
  if (!state.liveRunning && !state.activeLiveTarget && state.liveQueue.length === 0) return;
  clearLiveTimeout();
  const ws = state.ws;
  state.ws = null;
  state.activeLiveTarget = null;
  state.liveQueue = [];
  state.pendingLiveAction = null;
  state.liveRunning = false;
  state.liveProgressText = "";
  if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) {
    try {
      ws.close();
    } catch (_) {}
  }
  const statusEl = document.getElementById("live-status");
  if (statusEl) statusEl.textContent = "Live simulation cancelled. Click Run Live Simulation or press Play to retry.";
  updatePlaybackStatusUI();
  announceStatus("Live simulation cancelled.");
}

function sendNextLiveRequest() {
  if (state.activeLiveTarget || state.liveQueue.length === 0) return;
  if (!state.ws || state.ws.readyState !== WebSocket.OPEN) return;
  const next = state.liveQueue.shift();
  state.activeLiveTarget = next;
  const label = next.sideKey === "left" ? "Map A" : "Map B";
  state.liveProgressText = `Simulating ${label}…`;
  updatePlaybackStatusUI();
  state.ws.send(JSON.stringify(next.payload));
  const scen = SCENARIO_LABELS[next.payload.scenario] || next.payload.scenario;
  const eng = ENGINE_LABELS[next.payload.policy] || next.payload.policy;
  document.getElementById("live-status").textContent = `Running ${label} (${eng}, ${scen}, fleet ${next.payload.fleet_size})...`;
}

function enqueueLiveRuns(sideKeys) {
  const statusEl = document.getElementById("live-status");
  if (location.protocol === "file:" || !state.serverAvailable) {
    const msg =
      location.protocol === "file:"
        ? "Live simulation requires serving the app through the local server rather than opening a file directly."
        : "Local server is offline. Start the server or switch to Saved Replay.";
    statusEl.textContent = msg;
    showGlobalAlert(msg, {
      secondaryLabel: "Switch to Saved Replay",
      secondaryFn: () => setMode("replay"),
    });
    state.pendingLiveAction = null;
    return;
  }
  if (state.activeLiveTarget || state.liveQueue.length > 0) {
    return;
  }

  const effectiveSides = state.viewMode === "single" ? [state.singlePane] : sideKeys;

  hideGlobalAlert();
  stopLoop();
  state.playing = false;
  state.liveRunning = true;
  state.liveProgressText = "Connecting…";
  updatePlaybackStatusUI();
  for (const key of effectiveSides) {
    state.liveQueue.push(buildLiveRequest(key));
  }

  const resetLiveOnFailure = (msg) => {
    clearLiveTimeout();
    state.activeLiveTarget = null;
    state.liveQueue = [];
    state.pendingLiveAction = null;
    state.liveRunning = false;
    state.liveProgressText = "";
    state.ws = null;
    statusEl.textContent = msg;
    updatePlaybackStatusUI();
    showGlobalAlert(`${msg} Ensure the local server is running or switch to a saved replay.`, {
      retryFn: () => enqueueLiveRuns(effectiveSides),
      secondaryLabel: "Switch to Saved Replay",
      secondaryFn: () => setMode("replay"),
    });
  };

  clearLiveTimeout();
  state.liveTimeoutId = setTimeout(() => {
    if (state.liveRunning) {
      const ws = state.ws;
      state.ws = null;
      if (ws) {
        try { ws.close(); } catch (_) {}
      }
      resetLiveOnFailure("Live simulation timed out after 30 seconds.");
    }
  }, 30000);

  if (state.ws && state.ws.readyState === WebSocket.OPEN) {
    sendNextLiveRequest();
    return;
  }

  const wsProto = location.protocol === "https:" ? "wss:" : "ws:";
  const ws = new WebSocket(`${wsProto}//${location.host}/ws/live`);
  state.ws = ws;

  ws.onopen = () => {
    sendNextLiveRequest();
  };

  ws.onmessage = (msg) => {
    let data;
    try {
      data = JSON.parse(msg.data);
    } catch (_) {
      resetLiveOnFailure("Received an unreadable response from the live simulation server.");
      return;
    }
    const target = state.activeLiveTarget;
    if (!target) return;
    const { sideKey, payload } = target;

    if (data.type === "init") {
      state.hasLoadedLiveRun = true;
      state.runs[sideKey] = {
        meta: data.meta,
        zones: data.zones,
        hospitals: data.hospitals,
        stations: data.stations,
        initial_units: data.initial_units,
        events: [],
      };
      state.nearestHospitalByPane[sideKey] = buildNearestHospitalLookup(state.runs[sideKey]);
      state.durationMin = Math.max(
        state.runs.left?.meta?.duration_min || 0,
        state.runs.right?.meta?.duration_min || 0,
        data.meta.duration_min || 270
      );
      state.startHour = data.meta.start_hour ?? 17;
      state.targetMin = data.meta.target_response_minutes ?? 8;
      state.standardTargetMin = data.meta.standard_target_response_minutes ?? 15;
      state.trafficCurve = Array.isArray(data.meta.traffic_curve) ? data.meta.traffic_curve : state.trafficCurve;
      state.trafficScale = data.meta.traffic_scale ?? 1.0;
      state.simTimeMin = 0;
      state.debriefDismissed = false;

      const scenLabel = SCENARIO_LABELS[payload.scenario] || payload.scenario;
      document.getElementById(`pane-${sideKey}-context`).textContent = `${scenLabel} · ${payload.fleet_size} units`;
      const engLabel = document.getElementById(`pane-${sideKey}-engine-label`);
      if (engLabel) engLabel.textContent = ENGINE_LABELS[payload.policy] || payload.policy;

      if (state.panes[sideKey]) {
        state.panes[sideKey].hospitalsLoaded = false;
      }
      if (sideKey === "left") populateHospitalLookup(data.hospitals);
      syncStaticLayers();
    } else if (data.type === "events" && state.runs[sideKey]) {
      state.runs[sideKey].events.push(...data.events);
    } else if (data.type === "complete") {
      state.activeLiveTarget = null;
      if (state.liveQueue.length > 0) {
        sendNextLiveRequest();
        return;
      }
      clearLiveTimeout();
      state.liveRunning = false;
      state.liveProgressText = "";
      state.liveConfigDirty = false;
      state.fleetDirty = false;
      syncTimelineGuard();
      const scen = SCENARIO_LABELS[payload.scenario] || payload.scenario;
      statusEl.textContent = `Live run active (${scen}, ${payload.fleet_size} units, ${data.metrics.num_calls} calls).`;
      announceStatus(`Live simulation ready: ${scen}, ${data.metrics.num_calls} calls.`);

      const pending = state.pendingLiveAction;
      state.pendingLiveAction = null;
      if (pending === "play") {
        state.playing = true;
        renderFrame();
        startLoop();
      } else if (pending === "step") {
        state.simTimeMin = clamp(state.simTimeMin + 1, 0, state.durationMin);
        renderFrame();
      } else {
        renderFrame();
      }
    }
  };

  ws.onerror = () => {
    resetLiveOnFailure("Could not connect to the live simulation server.");
  };

  ws.onclose = () => {
    if (state.ws === ws) state.ws = null;
    if (state.liveRunning || state.activeLiveTarget || state.liveQueue.length > 0) {
      resetLiveOnFailure("Live simulation connection closed before completion.");
    }
  };
}

function populateEngineSelects(policies) {
  const allowed = (policies || []).filter((p) => Object.hasOwn(ENGINE_LABELS, p));
  const list = allowed.length ? allowed : ["nearest_free"];
  if (state.engines.left === "nearest_free" && state.engines.right === "nearest_free" && list.includes("ppo_B")) {
    state.engines.right = "ppo_B";
  }
  const optionsHtml = list
    .map((p) => `<option value="${p}">${ENGINE_LABELS[p] || p}</option>`)
    .join("");

  const ids = ["select-engine-left", "select-engine-right"];
  for (const id of ids) {
    const el = document.getElementById(id);
    if (!el) continue;
    el.innerHTML = optionsHtml;
    const side = id.endsWith("left") ? "left" : "right";
    if (list.includes(state.engines[side])) {
      el.value = state.engines[side];
    } else {
      state.engines[side] = list[0];
      el.value = list[0];
    }
    const labelEl = document.getElementById(`pane-${side}-engine-label`);
    if (labelEl) {
      labelEl.textContent = ENGINE_LABELS[state.engines[side]] || state.engines[side];
    }
  }
  syncSameEngineNote();
}

function setMode(mode) {
  state.mode = mode;
  const isReplay = mode === "replay";
  if (!isReplay) {
    state.liveConfigDirty = true;
    const statusEl = document.getElementById("live-status");
    if (statusEl) statusEl.textContent = "Ready — click Run Live Simulation or press Play.";
  }
  document.getElementById("replay-controls").hidden = !isReplay;
  document.getElementById("live-controls").hidden = isReplay;
  document.getElementById("btn-mode-replay").classList.toggle("active", isReplay);
  document.getElementById("btn-mode-live").classList.toggle("active", !isReplay);
  document.getElementById("btn-mode-replay").setAttribute("aria-pressed", String(isReplay));
  document.getElementById("btn-mode-live").setAttribute("aria-pressed", String(!isReplay));
  saveSettings();
  syncTimelineGuard();
  if (!state.restoringSettings) {
    if (isReplay && state.hasLoadedLiveRun) {
      const url = document.getElementById("select-replay-file")?.value;
      if (url) {
        loadReplayDataset(url).catch((err) => {
          showGlobalAlert(`Could not reload replay (${err.message || "network error"}).`, {
            retryFn: () => loadReplayDataset(url).catch(() => {}),
          });
        });
      }
    } else if (state.runs.left) {
      renderFrame();
    }
  }
}

function setupSidebarTabs() {
  const tablist = document.querySelector(".sidebar-tablist");
  const tabs = [...tablist.querySelectorAll('[role="tab"]')];
  const panels = [...document.querySelectorAll(".tab-panel")];

  function selectTab(tab) {
    state.activeTabId = tab.id;
    for (const t of tabs) {
      const active = t === tab;
      t.setAttribute("aria-selected", String(active));
      t.tabIndex = active ? 0 : -1;
    }
    for (const p of panels) {
      p.hidden = p.id !== tab.dataset.panel;
    }
    tab.scrollIntoView({ block: "nearest", inline: "nearest" });
    saveSettings();
  }

  tablist.addEventListener("click", (e) => {
    const tab = e.target.closest('[role="tab"]');
    if (tab) selectTab(tab);
  });

  tablist.addEventListener("keydown", (e) => {
    const current = tabs.indexOf(document.activeElement);
    if (current < 0) return;
    let next = current;
    if (e.key === "ArrowRight") next = (current + 1) % tabs.length;
    else if (e.key === "ArrowLeft") next = (current - 1 + tabs.length) % tabs.length;
    else if (e.key === "Home") next = 0;
    else if (e.key === "End") next = tabs.length - 1;
    else return;
    e.preventDefault();
    e.stopPropagation();
    tabs[next].focus();
    selectTab(tabs[next]);
  });
}

function setupToggletips() {
  // Fallback popover="hint" -> "auto" in browsers without hint support (tooltip guidance)
  const probe = document.createElement("div");
  probe.popover = "hint";
  if (probe.popover !== "hint") {
    document.addEventListener(
      "beforetoggle",
      (e) => {
        const target = e.target;
        const isToggletip =
          target.getAttribute("popover") === "hint" &&
          document.querySelector(`[popovertarget="${CSS.escape(target.id)}"]`);
        if (e.newState === "open" && isToggletip) {
          target.popover = "auto";
        }
      },
      true
    );
  }

  // Keep aria-expanded synced and position fallback popovers when CSS Anchor Positioning is missing
  const supportsAnchorPos = typeof CSS !== "undefined" && CSS.supports && CSS.supports("position-area", "block-end");
  document.addEventListener(
    "toggle",
    (e) => {
      const popover = e.target;
      if (!popover.id) return;
      const open = e.newState === "open";
      const triggers = document.querySelectorAll(
        `[popovertarget="${CSS.escape(popover.id)}"]`
      );
      for (const trigger of triggers) {
        trigger.setAttribute("aria-expanded", String(open));
      }
      if (!supportsAnchorPos && popover.classList.contains("toggletip-popover")) {
        if (open && triggers.length > 0) {
          const rect = triggers[0].getBoundingClientRect();
          popover.style.position = "fixed";
          popover.style.margin = "0";
          popover.style.right = "auto";
          popover.style.bottom = "auto";
          const top = Math.min(window.innerHeight - 110, rect.bottom + 6);
          const left = clamp(rect.left - 180, 12, Math.max(12, window.innerWidth - 284));
          popover.style.top = `${top}px`;
          popover.style.left = `${left}px`;
        } else if (!open) {
          popover.style.top = "";
          popover.style.left = "";
        }
      }
    },
    true
  );
}

function setSplitRatio(pct) {
  const clamped = clamp(pct, 20, 80);
  state.splitPct = clamped;
  const splitEl = document.getElementById("map-split");
  const divider = document.getElementById("split-divider");
  splitEl.style.setProperty("--split-pct", `${clamped}%`);
  divider.setAttribute("aria-valuenow", String(Math.round(clamped)));
  state.panes.left?.map?.resize();
  state.panes.right?.map?.resize();
}

function setupSplitDivider() {
  const divider = document.getElementById("split-divider");
  const splitEl = document.getElementById("map-split");
  let dragging = false;

  divider.addEventListener("pointerdown", (e) => {
    dragging = true;
    divider.classList.add("dragging");
    divider.setPointerCapture(e.pointerId);
    e.preventDefault();
  });

  divider.addEventListener("pointermove", (e) => {
    if (!dragging) return;
    const rect = splitEl.getBoundingClientRect();
    if (rect.width <= 0) return;
    const pct = ((e.clientX - rect.left) / rect.width) * 100;
    setSplitRatio(pct);
  });

  const endDrag = () => {
    if (!dragging) return;
    dragging = false;
    divider.classList.remove("dragging");
    saveSettings();
  };
  divider.addEventListener("pointerup", endDrag);
  divider.addEventListener("pointercancel", endDrag);

  divider.addEventListener("keydown", (e) => {
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      setSplitRatio(state.splitPct - 2);
      saveSettings();
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      setSplitRatio(state.splitPct + 2);
      saveSettings();
    }
  });
}

function setupVisibilityPause() {
  const stage = document.getElementById("map-stage");
  const setPaused = (skipped) => {
    state.pausedByVisibility = skipped || document.hidden;
    if (state.pausedByVisibility) {
      stopLoop();
    } else if (state.playing) {
      startLoop();
    }
  };
  document.addEventListener("visibilitychange", () => setPaused(document.hidden));
  if (stage && "oncontentvisibilityautostatechange" in stage) {
    stage.addEventListener("contentvisibilityautostatechange", (e) => setPaused(Boolean(e.skipped)));
  }
}

async function init() {
  setupSidebarTabs();
  setupToggletips();
  setupSplitDivider();
  setupVisibilityPause();

  const savedSettings = loadSavedSettings();
  applySavedSettings(savedSettings);

  state.panes.left = createMapPane("map-left", "left");
  state.panes.right = createMapPane("map-right", "right");
  syncViewModeUI();
  syncSameEngineNote();
  syncFollowUI();
  syncTimelineGuard();

  state.legendOpen = false;
  document.getElementById("map-legend-body").hidden = true;
  document.getElementById("btn-toggle-legend").setAttribute("aria-expanded", "false");

  const syncMobileDrawerInert = (collapsed) => {
    const stageEl = document.getElementById("map-stage");
    const topbarEl = document.querySelector(".topbar");
    const isMobile = window.matchMedia("(max-width: 980px)").matches;
    const inertState = isMobile && !collapsed;
    if (stageEl) stageEl.inert = inertState;
    if (topbarEl) topbarEl.inert = inertState;
  };
  syncMobileDrawerInert(state.sidebarCollapsed);

  const toggleSidebar = (forceCollapsed = null) => {
    const ws = document.getElementById("workspace");
    const collapsed = forceCollapsed === null ? ws.classList.toggle("sidebar-collapsed") : (ws.classList.toggle("sidebar-collapsed", forceCollapsed), forceCollapsed);
    state.sidebarCollapsed = collapsed;
    document.getElementById("btn-toggle-sidebar").setAttribute("aria-expanded", String(!collapsed));
    syncMobileDrawerInert(collapsed);
    if (window.matchMedia("(max-width: 980px)").matches) {
      if (!collapsed) {
        document.getElementById("btn-close-sidebar")?.focus();
      } else {
        document.getElementById("btn-toggle-sidebar")?.focus();
      }
    }
    saveSettings();
    setTimeout(() => {
      state.panes.left?.map?.resize();
      state.panes.right?.map?.resize();
    }, 30);
  };

  window.addEventListener("resize", () => syncMobileDrawerInert(state.sidebarCollapsed));

  // Topbar sidebar toggle & mobile backdrop/close
  document.getElementById("btn-toggle-sidebar").addEventListener("click", () => toggleSidebar());
  document.getElementById("btn-close-sidebar")?.addEventListener("click", () => toggleSidebar(true));
  document.getElementById("sidebar-backdrop").addEventListener("click", () => toggleSidebar(true));

  // Global alert dismiss, retry & secondary action
  document.getElementById("btn-alert-dismiss").addEventListener("click", hideGlobalAlert);
  document.getElementById("btn-alert-retry").addEventListener("click", () => {
    const fn = state.lastAlertRetryFn;
    hideGlobalAlert();
    if (fn) fn();
  });
  document.getElementById("btn-alert-secondary")?.addEventListener("click", () => {
    const fn = state.lastAlertSecondaryFn;
    hideGlobalAlert();
    if (fn) fn();
  });

  // Map overlay retry buttons
  for (const sideKey of ["left", "right"]) {
    document.getElementById(`btn-map-retry-${sideKey}`).addEventListener("click", () => {
      const existing = state.panes[sideKey];
      if (existing?.map) {
        setMapOverlay(sideKey, "loading", "Retrying Delhi NCR map…");
        existing.ready = false;
        existing.map.once("style.load", () => setupMapStyleLayers(existing));
        existing.map.setStyle(MAP_STYLES[getEffectiveTheme()], { diff: false });
      } else {
        state.panes[sideKey] = createMapPane(`map-${sideKey}`, sideKey);
      }
    });
  }

  // View mode (Split / Single) & mobile pane switcher
  document.getElementById("btn-view-split").addEventListener("click", () => {
    state.viewMode = "split";
    syncViewModeUI();
    renderFrame();
    saveSettings();
  });
  document.getElementById("btn-view-single").addEventListener("click", () => {
    state.viewMode = "single";
    syncViewModeUI();
    renderFrame();
    saveSettings();
  });
  document.getElementById("btn-single-pane-left").addEventListener("click", () => {
    state.singlePane = "left";
    syncViewModeUI();
    renderFrame();
    saveSettings();
  });
  document.getElementById("btn-single-pane-right").addEventListener("click", () => {
    state.singlePane = "right";
    syncViewModeUI();
    renderFrame();
    saveSettings();
  });
  document.getElementById("btn-mobile-pane-left").addEventListener("click", () => {
    state.mobilePane = "left";
    state.singlePane = "left";
    syncViewModeUI();
    renderFrame();
    saveSettings();
  });
  document.getElementById("btn-mobile-pane-right").addEventListener("click", () => {
    state.mobilePane = "right";
    state.singlePane = "right";
    syncViewModeUI();
    renderFrame();
    saveSettings();
  });

  // Help & shortcuts dialog
  const helpDialog = document.getElementById("help-dialog");
  document.getElementById("btn-help").addEventListener("click", () => {
    if (helpDialog.open) helpDialog.close();
    else helpDialog.showModal();
  });
  document.getElementById("btn-help-close").addEventListener("click", () => helpDialog.close());
  helpDialog.addEventListener("click", (e) => {
    if (e.target === helpDialog) helpDialog.close();
  });

  // Stage legend toggle
  document.getElementById("btn-toggle-legend").addEventListener("click", (e) => {
    state.legendOpen = !state.legendOpen;
    document.getElementById("map-legend-body").hidden = !state.legendOpen;
    e.currentTarget.setAttribute("aria-expanded", String(state.legendOpen));
  });

  // Theme toggle
  document.getElementById("btn-theme-toggle").addEventListener("click", () => {
    const next = getEffectiveTheme() === "dark" ? "light" : "dark";
    applyTheme(next, { persist: true });
  });
  window.addEventListener("storage", (e) => {
    if (e.key === "color-scheme" && (e.newValue === "light" || e.newValue === "dark")) {
      applyTheme(e.newValue, { persist: false });
    }
  });

  // Sync maps toggle
  document.getElementById("chk-sync-maps").addEventListener("change", (e) => {
    state.syncMaps = Boolean(e.target.checked);
    syncViewModeUI();
    saveSettings();
  });

  // Playback controls (never auto-start; Play auto-applies Live Run settings when needed)
  const triggerPlayPause = () => {
    if (state.liveRunning) return;
    if (!state.playing && state.mode === "live" && state.liveConfigDirty) {
      saveSettings();
      state.pendingLiveAction = "play";
      enqueueLiveRuns(["left", "right"]);
      return;
    }
    if (state.simTimeMin >= state.durationMin) {
      state.simTimeMin = 0;
      state.debriefDismissed = false;
    }
    state.playing = !state.playing;
    if (state.playing) {
      const alertEl = document.getElementById("global-alert");
      if (alertEl && !alertEl.hidden && alertEl.classList.contains("is-info")) {
        hideGlobalAlert();
      }
      renderFrame();
      startLoop();
      announceStatus(state.speed === 0 ? "Playback started at 0x speed (paused)." : "Simulation playing.");
    } else {
      stopLoop();
      updatePlaybackStatusUI();
      announceStatus("Simulation paused.");
    }
  };
  document.getElementById("btn-play-pause").addEventListener("click", triggerPlayPause);
  document.getElementById("btn-cancel-live").addEventListener("click", cancelLiveRun);

  const stepByMinutes = (deltaMin) => {
    if (state.liveRunning) return;
    if (state.mode === "live" && state.liveConfigDirty && !state.hasLoadedLiveRun) {
      if (deltaMin > 0) {
        saveSettings();
        state.pendingLiveAction = "step";
        enqueueLiveRuns(["left", "right"]);
      } else {
        showGlobalAlert("Run Live Simulation first before stepping backward.", { tone: "info" });
      }
      return;
    }
    if (deltaMin > 0 && state.mode === "live" && state.liveConfigDirty) {
      saveSettings();
      state.pendingLiveAction = "step";
      enqueueLiveRuns(["left", "right"]);
      return;
    }
    stopLoop();
    state.playing = false;
    state.simTimeMin = clamp(state.simTimeMin + deltaMin, 0, state.durationMin);
    if (state.simTimeMin < state.durationMin) state.debriefDismissed = false;
    renderFrame();
  };
  document.getElementById("btn-step-back").addEventListener("click", () => stepByMinutes(-1));
  document.getElementById("btn-step-fwd").addEventListener("click", () => stepByMinutes(1));

  const restartSimulation = ({ silent = false } = {}) => {
    if (state.liveRunning) return;
    const prevTime = state.simTimeMin;
    stopLoop();
    state.playing = false;
    state.simTimeMin = 0;
    state.debriefDismissed = false;
    renderFrame();
    if (!silent && prevTime > 0) {
      showGlobalAlert(`Simulation restarted from ${prevTime.toFixed(1)} min.`, {
        tone: "info",
        secondaryLabel: "Undo",
        secondaryFn: () => {
          state.simTimeMin = prevTime;
          renderFrame();
        },
      });
    } else {
      if (silent) hideGlobalAlert();
      announceStatus("Simulation restarted.");
    }
  };
  document.getElementById("btn-restart").addEventListener("click", () => restartSimulation());

  // Debrief banner actions
  document.getElementById("btn-debrief-metrics").addEventListener("click", () => {
    if (state.sidebarCollapsed) toggleSidebar(false);
    document.getElementById("tab-metrics").click();
  });
  document.getElementById("btn-export-metrics")?.addEventListener("click", exportMetricsCsv);
  document.getElementById("btn-debrief-export")?.addEventListener("click", exportMetricsCsv);
  document.getElementById("btn-debrief-replay").addEventListener("click", () => {
    restartSimulation({ silent: true });
    triggerPlayPause();
  });
  document.getElementById("btn-debrief-dismiss").addEventListener("click", () => {
    state.debriefDismissed = true;
    document.getElementById("debrief-banner").hidden = true;
  });

  const speedSlider = document.getElementById("speed-slider");
  speedSlider.addEventListener("input", (e) => {
    syncSpeedUI(Number(e.target.value));
    saveSettings();
  });

  const scrubberEl = document.getElementById("timeline-scrubber");
  let wasPlayingBeforeScrub = false;
  const beginScrub = () => {
    if (state.playing) {
      wasPlayingBeforeScrub = true;
      stopLoop();
    }
  };
  const endScrub = () => {
    if (wasPlayingBeforeScrub) {
      wasPlayingBeforeScrub = false;
      if (state.playing && state.simTimeMin < state.durationMin) {
        startLoop();
      }
    }
  };
  scrubberEl.addEventListener("pointerdown", beginScrub);
  scrubberEl.addEventListener("touchstart", beginScrub, { passive: true });
  scrubberEl.addEventListener("pointerup", endScrub);
  scrubberEl.addEventListener("change", endScrub);
  scrubberEl.addEventListener("input", (e) => {
    state.simTimeMin = Number(e.target.value);
    if (state.simTimeMin < state.durationMin) state.debriefDismissed = false;
    renderFrame();
  });

  // Mode & dataset controls
  document.getElementById("btn-mode-replay").addEventListener("click", () => setMode("replay"));
  document.getElementById("btn-mode-live").addEventListener("click", () => setMode("live"));

  const markLiveDirty = () => {
    state.liveConfigDirty = true;
    syncTimelineGuard();
    const statusEl = document.getElementById("live-status");
    if (statusEl) statusEl.textContent = "Settings updated — click Run Live Simulation or press Play.";
    saveSettings();
  };

  const loadSelectedReplay = () => {
    const url = document.getElementById("select-replay-file").value;
    saveSettings();
    loadReplayDataset(url).catch((err) => {
      showGlobalAlert(`Could not load replay (${err.message || "network error"}).`, { retryFn: loadSelectedReplay });
    });
  };

  document.getElementById("select-replay-file").addEventListener("change", loadSelectedReplay);
  document.getElementById("btn-run-live").addEventListener("click", () => {
    saveSettings();
    state.pendingLiveAction = "play";
    enqueueLiveRuns(["left", "right"]);
  });
  document.getElementById("live-scenario").addEventListener("change", (e) => {
    document.getElementById("live-surge-zone-wrap").hidden = e.target.value !== "local_surge";
    markLiveDirty();
  });
  document.getElementById("live-surge-zone").addEventListener("change", (e) => {
    state.savedSurgeZone = e.target.value;
    markLiveDirty();
  });
  document.getElementById("live-start-hour").addEventListener("change", markLiveDirty);
  const seedInput = document.getElementById("live-seed");
  seedInput.addEventListener("input", markLiveDirty);
  seedInput.addEventListener("change", markLiveDirty);
  seedInput.addEventListener("blur", () => {
    const raw = Number(seedInput.value);
    const normalized = Number.isFinite(raw) ? Math.round(clamp(raw, 0, 999999)) : 2000;
    if (String(normalized) !== seedInput.value) {
      seedInput.value = String(normalized);
      markLiveDirty();
    }
  });

  document.getElementById("btn-load-replays").addEventListener("click", loadSelectedReplay);

  const onFleetSizeInput = (e) => {
    const val = clamp(Number(e.target.value) || 1, 1, 20);
    state.configuredFleetSize = val;
    state.hasSavedFleetSize = true;
    state.fleetDirty = true;
    state.liveConfigDirty = true;
    syncTimelineGuard();
    document.getElementById("live-fleet-size-label").textContent = String(val);
    const statusEl = document.getElementById("live-status");
    if (statusEl) statusEl.textContent = "Settings updated — click Run Live Simulation or press Play.";
    if (state.isolatedUnitId !== null && state.isolatedUnitId >= val) {
      state.isolatedUnitId = null;
      state.followIsolatedUnit = false;
      syncFollowUI();
    }
    saveSettings();
    renderFrame();
  };
  document.getElementById("live-fleet-size").addEventListener("input", onFleetSizeInput);
  document.getElementById("live-fleet-size").addEventListener("change", (e) => {
    const val = clamp(Number(e.target.value) || 1, 1, 20);
    e.target.value = String(val);
    onFleetSizeInput(e);
  });

  const bindEngineSelect = (side, sidebarId) => {
    const sidebarEl = document.getElementById(sidebarId);
    const labelEl = document.getElementById(`pane-${side}-engine-label`);
    sidebarEl.addEventListener("change", (e) => {
      const val = e.target.value;
      state.engines[side] = val;
      if (state.mode === "replay") {
        if (labelEl) labelEl.textContent = ENGINE_LABELS[val] || val;
      } else {
        markLiveDirty();
      }
      syncSameEngineNote();
      saveSettings();
      if (state.mode === "replay") {
        loadSelectedReplay();
      }
    });
  };
  bindEngineSelect("left", "select-engine-left");
  bindEngineSelect("right", "select-engine-right");

  // Layer toggles & Solo "Only" buttons
  for (const input of document.querySelectorAll(".layer-toggle")) {
    input.addEventListener("change", (e) => {
      const key = e.target.dataset.layer;
      state.soloLayer = null;
      state.layersBeforeSolo = null;
      state.layers[key] = Boolean(e.target.checked);
      syncLayerSwitchesUI();
      saveSettings();
    });
  }
  for (const btn of document.querySelectorAll(".only-btn")) {
    btn.addEventListener("click", (e) => {
      const targetLayer = e.currentTarget.dataset.onlyLayer;
      if (state.soloLayer === targetLayer && state.layersBeforeSolo) {
        state.layers = { ...state.layersBeforeSolo };
        state.soloLayer = null;
        state.layersBeforeSolo = null;
      } else {
        if (!state.soloLayer) {
          state.layersBeforeSolo = { ...state.layers };
        }
        state.soloLayer = targetLayer;
        for (const key of Object.keys(state.layers)) {
          state.layers[key] = key === targetLayer;
        }
      }
      syncLayerSwitchesUI();
      saveSettings();
    });
  }
  document.getElementById("btn-layers-show-all").addEventListener("click", () => {
    state.soloLayer = null;
    state.layersBeforeSolo = null;
    for (const key of Object.keys(state.layers)) {
      state.layers[key] = true;
    }
    syncLayerSwitchesUI();
    saveSettings();
  });

  document.getElementById("hospital-lookup")?.addEventListener("change", (e) => {
    const val = e.target.value;
    if (!val) return;
    const [lonStr, latStr, zoneStr] = val.split(",");
    const lon = Number(lonStr);
    const lat = Number(latStr);
    const name = e.target.selectedOptions[0]?.textContent || "Hospital";
    if (Number.isFinite(lon) && Number.isFinite(lat)) {
      if (!state.layers.hospitals) {
        state.layers.hospitals = true;
        syncLayerSwitchesUI();
      }
      const targetKey = state.viewMode === "single" ? state.singlePane : "left";
      const panesToFly = state.viewMode === "split" && state.syncMaps ? [state.panes.left] : [state.panes[targetKey]];
      for (const pane of panesToFly) {
        if (pane?.ready) {
          pane.map.flyTo({ center: [lon, lat], zoom: Math.max(pane.map.getZoom(), 13.0), duration: getMotionDuration(450) });
        }
      }
      announceStatus(`Centered map on ${name}${zoneStr ? ` in Zone Z${zoneStr}` : ""}.`);
    }
  });

  // Fleet filter & isolation
  document.querySelectorAll("[data-fleet-filter]").forEach((chip) => {
    chip.addEventListener("click", (e) => {
      document.querySelectorAll("[data-fleet-filter]").forEach((c) => {
        c.classList.remove("active");
        c.setAttribute("aria-pressed", "false");
      });
      e.currentTarget.classList.add("active");
      e.currentTarget.setAttribute("aria-pressed", "true");
      state.fleetFilter = e.currentTarget.dataset.fleetFilter;
      saveSettings();
      renderFrame();
    });
  });

  document.getElementById("fleet-pane-source").addEventListener("change", (e) => {
    state.fleetSourcePane = e.target.value;
    saveSettings();
    renderFrame();
  });

  document.getElementById("fleet-list").addEventListener("click", (e) => {
    const btn = e.target.closest("[data-unit-id]");
    if (!btn) return;
    toggleIsolateUnit(Number(btn.dataset.unitId));
  });

  const clearIsolation = () => {
    state.isolatedUnitId = null;
    state.followIsolatedUnit = false;
    syncFollowUI();
    renderFrame();
    announceStatus("Exited unit isolation.");
  };
  document.getElementById("btn-clear-isolation").addEventListener("click", clearIsolation);
  document.getElementById("btn-banner-exit").addEventListener("click", clearIsolation);
  document.getElementById("btn-banner-inspect").addEventListener("click", () => {
    if (state.sidebarCollapsed) toggleSidebar(false);
    document.getElementById("tab-fleet").click();
  });

  document.getElementById("chk-follow-unit").addEventListener("change", (e) => {
    state.followIsolatedUnit = Boolean(e.target.checked);
    syncFollowUI();
    renderFrame();
  });
  document.getElementById("btn-banner-follow").addEventListener("click", () => {
    state.followIsolatedUnit = !state.followIsolatedUnit;
    syncFollowUI();
    renderFrame();
  });

  // Bottom Emergencies bar (accessible tablist + keyboard navigation)
  const bottomTablist = document.querySelector(".emergencies-tabs");
  const bottomTabs = [...bottomTablist.querySelectorAll('[role="tab"]')];
  const selectBottomTab = (tab) => {
    const isEmerg = tab.id === "btn-bottom-emergencies";
    const isLog = tab.id === "btn-bottom-log";
    const isCharts = tab.id === "btn-bottom-charts";
    state.bottomTab = isCharts ? "charts" : isLog ? "log" : "emergencies";
    for (const t of bottomTabs) {
      const active = t === tab;
      t.classList.toggle("active", active);
      t.setAttribute("aria-selected", String(active));
      t.tabIndex = active ? 0 : -1;
    }
    document.getElementById("emergencies-list").hidden = !isEmerg;
    document.getElementById("event-feed").hidden = !isLog;
    document.getElementById("charts-panel").hidden = !isCharts;
    document.getElementById("emergencies-bar")?.classList.toggle("is-charts", isCharts);
    saveSettings();
    if (isCharts) {
      state.lastChartsSignature = "";
      renderFrame();
    }
    setTimeout(() => {
      state.panes.left?.map?.resize();
      state.panes.right?.map?.resize();
    }, 30);
  };

  document.getElementById("charts-panel")?.addEventListener("click", (e) => {
    const wrap = e.target.closest('[data-scrub-chart="true"]');
    if (!wrap) return;
    const scrubber = document.getElementById("timeline-scrubber");
    if (scrubber && scrubber.disabled) return;
    const rect = wrap.getBoundingClientRect();
    if (rect.width <= 0) return;
    const relX = ((e.clientX - rect.left) / rect.width) * 360;
    const leftPad = wrap.id === "chart-queue-util" ? 28 : 34;
    const rightPad = wrap.id === "chart-queue-util" ? 28 : 10;
    const plotW = 360 - leftPad - rightPad;
    const frac = clamp((relX - leftPad) / plotW, 0, 1);
    stopLoop();
    state.playing = false;
    state.simTimeMin = frac * (state.durationMin || 270);
    if (state.simTimeMin < state.durationMin) state.debriefDismissed = false;
    renderFrame();
  });
  bottomTablist.addEventListener("click", (e) => {
    const tab = e.target.closest('[role="tab"]');
    if (tab) selectBottomTab(tab);
  });
  bottomTablist.addEventListener("keydown", (e) => {
    const current = bottomTabs.indexOf(document.activeElement);
    if (current < 0) return;
    let next = current;
    if (e.key === "ArrowRight") next = (current + 1) % bottomTabs.length;
    else if (e.key === "ArrowLeft") next = (current - 1 + bottomTabs.length) % bottomTabs.length;
    else if (e.key === "Home") next = 0;
    else if (e.key === "End") next = bottomTabs.length - 1;
    else return;
    e.preventDefault();
    e.stopPropagation();
    bottomTabs[next].focus();
    selectBottomTab(bottomTabs[next]);
  });

  document.getElementById("emergencies-pane-select").addEventListener("change", (e) => {
    state.bottomPane = e.target.value;
    saveSettings();
    renderFrame();
  });
  document.getElementById("btn-toggle-emergencies").addEventListener("click", (e) => {
    const bar = document.getElementById("emergencies-bar");
    const collapsed = bar.classList.toggle("collapsed");
    state.emergenciesCollapsed = collapsed;
    e.currentTarget.textContent = collapsed ? "Expand" : "Collapse";
    e.currentTarget.setAttribute("aria-expanded", String(!collapsed));
    saveSettings();
    setTimeout(() => {
      state.panes.left?.map?.resize();
      state.panes.right?.map?.resize();
    }, 30);
  });

  document.getElementById("emergencies-list").addEventListener("click", (e) => {
    const card = e.target.closest("[data-call-id]");
    if (!card) return;
    const callId = Number(card.dataset.callId);
    if (state.selectedCallId === callId) {
      state.selectedCallId = null;
      renderFrame();
      announceStatus(`Cleared selection for Emergency #${callId}.`);
      return;
    }
    const lon = Number(card.dataset.lon);
    const lat = Number(card.dataset.lat);
    state.selectedCallId = callId;
    const cardPane = card.dataset.pane || (state.viewMode === "single" ? state.singlePane : state.bottomPane === "right" ? "right" : "left");
    const panesToFly = state.viewMode === "split" && state.syncMaps ? [state.panes.left] : [state.panes[cardPane]];
    for (const pane of panesToFly) {
      if (pane?.ready) {
        pane.map.flyTo({ center: [lon, lat], zoom: Math.max(pane.map.getZoom(), 12.2), duration: getMotionDuration(450) });
      }
    }
    renderFrame();
    announceStatus(`Centered map on Emergency #${callId}.`);
  });

  // Per-pane / synchronized floating map toolbars
  document.querySelectorAll("[data-zoom-action]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const action = btn.dataset.zoomAction;
      const paneKey = btn.dataset.pane || "left";
      const targets = state.syncMaps && state.viewMode !== "single"
        ? [state.panes.left]
        : [state.panes[paneKey]];

      for (const pane of targets) {
        if (!pane?.map) continue;
        if (action === "in") {
          pane.map.zoomIn({ duration: getMotionDuration(200) });
        } else if (action === "out") {
          pane.map.zoomOut({ duration: getMotionDuration(200) });
        } else if (action === "reset") {
          const bounds = (state.runs[pane.sideKey] || state.runs.left)?.meta?.bounds;
          if (!bounds) continue;
          const [w, s, e, n] = bounds;
          pane.map.fitBounds([[w, s], [e, n]], { padding: 36, duration: getMotionDuration(350) });
        }
      }
    });
  });

  // Global keyboard shortcuts
  const SPEED_SHORTCUT_STEPS = [0, 1, 5, 15, 30, 60, 120, 240, 500, 1000];
  document.addEventListener("keydown", (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    if (helpDialog.open) {
      if (e.key === "Escape" || e.key === "?") {
        e.preventDefault();
        helpDialog.close();
      }
      return;
    }
    if (e.key === "Escape") {
      if (document.querySelector("[popover]:popover-open")) {
        return;
      }
      if (window.matchMedia("(max-width: 980px)").matches && !state.sidebarCollapsed) {
        toggleSidebar(true);
        return;
      }
    }
    const tag = document.activeElement?.tagName;
    if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA" || document.activeElement?.isContentEditable) {
      return;
    }
    if (e.key === " " || e.code === "Space") {
      if (document.activeElement?.tagName === "BUTTON") return;
      e.preventDefault();
      triggerPlayPause();
    } else if (e.key === "ArrowRight" || e.key === "]") {
      if (document.activeElement?.id === "split-divider" || document.activeElement?.getAttribute("role") === "tab") return;
      e.preventDefault();
      stepByMinutes(1);
    } else if (e.key === "ArrowLeft" || e.key === "[") {
      if (document.activeElement?.id === "split-divider" || document.activeElement?.getAttribute("role") === "tab") return;
      e.preventDefault();
      stepByMinutes(-1);
    } else if (e.key === "+" || e.key === "=") {
      e.preventDefault();
      const next = SPEED_SHORTCUT_STEPS.find((s) => s > state.speed);
      syncSpeedUI(next ?? 1000);
      saveSettings();
    } else if (e.key === "-" || e.key === "_") {
      e.preventDefault();
      const prev = [...SPEED_SHORTCUT_STEPS].reverse().find((s) => s < state.speed);
      syncSpeedUI(prev ?? 0);
      saveSettings();
    } else if (e.key === "r" || e.key === "R") {
      e.preventDefault();
      restartSimulation();
    } else if (e.key === "v" || e.key === "V") {
      e.preventDefault();
      state.viewMode = state.viewMode === "split" ? "single" : "split";
      syncViewModeUI();
      renderFrame();
      saveSettings();
    } else if (e.key === "s" || e.key === "S") {
      if (state.viewMode === "split") {
        e.preventDefault();
        state.syncMaps = !state.syncMaps;
        document.getElementById("chk-sync-maps").checked = state.syncMaps;
        syncViewModeUI();
        saveSettings();
      }
    } else if (e.key === "1" || e.key === "2" || e.key === "3" || e.key === "4") {
      e.preventDefault();
      const tabIds = ["tab-controls", "tab-layers", "tab-fleet", "tab-metrics"];
      if (state.sidebarCollapsed) toggleSidebar(false);
      document.getElementById(tabIds[Number(e.key) - 1])?.click();
    } else if (e.key === "?") {
      e.preventDefault();
      if (helpDialog.open) helpDialog.close();
      else helpDialog.showModal();
    } else if (e.key === "Escape") {
      let changed = false;
      if (state.isolatedUnitId !== null) {
        state.isolatedUnitId = null;
        state.followIsolatedUnit = false;
        syncFollowUI();
        changed = true;
      }
      if (state.selectedCallId !== null) {
        state.selectedCallId = null;
        changed = true;
      }
      if (changed) {
        renderFrame();
        announceStatus("Cleared selection.");
      }
    }
  });

  // Discover replays and available engines from backend if available
  const fetchServerMeta = async () => {
    const offlineNote = document.getElementById("live-offline-note");
    const liveFieldset = document.getElementById("live-setup-fieldset");
    if (location.protocol === "file:") {
      state.serverAvailable = false;
      populateEngineSelects(["nearest_free"]);
      syncSameEngineNote();
      if (offlineNote) offlineNote.hidden = false;
      if (liveFieldset) liveFieldset.disabled = true;
      updatePlaybackStatusUI();
      return;
    }
    try {
      const metaRes = await fetch("/api/meta");
      if (metaRes.ok) {
        const meta = await metaRes.json();
        state.serverAvailable = true;
        if (offlineNote) offlineNote.hidden = true;
        if (liveFieldset) liveFieldset.disabled = false;
        populateEngineSelects(meta.policies);
        syncSameEngineNote();
        if (meta.replays?.length) {
          const sel = document.getElementById("select-replay-file");
          const opts = meta.replays.map((f) => `<option value="replays/${f}">${formatReplayLabel(f)}</option>`).join("");
          sel.innerHTML = opts;
          if (savedSettings.replayFile && [...sel.options].some((o) => o.value === savedSettings.replayFile)) {
            sel.value = savedSettings.replayFile;
          }
        }
      } else {
        throw new Error(`HTTP ${metaRes.status}`);
      }
    } catch (_) {
      state.serverAvailable = false;
      if (offlineNote) offlineNote.hidden = false;
      if (liveFieldset) liveFieldset.disabled = true;
      populateEngineSelects(["nearest_free"]);
      syncSameEngineNote();
    }
    updatePlaybackStatusUI();
  };
  document.getElementById("btn-retry-meta")?.addEventListener("click", fetchServerMeta);
  document.getElementById("btn-offline-replay")?.addEventListener("click", () => setMode("replay"));
  await fetchServerMeta();

  const defaultReplay = document.getElementById("select-replay-file").value || "replays/delhi_ncr_seed2000.json";
  const loadInitialReplay = async () => {
    try {
      await loadReplayDataset(defaultReplay);
    } catch (err) {
      showGlobalAlert(`Could not load initial replay dataset (${err.message || "network error"}).`, {
        retryFn: loadInitialReplay,
      });
    }
  };
  await loadInitialReplay();
}

init();
