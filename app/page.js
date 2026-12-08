// app/page.js
"use client";
import { useEffect, useRef, useState } from "react";
import Link from "next/link";

// ---------------------------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------------------------
// Zone colour = how that zone's peak force compares with the pattern model's training sessions
// (z-score of the session peak): teal typical, blue slightly high, amber high, red far above.
const zoneColor = (z) => {
  if (z === null || z === undefined) return "#cbd5e1"; // sensor not recorded
  if (z < 1) return "#2dd4bf";
  if (z < 2) return "#60a5fa";
  if (z < 3) return "#fbbf24";
  return "#f87171";
};

const LEVEL_STYLE = {
  normal: { text: "text-teal-700", ring: "#14b8a6", chip: "bg-teal-50 border-teal-200 text-teal-800", label: "Typical" },
  borderline: { text: "text-amber-600", ring: "#f59e0b", chip: "bg-amber-50 border-amber-200 text-amber-800", label: "Borderline" },
  anomaly: { text: "text-red-600", ring: "#ef4444", chip: "bg-red-50 border-red-200 text-red-800", label: "Unusual" },
};

const RISK_STYLE = {
  LOW: { bg: "bg-teal-500", label: "Low risk" },
  MODERATE: { bg: "bg-amber-500", label: "Moderate risk" },
  HIGH: { bg: "bg-red-500", label: "High risk" },
};

const fmt = (v, digits = 1, unit = "") =>
  v === null || v === undefined || Number.isNaN(Number(v)) ? "—" : `${Number(v).toFixed(digits)}${unit}`;

const BOOL_FEATURES = new Set(["pt_neuropathy", "pt_pad", "pt_deformity", "pt_prior_ulcer", "pt_prior_amputation"]);
const formatDriver = (d) => {
  if (BOOL_FEATURES.has(d.feature)) return d.value ? "present" : "absent";
  if (d.feature === "pt_sex_male") return d.value ? "male" : "female";
  return `value ${d.value ?? "—"} · typical ${d.typical ?? "—"}`;
};

const ZONE_LABEL = { toe: "Great toe", met: "1st metatarsal", mid: "5th metatarsal", heel: "Heel" };

const CLINICAL_TOGGLES = [
  ["neuropathy", "Neuropathy (LOPS)"],
  ["deformity", "Foot deformity"],
  ["pad", "Peripheral artery disease"],
  ["prior_ulcer", "Previous ulcer"],
  ["prior_amputation", "Previous amputation"],
];

// gzip the JSON upload in the browser: terminal logs are verbose text and shrink 10-20x, which keeps
// long recordings under Vercel's 4.5 MB request limit. Falls back to plain JSON on old browsers.
const encodeUpload = async (payload) => {
  const json = JSON.stringify(payload);
  if (typeof CompressionStream === "undefined") return { body: json, gzipped: false };
  const stream = new Blob([json]).stream().pipeThrough(new CompressionStream("gzip"));
  return { body: await new Response(stream).blob(), gzipped: true };
};

// The three models a prediction can run. Real names/notes are fetched from the ML service (/api/models).
const DEFAULT_MODELS = [
  { id: "kmeans", name: "KMeans clustering (2 groups)", description: "Which of the 2 sensor-pattern groups the session resembles.", note: "Your Southampton model, trained in Google Colab", available: true },
  { id: "isolation_forest", name: "Isolation Forest anomaly detector", description: "Whether the session's sensor pattern is typical or unusual (0-100 anomaly index).", note: "Your Southampton model, trained in Google Colab", available: true },
  { id: "risk_classifier", name: "Ulcer risk classifier", description: "Low / moderate / high diabetic-foot-ulcer risk per foot.", note: "", available: true },
  { id: "ai_analysis", name: "AI analysis (OpenRouter LLMs)", description: "A large language model reads the session with a clinical prompt and gives its own assessment.", note: "Uses OpenRouter credit; takes 20-60 s", available: true },
];
const DEFAULT_SELECTED = ["kmeans", "isolation_forest", "risk_classifier"]; // AI is opt-in (costs credit)
const MODEL_PREF_KEY = "smartsole_models";
const ACTIVITY_OPTIONS = [
  ["sitting", "Sitting", "🪑", "Seated, feet resting"],
  ["standing", "Standing", "🧍", "Upright, not walking"],
  ["walking", "Walking", "🚶", "Normal walking"],
];
const MODEL_SHORT = { kmeans: "KMeans", isolation_forest: "Isolation Forest", risk_classifier: "Risk classifier", ai_analysis: "AI analysis" };

const readFile = (file) =>
  new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = (e) => resolve(e.target.result);
    r.onerror = reject;
    r.readAsText(file);
  });

// ---------------------------------------------------------------------------------------------
// Small components (defined at module level so they don't remount on every render)
// ---------------------------------------------------------------------------------------------
const InfoTooltip = ({ title, desc, optimal, danger }) => {
  const [isOpen, setIsOpen] = useState(false);
  return (
    <div className="relative inline-block ml-2 z-40" onMouseEnter={() => setIsOpen(true)} onMouseLeave={() => setIsOpen(false)}>
      <button
        type="button"
        aria-label={`About ${title}`}
        onClick={() => setIsOpen(!isOpen)}
        onBlur={() => setIsOpen(false)}
        className="cursor-help w-5 h-5 rounded-full bg-slate-200 border border-slate-300 text-slate-600 flex items-center justify-center text-[10px] font-black hover:bg-teal-500 hover:text-white focus:bg-teal-500 focus:text-white transition-all shadow-sm focus:outline-none"
      >
        i
      </button>
      <div className={`absolute bottom-full left-1/2 -translate-x-1/2 mb-3 w-64 p-4 bg-slate-900/95 backdrop-blur-xl text-slate-200 text-xs rounded-2xl shadow-2xl transition-all duration-300 text-left border border-slate-700 pointer-events-none ${isOpen ? "opacity-100 visible translate-y-0" : "opacity-0 invisible translate-y-2"}`}>
        <p className="font-black text-teal-400 mb-2 text-sm">{title}</p>
        <p className="mb-3 leading-relaxed text-slate-300">{desc}</p>
        {(optimal || danger) && (
          <div className="space-y-1.5 bg-slate-800/80 p-3 rounded-xl border border-slate-700/50">
            {optimal && <p><span className="text-teal-400 font-bold uppercase tracking-wider text-[10px]">Optimal:</span><br />{optimal}</p>}
            {danger && <p><span className="text-red-400 font-bold uppercase tracking-wider text-[10px]">Danger:</span><br />{danger}</p>}
          </div>
        )}
        <div className="absolute top-full left-1/2 -translate-x-1/2 border-8 border-transparent border-t-slate-900/95"></div>
      </div>
    </div>
  );
};

const FootMapZones = ({ zones, isLeft }) => {
  const renderZone = (cx, cy, r, zone) => {
    const z = zone?.z ?? null;
    return (
      <g>
        {z !== null && z >= 3 && <circle cx={cx} cy={cy} r={r * 1.5} fill="#f87171" className="opacity-50 animate-ping blur-md origin-center" />}
        <circle cx={cx} cy={cy} r={r} fill={zoneColor(z)} className="opacity-90 blur-[3px] transition-colors duration-1000" />
      </g>
    );
  };
  return (
    <svg viewBox="0 0 100 240" className={`w-full h-full max-h-72 mx-auto drop-shadow-2xl transition-transform duration-700 hover:scale-105 ${isLeft ? "scale-x-[-1]" : ""}`}>
      <path d="M30,10 C10,30 0,70 10,110 C15,140 20,180 20,200 C20,220 35,235 50,235 C65,235 80,220 80,200 C80,180 85,140 90,110 C100,70 90,30 70,10 C60,0 40,0 30,10 Z" fill="rgba(255,255,255,0.6)" stroke="rgba(255,255,255,0.9)" strokeWidth="3" />
      {renderZone(35, 40, 18, zones?.toe)}
      {renderZone(35, 88, 15, zones?.met)}
      {/* the pattern model's 4th sensor is the 5th metatarsal head (outer forefoot), else midfoot */}
      {zones?.mid?.site?.startsWith("5th") ? renderZone(68, 96, 13, zones?.mid) : renderZone(50, 145, 14, zones?.mid)}
      {renderZone(50, 200, 20, zones?.heel)}
    </svg>
  );
};

// Isolation Forest anomaly index (0-100). Above the threshold marker the session is "unusual".
const AnomalyGauge = ({ index, threshold, level }) => {
  const r = 52;
  const c = 2 * Math.PI * r;
  const pct = Math.max(0, Math.min(100, index)) / 100;
  const color = (LEVEL_STYLE[level] || LEVEL_STYLE.normal).ring;
  const a = (threshold / 100) * 2 * Math.PI;
  return (
    <div className="relative w-36 h-36 shrink-0">
      <svg viewBox="0 0 120 120" className="w-full h-full -rotate-90">
        <circle cx="60" cy="60" r={r} fill="none" stroke="rgba(148,163,184,0.25)" strokeWidth="11" />
        <circle cx="60" cy="60" r={r} fill="none" stroke={color} strokeWidth="11" strokeLinecap="round"
          strokeDasharray={c} strokeDashoffset={c * (1 - pct)} style={{ transition: "stroke-dashoffset 1.2s cubic-bezier(.16,1,.3,1)" }} />
        <line x1={60 + (r - 9) * Math.cos(a)} y1={60 + (r - 9) * Math.sin(a)} x2={60 + (r + 9) * Math.cos(a)} y2={60 + (r + 9) * Math.sin(a)}
          stroke="#0f172a" strokeWidth="3" strokeLinecap="round" />
      </svg>
      <div className="absolute inset-0 flex flex-col items-center justify-center">
        <span className="text-4xl font-black text-slate-900 leading-none">{Math.round(index)}</span>
        <span className="text-[10px] font-bold uppercase tracking-widest text-slate-500 mt-1">limit {Math.round(threshold)}</span>
      </div>
    </div>
  );
};

const ProbabilityBars = ({ probabilities }) => (
  <div className="space-y-2 w-full">
    {[["low", "Low", "bg-teal-500"], ["moderate", "Moderate", "bg-amber-500"], ["high", "High", "bg-red-500"]].map(([k, label, color]) => (
      <div key={k}>
        <div className="flex justify-between text-[11px] font-bold text-slate-600 mb-1">
          <span>{label}</span>
          <span>{Math.round((probabilities?.[k] || 0) * 100)}%</span>
        </div>
        <div className="h-2 rounded-full bg-slate-200/70 overflow-hidden">
          <div className={`h-full ${color} rounded-full`} style={{ width: `${(probabilities?.[k] || 0) * 100}%`, transition: "width 1s ease" }} />
        </div>
      </div>
    ))}
  </div>
);

const GlassBackground = () => (
  <div className="fixed inset-0 z-0 overflow-hidden pointer-events-none print:hidden">
    {/* eslint-disable-next-line @next/next/no-img-element */}
    <img src="https://images.unsplash.com/photo-1581594693702-fbdc51b2763b?q=80&w=2070&auto=format&fit=crop" alt="" className="absolute inset-0 w-full h-full object-cover opacity-[0.35] mix-blend-luminosity" />
    <div className="absolute inset-0 bg-gradient-to-br from-teal-50/90 via-slate-50/90 to-blue-50/90 backdrop-blur-[40px]"></div>
    <div className="absolute top-[-10%] left-[-10%] w-[50vw] h-[50vw] rounded-full bg-teal-400/30 blur-[120px] animate-blob"></div>
    <div className="absolute bottom-[-10%] right-[-10%] w-[40vw] h-[40vw] rounded-full bg-blue-500/20 blur-[120px] animate-blob animation-delay-2000"></div>
  </div>
);

const MadeInPecBadge = ({ className = "mb-6" }) => (
  <div className={`glass-card px-5 py-2.5 rounded-full inline-flex items-center gap-3 shadow-sm border border-white/80 animate-fade-in ${className}`}>
    <span className="w-7 h-7 bg-teal-600 text-white rounded-full flex items-center justify-center font-black text-[10px] shadow-sm">PEC</span>
    <span className="text-xs font-black text-slate-800 tracking-widest uppercase">Made In PEC</span>
  </div>
);

const AnimatedHeroVisual = () => (
  <div className="relative w-full h-[500px] hidden lg:flex items-center justify-center animate-fade-in delay-200">
    <div className="absolute w-72 h-72 bg-teal-400/30 rounded-full blur-[80px] animate-pulse"></div>
    <div className="glass-card p-5 rounded-3xl absolute top-10 right-12 z-20 animate-[float_4s_ease-in-out_infinite] shadow-xl border border-white">
      <p className="text-[10px] text-slate-500 font-bold uppercase tracking-widest mb-2 flex items-center gap-2">
        <span className="w-2 h-2 rounded-full bg-teal-500 animate-ping"></span> Live Telemetry
      </p>
      <div className="flex gap-2 items-end h-12">
        <div className="w-2 h-6 bg-teal-400 rounded-full animate-[pulse_1s_infinite]"></div>
        <div className="w-2 h-10 bg-blue-400 rounded-full animate-[pulse_1.5s_infinite]"></div>
        <div className="w-2 h-4 bg-teal-300 rounded-full animate-[pulse_1.2s_infinite]"></div>
        <div className="w-2 h-8 bg-blue-500 rounded-full animate-[pulse_0.8s_infinite]"></div>
        <div className="w-2 h-12 bg-teal-500 rounded-full animate-[pulse_1.1s_infinite]"></div>
      </div>
    </div>
    <div className="relative w-48 h-[360px] glass-card rounded-[4rem] border-2 border-white/60 flex flex-col items-center py-10 justify-between animate-[float_6s_ease-in-out_infinite] z-10 shadow-2xl">
      <div className="w-12 h-12 rounded-full border-[4px] border-teal-400 bg-white/50 shadow-[0_0_20px_#2dd4bf] animate-[pulse_2s_infinite]"></div>
      <div className="w-10 h-10 rounded-full border-[4px] border-blue-400 bg-white/50 shadow-[0_0_20px_#60a5fa] animate-[pulse_2.5s_infinite]"></div>
      <div className="w-10 h-10 rounded-full border-[4px] border-amber-400 bg-white/50 shadow-[0_0_20px_#fbbf24] animate-[pulse_3s_infinite]"></div>
      <div className="w-16 h-16 rounded-full border-[4px] border-teal-500 bg-white/50 shadow-[0_0_30px_#14b8a6] animate-[pulse_1.5s_infinite]"></div>
    </div>
    <div className="glass-card px-6 py-4 rounded-2xl shadow-xl flex items-center gap-4 absolute bottom-12 left-0 z-20 animate-[float_5s_ease-in-out_infinite] border border-white">
      <div className="w-10 h-10 bg-white rounded-full flex items-center justify-center text-xl shadow-inner">🧠</div>
      <div>
        <p className="text-[10px] uppercase tracking-widest text-slate-500 font-bold">Predictive Model</p>
        <p className="text-sm font-black text-slate-800">Pattern Model · KMeans + Isolation Forest</p>
      </div>
    </div>
  </div>
);

const UploadTile = ({ side, name, info, onFile }) => {
  const [drag, setDrag] = useState(false);
  return (
    <label
      onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
      onDragLeave={() => setDrag(false)}
      onDrop={(e) => { e.preventDefault(); setDrag(false); if (e.dataTransfer.files[0]) onFile(e.dataTransfer.files[0]); }}
      className={`glass-input border-dashed border-2 rounded-3xl p-7 text-center cursor-pointer relative group transition-all hover:bg-white/80 block ${drag ? "border-teal-500 bg-white/80" : name ? "border-teal-400" : "hover:border-teal-400"}`}
    >
      <input type="file" accept=".csv,.txt" onChange={(e) => e.target.files[0] && onFile(e.target.files[0])} className="sr-only" />
      <div className={`w-14 h-14 rounded-2xl flex items-center justify-center mx-auto mb-3 shadow-sm group-hover:scale-110 transition-transform ${name ? "bg-teal-600 text-white" : "bg-white/90 text-teal-600"}`}>
        <span className="font-black text-xl">{name ? "✓" : side}</span>
      </div>
      <p className="text-slate-800 font-bold truncate">{name || `${side === "L" ? "Left" : "Right"} Shoe Log`}</p>
      <p className="text-xs text-slate-500 font-medium mt-1">{info || "Drop CSV here or click to browse"}</p>
    </label>
  );
};

const FootCard = ({ title, data, risk, riskStarter, isLeft, forceUnit }) => {
  const s = data.sensors || {};
  const rawUnit = data.pressureUnit === "adc" ? "ADC" : data.pressureUnit;
  const tiles = [
    data.skinTemp != null && ["Skin temp", fmt(data.skinTemp, 1, "°C"), "text-orange-500", "Skin / object temperature from the IR sensor."],
    data.shoeTemp != null && ["Shoe temp", fmt(data.shoeTemp, 1, "°C"), "text-amber-600", "Temperature inside the shoe."],
    data.skinTemp == null && data.shoeTemp == null && data.temp != null && ["Temperature", fmt(data.temp, 1, "°C"), "text-orange-500", "Mean temperature."],
    data.humidity != null && ["Humidity", fmt(data.humidity, 0, "%"), "text-teal-600", "In-shoe humidity. Prolonged values above 75% soften the skin."],
    data.steps != null && ["Steps", data.steps, "text-slate-700", "Steps counted by the shoe during the recording."],
    data.acceleration != null && ["Accel.", fmt(data.acceleration, 2, " g"), "text-blue-600", "Mean acceleration magnitude."],
  ].filter(Boolean);
  return (
    <div className="lg:col-span-6 glass-card rounded-[3rem] p-7 md:p-8 flex flex-col relative shadow-xl break-inside-avoid">
      <div className="w-full flex flex-wrap gap-3 justify-between items-center mb-6 border-b border-slate-300/40 pb-4">
        <div>
          <h3 className="text-2xl font-black text-slate-900 tracking-tight">{title}</h3>
          <p className="text-xs font-semibold text-slate-500">{data.readings} readings · {Math.round(data.durationS || 0)} s recorded</p>
        </div>
        <div className="flex flex-col items-end gap-2">
          {risk && (
            <span className={`px-4 py-2 rounded-xl text-xs font-black uppercase tracking-widest shadow-sm text-white ${(RISK_STYLE[risk.riskLevel] || RISK_STYLE.LOW).bg}`}>
              {(RISK_STYLE[risk.riskLevel] || RISK_STYLE.LOW).label} · {risk.score}{riskStarter ? " · starter" : ""}
            </span>
          )}
          <div className="flex flex-wrap gap-1.5 justify-end">
            {[["FSR", s.pressure?.length], ["Temp", s.temperature], ["Humidity", s.humidity], ["Motion", s.motion]].map(([l, on]) => (
              <span key={l} className={`px-2.5 py-1 rounded-lg text-[10px] font-black uppercase tracking-wider border ${on ? "bg-white text-slate-700 border-slate-200" : "bg-slate-100/60 text-slate-400 border-transparent line-through"}`}>{l}</span>
            ))}
          </div>
        </div>
      </div>

      {data.allZero && (
        <div className="mb-5 p-4 rounded-2xl bg-red-50 border border-red-200 text-red-700 text-sm font-bold">
          Every FSR reading on this shoe is 0: no foot load was recorded. Record again while wearing the shoe and walking.
        </div>
      )}

      <div className="grid grid-cols-1 sm:grid-cols-5 lg:grid-cols-1 xl:grid-cols-5 gap-6 items-center mb-6">
        <div className="sm:col-span-2 lg:col-span-1 xl:col-span-2 h-64"><FootMapZones zones={data.zones} isLeft={isLeft} /></div>
        <div className="sm:col-span-3 lg:col-span-1 xl:col-span-3">
          <div className="flex items-center mb-2">
            <p className="text-[10px] font-bold text-slate-500 uppercase tracking-widest">Force by zone ({forceUnit})</p>
            <InfoTooltip title="Force by zone" desc={`Calibrated from the raw FSR values. Colour shows how the peak compares with the model's training sessions (standard deviations above their average). Raw values are in ${rawUnit}.`} optimal="within 1 SD (teal)" danger="3+ SD above (red)" />
          </div>
          <table className="w-full text-sm">
            <thead>
              <tr className="text-[10px] uppercase tracking-wider text-slate-500 text-left">
                <th className="py-1 font-bold">Zone</th><th className="py-1 font-bold text-right">Avg</th><th className="py-1 font-bold text-right">Peak</th><th className="py-1 font-bold text-right">Raw peak</th><th className="py-1 font-bold text-right">vs train</th>
              </tr>
            </thead>
            <tbody>
              {["toe", "met", "mid", "heel"].map((z) => {
                const zone = data.zones?.[z];
                return (
                  <tr key={z} className="border-t border-slate-200/60">
                    <td className="py-1.5 font-bold text-slate-800 capitalize">
                      <span className="inline-block w-2.5 h-2.5 rounded-full mr-2 align-middle" style={{ background: zoneColor(zone?.z ?? null) }} />
                      {zone?.site || ZONE_LABEL[z]}
                    </td>
                    <td className="py-1.5 text-right font-semibold text-slate-700">{fmt(zone?.average)}</td>
                    <td className="py-1.5 text-right font-black text-slate-900">{fmt(zone?.peak)}</td>
                    <td className="py-1.5 text-right text-slate-500">{fmt(data.raw?.[z]?.peak, 0)}</td>
                    <td className="py-1.5 text-right font-bold text-slate-700">{zone?.z == null ? "—" : `${zone.z > 0 ? "+" : ""}${zone.z.toFixed(1)}σ`}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {tiles.length > 0 ? (
        <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
          {tiles.map(([label, value, color, desc]) => (
            <div key={label} className="glass-input p-4 rounded-2xl">
              <div className="flex items-center"><p className="text-[10px] font-bold text-slate-500 uppercase tracking-widest">{label}</p><InfoTooltip title={label} desc={desc} /></div>
              <p className={`text-2xl font-black ${color}`}>{value}</p>
            </div>
          ))}
        </div>
      ) : (
        <p className="text-sm text-slate-500 font-semibold glass-input rounded-2xl p-4">This shoe sent pressure (FSR) readings only — no temperature, humidity or motion sensors.</p>
      )}

      {risk && (
        <div className="glass-input p-5 rounded-2xl mt-5">
          <div className="flex items-center mb-3">
            <p className="text-[10px] font-bold text-slate-500 uppercase tracking-widest">Ulcer risk estimate · {riskStarter ? "starter model (simulated data)" : "your trained model"}</p>
            <InfoTooltip title="Ulcer risk estimate" desc="Low / moderate / high DFU risk for this foot from the trainable classifier (pressure, temperature, humidity, asymmetry and clinical history). Risk drivers show how much each measurement raises the score compared with a typical low-risk foot." optimal="Low (0-30)" danger="High (60-100)" />
          </div>
          <ProbabilityBars probabilities={risk.probabilities} />
          {risk.drivers?.length > 0 ? (
            <ul className="space-y-2 mt-4">
              {risk.drivers.map((d) => (
                <li key={d.feature} className="flex justify-between gap-3 text-sm">
                  <span className="font-bold text-slate-800 truncate">{d.label}<span className="block text-[11px] text-slate-500 font-medium">{formatDriver(d)}</span></span>
                  <span className="font-black text-slate-700">+{d.impact}</span>
                </li>
              ))}
            </ul>
          ) : (
            <p className="text-sm text-slate-500 font-medium mt-3">No measurement is raising the risk: readings look typical of low-risk feet.</p>
          )}
        </div>
      )}
    </div>
  );
};

const FindingList = ({ title, items }) => (items?.length ? (
  <div><p className="text-[10px] font-bold uppercase tracking-widest text-slate-500 mb-1.5">{title}</p>
    <ul className="text-sm text-slate-700 font-medium space-y-1 list-disc pl-5">{items.map((x, i) => <li key={i}>{x}</li>)}</ul></div>
) : null);

const AI_STYLE = { low: "bg-teal-500", moderate: "bg-amber-500", high: "bg-red-500" };
const AICard = ({ ai }) => {
  const [showAttempts, setShowAttempts] = useState(false);
  const r = ai.result;
  return (
    <div className="lg:col-span-12 glass-card rounded-[2.5rem] p-7 shadow-xl border-l-8 border-l-indigo-400">
      <div className="flex flex-col md:flex-row md:items-start justify-between gap-6">
        <div className="min-w-0 flex-1">
          <div className="flex items-center mb-1">
            <p className="text-sm font-bold uppercase tracking-widest text-slate-500">AI analysis</p>
            <InfoTooltip title="AI analysis" desc="A large language model (via OpenRouter) read a de-identified summary of this session with a fixed clinical prompt (IWGDF guidance) and gave its own assessment. Models are tried best-first; if one fails, the next is used, and API keys switch automatically when one runs out." />
          </div>
          {r ? (
            <>
              <p className="text-xs font-semibold text-slate-500 mb-3">by <b className="text-slate-700">{ai.model}</b> · API key {ai.keyNumber} · {ai.seconds}s{ai.attempts?.length > 1 ? ` · after ${ai.attempts.length - 1} failed attempt(s)` : ""}</p>
              <p className="text-base font-semibold text-slate-800 leading-relaxed">{r.summary}</p>
            </>
          ) : (
            <p className="text-sm font-bold text-red-700 mt-2">AI analysis unavailable: {ai.error}</p>
          )}
        </div>
        {r && (
          <div className="flex gap-3 shrink-0">
            <div className="glass-input rounded-2xl px-6 py-4 text-center min-w-[9rem]">
              <p className="text-[10px] font-bold uppercase tracking-widest text-slate-500">Overall</p>
              <p className="text-3xl font-black text-slate-900 mt-1">{r.risk_score}</p>
              <span className={`inline-block mt-1 px-3 py-1 rounded-lg text-[10px] font-black uppercase tracking-widest text-white ${AI_STYLE[r.overall_risk]}`}>{r.overall_risk} risk</span>
              <p className="text-[10px] font-bold text-slate-500 mt-1">confidence {r.confidence}{r.iwgdf_risk_category != null ? ` · IWGDF ${r.iwgdf_risk_category}` : ""}</p>
            </div>
            {["left_foot", "right_foot"].map((k) => (
              <div key={k} className="glass-input rounded-2xl px-4 py-4 text-center min-w-[7rem]">
                <p className="text-[10px] font-bold uppercase tracking-widest text-slate-500">{k === "left_foot" ? "Left" : "Right"}</p>
                <span className={`inline-block mt-3 px-3 py-1 rounded-lg text-[10px] font-black uppercase tracking-widest text-white ${AI_STYLE[r[k]?.risk] || "bg-slate-400"}`}>{r[k]?.risk || "n/a"}</span>
              </div>
            ))}
          </div>
        )}
      </div>
      {r && (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-5 mt-6">
          <FindingList title="Key findings" items={r.key_findings} />
          <FindingList title="Recommendations" items={r.recommendations} />
          <FindingList title="Left foot" items={r.left_foot?.findings} />
          <FindingList title="Right foot" items={r.right_foot?.findings} />
          <FindingList title="Data quality" items={r.data_quality_issues} />
        </div>
      )}
      {ai.attempts?.length > 0 && (
        <div className="mt-5">
          <button type="button" onClick={() => setShowAttempts(!showAttempts)} className="text-xs font-bold text-indigo-700 hover:underline">
            {showAttempts ? "Hide" : "Show"} model attempts ({ai.attempts.length})
          </button>
          {showAttempts && (
            <ol className="mt-2 text-xs text-slate-600 font-medium space-y-1 list-decimal pl-5">
              {ai.attempts.map((a, i) => (
                <li key={i}><b className="text-slate-800">{a.model}</b>{a.key ? ` · key ${a.key}` : ""} · {a.status}{a.error ? ` — ${a.error}` : ""}</li>
              ))}
            </ol>
          )}
        </div>
      )}
      <p className="text-[10px] font-semibold text-slate-400 mt-4">AI output is generated text: verify findings against the measurements. Only a de-identified data summary is sent to OpenRouter (no names or IDs).</p>
    </div>
  );
};

// ---------------------------------------------------------------------------------------------
// Page
// ---------------------------------------------------------------------------------------------
export default function Home() {
  const [step, setStep] = useState(0);
  const [age, setAge] = useState("");
  const [gender, setGender] = useState("Male");
  const [weight, setWeight] = useState("");
  const [clinical, setClinical] = useState({ height_cm: "", diabetes_years: "", hba1c: "" });
  const [showClinical, setShowClinical] = useState(false);

  const [left, setLeft] = useState({ csv: "", name: "", info: "" });
  const [right, setRight] = useState({ csv: "", name: "", info: "" });

  const [progress, setProgress] = useState(0);
  const [scanMessage, setScanMessage] = useState("Initializing Bio-Sensors...");
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [demoLoading, setDemoLoading] = useState("");

  const [sessionID, setSessionID] = useState("---");
  const [currentDate, setCurrentDate] = useState("---");
  const [activity, setActivity] = useState("");
  const [modelList, setModelList] = useState(DEFAULT_MODELS);
  const [selectedModels, setSelectedModels] = useState(DEFAULT_SELECTED);
  const requestRef = useRef(null);

  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect -- random ID / locale date must be generated client-side to avoid a hydration mismatch
    setSessionID(`PT-${Math.floor(1000 + Math.random() * 9000)}`);
    setCurrentDate(new Date().toLocaleDateString());
    try {
      const saved = JSON.parse(localStorage.getItem(MODEL_PREF_KEY) || "null");
      if (Array.isArray(saved) && saved.length) setSelectedModels(saved.filter((id) => DEFAULT_MODELS.some((m) => m.id === id)));
    } catch { /* storage unavailable: keep defaults */ }
    fetch("/api/models")
      .then((r) => (r.ok ? r.json() : null))
      .then((list) => { if (Array.isArray(list) && list.length) setModelList(list); })
      .catch(() => { /* keep built-in names */ });
  }, []);

  const toggleModel = (id) => {
    setSelectedModels((cur) => {
      const next = cur.includes(id) ? cur.filter((m) => m !== id) : DEFAULT_MODELS.map((m) => m.id).filter((m) => m === id || cur.includes(m));
      try { localStorage.setItem(MODEL_PREF_KEY, JSON.stringify(next)); } catch { /* ignore */ }
      return next;
    });
  };

  const describe = (text) => {
    const size = text.length > 1048576 ? `${(text.length / 1048576).toFixed(1)} MB` : `${Math.max(1, Math.round(text.length / 1024))} KB`;
    const readings = (text.match(/SMART\s*SHOE/gi) || []).length;  // one header per terminal-log reading
    if (readings) return `${readings} readings · ${size}`;
    const rows = text.trim().split(/\r?\n/).filter(Boolean).length - 1;
    return `${Math.max(rows, 0)} rows · ${size}`;
  };

  // Check each file as soon as it is chosen, so problems show up on the tile instead of as a
  // silently disabled button or a server error later.
  const handleFile = (setter, side) => async (file) => {
    const clear = () => setter({ csv: "", name: "", info: "" });
    let csv;
    try {
      csv = await readFile(file);
    } catch {
      clear();
      return setError(`${side} shoe: could not read "${file.name}".`);
    }
    if (!csv.trim()) {
      clear();
      return setError(`${side} shoe: "${file.name}" is empty. Choose the log saved from the phone terminal app.`);
    }
    if (csv.startsWith("PK") || csv.slice(0, 2000).includes("\u0000")) {
      clear();
      return setError(`${side} shoe: "${file.name}" is a binary file (e.g. an Excel workbook). Save or export it as .csv or .txt.`);
    }
    setError("");
    setter({ csv, name: file.name, info: describe(csv) });
  };

  const loadDemo = async (scenario) => {
    setDemoLoading(scenario);
    setError("");
    try {
      const res = await fetch(`/api/demo/${scenario}`);
      const d = await res.json();
      if (!res.ok) throw new Error(d.error || "Could not load demo");
      setAge(String(d.meta.age));
      setGender(d.meta.sex);
      setWeight(String(d.meta.weight_kg));
      setClinical({
        height_cm: d.meta.height_cm ?? "", diabetes_years: d.meta.diabetes_years ?? "", hba1c: d.meta.hba1c ?? "",
        neuropathy: d.meta.neuropathy, pad: d.meta.pad, deformity: d.meta.deformity,
        prior_ulcer: d.meta.prior_ulcer, prior_amputation: d.meta.prior_amputation,
      });
      setShowClinical(true);
      setActivity("walking"); // the demo recordings are walking sessions
      setLeft({ csv: d.left_csv, name: `left_${scenario}.csv`, info: describe(d.left_csv) });
      setRight({ csv: d.right_csv, name: `right_${scenario}.csv`, info: describe(d.right_csv) });
    } catch (e) {
      setError(e.message);
    } finally {
      setDemoLoading("");
    }
  };

  const runAnalysis = () => {
    setError("");
    setResult(null);
    setProgress(0);
    setScanMessage("Synchronizing Telemetry Arrays...");
    setStep(2);
    const meta = { age, sex: gender, weight_kg: weight };
    for (const [k, v] of Object.entries(clinical)) if (v !== undefined && v !== "") meta[k] = v;
    requestRef.current = (async () => {
      const { body, gzipped } = await encodeUpload({ meta, left_csv: left.csv, right_csv: right.csv, models: selectedModels, activity });
      const res = await fetch("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json", ...(gzipped ? { "Content-Encoding": "gzip" } : {}) },
        body,
      });
      const text = await res.text();
      let data;
      try {
        data = JSON.parse(text);
      } catch {
        if (res.status === 413) return { error: "The recordings are too large to upload, even compressed. Upload a shorter session (a few minutes per foot)." };
        if (res.status === 504) return { error: "The analysis service took too long to respond (it may be waking up). Please try again in a minute." };
        return { error: `The server returned an unexpected response (HTTP ${res.status}). Please try again.` };
      }
      return res.ok ? data : { error: data.error || `Request failed (${res.status})` };
    })().catch(() => ({ error: "Network error — check your connection and try again." }));
  };

  useEffect(() => {
    if (step !== 2) return;
    const messages = [
      [20, "Reading FSR, temperature & motion logs..."],
      [45, "Summarising the session (41 sensor statistics)..."],
      [70, "Running the pattern model (KMeans + Isolation Forest)..."],
      [88, selectedModels.includes("ai_analysis") ? "Waiting for the AI analysis (can take up to a minute)..." : "Comparing with the training sessions..."],
    ];
    const interval = setInterval(() => {
      setProgress((old) => {
        const next = Math.min(old + 2, 100);
        const msg = messages.filter(([p]) => next >= p).pop();
        if (msg) setScanMessage(msg[1]);
        if (next >= 100) {
          clearInterval(interval);
          requestRef.current?.then((data) => {
            if (data.error) { setError(data.error); setStep(1); }
            else { setResult(data); setStep(3); }
          });
        }
        return next;
      });
    }, 45);
    return () => clearInterval(interval);
  }, [step]); // eslint-disable-line react-hooks/exhaustive-deps -- message text only

  const reset = () => {
    setStep(0);
    setResult(null);
  };

  const overallStyle = LEVEL_STYLE[result?.overallLevel] || LEVEL_STYLE.normal;
  const pattern = result?.pattern;
  const usedKmeans = pattern?.cluster !== null && pattern?.cluster !== undefined;
  const usedIforest = pattern?.anomalyIndex !== null && pattern?.anomalyIndex !== undefined;

  return (
    <>
      <style dangerouslySetInnerHTML={{ __html: `
        @keyframes blob { 0%, 100% { transform: translate(0px, 0px) scale(1); } 50% { transform: translate(20px, -30px) scale(1.05); } }
        .animate-blob { animation: blob 15s infinite; }
        .animation-delay-2000 { animation-delay: 2s; }
        .glass-card { background: rgba(255, 255, 255, 0.55); backdrop-filter: blur(24px); -webkit-backdrop-filter: blur(24px); border: 1px solid rgba(255, 255, 255, 0.7); box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.05); }
        .glass-input { background: rgba(255, 255, 255, 0.6); border: 1px solid rgba(255, 255, 255, 0.9); box-shadow: inset 0 2px 10px 0 rgba(0, 0, 0, 0.03); }
        .animate-fade-in { animation: fadeIn 0.8s cubic-bezier(0.16, 1, 0.3, 1) forwards; opacity: 0; }
        @keyframes fadeIn { from { opacity: 0; transform: translateY(20px); } to { opacity: 1; transform: translateY(0); } }
        @keyframes float { 0%, 100% { transform: translateY(0); } 50% { transform: translateY(-15px); } }
        .delay-100 { animation-delay: 100ms; } .delay-200 { animation-delay: 200ms; } .delay-300 { animation-delay: 300ms; }
        @keyframes scanline { 0% { transform: translateY(0); opacity: 0; } 10% { opacity: 1; } 90% { opacity: 1; } 100% { transform: translateY(200px); opacity: 0; } }
        .animate-scanner { animation: scanline 2.5s ease-in-out infinite; }
        @media print { .glass-card, .glass-input { background: white !important; backdrop-filter: none !important; box-shadow: none !important; border: 1px solid #e2e8f0 !important; } .animate-fade-in { opacity: 1 !important; animation: none !important; } }
      ` }} />

      <GlassBackground />

      {/* --- SCREEN 0: LANDING --- */}
      {step === 0 && (
        <main className="min-h-screen relative z-10 flex items-center justify-center p-4 md:p-8 font-sans">
          <div className="max-w-7xl w-full grid grid-cols-1 lg:grid-cols-2 gap-8 items-center">
            <div className="flex flex-col items-start text-left space-y-8 animate-fade-in z-10">
              <MadeInPecBadge />
              <h1 className="text-6xl md:text-8xl font-black text-slate-900 tracking-tighter leading-tight drop-shadow-sm">
                Smart<span className="text-transparent bg-clip-text bg-gradient-to-r from-teal-500 to-blue-500">Sole</span><br />System.
              </h1>
              <p className="text-slate-600 text-xl font-medium max-w-md leading-relaxed border-l-4 border-teal-400 pl-4">
                Bilateral smart-insole telemetry analysed by a Southampton-trained machine-learning model that flags unusual foot-loading patterns for early Diabetic Foot Ulcer screening.
              </p>
              <div className="flex flex-wrap gap-3 text-xs font-bold text-slate-600">
                {["4 FSR zones per foot", "Temperature & humidity", "Motion & steps", "Anomaly detection"].map((t) => (
                  <span key={t} className="glass-card px-3 py-1.5 rounded-full">{t}</span>
                ))}
              </div>
              <div className="flex gap-4 w-full">
                <button onClick={() => setStep(1)} className="w-full sm:w-auto px-10 py-5 bg-slate-900 hover:bg-slate-800 text-white text-lg font-bold rounded-2xl shadow-[0_10px_40px_rgba(0,0,0,0.2)] transition-all transform hover:-translate-y-1">Initiate Assessment &rarr;</button>
              </div>
              <div className="flex items-center justify-between gap-4 pt-6 border-t border-slate-300/50 w-full mt-4">
                <div className="flex items-center gap-4">
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img src="https://images.unsplash.com/photo-1559839734-2b71ea197ec2?q=80&w=150&auto=format&fit=crop" className="w-12 h-12 rounded-full border-2 border-white shadow-md object-cover" alt="Dr. Jai Mala Gambhir" />
                  <div><p className="text-xs text-slate-500 uppercase tracking-widest font-bold">Module Group • Guided By</p><p className="text-sm font-black text-slate-900">Dr. Jai Mala Gambhir</p></div>
                </div>
                <Link href="/admin" className="text-xs font-bold text-slate-500 hover:text-teal-600 uppercase tracking-widest">Admin ↗</Link>
              </div>
            </div>
            <AnimatedHeroVisual />
          </div>
        </main>
      )}

      {/* --- SCREEN 1: PROFILE + DUAL UPLOAD --- */}
      {step === 1 && (
        <main className="min-h-screen relative z-10 flex items-center justify-center p-4 font-sans">
          <div className="w-full max-w-6xl glass-card p-8 md:p-12 rounded-[3rem] grid grid-cols-1 lg:grid-cols-3 gap-10 animate-fade-in">
            <div className="col-span-1 border-r-0 lg:border-r border-slate-300/30 pr-0 lg:pr-8 flex flex-col justify-between gap-6">
              <div>
                <h2 className="text-3xl font-black text-slate-900 tracking-tight mb-2">Patient Profile</h2>
                <p className="text-slate-600 text-sm font-medium mb-8">Patient details are saved with the session. The pattern model analyses the two shoe logs.</p>
                <div className="glass-input p-5 rounded-2xl mb-6 text-center">
                  <p className="text-[10px] uppercase font-bold tracking-widest text-slate-500 mb-1">Generated Session ID</p>
                  <p className="text-2xl font-mono font-black text-teal-600">{sessionID}</p>
                </div>
                <div className="rounded-2xl bg-slate-900 text-white p-5 shadow-xl">
                  <p className="text-[10px] uppercase font-bold tracking-widest text-slate-400 mb-3">Try a demo recording</p>
                  <div className="grid grid-cols-3 gap-2">
                    {[["healthy", "Typical", "bg-teal-500"], ["moderate", "Borderline", "bg-amber-500"], ["critical", "Unusual", "bg-red-500"]].map(([k, l, c]) => (
                      <button key={k} type="button" onClick={() => loadDemo(k)} disabled={!!demoLoading}
                        className="px-2 py-2.5 rounded-xl bg-white/10 hover:bg-white/20 text-xs font-bold transition-all flex items-center justify-center gap-1.5 disabled:opacity-50">
                        <span className={`w-2 h-2 rounded-full ${c}`} />{demoLoading === k ? "…" : l}
                      </button>
                    ))}
                  </div>
                </div>
              </div>
              <div className="hidden lg:block"><MadeInPecBadge className="" /></div>
            </div>

            <div className="col-span-2 space-y-7">
              <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
                <div><label className="block text-xs font-bold text-slate-500 uppercase tracking-widest mb-2 ml-2">Age</label><input type="number" min="1" max="120" value={age} onChange={(e) => setAge(e.target.value)} className="w-full glass-input text-slate-900 p-4 rounded-2xl focus:ring-2 focus:ring-teal-400 outline-none font-bold text-lg transition-all" /></div>
                <div><label className="block text-xs font-bold text-slate-500 uppercase tracking-widest mb-2 ml-2">Sex</label><select value={gender} onChange={(e) => setGender(e.target.value)} className="w-full glass-input text-slate-900 p-4 rounded-2xl focus:ring-2 focus:ring-teal-400 outline-none appearance-none font-bold text-lg transition-all"><option value="Male">Male</option><option value="Female">Female</option></select></div>
                <div><label className="block text-xs font-bold text-slate-500 uppercase tracking-widest mb-2 ml-2">Weight (kg)</label><input type="number" min="20" max="250" value={weight} onChange={(e) => setWeight(e.target.value)} className="w-full glass-input text-slate-900 p-4 rounded-2xl focus:ring-2 focus:ring-teal-400 outline-none font-bold text-lg transition-all" /></div>
              </div>

              <div className="glass-input rounded-2xl">
                <button type="button" onClick={() => setShowClinical(!showClinical)} className="w-full flex items-center justify-between p-4 text-left">
                  <span className="text-xs font-bold text-slate-600 uppercase tracking-widest">Clinical history <span className="normal-case tracking-normal text-slate-400 font-semibold">— optional, improves accuracy</span></span>
                  <span className={`text-slate-500 transition-transform ${showClinical ? "rotate-180" : ""}`}>▾</span>
                </button>
                {showClinical && (
                  <div className="px-4 pb-5 space-y-4">
                    <div className="grid grid-cols-3 gap-3">
                      {[["height_cm", "Height (cm)"], ["diabetes_years", "Diabetes (yrs)"], ["hba1c", "HbA1c (%)"]].map(([k, l]) => (
                        <div key={k}>
                          <label className="block text-[10px] font-bold text-slate-500 uppercase tracking-widest mb-1 ml-1">{l}</label>
                          <input type="number" step="0.1" value={clinical[k] ?? ""} onChange={(e) => setClinical({ ...clinical, [k]: e.target.value })} className="w-full bg-white/80 border border-white text-slate-900 p-3 rounded-xl focus:ring-2 focus:ring-teal-400 outline-none font-bold" />
                        </div>
                      ))}
                    </div>
                    <div className="flex flex-wrap gap-2">
                      {CLINICAL_TOGGLES.map(([k, l]) => (
                        <button key={k} type="button" onClick={() => setClinical({ ...clinical, [k]: !clinical[k] })}
                          className={`px-3 py-2 rounded-xl text-xs font-bold border transition-all ${clinical[k] ? "bg-teal-600 text-white border-teal-600" : "bg-white/70 text-slate-600 border-white hover:border-teal-300"}`}>
                          {clinical[k] ? "✓ " : ""}{l}
                        </button>
                      ))}
                    </div>
                  </div>
                )}
              </div>

              <div>
                <label className="block text-xs font-bold text-slate-500 uppercase tracking-widest mb-2 ml-2">Bilateral Telemetry Upload</label>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
                  <UploadTile side="L" name={left.name} info={left.info} onFile={handleFile(setLeft, "Left")} />
                  <UploadTile side="R" name={right.name} info={right.info} onFile={handleFile(setRight, "Right")} />
                </div>
                <p className="text-[11px] text-slate-500 font-medium mt-2 ml-2">Upload the shoe&apos;s terminal log (lines like <code className="font-mono">FSR 1: 812</code>, <code className="font-mono">Shoe Temp: 22.3 C</code>) saved as .csv or .txt, one file per foot from the same session. The older <code className="font-mono">Time, P1_Toe, …</code> table also works.</p>
              </div>

              <div>
                <label className="block text-xs font-bold text-slate-500 uppercase tracking-widest mb-2 ml-2">Activity during recording <span className="normal-case tracking-normal text-slate-400 font-semibold">— what was the patient doing?</span></label>
                <div className="grid grid-cols-3 gap-3">
                  {ACTIVITY_OPTIONS.map(([key, label, icon, hint]) => (
                    <button key={key} type="button" onClick={() => setActivity(key)} aria-pressed={activity === key}
                      className={`glass-input rounded-2xl p-4 border-2 text-left transition-all ${activity === key ? "border-teal-500 bg-white/80" : "border-transparent hover:border-teal-200"}`}>
                      <span className="text-2xl">{icon}</span>
                      <span className="block text-sm font-black text-slate-900 mt-1">{label}</span>
                      <span className="block text-[11px] text-slate-500 font-medium">{hint}</span>
                    </button>
                  ))}
                </div>
                {!activity && <p className="text-[11px] text-slate-500 font-semibold mt-2 ml-2">Choose one. Your model can use a separate version per activity, and the data is double-checked after upload.</p>}
              </div>

              <div>
                <label className="block text-xs font-bold text-slate-500 uppercase tracking-widest mb-2 ml-2">Models to run <span className="normal-case tracking-normal text-slate-400 font-semibold">— choose one or more</span></label>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                  {modelList.map((m) => {
                    const on = selectedModels.includes(m.id);
                    return (
                      <button key={m.id} type="button" disabled={!m.available} onClick={() => toggleModel(m.id)} aria-pressed={on}
                        className={`text-left glass-input rounded-2xl p-4 border-2 transition-all disabled:opacity-50 disabled:cursor-not-allowed ${on ? "border-teal-500 bg-white/80" : "border-transparent hover:border-teal-200"}`}>
                        <div className="flex items-start gap-3">
                          <span className={`mt-0.5 w-5 h-5 shrink-0 rounded-md border-2 flex items-center justify-center text-[11px] font-black ${on ? "bg-teal-600 border-teal-600 text-white" : "border-slate-300 bg-white"}`}>{on ? "✓" : ""}</span>
                          <span className="min-w-0">
                            <span className="block text-sm font-black text-slate-900">{m.name}</span>
                            <span className="block text-[11px] text-slate-600 font-medium mt-0.5">{m.description}</span>
                            {m.note && <span className={`block text-[10px] font-bold mt-1 ${m.isStarter ? "text-amber-700" : "text-slate-400"}`}>{m.note}</span>}
                          </span>
                        </div>
                      </button>
                    );
                  })}
                </div>
                {selectedModels.length === 0 && <p className="text-[11px] text-red-600 font-bold mt-2 ml-2">Select at least one model.</p>}
              </div>

              {error && <div className="p-4 rounded-2xl bg-red-50 border border-red-200 text-red-700 text-sm font-bold">{error}</div>}

              <div className="flex justify-end gap-4 pt-2">
                <button onClick={() => setStep(0)} className="px-8 py-4 text-slate-600 font-bold hover:bg-white/80 rounded-2xl transition-all">Cancel</button>
                <button disabled={!age || !weight || !left.csv || !right.csv || !activity || selectedModels.length === 0} onClick={runAnalysis} className="px-10 py-4 bg-teal-600 hover:bg-teal-500 disabled:bg-slate-300 disabled:text-slate-400 text-white font-bold rounded-2xl shadow-xl transition-all">Execute Diagnostics &rarr;</button>
              </div>
            </div>
          </div>
        </main>
      )}

      {/* --- SCREEN 2: BIO-SCANNER --- */}
      {step === 2 && (
        <main className="min-h-screen relative z-10 flex flex-col items-center justify-center p-6 text-center font-sans animate-fade-in">
          <MadeInPecBadge />
          <div className="glass-card p-12 rounded-[3rem] w-full max-w-lg flex flex-col items-center relative overflow-hidden mt-4 shadow-2xl">
            <div className="absolute inset-0 bg-gradient-to-t from-teal-400/20 to-transparent animate-[pulse_2s_infinite]"></div>
            <div className="relative w-32 h-40 mb-8 z-10">
              <svg viewBox="0 0 100 240" className="w-full h-full opacity-40 drop-shadow-xl"><path d="M30,10 C10,30 0,70 10,110 C15,140 20,180 20,200 C20,220 35,235 50,235 C65,235 80,220 80,200 C80,180 85,140 90,110 C100,70 90,30 70,10 C60,0 40,0 30,10 Z" fill="#334155" /></svg>
              <div className="absolute top-0 left-[-10%] w-[120%] h-1 bg-teal-400 shadow-[0_0_20px_#2dd4bf] animate-scanner"></div>
            </div>
            <h2 className="text-3xl font-black text-slate-900 mb-2 relative z-10 tracking-tight">Processing Telemetry</h2>
            <p className="text-slate-600 font-bold mb-10 h-6 relative z-10">{scanMessage}</p>
            <div className="w-full bg-white/70 border border-white p-1 rounded-full shadow-inner relative z-10">
              <div className="h-3 bg-teal-500 rounded-full transition-all duration-200" style={{ width: `${progress}%` }}></div>
            </div>
          </div>
        </main>
      )}

      {/* --- SCREEN 3: DASHBOARD --- */}
      {step === 3 && result && (
        <main className="min-h-screen relative z-10 text-slate-800 p-4 md:p-8 font-sans pb-20 animate-fade-in">
          <div className="max-w-[1400px] mx-auto">
            <div className="glass-card p-6 rounded-[2rem] flex flex-col md:flex-row justify-between items-center gap-4 mb-8 shadow-md">
              <div className="flex items-center gap-5">
                <div className="hidden sm:block"><MadeInPecBadge className="" /></div>
                <div>
                  <h1 className="text-3xl font-black text-slate-900 tracking-tight">Foot Assessment</h1>
                  <p className="text-sm font-bold text-slate-600">Subject: {sessionID} • {gender}, {age} y • {weight} kg • {currentDate}</p>
                </div>
              </div>
              <div className="flex gap-3 print:hidden">
                <button onClick={() => window.print()} className="px-6 py-3.5 bg-white/70 hover:bg-white text-slate-700 font-bold rounded-2xl shadow-sm transition-all border border-slate-200">Print report</button>
                <button onClick={reset} className="px-6 py-3.5 bg-slate-900 hover:bg-slate-800 text-white font-bold rounded-2xl shadow-sm transition-all">Close Session</button>
              </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
              <div className="lg:col-span-12 glass-card rounded-[3rem] p-8 md:p-10 flex flex-col md:flex-row items-center justify-between gap-8 overflow-hidden relative border-l-8 shadow-xl" style={{ borderLeftColor: overallStyle.ring }}>
                <div className="relative z-10 min-w-0">
                  <div className="flex flex-wrap items-center gap-2 mb-2">
                    <p className="text-sm font-bold uppercase tracking-widest text-slate-500">Result · models used:</p>
                    {(result.modelsUsed || []).map((id) => (
                      <span key={id} className="px-2.5 py-1 rounded-lg bg-slate-900 text-white text-[10px] font-black uppercase tracking-wider">{MODEL_SHORT[id] || id}</span>
                    ))}
                    {result.activity && (
                      <span title={result.activity.model?.note} className={`px-2.5 py-1 rounded-lg text-[10px] font-black uppercase tracking-wider border ${result.activity.selected && result.activity.selected !== result.activity.detected?.activity ? "bg-amber-100 text-amber-800 border-amber-300" : "bg-white text-slate-700 border-slate-200"}`}>
                        {(ACTIVITY_OPTIONS.find(([k]) => k === result.activity.used) || [])[2]} {result.activity.used}
                      </span>
                    )}
                  </div>
                  {result.activity && (
                    <p className="text-[11px] font-semibold text-slate-500 mb-1">
                      Activity: <b className="text-slate-700">{result.activity.used}</b>{result.activity.selected ? " (selected)" : " (detected)"}
                      {" · data looks like "}<b className="text-slate-700">{result.activity.detected?.activity}</b> ({result.activity.detected?.reason})
                      {" · "}{result.activity.model?.note}
                    </p>
                  )}
                  <h2 className={`text-4xl md:text-6xl font-black tracking-tighter ${overallStyle.text}`}>{result.overallStatus}</h2>
                  {usedKmeans && <p className="text-sm font-semibold text-slate-600 mt-3 max-w-2xl">{pattern.clusterSummary}</p>}
                  <div className="flex flex-wrap items-center gap-2 mt-4">
                    {usedKmeans && <span className={`px-3 py-1.5 rounded-full border text-[11px] font-black ${overallStyle.chip}`}>KMeans group {pattern.cluster}</span>}
                    {pattern && <span className="px-3 py-1.5 rounded-full bg-white/80 border border-white text-[11px] font-bold text-slate-600">🧠 {result.model?.name}</span>}
                    {pattern && <span className="px-3 py-1.5 rounded-full bg-white/80 border border-white text-[11px] font-bold text-slate-600">{pattern.featuresUsed}/{pattern.featuresUsed + pattern.featuresImputed} features measured</span>}
                    {!result.model?.calibrationConfirmed && (
                      <span className="px-3 py-1.5 rounded-full bg-amber-100 border border-amber-200 text-[11px] font-bold text-amber-800">FSR calibration not confirmed</span>
                    )}
                  </div>
                </div>
                <div className="flex items-center gap-6 relative z-10">
                  {usedIforest && (
                    <div className="text-center">
                      <AnomalyGauge index={pattern.anomalyIndex} threshold={pattern.anomalyThreshold} level={result.overallLevel} />
                      <div className="flex items-center justify-center mt-1">
                        <p className="text-[10px] font-bold uppercase tracking-widest text-slate-500">Anomaly index</p>
                        <InfoTooltip title="Anomaly index (Isolation Forest)" desc="How isolated this session is compared with the training sessions (0-100). Above the limit marker the Isolation Forest calls it an anomaly." optimal={`below ${Math.round(pattern.anomalyThreshold)}`} danger={`above ${Math.round(pattern.anomalyThreshold)}`} />
                      </div>
                    </div>
                  )}
                  {result.abs_deltaT !== null && result.abs_deltaT !== undefined && (
                    <div className="text-center">
                      <p className={`text-4xl font-black ${parseFloat(result.abs_deltaT) > 2.2 ? "text-red-500" : "text-orange-500"}`}>{result.abs_deltaT}°C</p>
                      <div className="flex items-center justify-center">
                        <p className="text-[10px] font-bold uppercase tracking-widest text-slate-500">Left/right ΔT</p>
                        <InfoTooltip title="Thermal asymmetry (ΔT)" desc="Difference in mean temperature between the feet: an early sign of inflammation." optimal="0 - 1 °C" danger="> 2.2 °C" />
                      </div>
                    </div>
                  )}
                </div>
              </div>

              {pattern && (
                <div className="lg:col-span-7 glass-card rounded-[2.5rem] p-7 shadow-xl">
                  <div className="flex items-center mb-4">
                    <p className="text-sm font-bold uppercase tracking-widest text-slate-500">What stands out</p>
                    <InfoTooltip title="What stands out" desc="The measured statistics furthest from your training sessions' average, in standard deviations (σ). These drive the anomaly index and the KMeans group." />
                  </div>
                  <ul className="space-y-3">
                    {pattern.topDeviations.map((d) => {
                      const w = Math.min(100, (Math.abs(d.z) / 4) * 100);
                      return (
                        <li key={d.feature} className="grid grid-cols-[1fr_auto] gap-3 items-center">
                          <div className="min-w-0">
                            <p className="text-sm font-bold text-slate-800 truncate">{d.label}</p>
                            <p className="text-[11px] text-slate-500 font-medium">measured {fmt(d.value, 2)} · training avg {fmt(d.trainingMean, 2)}</p>
                            <div className="h-2 mt-1 rounded-full bg-slate-200/70 overflow-hidden">
                              <div className="h-full rounded-full" style={{ width: `${w}%`, background: zoneColor(Math.abs(d.z)) }} />
                            </div>
                          </div>
                          <span className="text-sm font-black text-slate-800 w-16 text-right">{d.z > 0 ? "+" : ""}{fmt(d.z, 1)}σ</span>
                        </li>
                      );
                    })}
                  </ul>
                </div>
              )}

              {pattern && (
                <div className="lg:col-span-5 glass-card rounded-[2.5rem] p-7 shadow-xl space-y-4">
                  <p className="text-sm font-bold uppercase tracking-widest text-slate-500">About this result</p>
                  <ul className="text-sm text-slate-700 font-medium space-y-2.5 list-disc pl-5">
                    <li>Your Southampton model ({[usedKmeans && "KMeans", usedIforest && "Isolation Forest"].filter(Boolean).join(" + ")}) compares this session with the {pattern.featuresUsed + pattern.featuresImputed}-feature profile of its training sessions. <b>It does not predict future ulcers.</b></li>
                    {pattern.unavailable?.length > 0 && (
                      <li>Not measured ({pattern.featuresImputed} features, set to the training average):
                        <ul className="list-[circle] pl-5 mt-1 text-slate-600">{pattern.unavailable.map((u) => <li key={u.reason}>{u.reason}</li>)}</ul>
                      </li>
                    )}
                    {!result.model?.calibrationConfirmed && (
                      <li className="text-amber-800">FSR readings are converted from raw ADC to {result.model?.forceUnit || "N"} with a placeholder factor. Calibrate the sensors for results you can rely on.</li>
                    )}
                  </ul>
                </div>
              )}

              {result.risk && (
                <div className="lg:col-span-12 glass-card rounded-[2.5rem] p-7 shadow-xl">
                  <div className="flex flex-col md:flex-row md:items-center justify-between gap-6">
                    <div className="min-w-0">
                      <div className="flex items-center mb-1">
                        <p className="text-sm font-bold uppercase tracking-widest text-slate-500">Ulcer risk estimate</p>
                        <InfoTooltip title="Ulcer risk estimate" desc="The trainable risk classifier predicts low / moderate / high diabetic-foot-ulcer risk per foot from pressure, temperature, humidity, left/right asymmetry and the clinical history entered on the profile page." optimal="Low" danger="High" />
                      </div>
                      <p className="text-sm font-semibold text-slate-600">
                        {result.risk.model.algorithm.replaceAll("_", " ")} · {result.risk.model.version}
                        {result.risk.model.metrics?.macro_f1 != null && <> · CV macro-F1 {(result.risk.model.metrics.macro_f1 * 100).toFixed(0)}%</>}
                      </p>
                      {result.risk.model.isStarter ? (
                        <p className="mt-3 text-xs font-bold text-amber-800 bg-amber-100 border border-amber-200 rounded-xl px-3 py-2 inline-block">
                          Experimental: starter model trained on simulated patients, not real clinical outcomes. Train it on your labelled sessions in /admin to replace it.
                        </p>
                      ) : (
                        <p className="mt-3 text-xs font-bold text-teal-800 bg-teal-50 border border-teal-200 rounded-xl px-3 py-2 inline-block">
                          Trained on {result.risk.model.trainedOn} labelled feet from your own data.
                        </p>
                      )}
                      {(() => {
                        const n = Math.max(result.risk.left?.outOfRange?.count || 0, result.risk.right?.outOfRange?.count || 0);
                        if (!n) return null;
                        const names = [...new Set([...(result.risk.left?.outOfRange?.features || []), ...(result.risk.right?.outOfRange?.features || [])])].slice(0, 4);
                        return (
                          <p className="mt-2 text-xs font-bold text-amber-800 bg-amber-100 border border-amber-200 rounded-xl px-3 py-2">
                            Low reliability: {n} measurement{n > 1 ? "s are" : " is"} outside the range this model was trained on
                            {names.length ? ` (${names.join(", ")}${n > names.length ? ", ..." : ""})` : ""}. They were held at the edge of that range, so treat this estimate with caution.
                          </p>
                        );
                      })()}
                    </div>
                    <div className="flex gap-4 shrink-0">
                      {["left", "right"].map((side) => {
                        const r = result.risk[side];
                        return (
                          <div key={side} className="glass-input rounded-2xl px-6 py-4 text-center min-w-[9rem]">
                            <p className="text-[10px] font-bold uppercase tracking-widest text-slate-500">{side} foot</p>
                            <p className="text-3xl font-black text-slate-900 mt-1">{r.score}</p>
                            <span className={`inline-block mt-1 px-3 py-1 rounded-lg text-[10px] font-black uppercase tracking-widest text-white ${(RISK_STYLE[r.riskLevel] || RISK_STYLE.LOW).bg}`}>
                              {(RISK_STYLE[r.riskLevel] || RISK_STYLE.LOW).label}
                            </span>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                </div>
              )}

              {result.ai && <AICard ai={result.ai} />}

              {(result.clinicalFlags?.length > 0 || result.warnings?.length > 0) && (
                <div className="lg:col-span-12 grid grid-cols-1 md:grid-cols-2 gap-4">
                  {result.clinicalFlags?.map((f, i) => (
                    <div key={`f${i}`} className={`glass-card rounded-2xl p-4 flex gap-3 items-start border-l-4 ${f.severity === "high" ? "border-l-red-500" : f.severity === "moderate" ? "border-l-amber-500" : "border-l-sky-400"}`}>
                      <span className="text-lg">{f.severity === "high" ? "🔴" : f.severity === "moderate" ? "🟠" : "🔵"}</span>
                      <p className="text-sm font-semibold text-slate-700">{f.message}</p>
                    </div>
                  ))}
                  {result.warnings?.map((w, i) => (
                    <div key={`w${i}`} className="glass-card rounded-2xl p-4 flex gap-3 items-start border-l-4 border-l-slate-400">
                      <span className="text-lg">⚠️</span>
                      <p className="text-sm font-semibold text-slate-600">{w}</p>
                    </div>
                  ))}
                </div>
              )}

              <FootCard title="Left Foot" data={result.left} risk={result.risk?.left} riskStarter={result.risk?.model?.isStarter} isLeft forceUnit={result.model?.forceUnit || "N"} />
              <FootCard title="Right Foot" data={result.right} risk={result.risk?.right} riskStarter={result.risk?.model?.isStarter} isLeft={false} forceUnit={result.model?.forceUnit || "N"} />

              <p className="lg:col-span-12 text-center text-xs text-slate-500 font-semibold max-w-3xl mx-auto">
                SmartSole is a screening aid, not a diagnosis. The sensor-pattern model flags sessions that differ from its training data; it does not predict ulcers. Results must be interpreted by a qualified clinician together with a physical foot examination.
              </p>
            </div>
          </div>
        </main>
      )}
    </>
  );
}
