import React, { useCallback, useEffect, useRef, useState } from 'react';
import { motion } from 'framer-motion';
import { ArrowLeft, Camera, Video, Image as ImageIcon, Square, Bell, BellOff, ShieldCheck, Loader2, Hand, Check, RotateCcw, PencilRuler } from 'lucide-react';
import { detect, handRaised, handRaiseProb, loadModel, Person, SKELETON } from './yolo';

// ---------- table zones ----------
type Zone = { id: number; x: number; y: number; w: number; h: number }; // normalised 0..1
interface TableState {
  present: boolean;
  seenSince: number | null; // first time someone was seen (debounce)
  lastSeen: number;
  seatedAt: number | null;
  servedAt: number | null;
  raisedSince: number | null;
  calling: boolean;
  callAt: number | null;
}
const fresh = (): TableState => ({ present: false, seenSince: null, lastSeen: 0, seatedAt: null, servedAt: null, raisedSince: null, calling: false, callAt: null });

function gridZones(n: number): Zone[] {
  const rows = n <= 3 ? 1 : 2;
  const cols = Math.ceil(n / rows);
  const zones: Zone[] = [];
  for (let i = 0; i < n; i++) {
    const r = Math.floor(i / cols);
    const c = i % cols;
    zones.push({ id: i + 1, x: c / cols, y: r / rows, w: 1 / cols, h: 1 / rows });
  }
  return zones;
}

const fmt = (ms: number) => {
  const s = Math.max(0, Math.floor(ms / 1000));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
};

type Source = 'none' | 'camera' | 'video' | 'photo';

export const WaiterCall: React.FC = () => {
  const videoRef = useRef<HTMLVideoElement>(null);
  const imgRef = useRef<HTMLImageElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const rafRef = useRef(0);
  const busyRef = useRef(false);
  const lastRunRef = useRef(0);
  const peopleRef = useRef<Person[]>([]);
  const tablesRef = useRef<Record<number, TableState>>({});
  const audioRef = useRef<AudioContext | null>(null);

  const [source, setSource] = useState<Source>('none');
  const [status, setStatus] = useState<'idle' | 'loading' | 'running' | 'error'>('idle');
  const [error, setError] = useState('');
  const [tableCount, setTableCount] = useState(3);
  const [zones, setZones] = useState<Zone[]>(gridZones(3));
  const [drawing, setDrawing] = useState(false);
  const [draft, setDraft] = useState<Zone | null>(null);
  const [threshold, setThreshold] = useState(30); // seconds before "waiting too long"
  const [sound, setSound] = useState(true);
  const [fps, setFps] = useState(0);
  const [, force] = useState(0); // re-render the kitchen board
  const [log, setLog] = useState<string[]>([]);

  const zonesRef = useRef(zones);
  zonesRef.current = zones;
  const thresholdRef = useRef(threshold);
  thresholdRef.current = threshold;
  const soundRef = useRef(sound);
  soundRef.current = sound;

  const addLog = (msg: string) => setLog((l) => [`${new Date().toLocaleTimeString()} · ${msg}`, ...l].slice(0, 10));

  const beep = () => {
    if (!soundRef.current) return;
    try {
      const ac = audioRef.current ?? new AudioContext();
      audioRef.current = ac;
      const o = ac.createOscillator();
      const g = ac.createGain();
      o.frequency.value = 880;
      g.gain.setValueAtTime(0.15, ac.currentTime);
      g.gain.exponentialRampToValueAtTime(0.001, ac.currentTime + 0.5);
      o.connect(g).connect(ac.destination);
      o.start();
      o.stop(ac.currentTime + 0.5);
    } catch {
      /* audio not allowed */
    }
  };

  useEffect(() => {
    if (!drawing) setZones(gridZones(tableCount));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [tableCount]);

  // ---------- table logic ----------
  const updateTables = useCallback((people: Person[], w: number, h: number, now: number) => {
    for (const z of zonesRef.current) {
      const t = (tablesRef.current[z.id] ??= fresh());
      const inZone = people.filter((p) => {
        const cx = (p.box[0] + p.box[2]) / 2 / w;
        const cy = Math.min(p.box[3], (p.kp[11].y + p.kp[12].y) / 2 || p.box[3]) / h;
        return cx >= z.x && cx < z.x + z.w && cy >= z.y && cy < z.y + z.h + 0.05;
      });
      if (inZone.length) {
        t.lastSeen = now;
        t.seenSince ??= now;
        if (!t.present && now - t.seenSince > 1500) {
          t.present = true;
          t.seatedAt = now;
          addLog(`Table ${z.id}: guests seated`);
        }
      } else {
        t.seenSince = null;
        if (t.present && now - t.lastSeen > 5000) {
          Object.assign(t, fresh());
          addLog(`Table ${z.id}: table free`);
        }
      }
      const raised = inZone.some(handRaised);
      if (raised) {
        t.raisedSince ??= now;
        if (!t.calling && now - t.raisedSince > 800) {
          t.calling = true;
          t.callAt = now;
          if (!t.present) {
            t.present = true;
            t.seatedAt = now;
          }
          addLog(`Table ${z.id}: 🖐 CALLING a waiter`);
          beep();
        }
      } else {
        t.raisedSince = null;
      }
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // ---------- drawing ----------
  const draw = useCallback((people: Person[], w: number, h: number, now: number) => {
    const cv = canvasRef.current;
    if (!cv) return;
    if (cv.width !== w || cv.height !== h) {
      cv.width = w;
      cv.height = h;
    }
    const g = cv.getContext('2d')!;
    g.clearRect(0, 0, w, h);
    const lw = Math.max(2, Math.round(w / 320));
    // zones
    for (const z of zonesRef.current) {
      const t = tablesRef.current[z.id];
      const waiting = t?.present && !t.calling && now - (t.servedAt ?? t.seatedAt ?? now) > thresholdRef.current * 1000;
      const colour = t?.calling ? '#ff3366' : waiting ? '#f59e0b' : t?.present ? '#22c55e' : '#ffffff';
      const flash = t?.calling && Math.floor(now / 400) % 2 === 0;
      g.lineWidth = lw * (t?.calling ? 2 : 1);
      g.strokeStyle = colour;
      g.setLineDash(t?.present ? [] : [10, 8]);
      g.strokeRect(z.x * w + lw, z.y * h + lw, z.w * w - 2 * lw, z.h * h - 2 * lw);
      if (flash) {
        g.fillStyle = 'rgba(255,51,102,0.18)';
        g.fillRect(z.x * w, z.y * h, z.w * w, z.h * h);
      }
      g.setLineDash([]);
      const label = `T${z.id}${t?.calling ? ' · CALLING' : waiting ? ' · WAITING' : ''}`;
      g.font = `bold ${Math.max(14, Math.round(w / 40))}px "Space Mono", monospace`;
      const tw = g.measureText(label).width + 14;
      g.fillStyle = colour;
      g.fillRect(z.x * w + lw, z.y * h + lw, tw, Math.max(22, w / 28));
      g.fillStyle = '#181511';
      g.fillText(label, z.x * w + lw + 7, z.y * h + lw + Math.max(16, w / 38));
    }
    // people
    for (const p of people) {
      const up = handRaised(p);
      const prob = handRaiseProb(p);
      g.strokeStyle = up ? '#ff3366' : '#9de5c1';
      g.lineWidth = lw;
      g.strokeRect(p.box[0], p.box[1], p.box[2] - p.box[0], p.box[3] - p.box[1]);
      if (prob !== null && prob > 0.3) {
        const fs = Math.max(12, w / 60);
        g.font = `bold ${fs}px ui-monospace, monospace`;
        g.fillStyle = up ? '#ff3366' : 'rgba(24,21,17,0.75)';
        g.fillText(`✋ ${Math.round(prob * 100)}%`, p.box[0] + 4, p.box[1] + fs + 2);
      }
      g.lineWidth = lw;
      for (const [a, b] of SKELETON) {
        if (p.kp[a].c < 0.35 || p.kp[b].c < 0.35) continue;
        g.beginPath();
        g.moveTo(p.kp[a].x, p.kp[a].y);
        g.lineTo(p.kp[b].x, p.kp[b].y);
        g.stroke();
      }
      g.fillStyle = up ? '#ff3366' : '#ffe55c';
      for (const k of p.kp) if (k.c > 0.35) g.fillRect(k.x - lw, k.y - lw, lw * 2, lw * 2);
    }
  }, []);

  // ---------- main loop ----------
  const loop = useCallback(() => {
    const v = videoRef.current;
    rafRef.current = requestAnimationFrame(loop);
    if (!v || v.readyState < 2 || v.paused) return;
    const now = performance.now();
    if (!busyRef.current && now - lastRunRef.current > 120) {
      busyRef.current = true;
      const t0 = performance.now();
      detect(v, v.videoWidth, v.videoHeight)
        .then((people) => {
          peopleRef.current = people;
          updateTables(people, v.videoWidth, v.videoHeight, performance.now());
          setFps(Math.round(1000 / Math.max(1, performance.now() - t0)));
          force((x) => x + 1);
        })
        .catch((e) => console.error(e))
        .finally(() => {
          busyRef.current = false;
          lastRunRef.current = performance.now();
        });
    }
    draw(peopleRef.current, v.videoWidth, v.videoHeight, now);
  }, [draw, updateTables]);

  const stop = () => {
    cancelAnimationFrame(rafRef.current);
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    const v = videoRef.current;
    if (v) {
      v.pause();
      v.removeAttribute('src');
      v.srcObject = null;
    }
    peopleRef.current = [];
    tablesRef.current = {};
    setSource('none');
    setStatus('idle');
  };

  useEffect(() => () => stop(), []); // eslint-disable-line react-hooks/exhaustive-deps

  const prepare = async () => {
    setError('');
    setStatus('loading');
    await loadModel();
  };

  const startCamera = async () => {
    try {
      stop();
      await prepare();
      const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 960, height: 540 } });
      streamRef.current = stream;
      const v = videoRef.current!;
      v.srcObject = stream;
      await v.play();
      setSource('camera');
      setStatus('running');
      addLog('Camera started. Sit in a table zone and raise your hand.');
      loop();
    } catch (e) {
      setStatus('error');
      setError(e instanceof DOMException && e.name === 'NotAllowedError' ? 'Camera permission was blocked.' : 'Could not start the camera or the model on this device.');
    }
  };

  const startVideo = async (file?: File | null) => {
    if (!file) return;
    try {
      stop();
      await prepare();
      const v = videoRef.current!;
      v.src = URL.createObjectURL(file);
      v.loop = true;
      v.muted = true;
      await v.play();
      setSource('video');
      setStatus('running');
      addLog(`Playing ${file.name}`);
      loop();
    } catch {
      setStatus('error');
      setError('Could not play that video. Try an MP4 (H.264) file.');
    }
  };

  const startPhoto = async (file?: File | null) => {
    if (!file) return;
    try {
      stop();
      await prepare();
      const img = new Image();
      img.src = URL.createObjectURL(file);
      await img.decode();
      imgRef.current = img;
      setSource('photo');
      const people = await detect(img, img.naturalWidth, img.naturalHeight);
      const now = performance.now();
      // a photo is a single moment: treat raised hands as instant calls
      for (const z of zones) tablesRef.current[z.id] = fresh();
      updateTables(people, img.naturalWidth, img.naturalHeight, now);
      updateTables(people, img.naturalWidth, img.naturalHeight, now + 2000);
      peopleRef.current = people;
      draw(people, img.naturalWidth, img.naturalHeight, now + 2000);
      setStatus('running');
      addLog(`Photo: ${people.length} people found, ${people.filter(handRaised).length} with a hand raised`);
      force((x) => x + 1);
    } catch {
      setStatus('error');
      setError('Could not read that image.');
    }
  };

  const serve = (id: number) => {
    const t = tablesRef.current[id];
    if (!t) return;
    t.calling = false;
    t.callAt = null;
    t.raisedSince = null;
    t.servedAt = performance.now();
    addLog(`Table ${id}: served ✓`);
    force((x) => x + 1);
  };

  // ---------- drawing custom zones ----------
  const rel = (e: React.PointerEvent) => {
    const r = (e.currentTarget as HTMLElement).getBoundingClientRect();
    return { x: Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)), y: Math.min(1, Math.max(0, (e.clientY - r.top) / r.height)) };
  };
  const startRef = useRef<{ x: number; y: number } | null>(null);

  const now = performance.now();
  const board = zones.map((z) => {
    const t = tablesRef.current[z.id];
    const since = t ? t.servedAt ?? t.seatedAt : null;
    const waitMs = t?.present && since ? now - since : 0;
    const state = t?.calling ? 'calling' : t?.present && waitMs > threshold * 1000 ? 'waiting' : t?.present ? 'seated' : 'free';
    return { z, t, waitMs, state };
  });
  const sorted = [...board].sort((a, b) => ['calling', 'waiting', 'seated', 'free'].indexOf(a.state) - ['calling', 'waiting', 'seated', 'free'].indexOf(b.state));

  return (
    <div className="min-h-screen" style={{ backgroundImage: 'radial-gradient(circle, rgba(24,21,17,0.07) 1.5px, transparent 1.5px)', backgroundSize: '22px 22px' }}>
      <header className="sticky top-0 z-30 bg-paper/90 backdrop-blur border-b-2 border-ink">
        <div className="max-w-6xl mx-auto px-4 h-14 flex items-center justify-between gap-3">
          <a href="https://mhdferos.vercel.app/#flagship" className="inline-flex items-center gap-1.5 font-mono text-xs font-bold uppercase text-ink hover:text-crayon-pink">
            <ArrowLeft className="w-4 h-4" /> Portfolio
          </a>
          <div className="font-sans font-black uppercase text-ink text-sm sm:text-base">🖐 Waiter Call Vision</div>
          <span className="font-mono text-[10px] font-bold uppercase text-ink/60 hidden sm:inline">{status === 'running' && source !== 'photo' ? `${fps} fps` : ''}</span>
        </div>
      </header>

      <main className="max-w-6xl mx-auto px-4 py-8 space-y-6">
        <section className="text-center max-w-2xl mx-auto">
          <span className="font-handwriting text-2xl text-crayon-pink -rotate-1 inline-block">no app · no buzzer · just raise a hand</span>
          <h1 className="font-sans text-4xl sm:text-5xl font-black uppercase text-ink leading-none mt-1">Spot tables that need a waiter</h1>
          <p className="mt-3 font-clean text-ink-light">
            A YOLO pose model watches the camera, splits the room into tables, and flags any table where a guest raises a hand or has waited too
            long. Try it with your webcam: sit in a table zone and raise your hand.
          </p>
          <div className="mt-3 inline-flex items-center gap-1.5 font-mono text-[11px] font-bold text-ink/70 bg-paper-surface border border-ink/30 rounded-full px-3 py-1">
            <ShieldCheck className="w-3.5 h-3.5 text-[#16a34a]" /> Runs fully in your browser. No video is uploaded or stored.
          </div>
        </section>

        {/* controls */}
        <div className="bg-paper-surface border-2 border-ink rounded-lg shadow-brutal p-4 flex flex-wrap items-center gap-3">
          <button onClick={startCamera} className="inline-flex items-center gap-1.5 bg-ink text-paper-surface border-2 border-ink rounded-sm px-3 py-2 font-mono text-[11px] font-bold uppercase">
            <Camera className="w-4 h-4" /> Use camera
          </button>
          <label className="inline-flex items-center gap-1.5 bg-crayon-yellow border-2 border-ink rounded-sm px-3 py-2 font-mono text-[11px] font-bold uppercase cursor-pointer">
            <Video className="w-4 h-4" /> Upload video
            <input type="file" accept="video/*" className="hidden" onChange={(e) => startVideo(e.target.files?.[0])} />
          </label>
          <label className="inline-flex items-center gap-1.5 bg-paper-surface border-2 border-ink rounded-sm px-3 py-2 font-mono text-[11px] font-bold uppercase cursor-pointer">
            <ImageIcon className="w-4 h-4" /> Upload photo
            <input type="file" accept="image/*" className="hidden" onChange={(e) => startPhoto(e.target.files?.[0])} />
          </label>
          {status !== 'idle' && (
            <button onClick={stop} className="inline-flex items-center gap-1.5 border-2 border-ink rounded-sm px-3 py-2 font-mono text-[11px] font-bold uppercase">
              <Square className="w-4 h-4" /> Stop
            </button>
          )}
          <div className="flex-1" />
          <label className="flex items-center gap-2 font-mono text-[11px] font-bold uppercase">
            Tables
            <select value={tableCount} onChange={(e) => { setDrawing(false); setTableCount(+e.target.value); }} className="bg-paper border border-ink rounded-sm px-2 py-1">
              {[1, 2, 3, 4, 5, 6].map((n) => <option key={n}>{n}</option>)}
            </select>
          </label>
          <button
            onClick={() => { setDrawing((d) => !d); if (!drawing) setZones([]); }}
            className={`inline-flex items-center gap-1.5 border-2 border-ink rounded-sm px-2.5 py-1.5 font-mono text-[11px] font-bold uppercase ${drawing ? 'bg-crayon-pink' : 'bg-paper-surface'}`}
          >
            <PencilRuler className="w-3.5 h-3.5" /> {drawing ? 'Drawing: drag on video' : 'Draw tables'}
          </button>
          <label className="flex items-center gap-2 font-mono text-[11px] font-bold uppercase">
            Alert after
            <select value={threshold} onChange={(e) => setThreshold(+e.target.value)} className="bg-paper border border-ink rounded-sm px-2 py-1">
              {[15, 30, 60, 180, 300, 600].map((s) => <option key={s} value={s}>{s < 60 ? `${s}s` : `${s / 60}m`}</option>)}
            </select>
          </label>
          <button onClick={() => setSound((s) => !s)} aria-label="Toggle sound" className="border-2 border-ink rounded-sm p-1.5">
            {sound ? <Bell className="w-4 h-4" /> : <BellOff className="w-4 h-4" />}
          </button>
        </div>

        {error && <div role="alert" className="bg-crayon-pink/30 border-2 border-ink rounded-sm px-4 py-3 font-clean text-sm">{error}</div>}

        <div className="grid lg:grid-cols-[1fr_320px] gap-6">
          {/* stage */}
          <div className="relative bg-[#16141f] border-2 border-ink rounded-lg overflow-hidden shadow-brutal aspect-video">
            <video ref={videoRef} playsInline muted className={`absolute inset-0 w-full h-full object-contain ${source === 'photo' ? 'hidden' : ''}`} />
            {source === 'photo' && imgRef.current && <img src={imgRef.current.src} alt="" className="absolute inset-0 w-full h-full object-contain" />}
            <canvas ref={canvasRef} className="absolute inset-0 w-full h-full object-contain pointer-events-none" />
            {/* zone drawing layer */}
            <div
              className={`absolute inset-0 ${drawing ? 'cursor-crosshair' : 'pointer-events-none'}`}
              onPointerDown={(e) => { if (!drawing) return; startRef.current = rel(e); setDraft({ id: zones.length + 1, ...rel(e), w: 0, h: 0 }); }}
              onPointerMove={(e) => {
                if (!drawing || !startRef.current) return;
                const p = rel(e), s = startRef.current;
                setDraft({ id: zones.length + 1, x: Math.min(s.x, p.x), y: Math.min(s.y, p.y), w: Math.abs(p.x - s.x), h: Math.abs(p.y - s.y) });
              }}
              onPointerUp={() => {
                if (draft && draft.w > 0.04 && draft.h > 0.04) {
                  setZones((zs) => [...zs, { ...draft, id: zs.length + 1 }]);
                }
                startRef.current = null;
                setDraft(null);
              }}
            >
              {draft && <div className="absolute border-2 border-dashed border-crayon-yellow bg-crayon-yellow/10" style={{ left: `${draft.x * 100}%`, top: `${draft.y * 100}%`, width: `${draft.w * 100}%`, height: `${draft.h * 100}%` }} />}
            </div>
            {status === 'idle' && (
              <div className="absolute inset-0 flex flex-col items-center justify-center text-center p-6 text-paper-surface">
                <Hand className="w-10 h-10 mb-2" />
                <div className="font-sans font-black uppercase text-xl">Press “Use camera”</div>
                <div className="font-mono text-xs opacity-70 mt-1">or upload a restaurant video or photo</div>
              </div>
            )}
            {status === 'loading' && (
              <div className="absolute inset-0 flex items-center justify-center text-paper-surface font-mono text-sm gap-2">
                <Loader2 className="w-5 h-5 animate-spin" /> Loading the YOLO pose model (13 MB, once)…
              </div>
            )}
          </div>

          {/* kitchen board */}
          <aside className="bg-paper-surface border-2 border-ink rounded-lg shadow-brutal p-4">
            <div className="flex items-center justify-between mb-3">
              <h2 className="font-sans text-lg font-black uppercase">Kitchen board</h2>
              {drawing && zones.length > 0 && (
                <button onClick={() => setZones([])} className="inline-flex items-center gap-1 font-mono text-[10px] font-bold uppercase underline">
                  <RotateCcw className="w-3 h-3" /> clear
                </button>
              )}
            </div>
            <div className="space-y-2">
              {sorted.map(({ z, waitMs, state }) => (
                <motion.div
                  layout
                  key={z.id}
                  className={`flex items-center justify-between gap-2 border-2 border-ink rounded-md px-3 py-2 ${
                    state === 'calling' ? 'bg-[#ff3366] text-white animate-pulse' : state === 'waiting' ? 'bg-crayon-yellow' : state === 'seated' ? 'bg-crayon-mint/50' : 'bg-paper'
                  }`}
                >
                  <div>
                    <div className="font-sans font-black">TABLE {z.id}</div>
                    <div className="font-mono text-[10px] font-bold uppercase">
                      {state === 'calling' ? '🖐 calling a waiter' : state === 'waiting' ? `waiting ${fmt(waitMs)}` : state === 'seated' ? `seated ${fmt(waitMs)}` : 'free'}
                    </div>
                  </div>
                  {(state === 'calling' || state === 'waiting' || state === 'seated') && (
                    <button onClick={() => serve(z.id)} className="inline-flex items-center gap-1 bg-paper-surface text-ink border-2 border-ink rounded-sm px-2 py-1 font-mono text-[10px] font-bold uppercase">
                      <Check className="w-3 h-3" /> served
                    </button>
                  )}
                </motion.div>
              ))}
              {zones.length === 0 && <p className="font-clean text-sm text-ink-light">Drag on the video to draw each table.</p>}
            </div>
            <div className="mt-4">
              <div className="font-mono text-[10px] font-bold uppercase text-ink/60 mb-1">Event log</div>
              <ul className="space-y-0.5 font-mono text-[10px] text-ink-light max-h-40 overflow-y-auto">
                {log.length === 0 ? <li>—</li> : log.map((l, i) => <li key={i}>{l}</li>)}
              </ul>
            </div>
          </aside>
        </div>

        {/* how it works */}
        <section className="grid sm:grid-cols-2 lg:grid-cols-4 gap-4">
          {[
            ['1 · Detect', 'YOLOv8-pose finds every person and 17 body keypoints per frame, on-device via ONNX Runtime Web.'],
            ['2 · Assign', 'Each person is placed in a table zone by their hip position. Zones are a grid or drawn by hand to match the room.'],
            ['3 · Decide', 'A small learned model reads the pose and decides "hand raised". Trained on 6,881 labeled people from real CCTV: it catches 65% of raised hands per frame, vs 9% for a hand-written rule. Held for 0.8 s = a call.'],
            ['4 · Alert', 'The kitchen board flashes the table, and tables turn amber when guests wait past the limit. Staff tap "served" to reset. The CCTV version can also message staff through n8n.'],
          ].map(([t, b]) => (
            <div key={t} className="bg-paper-surface border-2 border-ink rounded-lg p-4 shadow-brutal-sm">
              <div className="font-sans font-black uppercase">{t}</div>
              <p className="font-clean text-sm text-ink-light mt-1">{b}</p>
            </div>
          ))}
        </section>

        <footer className="pt-4 pb-10 text-center font-mono text-[11px] text-ink/60 space-y-1">
          <div>For real CCTV (RTSP cameras, a TV in the kitchen, webhooks), see the Python version in the cctv/ folder of the repo.</div>
          <div>
            Built by <a href="https://mhdferos.vercel.app/" className="underline">Muhammad Feros</a> · pose model: Ultralytics YOLOv8n-pose (AGPL-3.0) ·{' '}
            <a href="https://github.com/Nseconds/waiter-call-vision" target="_blank" rel="noopener noreferrer" className="underline">source code</a>
          </div>
        </footer>
      </main>
    </div>
  );
};
