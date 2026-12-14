import React, { useState, useRef, useEffect } from "react";
import { createRoot } from "react-dom/client";
import {
  AudioLines,
  Mic,
  Square,
  ArrowUp,
  Keyboard,
  Download,
  Activity,
  SlidersHorizontal,
  MessageSquare,
  OctagonPause,
} from "lucide-react";
import "@fontsource-variable/inter";
import "@fontsource/ibm-plex-mono/400.css";
import "./style.css";
import { Connection, base, type EventRow } from "./audio";
import { Benchmarks, Performance } from "./Dashboard";

function Scope({ conn }: { conn: React.RefObject<Connection | null> }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    let frame = 0;
    const c = canvas.current!,
      ctx = c.getContext("2d")!,
      samples = new Uint8Array(2048);
    function draw() {
      const d = devicePixelRatio,
        w = c.clientWidth,
        h = c.clientHeight;
      if (c.width !== Math.round(w * d) || c.height !== Math.round(h * d)) {
        c.width = w * d;
        c.height = h * d;
      }
      ctx.setTransform(d, 0, 0, d, 0, 0);
      ctx.clearRect(0, 0, w, h);
      const a = conn.current?.analyser;
      a?.getByteTimeDomainData(samples);
      ctx.fillStyle = "#f04b22";
      const n = Math.floor(w / 5);
      for (let i = 0; i < n; i++) {
        const t = i / n,
          x = (t - 0.5) * 10;
        const idle =
          Math.exp((-x * x) / 5) *
          (0.32 + 0.68 * Math.cos(x * 1.7) ** 2) *
          (0.45 + 0.55 * Math.cos(x * 5) ** 2);
        let amp = 0;
        for (let k = Math.floor(t * 2048); k < ((i + 1) * 2048) / n; k++)
          amp = Math.max(amp, Math.abs(samples[k] - 128) / 128);
        const size = 2 + h * 0.88 * (a ? Math.min(1, amp * 3) : idle);
        ctx.fillRect(i * 5, h / 2 - size / 2, 2.3, size);
      }
      frame = requestAnimationFrame(draw);
    }
    draw();
    return () => cancelAnimationFrame(frame);
  }, [conn]);
  return <canvas ref={canvas} aria-label="Audio scope" />;
}
function Spectrum({ conn }: { conn: React.RefObject<Connection | null> }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current!,
      ctx = c.getContext("2d")!,
      bins = new Uint8Array(1024);
    const timer = setInterval(() => {
      const a = conn.current?.analyser;
      if (!a) return;
      a.getByteFrequencyData(bins);
      ctx.drawImage(c, -3, 0);
      for (let j = 0; j < 96; j++) {
        const b = bins[Math.round((j * j) / 26)] / 255;
        ctx.fillStyle =
          "rgb(" +
          Math.round(30 + 225 * b) +
          "," +
          Math.round(32 + 95 * b * b) +
          "," +
          Math.round(28 + 30 * b) +
          ")";
        ctx.fillRect(c.width - 3, 95 - j, 3, 1);
      }
    }, 40);
    return () => clearInterval(timer);
  }, [conn]);
  return (
    <canvas
      ref={ref}
      width={900}
      height={96}
      className="spectrum"
      aria-label="Live input and output spectrum"
    />
  );
}
function App() {
  const [fault, setFault] = useState(false),
    [lexicon, setLexicon] = useState(true),
    [echo, setEcho] = useState(true),
    [dsp, setDsp] = useState("raw"),
    [signal, setSignal] = useState<EventRow["metrics"]>();

  const connection = useRef<Connection | null>(null);
  const [modes, setModes] = useState<string[]>([]),
    [mode, setMode] = useState("local"),
    [strategy, setStrategy] = useState("learned"),
    [voice, setVoice] = useState("0");
  const [spec, setSpec] = useState(false),
    [mic, setMic] = useState(true),
    [running, setRunning] = useState(false),
    [phase, setPhase] = useState("Idle"),
    [err, setErr] = useState("");
  const [events, setEvents] = useState<EventRow[]>([]),
    [partial, setPartial] = useState(""),
    [text, setText] = useState(""),
    [time, setTime] = useState(0);
  const log = useRef<HTMLDivElement>(null);
  const [view, setView] = useState("live");
  function check() {
    setErr("");
    fetch(base + "/health")
      .then((r) => r.json())
      .then((d) => setModes(d.modes))
      .catch(() => setErr("Runtime unavailable."));
  }
  useEffect(() => {
    check();
    return () => connection.current?.stop();
  }, []);
  useEffect(() => {
    if (!running) return;
    const timer = setInterval(() => setTime((t) => t + 1), 1000);
    return () => clearInterval(timer);
  }, [running]);
  useEffect(() => {
    if (log.current) log.current.scrollTop = log.current.scrollHeight;
  }, [events, partial]);
  const native = mode === "native",
    booking = mode === "booking";
  const state = [...events].reverse().find((e) => e.state)?.state;
  function start() {
    if (running) {
      connection.current?.stop();
      return;
    }
    setRunning(true);
    setPhase("Connecting");
    setEvents([]);
    setSignal(undefined);
    setTime(0);
    setErr("");
    const c = (connection.current = new Connection(
      (e) => {
        if (e.type === "signal") {
          setSignal(e.metrics);
          return;
        }
        if (e.type === "partial") {
          setPartial(e.text || "");
          return;
        }
        if (e.type === "user" || e.type === "ignored") setPartial("");
        if (e.type === "user") setPhase("Thinking");
        if (e.type === "audio") setPhase("Speaking");
        if (["ready", "silent", "interrupt", "error"].includes(e.type))
          setPhase(mic ? "Listening" : "Ready");
        if (e.type === "error") setErr(e.text || "Session error");
        if (e.type !== "silent") setEvents((old) => [...old.slice(-499), e]);
      },
      (reason) => {
        setErr(reason);
        setRunning(false);
        setPhase("Idle");
        setPartial("");
        connection.current = null;
      },
    ));
    void c.connect(
      new URLSearchParams({
        strategy,
        voice,
        mode,
        speculate: String(!booking && spec),
        fault: String(booking && fault),
        lexicon: String(booking && lexicon),
        echo: String(booking && echo),
        dsp,
      }).toString(),
      mic,
    );
  }
  const lines = events.filter((e) =>
    ["user", "agent", "interrupt"].includes(e.type),
  );
  const names: Record<string, string> = {
    booking: "Reservation lab",
    groq: "Groq · Hosted",
    local: "Qwen 2.5 · 0.5B",
    flash: "Gemini Flash",
    native: "Gemini Live",
  };
  function save() {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(
      new Blob([JSON.stringify(events, null, 2)], { type: "application/json" }),
    );
    a.download = "cadence-trace.json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }
  return (
    <>
      <header>
        <b>
          <AudioLines size={30} strokeWidth={2.6} />
          Cadence
        </b>
        <span>Voice playground</span>
        <nav>
          {["live", "benchmarks"].map((v) => (
            <button
              key={v}
              className={view === v ? "chosen" : ""}
              onClick={() => setView(v)}
            >
              {v === "live" ? "Conversation" : "Benchmarks"}
            </button>
          ))}
        </nav>
        <small>
          <i className={modes.length ? "on" : ""} />
          {modes.length ? "Runtime online" : "Checking runtime"}
        </small>
      </header>
      {view === "benchmarks" && <Benchmarks />}
      <main hidden={view !== "live"}>
        <aside>
          <h3>
            <SlidersHorizontal />
            Configuration
          </h3>
          <fieldset disabled={running}>
            <label>
              Runtime
              <select
                value={mode}
                onChange={(e) => {
                  setMode(e.target.value);
                  setEvents([]);
                  setSignal(undefined);
                  if (e.target.value === "native") setMic(true);
                }}
              >
                {modes.map((m) => (
                  <option key={m} value={m}>
                    {names[m]}
                  </option>
                ))}
              </select>
            </label>
            {!native && (
              <>
                <label>
                  Turn detection
                  <select
                    value={strategy}
                    onChange={(e) => setStrategy(e.target.value)}
                  >
                    <option value="fused">SmartTurn + Cadence</option>
                    <option value="learned">Learned · acoustic + words</option>
                    <option value="prosody">Prosody + adaptive</option>
                    <option value="adaptive">Adaptive</option>
                    <option value="vad">Voice activity</option>
                    <option value="fixed">Fixed · 500 ms</option>
                  </select>
                </label>
                <label>
                  Voice
                  <select
                    value={voice}
                    onChange={(e) => setVoice(e.target.value)}
                  >
                    <option value="0">Kokoro · 01</option>
                    <option value="1">Kokoro · 02</option>
                  </select>
                </label>
                {mic && (
                  <label>
                    Signal processing
                    <select
                      value={dsp}
                      onChange={(e) => setDsp(e.target.value)}
                    >
                      <option value="raw">High-pass only</option>
                      <option value="wiener">Wiener filter</option>
                      <option value="spectral">Spectral subtraction</option>
                    </select>
                  </label>
                )}
                <label className="toggle">
                  {booking ? "Timeout after write" : "Speculative generation"}
                  <input
                    type="checkbox"
                    checked={booking ? fault : spec}
                    onChange={(e) =>
                      booking
                        ? setFault(e.target.checked)
                        : setSpec(e.target.checked)
                    }
                  />
                </label>
                {booking && (
                  <label className="toggle">
                    Sound-alike city match
                    <input
                      type="checkbox"
                      checked={lexicon}
                      onChange={(e) => setLexicon(e.target.checked)}
                    />
                  </label>
                )}
                {booking && (
                  <label className="toggle">
                    Restate city and count
                    <input
                      type="checkbox"
                      checked={echo}
                      onChange={(e) => setEcho(e.target.checked)}
                    />
                  </label>
                )}
              </>
            )}
            <label>Input</label>
            <div className="pair">
              <button
                className={mic ? "chosen" : ""}
                onClick={() => setMic(true)}
              >
                <Mic />
                Voice
              </button>
              <button
                disabled={native}
                className={!mic ? "chosen" : ""}
                onClick={() => setMic(false)}
              >
                <Keyboard />
                Text
              </button>
            </div>
          </fieldset>
          <p>
            {booking
              ? "Session-only SQLite sandbox. No tickets are issued. Let the readback finish before confirming."
              : mode === "groq"
                ? "Transcripts go to Groq."
                : native
                  ? "Audio goes to Gemini Live. The provider manages context."
                  : mode === "flash"
                    ? "Transcripts go to Gemini Flash. Audio stays on this runtime."
                    : "Speech and text stay on this runtime. No API key required."}
          </p>
        </aside>
        <article>
          <section className="scope">
            <div className="top">
              <small>{phase}</small>
              <small>
                {String(Math.floor(time / 60)).padStart(2, "0")}:
                {String(time % 60).padStart(2, "0")}
              </small>
            </div>
            <Scope conn={connection} />
            {mic && running && <Spectrum conn={connection} />}
            {mic && running && !native && signal && (
              <div className="meters">
                <small>Est. SNR {signal.snr_db.toFixed(1)} dB</small>
                <small>Pitch {Math.round(signal.pitch_hz)} Hz</small>
                <small>{signal.rms_db.toFixed(0)} dBFS</small>
              </div>
            )}
            <div className="controls">
              <button
                className="primary"
                disabled={!modes.length}
                onClick={start}
              >
                {running ? (
                  <Square fill="currentColor" />
                ) : mic ? (
                  <Mic />
                ) : (
                  <Keyboard />
                )}
                {running ? "End session" : "Start session"}
              </button>
              {running && !native && (
                <button
                  onClick={() =>
                    connection.current?.send({ type: "interrupt" })
                  }
                >
                  <OctagonPause />
                  Interrupt
                </button>
              )}
            </div>
            {err && (
              <div role="alert">
                {err} {!modes.length && <button onClick={check}>Retry</button>}
              </div>
            )}
          </section>
          {booking && (
            <div className="ledger">
              <div>
                <small>Reservation · v{state?.version ?? 0}</small>
                <strong>
                  {state?.destination || "Destination pending"}{" "}
                  {state?.day && " / " + state.day}{" "}
                  {state?.passengers && " / " + state.passengers + " seats"}
                </strong>
              </div>
              <div>
                <small>Readback</small>
                <strong>
                  {state?.status === "ready" || state?.status === "confirmed"
                    ? "Acknowledged"
                    : "Unconfirmed"}
                </strong>
              </div>
              <div>
                <small>SQLite writes</small>
                <strong>
                  {state?.count ?? 0}{" "}
                  {state?.recovered
                    ? "· Timeout recovered"
                    : state?.status || "· Waiting"}
                </strong>
              </div>
            </div>
          )}
          <Performance events={events} />
          <div className="bottom">
            <section>
              <h3>
                <MessageSquare />
                Transcript
              </h3>
              <div className="log" ref={log}>
                {!lines.length && !partial && (
                  <p>
                    {running
                      ? booking
                        ? "Try “Book fifteen seats to Delhi on Tuesday”, then change the day or destination."
                        : "Ask “What time is it?” to try the clock tool."
                      : "Start a session to see the conversation here."}
                  </p>
                )}
                {lines.map((e, i) => (
                  <div className="line" key={i}>
                    <small>
                      {e.type === "user"
                        ? "You"
                        : e.type === "agent"
                          ? "Cadence"
                          : "Interrupted"}
                    </small>
                    {e.type === "interrupt"
                      ? native
                        ? "Playback stopped"
                        : e.text
                          ? "Confirmed playback · " + e.text
                          : "No full phrase confirmed"
                      : e.text}
                  </div>
                ))}
                {partial && <p>{partial}</p>}
              </div>
              {!native && (
                <form
                  onSubmit={(e) => {
                    e.preventDefault();
                    if (text.trim()) {
                      connection.current?.send({ type: "text", text });
                      setText("");
                    }
                  }}
                >
                  <input
                    disabled={!running || phase === "Connecting"}
                    value={text}
                    maxLength={320}
                    onChange={(e) => setText(e.target.value)}
                    placeholder="Type a message"
                    aria-label="Message"
                  />
                  <button aria-label="Send" disabled={!running || !text.trim()}>
                    <ArrowUp />
                  </button>
                </form>
              )}
            </section>
            <section>
              <h3>
                <Activity />
                Event inspector
                <button
                  title="Export JSON"
                  disabled={!events.length}
                  onClick={save}
                >
                  <Download />
                </button>
              </h3>
              <div className="trace">
                {!events.length && (
                  <p>Timing and playback events appear here.</p>
                )}
                {[...events].reverse().map((e, i) => (
                  <div key={i}>
                    <time>{(e.at / 1000).toFixed(2)}s</time>{" "}
                    {e.type === "tool" ? e.text : e.type}
                    {e.risk ? " · uncertain" : ""}
                    {e.ms != null && <em>{e.ms} ms</em>}
                  </div>
                ))}
              </div>
            </section>
          </div>
        </article>
      </main>
    </>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
