export const base =
  import.meta.env.VITE_API_URL ||
  (import.meta.env.DEV ? "http://127.0.0.1:7860" : location.origin);
export type EventRow = {
  type: string;
  metrics?: { snr_db: number; pitch_hz: number; rms_db: number; risk: boolean };
  risk?: boolean;
  state?: {
    status: string;
    version: number;
    passengers: number;
    destination: string;
    day: string;
    count: number;
    recovered: boolean;
    disclosed: boolean;
  };
  at: number;
  text?: string;
  turn?: number;
  seq?: number;
  ms?: number;
  data?: string;
  rate?: number;
};
export class Connection {
  ctx = new AudioContext();
  analyser = this.ctx.createAnalyser();
  sources = new Set<AudioBufferSourceNode>();
  stream?: MediaStream;
  // Capture runs in its own context so pausing playback never pauses the mic.
  micCtx?: AudioContext;
  node?: AudioWorkletNode;
  socket?: WebSocket;
  next = 0;
  closed = false;
  ready = false;
  constructor(
    public event: (e: EventRow) => void,
    public end: (reason: string) => void,
  ) {}
  async connect(params: string, mic: boolean) {
    try {
      await this.ctx.resume();
      if (mic) {
        this.stream = await navigator.mediaDevices.getUserMedia({
          audio: {
            echoCancellation: true,
            noiseSuppression: true,
            channelCount: 1,
          },
        });
        if (this.closed) {
          this.stream.getTracks().forEach((t) => t.stop());
          return;
        }
        const capture = (this.micCtx = new AudioContext());
        await capture.resume();
        await capture.audioWorklet.addModule("/capture.js");
        this.node = new AudioWorkletNode(capture, "capture");
        capture
          .createMediaStreamSource(this.stream)
          .connect(this.node)
          .connect(capture.destination);
        this.ctx.createMediaStreamSource(this.stream).connect(this.analyser);
        this.node.port.onmessage = (e) => {
          if (this.ready && this.socket?.readyState === 1) {
            if (this.socket.bufferedAmount > 64000)
              this.stop("Upload stalled. Reconnect to try again.");
            else this.socket.send(e.data);
          }
        };
      }
      if (this.closed) return;
      const ws = (this.socket = new WebSocket(
        base.replace(/^http/, "ws") + "/session?" + params,
      ));
      ws.onmessage = ({ data }) => {
        if (this.closed) return;
        const e: EventRow = JSON.parse(data);
        if (e.type === "ready") this.ready = true;
        if (e.type === "hold") void this.ctx.suspend();
        if (e.type === "resume") void this.ctx.resume();
        if (e.type === "interrupt") {
          this.flush();
          void this.ctx.resume();
        }
        if (e.data && e.rate) {
          const raw = Int16Array.from(
            new Int16Array(
              Uint8Array.from(atob(e.data), (c) => c.charCodeAt(0)).buffer,
            ),
          );
          const buffer = this.ctx.createBuffer(1, raw.length, e.rate);
          buffer.copyToChannel(
            Float32Array.from(raw, (v) => v / 32768),
            0,
          );
          const s = this.ctx.createBufferSource();
          s.buffer = buffer;
          s.connect(this.ctx.destination);
          s.connect(this.analyser);
          this.sources.add(s);
          s.onended = () => {
            if (this.sources.delete(s) && e.seq !== undefined)
              this.send({ type: "ack", turn: e.turn, seq: e.seq });
            if (!this.sources.size && !this.closed)
              this.event({ type: "silent", at: e.at });
          };
          this.next = Math.max(this.next, this.ctx.currentTime + 0.015);
          if (this.next - this.ctx.currentTime > 30) {
            this.stop("Playback queue exceeded 30 seconds.");
            return;
          }
          s.start(this.next);
          this.next += buffer.duration;
          delete e.data;
        }
        this.event(e);
      };
      ws.onclose = (e) =>
        this.stop(
          e.reason || "Session closed. Check the runtime and try again.",
        );
    } catch (e) {
      this.stop(e instanceof Error ? e.message : "Audio unavailable");
    }
  }
  send(data: object) {
    if (this.socket?.readyState === 1) this.socket.send(JSON.stringify(data));
  }
  flush() {
    for (const s of this.sources) {
      s.onended = null;
      s.stop();
    }
    this.sources.clear();
    this.next = 0;
  }
  stop(message = "") {
    if (this.closed) return;
    this.closed = true;
    this.flush();
    this.stream?.getTracks().forEach((t) => t.stop());
    this.node?.disconnect();
    this.socket?.close();
    void this.ctx.close();
    void this.micCtx?.close();
    this.end(message);
  }
}
