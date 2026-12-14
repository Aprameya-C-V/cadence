class Capture extends AudioWorkletProcessor {
  samples = new Int16Array(512);
  count = 0;
  phase = 0;
  sum = 0;
  n = 0;
  process(inputs) {
    for (const x of inputs[0]?.[0] || []) {
      this.sum += x;
      this.n++;
      this.phase += 16000;
      if (this.phase >= sampleRate) {
        this.phase -= sampleRate;
        this.samples[this.count++] =
          Math.max(-1, Math.min(1, this.sum / this.n)) * 32767;
        this.sum = this.n = 0;
        if (this.count === 512) {
          this.port.postMessage(this.samples.buffer);
          this.count = 0;
        }
      }
    }
    return true;
  }
}
registerProcessor("capture", Capture);
