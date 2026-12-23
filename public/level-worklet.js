class LevelProcessor extends AudioWorkletProcessor {
  sum = 0;
  count = 0;

  process([input]) {
    const samples = input[0];
    if (samples) {
      for (const x of samples) this.sum += x * x;
      this.count += samples.length;
      if (this.count >= sampleRate / 20) {
        this.port.postMessage(Math.sqrt(this.sum / this.count));
        this.sum = this.count = 0;
      }
    }
    return true;
  }
}

registerProcessor('level', LevelProcessor);
