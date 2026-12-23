export type MicStatus = 'off' | 'starting' | 'on' | 'suspended' | 'denied' | 'missing' | 'lost' | 'unsupported' | 'failed';

/**
 * Opens the microphone and reports loudness in dBFS about 20 times per second.
 * `onStatus` also reports later changes, such as an unplugged microphone.
 */
export class Mic {
  #ctx: AudioContext | null = null;
  #stream: MediaStream | null = null;
  #clip: AudioBuffer | null = null;
  /** Changes on every start and stop, so an interrupted start can tell that it is outdated. */
  #run = 0;

  constructor(
    private onLevel: (db: number) => void,
    private onStatus: (s: MicStatus) => void,
    private sound: ArrayBuffer,
  ) {}

  async start(): Promise<boolean> {
    this.stop();
    const run = this.#run;
    if (!navigator.mediaDevices?.getUserMedia || !window.AudioWorkletNode) {
      this.onStatus('unsupported');
      return false;
    }
    this.onStatus('starting');
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { autoGainControl: false, noiseSuppression: false, echoCancellation: false },
      });
      if (run !== this.#run) {
        stream.getTracks().forEach((t) => t.stop());
        return false;
      }
      this.#stream = stream;
      const ctx = new AudioContext();
      this.#ctx = ctx;
      // Decoding empties the buffer it is given, so it gets a copy. Without the clip, listening still works.
      if (!this.#clip) ctx.decodeAudioData(this.sound.slice(0)).then((clip) => (this.#clip = clip), () => {});
      stream.getAudioTracks()[0].onended = () => {
        this.stop();
        this.onStatus('lost');
      };
      await ctx.audioWorklet.addModule(`${import.meta.env.BASE_URL}level-worklet.js`);
      if (run !== this.#run) return false;
      const node = new AudioWorkletNode(ctx, 'level');
      node.port.onmessage = (e: MessageEvent<number>) => this.onLevel(20 * Math.log10(e.data + 1e-5));
      // The node outputs silence; browsers only run nodes that lead to an output.
      ctx.createMediaStreamSource(stream).connect(node).connect(ctx.destination);
      const report = () => {
        if (this.#ctx === ctx) this.onStatus(ctx.state === 'running' ? 'on' : 'suspended');
      };
      ctx.onstatechange = report;
      // Without a click on the page, resume() can wait forever, so it is not awaited.
      ctx.resume().catch(() => {});
      report();
      return true;
    } catch (e) {
      if (run !== this.#run) return false;
      this.stop();
      const name = e instanceof DOMException ? e.name : '';
      this.onStatus(name === 'NotAllowedError' ? 'denied' : name === 'NotFoundError' ? 'missing' : 'failed');
      return false;
    }
  }

  /**
   * Plays the sound and returns its length in seconds, or 0 when it cannot play.
   * It uses the microphone's audio context, because phones block media elements that start without a tap.
   */
  play(): number {
    if (!this.#clip || this.#ctx?.state !== 'running') return 0;
    const source = new AudioBufferSourceNode(this.#ctx, { buffer: this.#clip });
    source.connect(this.#ctx.destination);
    source.start();
    return this.#clip.duration;
  }

  stop() {
    this.#run++;
    this.#stream?.getTracks().forEach((t) => {
      t.onended = null;
      t.stop();
    });
    const ctx = this.#ctx;
    this.#stream = this.#ctx = null;
    void ctx?.close();
  }
}
