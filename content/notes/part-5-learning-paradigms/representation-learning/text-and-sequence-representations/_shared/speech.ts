/**
 * Synthetic speech for the audio-and-speech-representations figure: utterances of five vowels, a fricative and silence
 * spoken by a few synthetic speakers, sampled at 8 kHz. A vowel is a harmonic series on the speaker's pitch shaped by
 * three formant resonances (values close to adult male averages for the vowels of "father", "bed", "beet", "bought"
 * and "boot"), scaled by the speaker's vocal-tract factor; the fricative is high-passed noise. Every utterance carries
 * the phone of every sample, so frame features come with true phone and speaker labels. Randomness comes from
 * omai-engine keys.
 */

import { keyFromPath, normal } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'
import { uniformStream } from './corpora'

export const SAMPLE_RATE = 8000
/** Frame hop (10 ms) and FFT length (32 ms) of the features. */
export const HOP = 80
export const N_FFT = 256
export const N_MELS = 40
export const PHONES = ['a', 'e', 'i', 'o', 'u', 's', 'sil'] as const
export const SILENCE = 6
const FRICATIVE = 5
/** First three formants (Hz) of the five vowels. */
const FORMANTS = [
  [730, 1090, 2440],
  [530, 1840, 2480],
  [270, 2290, 3010],
  [570, 840, 2410],
  [300, 870, 2240],
]
const FORMANT_GAINS = [1, 0.5, 0.25]
const BANDWIDTHS = [80, 100, 140]

export interface Speaker {
  /** Mean pitch (Hz). */
  readonly f0: number
  /** Vocal-tract factor multiplying every formant. */
  readonly scale: number
  /** Loudness factor. */
  readonly gain: number
}

/**
 * Draw speakers whose pitch, formant scale and loudness spread with `variation`.
 *
 * @param count - Speakers.
 * @param variation - 0 makes every speaker identical (pitch 140 Hz, scale 1, gain 1); 0.2 spreads the formant scale over
 *   0.8 to 1.2, the pitch over 84 to 196 Hz and the loudness over plus or minus 6 dB.
 * @param seed - The seed.
 * @returns The speakers.
 */
export function speakers(count: number, variation: number, seed: number): Speaker[] {
  const u = uniformStream(seed, 81)
  return Array.from({ length: count }, () => ({
    scale: 1 + variation * (2 * u() - 1),
    f0: 140 * (1 + 2 * variation * (2 * u() - 1)),
    gain: 10 ** ((30 * variation * (2 * u() - 1)) / 20),
  }))
}

export interface Segment {
  readonly phone: number
  /** First and one-past-last frame. */
  readonly start: number
  readonly end: number
}

export interface Utterance {
  readonly y: number[]
  readonly speaker: number
  /** The phone of every sample. */
  readonly sampleLabels: number[]
  /** The phones in frames. */
  readonly segments: Segment[]
}

/**
 * Synthesise one utterance: silence, `phones` phones (no phone twice in a row), silence.
 *
 * @param speaker - The speaker.
 * @param speakerId - Its index, stored on the utterance.
 * @param phones - Phones between the silences.
 * @param noise - Standard deviation of the background noise, relative to a vowel's level.
 * @param seed - The seed.
 * @param stream - The utterance's stream of the seed.
 * @returns The utterance.
 */
export function utterance(
  speaker: Speaker,
  speakerId: number,
  phones: number,
  noise: number,
  seed: number,
  stream: number,
): Utterance {
  const u = uniformStream(seed, 82, stream)
  const plan: { phone: number; frames: number }[] = [{ phone: SILENCE, frames: 4 + Math.floor(4 * u()) }]
  let last = -1
  for (let p = 0; p < phones; p++) {
    let phone = Math.min(FRICATIVE, Math.floor(6 * u()))
    if (phone === last) phone = (phone + 1 + Math.min(4, Math.floor(5 * u()))) % 6
    plan.push({ phone, frames: 6 + Math.floor(9 * u()) })
    last = phone
  }
  plan.push({ phone: SILENCE, frames: 4 + Math.floor(4 * u()) })
  const length = plan.reduce((a, s) => a + s.frames * HOP, 0)
  const eps = toFlat(normal(keyFromPath(seed, 83, stream), [2, length])) as number[]
  const y = new Array<number>(length).fill(0)
  const sampleLabels: number[] = []
  const segments: Segment[] = []
  let phase = 0
  let n0 = 0
  let frame = 0
  const vowelLevel = 0.3 * speaker.gain
  for (const s of plan) {
    const n1 = n0 + s.frames * HOP
    if (s.phone < FRICATIVE) {
      const formants = FORMANTS[s.phone] as number[]
      const harmonics = Math.floor(3800 / (speaker.f0 * 1.03))
      const amp = Array.from({ length: harmonics }, (_, h) => {
        const f = (h + 1) * speaker.f0
        return formants.reduce(
          (a, fk, k) =>
            a + (FORMANT_GAINS[k] as number) / (1 + ((f - speaker.scale * fk) / (BANDWIDTHS[k] as number)) ** 2),
          0,
        )
      })
      let energy = 0
      for (let n = n0; n < n1; n++) {
        // A slight vibrato keeps the harmonics from sitting exactly on FFT bins.
        phase += (2 * Math.PI * speaker.f0 * (1 + 0.02 * Math.sin((2 * Math.PI * 4 * n) / SAMPLE_RATE))) / SAMPLE_RATE
        let v = 0
        for (let h = 0; h < harmonics; h++) v += (amp[h] as number) * Math.sin((h + 1) * phase)
        y[n] = v
        energy += v * v
      }
      const scale = vowelLevel / Math.sqrt(energy / (n1 - n0) || 1)
      for (let n = n0; n < n1; n++) y[n] = (y[n] as number) * scale
    } else if (s.phone === FRICATIVE) {
      // Differenced white noise: its power rises with frequency, as in a hiss.
      for (let n = n0; n < n1; n++) y[n] = 0.5 * vowelLevel * ((eps[n] as number) - (eps[Math.max(0, n - 1)] as number))
    }
    for (let n = n0; n < n1; n++) {
      y[n] = (y[n] as number) + noise * 0.3 * (eps[length + n] as number)
      sampleLabels.push(s.phone)
    }
    segments.push({ phone: s.phone, start: frame, end: frame + s.frames })
    frame += s.frames
    n0 = n1
  }
  return { y, speaker: speakerId, sampleLabels, segments }
}
