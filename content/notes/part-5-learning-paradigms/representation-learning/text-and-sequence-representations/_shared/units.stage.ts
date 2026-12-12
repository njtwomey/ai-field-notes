/**
 * Discrete acoustic units from k-means on frame features (audio-and-speech-representations figure), the targets of
 * HuBERT's first iteration: synthetic utterances by eight speakers are turned into log-mel spectrograms or MFCCs with
 * omai-engine's audio features, omai-engine's `kMeans` (Lloyd's algorithm from k-means++ centres) clusters the training
 * frames, and held-out frames are scored against their true phones and speakers with HuBERT's phone purity and cluster
 * purity (`purity`) and phone-normalised mutual information (`homogeneityCompletenessVMeasure`'s homogeneity).
 */

import { kMeans } from 'omai-engine/cluster'
import { homogeneityCompletenessVMeasure, purity as purityScores } from 'omai-engine/metrics'
import { keyFromPath } from 'omai-engine/random'
import { audio } from 'omai-engine/signal'
import { toArray, toFlat } from 'omai-engine/tensor'
import { HOP, N_FFT, N_MELS, PHONES, SAMPLE_RATE, type Segment, speakers, utterance, type Utterance } from './speech'

export type FeatureKind = 'logmel' | 'mfcc' | 'mfcc-cmn'

export interface UnitsInput {
  readonly clusters: number
  readonly features: FeatureKind
  readonly variation: number
  readonly noise: number
  readonly seed: number
}

export interface UnitsResult {
  /** p(phone | unit) for every phone (rows) and unit (columns, sorted by their likeliest phone). */
  readonly phoneGivenUnit: number[][]
  /** The likeliest phone of each sorted unit. */
  readonly unitPhone: number[]
  /** A held-out utterance: its log-mel spectrogram in dB `[mels][frames]`, true phones and phones read from its units. */
  readonly example: { db: number[][]; truth: Segment[]; decoded: Segment[] }
  readonly scores: {
    phonePurity: number
    clusterPurity: number
    pnmi: number
    speakerInformation: number
    unitsUsed: number
  }
}

const SPEAKERS = 8
const TRAIN_PER_SPEAKER = 6
const TEST_PER_SPEAKER = 3
const PHONES_PER_UTTERANCE = 12

/** The log-mel spectrogram of an utterance in dB, `[mels][frames]`. */
function logMel(u: Utterance): number[][] {
  const s = audio.melSpectrogram(u.y, SAMPLE_RATE, { nFft: N_FFT, hopLength: HOP, nMels: N_MELS })
  return toArray(audio.powerToDb(s, { ref: 1, topDb: 80 })) as number[][]
}

/** Frame features `[frames][dims]` and the true phone of every frame. */
function frameFeatures(u: Utterance, kind: FeatureKind): { x: number[][]; phones: number[] } {
  const db = logMel(u)
  const columns = kind === 'logmel' ? db : (toArray(audio.mfccFromDb(db, { nMfcc: 13 })) as number[][])
  const frames = columns[0]?.length ?? 0
  let x = Array.from({ length: frames }, (_, j) => columns.map((row) => row[j] as number))
  if (kind === 'mfcc-cmn') {
    // Cepstral mean normalisation: subtract the utterance's mean of every coefficient.
    const mean = columns.map((row) => row.reduce((a, b) => a + b, 0) / frames)
    x = x.map((r) => r.map((v, d) => v - (mean[d] as number)))
  }
  const phones = Array.from({ length: frames }, (_, j) => u.sampleLabels[Math.min(j * HOP, u.y.length - 1)] as number)
  return { x, phones }
}

export function discreteUnits(input: UnitsInput, progress: (fraction: number) => void): UnitsResult {
  const voices = speakers(SPEAKERS, input.variation, input.seed)
  const make = (perSpeaker: number, offset: number) =>
    voices.flatMap((v, s) =>
      Array.from({ length: perSpeaker }, (_, i) =>
        utterance(v, s, PHONES_PER_UTTERANCE, input.noise, input.seed, offset + s * 100 + i),
      ),
    )
  const train = make(TRAIN_PER_SPEAKER, 0)
  const test = make(TEST_PER_SPEAKER, 50)
  progress(0.2)
  const trainX = train.flatMap((u) => frameFeatures(u, input.features).x)
  progress(0.4)
  const k = Math.max(2, Math.min(trainX.length, Math.round(input.clusters)))
  const fitted = kMeans
    .with({ nClusters: k, maxIter: 100 })
    .fit({ x: trainX }, { key: keyFromPath(input.seed, 84), explain: false })
  progress(0.8)
  const testFeatures = test.map((u) => frameFeatures(u, input.features))
  const units = testFeatures.map((f) => Array.from(toFlat(fitted.predict(f.x))))
  const phones = testFeatures.flatMap((f) => f.phones)
  const flatUnits = units.flat()
  const speakerOf = test.flatMap((u, i) => (testFeatures[i] as { phones: number[] }).phones.map(() => u.speaker))

  // Joint counts of phone and unit over the held-out frames.
  const joint = PHONES.map(() => new Array<number>(k).fill(0))
  phones.forEach((p, t) => {
    const row = joint[p] as number[]
    row[flatUnits[t] as number] = (row[flatUnits[t] as number] as number) + 1
  })
  const unitCount = Array.from({ length: k }, (_, j) => joint.reduce((a, row) => a + (row[j] as number), 0))
  const majority = Array.from({ length: k }, (_, j) => {
    let best = 0
    joint.forEach((row, i) => {
      if ((row[j] as number) > ((joint[best] as number[])[j] as number)) best = i
    })
    return best
  })
  const { purity: phonePurity, inversePurity: clusterPurity } = purityScores(phones, flatUnits)
  const pnmi = homogeneityCompletenessVMeasure(phones, flatUnits).homogeneity
  const speakerInformation = homogeneityCompletenessVMeasure(speakerOf, flatUnits).homogeneity

  // Units seen in the held-out frames, sorted by likeliest phone, then by how pure they are.
  const used = Array.from({ length: k }, (_, j) => j).filter((j) => (unitCount[j] as number) > 0)
  const purity = (j: number) => ((joint[majority[j] as number] as number[])[j] as number) / (unitCount[j] as number)
  used.sort((a, b) => (majority[a] as number) - (majority[b] as number) || purity(b) - purity(a))
  const phoneGivenUnit = joint.map((row) => used.map((j) => (row[j] as number) / (unitCount[j] as number)))

  // Phones read from the units of the first held-out utterance: each frame takes its unit's likeliest phone.
  const first = test[0] as Utterance
  const readPhones = (units[0] as number[]).map((j) => majority[j] as number)
  const decoded: Segment[] = []
  readPhones.forEach((p, t) => {
    const last = decoded[decoded.length - 1]
    if (last && last.phone === p) decoded[decoded.length - 1] = { ...last, end: t + 1 }
    else decoded.push({ phone: p, start: t, end: t + 1 })
  })
  progress(1)
  return {
    phoneGivenUnit,
    unitPhone: used.map((j) => majority[j] as number),
    example: { db: logMel(first), truth: first.segments, decoded },
    scores: { phonePurity, clusterPurity, pnmi, speakerInformation, unitsUsed: used.length },
  }
}
