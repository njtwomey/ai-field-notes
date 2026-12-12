/**
 * The topic-model comparison, composed from omai-engine: a seeded corpus of short sentences about five subjects
 * (animals, food, vehicles, colours, places; the sentence frames of the lab's earlier topic corpus, drawn with omai
 * keys), joined into documents of one subject each and counted by `countVectorize`; LDA by variational EM
 * (`ldaAlgorithm`), pLSA as KL-divergence NMF (whose multiplicative updates are pLSA's EM), NMF (`nmfAlgorithm`), LSA
 * (`truncatedSvdAlgorithm`) and labelled LDA (one label per document: each topic is its label's smoothed word
 * frequencies); NPMI coherence from `topicCoherence`. Runs in topic.worker.ts.
 */
import { initialNmfFactors, ldaAlgorithm, nmfAlgorithm, truncatedSvdAlgorithm } from 'omai-engine/decomposition'
import { toDense } from 'omai-engine/numerics/sparse'
import { foldIn, gamma, keyFromPath, uniform } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'
import { countVectorize, topicCoherence } from 'omai-engine/text'
import { iterate } from 'omai-engine/trace'

// ── The corpus ─────────────────────────────────────────────────────────────────────────────────────────────────────

type Frame = {
  subjects: [string, string][]
  transitive: [string, string][]
  objects: string[]
  intransitive: [string, string][]
}
const FRAMES: Record<string, Frame> = {
  animals: {
    subjects: [
      ['cat', 'cats'],
      ['dog', 'dogs'],
      ['horse', 'horses'],
      ['cow', 'cows'],
      ['bird', 'birds'],
    ],
    transitive: [
      ['chases', 'chase'],
      ['watches', 'watch'],
      ['bites', 'bite'],
    ],
    objects: ['fish', 'bone', 'grass', 'mouse', 'seed'],
    intransitive: [
      ['sleeps', 'sleep'],
      ['runs', 'run'],
      ['hides', 'hide'],
    ],
  },
  food: {
    subjects: [
      ['cook', 'cooks'],
      ['chef', 'chefs'],
      ['baker', 'bakers'],
      ['waiter', 'waiters'],
    ],
    transitive: [
      ['bakes', 'bake'],
      ['serves', 'serve'],
      ['slices', 'slice'],
      ['stirs', 'stir'],
    ],
    objects: ['bread', 'cake', 'soup', 'pie', 'rice', 'cheese'],
    intransitive: [
      ['eats', 'eat'],
      ['smiles', 'smile'],
    ],
  },
  vehicles: {
    subjects: [
      ['car', 'cars'],
      ['bus', 'buses'],
      ['truck', 'trucks'],
      ['train', 'trains'],
      ['van', 'vans'],
    ],
    transitive: [
      ['carries', 'carry'],
      ['pulls', 'pull'],
      ['tows', 'tow'],
    ],
    objects: ['cargo', 'trailer', 'load', 'crate', 'timber'],
    intransitive: [
      ['stops', 'stop'],
      ['turns', 'turn'],
      ['speeds', 'speed'],
    ],
  },
  colours: {
    subjects: [
      ['painter', 'painters'],
      ['artist', 'artists'],
      ['decorator', 'decorators'],
    ],
    transitive: [
      ['paints', 'paint'],
      ['colours', 'colour'],
      ['dyes', 'dye'],
    ],
    objects: ['wall', 'door', 'canvas', 'fence', 'ceiling'],
    intransitive: [
      ['sketches', 'sketch'],
      ['draws', 'draw'],
    ],
  },
  places: {
    subjects: [
      ['tourist', 'tourists'],
      ['traveller', 'travellers'],
      ['visitor', 'visitors'],
    ],
    transitive: [
      ['visits', 'visit'],
      ['explores', 'explore'],
      ['leaves', 'leave'],
    ],
    objects: ['harbour', 'museum', 'castle', 'cathedral', 'bridge'],
    intransitive: [
      ['arrives', 'arrive'],
      ['wanders', 'wander'],
    ],
  },
}
const COLOURS = ['red', 'blue', 'green', 'yellow', 'white', 'black']
const PLACES = ['city', 'town', 'village', 'park', 'market']
/** The corpus's subjects, in label order. */
export const CORPUS_TOPICS = Object.keys(FRAMES)
/** Determiners and prepositions, removed before counting. */
const STOP = new Set(['the', 'a', 'some', 'in', 'to', 'near'])

/**
 * Short sentences, each about one subject drawn uniformly: 35% plural, 60% transitive ("the cat chases the mouse"),
 * colour adjectives at rate 0.2, place phrases on 70% of intransitive ones. Sentence k depends only on key k, so a
 * longer corpus extends a shorter one.
 */
function sentences(n: number): { words: string[][]; labels: number[] } {
  const root = keyFromPath(3, 'topic-corpus')
  const at = <T>(xs: readonly T[], u: number) => xs[Math.min(xs.length - 1, Math.floor(u * xs.length))]
  const words: string[][] = []
  const labels: number[] = []
  for (let k = 0; k < n; k++) {
    const u = toFlat(uniform(foldIn(root, k), [16]))
    const t = Math.min(CORPUS_TOPICS.length - 1, Math.floor(u[0] * CORPUS_TOPICS.length))
    const name = CORPUS_TOPICS[t]
    const f = FRAMES[name]
    const plural = u[1] < 0.35
    const subject = at(f.subjects, u[2])
    const w = [u[3] < 0.7 ? 'the' : plural ? 'some' : 'a']
    if (u[4] < 0.2) w.push(at(COLOURS, u[5]))
    w.push(plural ? subject[1] : subject[0])
    if (u[6] < 0.6) {
      w.push(at(f.transitive, u[7])[plural ? 1 : 0], 'the')
      if (u[8] < 0.2 && name !== 'colours') w.push(at(COLOURS, u[9]))
      w.push(at(f.objects, u[10]))
      if (name === 'colours') w.push(at(COLOURS, u[9]))
    } else {
      w.push(at(f.intransitive, u[11])[plural ? 1 : 0])
      if (u[12] < 0.7) w.push(at(['in', 'near', 'to'], u[13]), 'the', at(PLACES, u[14]))
    }
    words.push(w)
    labels.push(t)
  }
  return { words, labels }
}

export interface Corpus {
  /** Each document's words, stop words removed, as ids into `words`. */
  readonly documents: number[][]
  /** Each document's subject. */
  readonly labels: number[]
  /** The vocabulary, alphabetical. */
  readonly words: string[]
  /** Each document's tokens (for coherence). */
  readonly texts: string[][]
  /** Document-word counts [D, V]. */
  readonly counts: number[][]
}

/** The sentences of each subject joined, in order, into documents of `perDocument` sentences; documents grouped by subject. */
export function corpusOf(n: number, perDocument: number): Corpus {
  const s = sentences(n)
  const texts: string[][] = []
  const labels: number[] = []
  CORPUS_TOPICS.forEach((_, t) => {
    const mine = s.words.filter((_, i) => s.labels[i] === t)
    for (let i = 0; i < mine.length; i += perDocument) {
      texts.push(
        mine
          .slice(i, i + perDocument)
          .flat()
          .filter((w) => !STOP.has(w)),
      )
      labels.push(t)
    }
  })
  const { vectorizer, matrix } = countVectorize(texts.map((t) => t.join(' ')))
  const words = [...vectorizer.featureNames]
  const id = new Map(words.map((w, i) => [w, i]))
  return {
    documents: texts.map((t) => t.flatMap((w) => (id.has(w) ? [id.get(w) as number] : []))),
    labels,
    words,
    texts,
    counts: toArray(toDense(matrix)) as number[][],
  }
}

// ── The methods ────────────────────────────────────────────────────────────────────────────────────────────────────

export const TOPIC_METHODS = [
  { method: 'lda', name: 'LDA (variational EM)' },
  { method: 'plsa', name: 'pLSA (EM, as KL-divergence NMF)' },
  { method: 'nmf', name: 'NMF' },
  { method: 'lsa', name: 'LSA' },
  { method: 'labelled-lda', name: 'labelled LDA' },
] as const
export type TopicMethod = (typeof TOPIC_METHODS)[number]['method']

export interface TopicInput {
  readonly method: TopicMethod
  readonly topics: number
  readonly steps: number
  readonly alpha: number
  readonly beta: number
  readonly sentences: number
  readonly perDocument: number
  readonly seed: number
}
export interface TopicCheckpoint {
  readonly step: number
  readonly topics: number
  /** Each topic's top words, as word ids. */
  readonly top: number[][]
  /** Each topic's NPMI coherence. */
  readonly coherence: number[]
  /** Each document's topic proportions [D, K] (LSA: its signed coordinates). */
  readonly docTopic: number[][]
}
export interface TopicRun {
  readonly input: TopicInput
  /** The steps the method takes (0 for the one-shot LSA and labelled LDA). */
  readonly steps: number
  readonly history: { step: number[]; logLikelihood: number[]; coherence: number[] }
  readonly checkpoints: TopicCheckpoint[]
}

const TOP = 8
const rowNormalise = (rows: number[][]) =>
  rows.map((r) => {
    const s = r.reduce((a, b) => a + b, 0)
    return r.map((v) => (s > 0 ? v / s : 1 / r.length))
  })
const topOf = (phi: number[][]) =>
  phi.map((r) =>
    r
      .map((v, w) => [v, w] as const)
      .sort((a, b) => b[0] - a[0])
      .slice(0, TOP)
      .map(([, w]) => w),
  )

/** Σ_d Σ_w n_dw log Σ_k θ_dk φ_kw over the tokens. */
function logLikelihoodPerToken(counts: number[][], theta: number[][], phi: number[][]): number {
  let total = 0
  let tokens = 0
  counts.forEach((row, d) =>
    row.forEach((n, w) => {
      if (n === 0) return
      let p = 0
      for (let k = 0; k < phi.length; k++) p += theta[d][k] * phi[k][w]
      total += n * Math.log(p)
      tokens += n
    }),
  )
  return total / Math.max(1, tokens)
}

/** θ and φ from NMF factors X ≈ W H: φ_k = H_k / Σ H_k, θ_dk ∝ W_dk Σ_w H_kw. */
function nmfTopics(w: number[][], h: number[][]) {
  const mass = h.map((r) => r.reduce((a, b) => a + b, 0))
  return { theta: rowNormalise(w.map((r) => r.map((v, k) => v * mass[k]))), phi: rowNormalise(h) }
}

/**
 * Fit one method, recording the log-likelihood per token and the mean NPMI at every step, and the top words, the
 * coherences and the document-topic weights at step 0, every max(1, round(steps/100)) steps and the end.
 */
export function topicRun(input: TopicInput, progress?: (fraction: number) => void): TopicRun {
  const { method, steps, alpha, beta, seed } = input
  const c = corpusOf(input.sentences, input.perDocument)
  const V = c.words.length
  const K = method === 'labelled-lda' ? CORPUS_TOPICS.length : input.topics
  const history = { step: [] as number[], logLikelihood: [] as number[], coherence: [] as number[] }
  const checkpoints: TopicCheckpoint[] = []
  const every = Math.max(1, Math.round(steps / 100))
  const record = (t: number, docTopic: number[][], phi: number[][], probabilistic: boolean, keep: boolean) => {
    const top = topOf(phi)
    const coherence = topicCoherence(
      top.map((ws) => ws.map((w) => c.words[w])),
      c.texts,
      { measure: 'c_npmi' },
    ).perTopic
    history.step.push(t)
    history.logLikelihood.push(probabilistic ? logLikelihoodPerToken(c.counts, docTopic, phi) : Number.NaN)
    history.coherence.push(coherence.reduce((a, b) => a + b, 0) / coherence.length)
    if (keep) checkpoints.push({ step: t, topics: phi.length, top, coherence, docTopic })
  }
  if (method === 'lsa') {
    let last: { components: number[][] } | undefined
    for (const { state } of iterate(truncatedSvdAlgorithm(c.counts, K), { seed, maxSteps: 50 })) last = state
    const components = last?.components ?? []
    const coords = c.counts.map((row) => components.map((comp) => comp.reduce((s, v, w) => s + v * row[w], 0)))
    record(0, coords, components, false, true)
    return { input, steps: 0, history, checkpoints }
  }
  if (method === 'labelled-lda') {
    const nkw = Array.from({ length: K }, () => new Array<number>(V).fill(beta))
    c.counts.forEach((row, d) => row.forEach((n, w) => (nkw[c.labels[d]][w] += n)))
    const theta = c.documents.map((doc, d) =>
      Array.from({ length: K }, (_, k) => ((k === c.labels[d] ? doc.length : 0) + alpha) / (doc.length + K * alpha)),
    )
    record(0, theta, rowNormalise(nkw), true, true)
    return { input, steps: 0, history, checkpoints }
  }
  if (method === 'lda') {
    const start = toArray(gamma(keyFromPath(seed, 'lda-init'), [K, V], 100)) as number[][]
    const alg = ldaAlgorithm(
      c.counts,
      start.map((r) => r.map((v) => v * 0.01)),
      { docTopicPrior: alpha, topicWordPrior: beta, learningMethod: 'batch', docInit: 'constant' },
    )
    for (const { t, state } of iterate(alg, { seed, maxSteps: steps })) {
      const theta = state.docTopic.length
        ? rowNormalise(state.docTopic)
        : c.counts.map(() => new Array<number>(K).fill(1 / K))
      record(t, theta, rowNormalise(state.components), true, t % every === 0 || t === steps)
      progress?.(t / Math.max(1, steps))
    }
    return { input, steps, history, checkpoints }
  }
  const start = initialNmfFactors(
    c.counts,
    { nComponents: K, init: 'random', wInit: null, hInit: null },
    keyFromPath(seed, 'nmf-init'),
  )
  const alg = nmfAlgorithm(c.counts, start.w, start.h, {
    loss: method === 'plsa' ? 'kullback-leibler' : 'frobenius',
    solver: 'mu',
    tol: 0,
  })
  for (const { t, state } of iterate(alg, { seed, maxSteps: steps })) {
    const { theta, phi } = nmfTopics(state.w, state.h)
    record(t, theta, phi, true, t % every === 0 || t === steps)
    progress?.(t / Math.max(1, steps))
  }
  return { input, steps, history, checkpoints }
}
