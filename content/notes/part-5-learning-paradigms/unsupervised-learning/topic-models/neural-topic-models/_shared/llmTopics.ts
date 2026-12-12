/**
 * A small corpus of document embeddings with known topics, and the two ways a language model enters topic modelling,
 * composed from omai-engine calls for the note topic-modelling-with-large-language-models.
 *
 * The embeddings stand in for a sentence encoder's output: unit vectors around one centre per topic. The prompt-based
 * pipeline (TopicGPT: generate topics on a sample, merge near-duplicates, drop rare topics, assign every document) is
 * simulated with cosine similarity in place of the language model's judgement, so the figure shows its control flow
 * and its dependence on document order, not the quality of real labels.
 */
import { cutTree, hdbscan, linkageMatrix } from 'omai-engine/cluster'
import { makeBlobs } from 'omai-engine/datasets'
import { pairwiseSimilarities } from 'omai-engine/distances'
import { normalizedMutualInfoScore, purity } from 'omai-engine/metrics'
import { choice, keyFromPath, permutation } from 'omai-engine/random'
import { toArray } from 'omai-engine/tensor'

/** The true topics: two sibling sports topics, two unrelated ones and one rare one. */
export const TOPIC_NAMES = ['football', 'tennis', 'interest rates', 'storms', 'beekeeping'] as const
export const TOPIC_SIZES = [36, 24, 24, 16, 8] as const
/** Embedding width and the cosine between the centres of the two sibling topics. */
const DIM = 16
const SIBLING_COSINE = 0.6

export interface Corpus {
  /** Unit-length document embeddings [n][DIM]. */
  readonly x: number[][]
  /** The true topic of each document. */
  readonly labels: number[]
}

function normalise(v: readonly number[]): number[] {
  const len = Math.hypot(...v)
  return v.map((a) => a / len)
}

/** Documents as unit vectors around one centre per topic (engine makeBlobs, then scaled to unit length). */
export function topicCorpus(seed: number, spread: number): Corpus {
  const centres = TOPIC_NAMES.map((_, k) => {
    const c = new Array<number>(DIM).fill(0)
    if (k === 1) {
      c[0] = SIBLING_COSINE
      c[1] = Math.sqrt(1 - SIBLING_COSINE ** 2)
    } else c[k] = 1
    return c
  })
  const { data } = makeBlobs(keyFromPath(seed, 0), {
    centers: centres,
    counts: [...TOPIC_SIZES],
    sd: spread,
    shuffle: false,
  })
  const x = (toArray(data.x) as number[][]).map(normalise)
  const labels = TOPIC_SIZES.flatMap((size, k) => new Array<number>(size).fill(k))
  return { x, labels }
}

/** Cosine similarity between every pair of documents, split into pairs from the same topic and from different ones. */
export function pairSimilarities(corpus: Corpus): { within: number[]; between: number[] } {
  const s = toArray(pairwiseSimilarities(corpus.x, undefined, 'cosine')) as number[][]
  const within: number[] = []
  const between: number[] = []
  for (let i = 0; i < s.length; i++)
    for (let j = i + 1; j < s.length; j++) (corpus.labels[i] === corpus.labels[j] ? within : between).push(s[i][j])
  return { within, between }
}

function argmaxRow(row: readonly number[]): number {
  let best = 0
  for (let j = 1; j < row.length; j++) if (row[j] > row[best]) best = j
  return best
}

/**
 * Leader clustering (Hartigan 1975) in cosine similarity: rows are read in the given order; a row whose similarity to
 * every leader is below the threshold becomes a new leader, otherwise it joins the most similar one. Stands in for a
 * missing engine function (see OMAI_ENGINE_GAPS.md, neural-topic-models-1).
 */
export function leaderClustering(
  x: readonly (readonly number[])[],
  order: readonly number[],
  threshold: number,
): { leaders: number[]; counts: number[]; labels: number[] } {
  const leaders: number[] = []
  const counts: number[] = []
  const labels = new Array<number>(x.length).fill(-1)
  for (const i of order) {
    let best = -1
    let bestSim = -Infinity
    for (let j = 0; j < leaders.length; j++) {
      const l = x[leaders[j]]
      let dot = 0
      for (let d = 0; d < l.length; d++) dot += l[d] * x[i][d]
      if (dot > bestSim) {
        bestSim = dot
        best = j
      }
    }
    if (best < 0 || bestSim < threshold) {
      leaders.push(i)
      counts.push(1)
      labels[i] = leaders.length - 1
    } else {
      counts[best] += 1
      labels[i] = best
    }
  }
  return { leaders, counts, labels }
}

export interface PromptSettings {
  /** Documents the generation stage reads. */
  readonly sample: number
  /** A document less similar than this to every topic so far starts a new topic. */
  readonly newTopic: number
  /** Two topic descriptions at least this similar are merged. */
  readonly merge: number
  /** Topics generated from fewer sample documents than this are dropped. */
  readonly minCount: number
}

export interface PromptRun {
  /** Topics after generation, after merging, and after dropping rare ones. */
  readonly generated: number
  readonly merged: number
  readonly kept: number
  /** The topic of every document after the assignment stage. */
  readonly labels: number[]
  /** True topics that are the majority of a kept topic which in turn holds most of their documents. */
  readonly recovered: number
  readonly nmi: number
  /** TopicGPT's harmonic-mean purity: harmonic mean of purity and inverse purity. */
  readonly p1: number
}

/** Score a labelling against the true topics: NMI, harmonic-mean purity and the true topics recovered one-to-one. */
export function scoreLabels(
  truth: readonly number[],
  labels: readonly number[],
): { nmi: number; p1: number; recovered: number } {
  const nmi = normalizedMutualInfoScore([...truth], [...labels]).estimate.value
  const pur = purity([...truth], [...labels])
  const p1 = (2 * pur.purity * pur.inversePurity) / (pur.purity + pur.inversePurity)
  const topics = [...new Set(labels)].filter((l) => l >= 0)
  const majority = (members: number[], of: readonly number[]): number => {
    const tally = new Map<number, number>()
    for (const i of members) tally.set(of[i], (tally.get(of[i]) ?? 0) + 1)
    let best = -2
    let bestN = 0
    for (const [k, n] of tally) if (n > bestN) [best, bestN] = [k, n]
    return best
  }
  const idx = truth.map((_, i) => i)
  let recovered = 0
  for (let k = 0; k < TOPIC_NAMES.length; k++) {
    const docs = idx.filter((i) => truth[i] === k)
    const j = majority(docs, labels)
    if (
      j >= 0 &&
      topics.includes(j) &&
      majority(
        idx.filter((i) => labels[i] === j),
        truth,
      ) === k
    )
      recovered += 1
  }
  return { nmi, p1, recovered }
}

/**
 * One run of the prompt-based pipeline. Generation: leader clustering of a random sample in a random order, each
 * leader's embedding standing for the topic description the model writes. Refinement: average-linkage merging of
 * descriptions closer than the merge threshold (engine linkageMatrix and cutTree), then dropping rare topics.
 * Assignment: every document goes to its most similar remaining description.
 */
export function promptRun(corpus: Corpus, settings: PromptSettings, seed: number, run: number): PromptRun {
  const n = corpus.x.length
  const sample = Math.min(settings.sample, n)
  const picked = Array.from(choice(keyFromPath(seed, 1, run), n, sample, { replace: false }).data as ArrayLike<number>)
  const order = Array.from(permutation(keyFromPath(seed, 2, run), sample).data as ArrayLike<number>).map(
    (p) => picked[p],
  )
  const gen = leaderClustering(corpus.x, order, settings.newTopic)
  let descriptions = gen.leaders.map((i) => corpus.x[i])
  let counts = gen.counts
  const generated = descriptions.length
  if (descriptions.length > 1) {
    const merges = linkageMatrix(descriptions, 'average', 'cosine')
    const group = cutTree(merges, descriptions.length, { height: 1 - settings.merge })
    const k = Math.max(...group) + 1
    const sums = Array.from({ length: k }, () => new Array<number>(DIM).fill(0))
    const total = new Array<number>(k).fill(0)
    group.forEach((g, t) => {
      total[g] += counts[t]
      descriptions[t].forEach((v, d) => (sums[g][d] += counts[t] * v))
    })
    descriptions = sums.map(normalise)
    counts = total
  }
  const merged = descriptions.length
  let keep = counts.map((c, t) => (c >= settings.minCount ? t : -1)).filter((t) => t >= 0)
  if (keep.length === 0) keep = [argmaxRow(counts)]
  const kept = keep.map((t) => descriptions[t])
  const sims = toArray(pairwiseSimilarities(corpus.x, kept, 'cosine')) as number[][]
  const labels = sims.map(argmaxRow)
  return { generated, merged, kept: kept.length, labels, ...scoreLabels(corpus.labels, labels) }
}

export interface PromptStudy {
  readonly runs: PromptRun[]
  /** Mean NMI between the labellings of every pair of runs: 1 when every run partitions the corpus alike. */
  readonly agreement: number
}

/** The prompt-based pipeline over several runs, which differ only in the sample and the reading order. */
export function promptStudy(corpus: Corpus, settings: PromptSettings, seed: number, nRuns: number): PromptStudy {
  const runs = Array.from({ length: nRuns }, (_, r) => promptRun(corpus, settings, seed, r))
  let sum = 0
  let pairs = 0
  for (let a = 0; a < runs.length; a++)
    for (let b = a + 1; b < runs.length; b++) {
      sum += normalizedMutualInfoScore(runs[a].labels, runs[b].labels).estimate.value
      pairs += 1
    }
  return { runs, agreement: pairs > 0 ? sum / pairs : 1 }
}

/** The embed-and-cluster pipeline: HDBSCAN on the embeddings; noise documents count as one extra group. */
export function clusterBaseline(
  corpus: Corpus,
  minClusterSize: number,
): { topics: number; noise: number; nmi: number; p1: number; recovered: number } {
  const { labels } = hdbscan(corpus.x, { minClusterSize })
  const topics = new Set(labels.filter((l) => l >= 0)).size
  const noise = labels.filter((l) => l < 0).length
  return { topics, noise, ...scoreLabels(corpus.labels, labels) }
}
