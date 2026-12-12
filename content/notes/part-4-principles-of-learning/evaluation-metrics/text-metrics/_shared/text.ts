/**
 * The text metrics of one sentence pair, for the TextPairExplorer figure of the text-metrics notes. Every score comes
 * from omai-engine/metrics (BLEU, chrF, ROUGE, WER and its relatives, as sacrebleu, rouge-score and jiwer compute
 * them); this module only gathers the per-order and per-alignment detail the figure draws, from omai-engine/text.
 */
import {
  bleuScore,
  characterErrorRate,
  chrfScore,
  matchErrorRate,
  rougeL,
  rougeN,
  wordErrorRate,
  wordInformationLost,
  wordInformationPreserved,
} from 'omai-engine/metrics'
import { clippedOverlap, countTotal, dpTable, longestCommonSubsequence, ngramCounts } from 'omai-engine/text'

export type EditOp = { op: 'hit' | 'sub' | 'del' | 'ins'; ref?: string; hyp?: string }

export interface Prf {
  P: number
  R: number
  F: number
}

/** rouge-score's tokeniser (lowercase, runs of anything but a-z and 0-9 become spaces), for the match counts. */
const rougeTokens = (s: string) =>
  s
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, ' ')
    .split(/\s+/)
    .filter(Boolean)
/** jiwer's word transform: whitespace-separated words. */
const words = (s: string) => s.trim().split(/\s+/).filter(Boolean)

const prf = (b: Readonly<Record<string, number>> | undefined): Prf => ({
  P: b?.['precision'] ?? 0,
  R: b?.['recall'] ?? 0,
  F: b?.['fmeasure'] ?? 0,
})

/** Character n-gram precision and recall for n = 1..N with whitespace removed, the terms chrF averages. */
function chrfOrders(ref: string, hyp: string, N = 6) {
  const h = Array.from(hyp.replace(/\s+/g, ''))
  const r = Array.from(ref.replace(/\s+/g, ''))
  const precisions: number[] = []
  const recalls: number[] = []
  let P = 0
  let R = 0
  let orders = 0
  for (let n = 1; n <= N; n++) {
    const hc = ngramCounts(h, n, '')
    const rc = ngramCounts(r, n, '')
    const m = clippedOverlap(hc, rc)
    const ht = countTotal(hc)
    const rt = countTotal(rc)
    precisions.push(ht ? m / ht : 0)
    recalls.push(rt ? m / rt : 0)
    // sacrebleu averages over the orders that both texts are long enough to have.
    if (ht && rt) {
      P += m / ht
      R += m / rt
      orders++
    }
  }
  return { precisions, recalls, P: orders ? P / orders : 0, R: orders ? R / orders : 0 }
}

/**
 * The minimum-edit alignment that jiwer counts (the engine's edit-counts table: shared prefix and suffix as hits, the
 * traceback of the middle preferring a deletion, then a substitution, then an insertion), as a list of operations.
 */
function editOps(ref: string[], hyp: string[]): EditOp[] {
  const { path, prefix, suffix } = dpTable(ref, hyp, { kind: 'edit-counts' })
  const hit = (k: number): EditOp => ({ op: 'hit', ref: ref[k], hyp: ref[k] })
  const middle: EditOp[] = []
  // The path runs from the corner (n, m) of the middle table back to (0, 0); each step is one operation.
  for (let k = 1; k < path.length; k++) {
    const [i, j] = path[k - 1] as [number, number]
    const [pi, pj] = path[k] as [number, number]
    const r = ref[prefix + i - 1]
    const h = hyp[prefix + j - 1]
    if (pj === j) middle.push({ op: 'del', ref: r })
    else if (pi === i) middle.push({ op: 'ins', hyp: h })
    else middle.push({ op: r === h ? 'hit' : 'sub', ref: r, hyp: h })
  }
  return [
    ...Array.from({ length: prefix }, (_, k) => hit(k)),
    ...middle.reverse(),
    ...Array.from({ length: suffix }, (_, k) => hit(ref.length - suffix + k)),
  ]
}

/** Every text metric of one reference and hypothesis, on a 0 to 1 scale, with the detail the figure shows. */
export function textPairMetrics(ref: string, hyp: string, beta: number) {
  const N = 4
  // Unsmoothed sentence BLEU, as the original definition, and add-one smoothing for n >= 2 (Chen and Cherry's method 2).
  const b = bleuScore([ref], [hyp], { smooth: 'none' })
  const bs = bleuScore([ref], [hyp], { smooth: 'add-k' })
  const bd = b.breakdown ?? {}
  const hypLength = bd['sysLen'] ?? 0
  const precisions = Array.from({ length: N }, (_, i) => (bd[`precision${i + 1}`] ?? 0) / 100)
  const total = Array.from({ length: N }, (_, i) => Math.max(0, hypLength - i))
  const matched = precisions.map((p, i) => Math.round(p * (total[i] ?? 0)))

  const c = chrfOrders(ref, hyp)
  const rt = rougeTokens(ref)
  const ht = rougeTokens(hyp)
  const w = wordErrorRate(ref, hyp).breakdown ?? {}
  return {
    bleu: {
      score: b.estimate.value / 100,
      precisions,
      matched,
      total,
      bp: bd['bp'] ?? 0,
      hypLength,
      refLength: bd['refLen'] ?? 0,
    },
    smoothedBleu: bs.estimate.value / 100,
    chrf: { F: chrfScore([ref], [hyp], { beta }).estimate.value / 100, ...c },
    rouge1: { ...prf(rougeN([ref], [hyp]).breakdown), matched: clippedOverlap(ngramCounts(ht, 1), ngramCounts(rt, 1)) },
    rouge2: {
      ...prf(rougeN([ref], [hyp], { n: 2 }).breakdown),
      matched: clippedOverlap(ngramCounts(ht, 2), ngramCounts(rt, 2)),
    },
    rougeL: { ...prf(rougeL([ref], [hyp]).breakdown), lcs: longestCommonSubsequence(ht, rt).length },
    wer: {
      wer: wordErrorRate(ref, hyp).estimate.value,
      mer: matchErrorRate(ref, hyp).estimate.value,
      wip: wordInformationPreserved(ref, hyp).estimate.value,
      wil: wordInformationLost(ref, hyp).estimate.value,
      H: w['hits'] ?? 0,
      S: w['substitutions'] ?? 0,
      D: w['deletions'] ?? 0,
      I: w['insertions'] ?? 0,
      ops: editOps(words(ref), words(hyp)),
    },
    cer: characterErrorRate(ref, hyp).estimate.value,
  }
}
