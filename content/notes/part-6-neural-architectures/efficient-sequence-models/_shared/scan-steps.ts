/**
 * The rounds of two parallel scans, for figures that step through them: Hillis–Steele (Hillis and Steele, 1986) and
 * Blelloch's work-efficient scan (Blelloch, 1990), over any associative operation on plain elements. The engine scans
 * in one call (`omai-engine/nn` linearRecurrence, parallelScan) and keeps no per-round trace (OMAI_ENGINE_GAPS NF-4).
 */

/** One update of a round: position `to` combined with `from` (Hillis–Steele, up-sweep) or swapped with it. */
export type ScanMove = { from: number; to: number }
export type BlellochPhase = 'up-sweep' | 'clear' | 'down-sweep' | 'done'

/** The state after each round: the working array, the round's moves and the combinations so far. */
export type ScanRound<E> = {
  values: E[]
  moves: ScanMove[]
  work: number
  /** Hillis–Steele: the offset of the next round. */
  offset?: number
  /** Blelloch: the phase the next round belongs to, and the inclusive scan once done. */
  phase?: BlellochPhase
  inclusive?: E[] | null
}

/**
 * Every round of the Hillis–Steele scan, from the input: in round r every position i ≥ 2^(r−1) combines with position
 * i − 2^(r−1) at once, so after ⌈log₂ n⌉ rounds every position holds its inclusive prefix. `op(a, b)` combines an
 * earlier element a with a later one b.
 */
export function hillisSteeleRounds<E>(op: (a: E, b: E) => E, x: readonly E[]): ScanRound<E>[] {
  const n = x.length
  const out: ScanRound<E>[] = [{ values: [...x], moves: [], work: 0, offset: 1 }]
  let offset = 1
  while (offset < n) {
    const prev = out[out.length - 1]
    const values = prev.values.map((v, i) => (i >= offset ? op(prev.values[i - offset], v) : v))
    const moves = Array.from({ length: n - offset }, (_, i) => ({ from: i, to: i + offset }))
    offset *= 2
    out.push({ values, moves, work: prev.work + moves.length, offset })
  }
  return out
}

/**
 * Every round of Blelloch's scan, from the input padded with `identity` to a power of two P: log₂ P up-sweep rounds
 * build partial reductions up a balanced tree, one round sets the root to the identity, and log₂ P down-sweep rounds
 * pass prefixes down (each left child takes its parent's prefix, each right child that prefix combined with the left
 * child's total). The result is the exclusive scan; the last round also forms the inclusive one (n more combinations).
 */
export function blellochRounds<E>(op: (a: E, b: E) => E, x: readonly E[], identity: E): ScanRound<E>[] {
  const n = x.length
  const levels = Math.max(0, Math.ceil(Math.log2(Math.max(1, n))))
  const P = 2 ** levels
  const pairsAt = (d: number) => {
    const left: number[] = []
    const right: number[] = []
    for (let k = 0; k < P; k += 2 ** (d + 1)) {
      left.push(k + 2 ** d - 1)
      right.push(k + 2 ** (d + 1) - 1)
    }
    return { left, right }
  }
  const finish = (values: E[], moves: ScanMove[], work: number): ScanRound<E> => ({
    values,
    moves,
    work: work + n,
    phase: 'done',
    inclusive: values.slice(0, n).map((e, i) => op(e, x[i])),
  })
  const out: ScanRound<E>[] = [
    {
      values: [...x, ...Array.from({ length: P - n }, () => identity)],
      moves: [],
      work: 0,
      phase: levels === 0 ? 'clear' : 'up-sweep',
      inclusive: null,
    },
  ]
  for (let level = 0; level < levels; level++) {
    const prev = out[out.length - 1]
    const { left, right } = pairsAt(level)
    const values = [...prev.values]
    right.forEach((r, i) => (values[r] = op(prev.values[left[i]], prev.values[r])))
    out.push({
      values,
      moves: left.map((l, i) => ({ from: l, to: right[i] })),
      work: prev.work + left.length,
      phase: level + 1 < levels ? 'up-sweep' : 'clear',
      inclusive: null,
    })
  }
  {
    const prev = out[out.length - 1]
    const values = [...prev.values]
    values[P - 1] = identity
    out.push(
      levels === 0
        ? finish(values, [], prev.work)
        : { values, moves: [], work: prev.work, phase: 'down-sweep', inclusive: null },
    )
  }
  for (let level = levels - 1; level >= 0; level--) {
    const prev = out[out.length - 1]
    const { left, right } = pairsAt(level)
    const values = [...prev.values]
    left.forEach((l, i) => {
      const prefix = prev.values[right[i]]
      values[l] = prefix
      values[right[i]] = op(prefix, prev.values[l])
    })
    const moves = left.map((l, i) => ({ from: right[i], to: l }))
    const work = prev.work + left.length
    out.push(level === 0 ? finish(values, moves, work) : { values, moves, work, phase: 'down-sweep', inclusive: null })
  }
  return out
}
