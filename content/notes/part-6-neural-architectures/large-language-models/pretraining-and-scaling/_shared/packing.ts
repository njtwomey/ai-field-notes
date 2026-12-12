/**
 * Packing documents into fixed-length training sequences, for the figure of language-model-pretraining. Stands in
 * for a missing engine function (`packSequences`; see OMAI_ENGINE_GAPS.md, pretraining-and-scaling-1).
 */

/** One position of a packed sequence: the document it comes from and the token's index in it, or padding. */
export interface Cell {
  /** The document's index, or -1 for padding. */
  readonly doc: number
  /** The token's position in its document (0 for its first token); -1 for padding. */
  readonly pos: number
}

export type Packing = 'concatenate' | 'best-fit' | 'pad'

/** Every document cut into pieces of at most `length` tokens, in order: [doc, start, end) triples. */
function chunks(lengths: readonly number[], length: number): [number, number, number][] {
  return lengths.flatMap((n, doc) =>
    Array.from({ length: Math.ceil(n / length) }, (_, k): [number, number, number] => [
      doc,
      k * length,
      Math.min(n, (k + 1) * length),
    ]),
  )
}

const pad = (row: Cell[], length: number): Cell[] => [
  ...row,
  ...Array.from({ length: length - row.length }, () => ({ doc: -1, pos: -1 })),
]
const span = (doc: number, start: number, end: number): Cell[] =>
  Array.from({ length: end - start }, (_, i) => ({ doc, pos: start + i }))

/**
 * Pack documents of the given token lengths (each including its end-of-document token) into sequences of `length`
 * tokens.
 * - `concatenate`: join all documents in order and cut the stream every `length` tokens; only the last sequence is
 *   padded.
 * - `best-fit`: cut documents longer than a sequence into sequence-length pieces, then place the pieces, longest
 *   first, each into the open sequence with the least room that still fits it (best-fit decreasing; Ding et al. 2024).
 * - `pad`: each piece of each document in its own sequence, padded.
 */
export function packSequences(lengths: readonly number[], length: number, packing: Packing): Cell[][] {
  if (packing === 'concatenate') {
    const stream = lengths.flatMap((n, doc) => span(doc, 0, n))
    const rows = Array.from({ length: Math.ceil(stream.length / length) }, (_, r) =>
      stream.slice(r * length, (r + 1) * length),
    )
    return rows.map((row) => pad(row, length))
  }
  const pieces = chunks(lengths, length)
  if (packing === 'pad') return pieces.map(([doc, start, end]) => pad(span(doc, start, end), length))
  const sorted = [...pieces].sort((a, b) => b[2] - b[1] - (a[2] - a[1]))
  const bins: Cell[][] = []
  for (const [doc, start, end] of sorted) {
    const size = end - start
    let best = -1
    for (let b = 0; b < bins.length; b++) {
      const room = length - bins[b].length
      if (room >= size && (best < 0 || room < length - bins[best].length)) best = b
    }
    if (best < 0) bins.push(span(doc, start, end))
    else bins[best] = [...bins[best], ...span(doc, start, end)]
  }
  return bins.map((row) => pad(row, length))
}

/** Padding cells, and tokens that cannot see the start of their document (its earlier tokens sit in another row). */
export function packingCosts(rows: readonly Cell[][]): { padding: number; cutOff: number; tokens: number } {
  let padding = 0
  let cutOff = 0
  let tokens = 0
  for (const row of rows) {
    const first = new Map<number, number>()
    for (const cell of row) {
      if (cell.doc < 0) {
        padding++
        continue
      }
      tokens++
      if (!first.has(cell.doc)) first.set(cell.doc, cell.pos)
      if ((first.get(cell.doc) ?? 0) > 0) cutOff++
    }
  }
  return { padding, cutOff, tokens }
}

/**
 * The attention mask of one packed sequence: entry [i][j] is the document of query i when position i may attend to
 * position j (j <= i, neither is padding, and, with `documentMask`, both are in the same document), -2 when the
 * plain causal mask lets i attend to another document, and NaN when attention is blocked.
 */
export function attentionMask(row: readonly Cell[], documentMask: boolean): number[][] {
  return row.map((q, i) =>
    row.map((k, j) => {
      if (j > i || q.doc < 0 || k.doc < 0) return Number.NaN
      if (q.doc === k.doc) return q.doc
      return documentMask ? Number.NaN : -2
    }),
  )
}
