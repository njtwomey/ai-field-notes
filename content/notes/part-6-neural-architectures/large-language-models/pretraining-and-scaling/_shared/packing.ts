/**
 * The attention mask of a packed training sequence, coloured for the figure of language-model-pretraining. Packing
 * itself is the engine's `packSequences` and `packingCosts` (omai-engine/nn).
 */
import type { PackedCell } from 'omai-engine/nn'

/**
 * The attention mask of one packed sequence: entry [i][j] is the document of query i when position i may attend to
 * position j (j <= i, neither is padding, and, with `documentMask`, both are in the same document), -2 when the
 * plain causal mask lets i attend to another document, and NaN when attention is blocked.
 */
export function attentionMask(row: readonly PackedCell[], documentMask: boolean): number[][] {
  return row.map((q, i) =>
    row.map((k, j) => {
      if (j > i || q.doc < 0 || k.doc < 0) return Number.NaN
      if (q.doc === k.doc) return q.doc
      return documentMask ? Number.NaN : -2
    }),
  )
}
