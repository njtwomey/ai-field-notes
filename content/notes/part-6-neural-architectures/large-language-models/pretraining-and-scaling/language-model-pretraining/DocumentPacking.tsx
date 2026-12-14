import { useCallback, useMemo } from 'react'
import { cartesian, heatmap, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Toggle, useParams, useTokens, Choice } from 'omai-render/react'
import { packingCosts, packSequences, type PackingMethod } from 'omai-engine/nn'
import { attentionMask } from '../_shared/packing'

/** Three documents of 5, 8 and 11 tokens, each ending in its end-of-document token, packed into 8-token sequences. */
const LENGTHS = [5, 8, 11]
const NAMES = ['A', 'B', 'C']
const LENGTH = 8
const POSITIONS = Array.from({ length: LENGTH }, (_, i) => i + 1)
const PACKINGS: { value: PackingMethod; label: string }[] = [
  { value: 'concatenate', label: 'concatenate and split' },
  { value: 'best-fit', label: 'best-fit packing' },
  { value: 'pad', label: 'one document per sequence' },
]

/** Documents packed into fixed-length sequences, and the attention mask of one sequence. */
export function DocumentPacking() {
  const t = useTokens()
  const { values, set } = useParams({ packing: 'concatenate' as PackingMethod, documentMask: false as boolean, row: 1 })
  const rows = useMemo(() => packSequences(LENGTHS, LENGTH, values.packing), [values.packing])
  const costs = useMemo(() => packingCosts(rows), [rows])
  const row = Math.min(rows.length, Math.max(1, Math.round(values.row)))
  const mask = useMemo(() => attentionMask(rows[row - 1], values.documentMask), [rows, row, values.documentMask])

  // Document colours as ramp stops: -2 (attention across documents) is muted, documents 0 to 2 take three slots.
  const ramp = useMemo(() => [t.muted, t.muted, t.tab0, t.tab1, t.tab2], [t])
  const label = (doc: number, pos: number) => (doc < 0 ? '' : `${NAMES[doc]}${pos + 1}`)

  const buildRows = useCallback(
    (fig: Figure) => {
      const n = rows.length
      // Sequence k (0 at the top) sits at y = n − k; heatmap rows run bottom-up, so z is flipped.
      const z = rows.map((r) => r.map((c) => (c.doc < 0 ? Number.NaN : c.doc)))
      return cartesian(
        [
          heatmap([...z].reverse(), {
            x: POSITIONS,
            y: Array.from({ length: n }, (_, k) => k + 1),
            smooth: 'cells',
            ramp,
            range: [-2, 2],
            colourBar: false,
            cellText: (v, r, col) => (Number.isNaN(v) ? 'padding' : `sequence ${n - r}, position ${col + 1}`),
          }),
          points([
            {
              x: rows.flatMap((r) => r.map((_, i) => i + 1)),
              y: rows.flatMap((r, k) => r.map(() => n - k)),
              labels: rows.flatMap((r) => r.map((c) => label(c.doc, c.pos))),
              labelPosition: 'inside',
              labelColour: t.fg,
              symbol: 'none',
              name: 'tokens',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'position in the sequence', limits: [0.5, LENGTH + 0.5] },
          y: {
            label: 'sequence',
            limits: [0.5, n + 0.5],
            ticks: { interval: 1 },
            format: (v) => (Number.isInteger(v) ? String(n + 1 - v) : ''),
          },
          legend: false,
        },
      )
    },
    [rows, ramp, t],
  )

  const buildMask = useCallback(
    (fig: Figure) => {
      const r = rows[row - 1]
      return cartesian(
        [
          // Query q (1 at the top) sits at y = 9 − q; heatmap rows run bottom-up, so the mask is flipped.
          heatmap([...mask].reverse(), {
            x: POSITIONS,
            y: POSITIONS,
            smooth: 'cells',
            ramp,
            range: [-2, 2],
            colourBar: false,
            cellText: (v, row, col) => {
              const rr = LENGTH - 1 - row
              return Number.isNaN(v)
                ? 'blocked'
                : `${label(r[rr].doc, r[rr].pos)} attends to ${label(r[col].doc, r[col].pos)}`
            },
          }),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'key position', limits: [0.5, LENGTH + 0.5] },
          y: {
            label: 'query position',
            limits: [0.5, LENGTH + 0.5],
            ticks: { interval: 1 },
            format: (v) => (Number.isInteger(v) ? String(LENGTH + 1 - v) : ''),
          },
        },
      )
    },
    [rows, row, mask, ramp],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Packing documents into training sequences"
      caption={`Three documents A, B and C of 5, 8 and 11 tokens (the last token of each is its end-of-document token) packed into sequences of 8 tokens. Concatenating and splitting wastes no positions but cuts documents, so some tokens are predicted without the start of their own document. Best-fit packing cuts only what is longer than a sequence; padding each document wastes positions. Left: the packed sequences, one row each, with every token coloured by its document. Right: the attention mask of the chosen sequence. A plain causal mask lets a token attend to the end of an unrelated document (faint cells); the document mask blocks it.`}
      controls={
        <>
          <Choice
            label="packing"
            value={values.packing}
            options={PACKINGS}
            onChange={(v) => set({ packing: v })}
            width="auto"
          />
          <Toggle
            label="mask attention across documents"
            value={values.documentMask}
            onChange={(v) => set({ documentMask: v })}
          />
          <NumberField
            label="sequence shown in the mask"
            value={row}
            onChange={(v) => set({ row: v })}
            min={1}
            max={rows.length}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'sequences', value: String(rows.length) },
        { label: 'padding positions', value: `${costs.padding} of ${rows.length * LENGTH}` },
        { label: 'tokens cut off from their document start', value: `${costs.cutOff} of ${costs.tokens}` },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={1.25} build={buildRows} />
        <ResponsiveChart square build={buildMask} />
      </div>
    </FigureFrame>
  )
}
