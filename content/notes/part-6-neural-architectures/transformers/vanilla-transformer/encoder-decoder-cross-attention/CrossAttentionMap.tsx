import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Toggle, useParams, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { crossAttentionWeights, PADDED, PAIRS, type PairId } from '../_shared/translation-attention'

const PAIR_OPTIONS = PAIRS.map((p) => ({ value: p.id, label: p.label }))
const COLUMNS = Array.from({ length: PADDED }, (_, j) => j)
const percent = (v: number) => `${formatNumber(Math.round(v * 1000) / 10)}%`

/** The m × n cross-attention weights of a short translation pair, with the padded source batch. */
export function CrossAttentionMap() {
  const { values, set } = useParams({
    pair: 'fr' as PairId,
    position: 0.7,
    scale: 6,
    maskPadding: true as boolean,
    seed: 1,
  })
  const pair = PAIRS.find((p) => p.id === values.pair) ?? PAIRS[0]
  const result = useMemo(
    () =>
      crossAttentionWeights(pair, {
        position: values.position,
        scale: values.scale,
        maskPadding: values.maskPadding,
        seed: values.seed,
      }),
    [pair, values.position, values.scale, values.maskPadding, values.seed],
  )
  const m = pair.target.length

  const build = useCallback(
    (fig: Figure) => {
      // heatmap row 0 is drawn at the bottom: flip so the first target word is the top row.
      const z = [...result.weights].reverse()
      const rows = Array.from({ length: m }, (_, i) => i)
      const targetAt = (r: number) => pair.target[m - 1 - r] ?? ''
      return cartesian(
        [
          heatmap(z, {
            x: COLUMNS,
            y: rows,
            smooth: 'cells',
            ramp: palette.sequential,
            range: [0, 1],
            label: 'weight',
            cellText: (v, r, c) => `${targetAt(r)} reads ${result.columns[c]}: ${formatNumber(v)}`,
          }),
        ],
        {
          figure: fig,
          x: {
            label: 'source position (key)',
            limits: [-0.5, PADDED - 0.5],
            ticks: { interval: 1 },
            format: (v) => (Number.isInteger(v) ? (result.columns[v] ?? '') : ''),
          },
          y: {
            label: 'target position (query)',
            limits: [-0.5, m - 0.5],
            ticks: { interval: 1 },
            format: (v) => (Number.isInteger(v) ? targetAt(v) : ''),
          },
        },
      )
    },
    [result, pair, m],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Cross-attention weights on a translation pair"
      caption={
        <>
          Each row is one target word (a decoder query) and holds its softmax weights over the {PADDED} positions of the
          padded source batch (keys); every row sums to 1 and the matrix is {m} × {PADDED}, not square. The queries and
          keys are built by hand: a random unit meaning vector per source word plus, with the chosen weight, a
          sinusoidal position code; each query is the meaning and position of the source word it translates. With
          position weight 0 the two copies of &ldquo;the&rdquo; get identical keys and each &ldquo;le&rdquo; splits its
          weight between them. Lower the score scale to spread the weights, and turn the padding mask off to see weight
          leak onto the padding positions.
        </>
      }
      controls={
        <>
          <Select
            label="pair"
            width="auto"
            value={values.pair}
            options={PAIR_OPTIONS}
            onChange={(v) => set({ pair: v })}
          />
          <NumberField
            label="position weight"
            value={values.position}
            onChange={(v) => set({ position: v })}
            min={0}
            max={2}
            step={0.1}
          />
          <NumberField
            label="score scale"
            value={values.scale}
            onChange={(v) => set({ scale: v })}
            min={0}
            max={16}
            step={0.5}
          />
          <Toggle label="mask padding" value={values.maskPadding} onChange={(v) => set({ maskPadding: v })} />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={0} step={1} integer />
        </>
      }
      readouts={[
        { label: 'weight matrix', value: `${m} × ${PADDED}` },
        { label: 'mean weight on the aligned word', value: percent(result.onReference) },
        { label: 'mean weight on padding', value: percent(result.onPadding) },
        { label: 'rows peaked on the aligned word', value: percent(result.argmaxAgreement) },
      ]}
    >
      <ResponsiveChart aspect={720 / 340} narrowAspect={1.1} build={build} />
    </FigureFrame>
  )
}
