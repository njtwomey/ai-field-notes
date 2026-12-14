import { useCallback, useMemo } from 'react'
import { cartesian, heatmap, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Toggle, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { attentionMask, interleave, lossMask, type LossTask, type Position } from '../_shared/multimodal-tokens'

const WIDTH = 8
const TASKS: { value: LossTask; label: string }[] = [
  { value: 'all', label: 'mixed-modal pretraining' },
  { value: 'text', label: 'image understanding' },
  { value: 'image', label: 'image generation' },
]
const LETTER: Record<Position['modality'], string> = { text: 'T', boi: '[', image: 'I', eoi: ']' }
/** Colour index of a position: 0 text, 1 marker, 2 image; plus 3 when its target is outside the loss. */
const code = (p: Position, inLoss: boolean) =>
  (p.modality === 'text' ? 0 : p.modality === 'image' ? 2 : 1) + (inLoss ? 0 : 3)

/**
 * A short mixed-modal document as one token sequence, which targets enter the loss for three tasks, and the attention
 * mask: causal, or with full attention inside each image as in Transfusion.
 */
export function InterleavedStream() {
  const t = useTokens()
  const { values, set } = useParams({ side: 3, task: 'all' as LossTask, bidirectional: false as boolean })
  const seq = useMemo(
    () =>
      interleave([
        { kind: 'text', tokens: 5 },
        { kind: 'image', side: values.side },
        { kind: 'text', tokens: 4 },
      ]),
    [values.side],
  )
  const loss = useMemo(() => lossMask(seq, values.task), [seq, values.task])
  const mask = useMemo(() => attentionMask(seq, values.bidirectional), [seq, values.bidirectional])
  const full = useMemo(() => {
    const s = interleave([
      { kind: 'text', tokens: 12 },
      { kind: 'image', side: 32 },
      { kind: 'text', tokens: 20 },
    ])
    const l = lossMask(s, values.task)
    const targets = l.filter(Boolean).length
    const image = l.filter((on, i) => on && s[i]?.modality !== 'text').length
    return { length: s.length, targets, image }
  }, [values.task])

  const ramp = useMemo(() => [t.tab0, t.tab3, t.tab1, t.muted, t.muted, t.muted], [t])
  const rows = Math.ceil(seq.length / WIDTH)

  const buildStream = useCallback(
    (fig: Figure) => {
      const z = Array.from({ length: rows }, (_, r) =>
        Array.from({ length: WIDTH }, (_, c) => {
          const i = r * WIDTH + c
          const p = seq[i]
          return p ? code(p, loss[i] ?? false) : Number.NaN
        }),
      )
      // Row r of the sequence (0 at the top) sits at y = rows − r; heatmap rows run bottom-up, so z is flipped.
      return cartesian(
        [
          heatmap([...z].reverse(), {
            x: Array.from({ length: WIDTH }, (_, c) => c + 1),
            y: Array.from({ length: rows }, (_, r) => r + 1),
            smooth: 'cells',
            ramp,
            range: [0, 5],
            colourBar: false,
            cellText: (v, r, c) =>
              Number.isNaN(v)
                ? ''
                : `position ${(rows - 1 - r) * WIDTH + c + 1}: ${v >= 3 ? 'not a target' : 'target in the loss'}`,
          }),
          points([
            {
              x: seq.map((_, i) => (i % WIDTH) + 1),
              y: seq.map((_, i) => rows - Math.floor(i / WIDTH)),
              labels: seq.map((p) => LETTER[p.modality]),
              labelPosition: 'inside',
              labelColour: t.fg,
              symbol: 'none',
              name: 'tokens',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'position within the row', limits: [0.5, WIDTH + 0.5] },
          y: {
            label: 'row of the sequence',
            limits: [0.5, rows + 0.5],
            ticks: { interval: 1 },
            format: (v) => (Number.isInteger(v) ? String(rows + 1 - v) : ''),
          },
          legend: false,
        },
      )
    },
    [seq, loss, rows, ramp, t],
  )

  const buildMask = useCallback(
    (fig: Figure) => {
      const n = seq.length
      const pos = Array.from({ length: n }, (_, i) => i + 1)
      const z = mask.map((row, i) => row.map((ok, j) => (!ok ? Number.NaN : j <= i ? 0 : 1)))
      // Query q (1 at the top) sits at y = n + 1 − q; heatmap rows run bottom-up, so z is flipped.
      return cartesian(
        [
          heatmap([...z].reverse(), {
            x: pos,
            y: pos,
            smooth: 'cells',
            ramp: [t.tab0, t.tab1],
            range: [0, 1],
            colourBar: false,
            cellText: (v, row, c) => {
              const r = n - 1 - row
              return Number.isNaN(v)
                ? 'blocked'
                : `${LETTER[seq[r]?.modality ?? 'text']}${r + 1} attends to ${LETTER[seq[c]?.modality ?? 'text']}${c + 1}`
            },
          }),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'key position', limits: [0.5, n + 0.5] },
          y: {
            label: 'query position',
            limits: [0.5, n + 0.5],
            format: (v) => (Number.isInteger(v) ? String(n + 1 - v) : ''),
          },
        },
      )
    },
    [seq, mask, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="One sequence for text and images"
      caption="Left: a document of 5 text tokens (T), an image of $g \times g$ tokens (I) between begin and end markers ([ and ]), and 4 more text tokens, read row by row. Coloured cells are targets of the next-token loss for the chosen task; grey cells are context only. Pretraining puts every target in the loss; image understanding keeps the text after the image, the answer; image generation keeps the markers and image tokens. Right: which earlier positions each position attends to. A causal mask lets an image token see only the image tokens before it in raster order; Transfusion lets the tokens of one image see each other (orange cells). The readouts give the same counts at full scale: 12 text tokens, a 512 × 512 image as 32 × 32 = 1024 tokens, and a 20-token caption."
      controls={
        <>
          <Choice label="task" value={values.task} options={TASKS} onChange={(v) => set({ task: v })} width="auto" />
          <NumberField
            label="image side $g$ (tokens)"
            value={values.side}
            onChange={(v) => set({ side: v })}
            min={1}
            max={5}
            step={1}
            integer
          />
          <Toggle
            label="full attention inside each image"
            value={values.bidirectional}
            onChange={(v) => set({ bidirectional: v })}
          />
        </>
      }
      readouts={[
        { label: 'sequence length (full scale)', value: formatNumber(full.length) },
        { label: 'targets in the loss', value: formatNumber(full.targets) },
        {
          label: 'share of loss targets that are image tokens or markers',
          value: `${full.targets ? Math.round((100 * full.image) / full.targets) : 0}%`,
        },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={1.25} build={buildStream} />
        <ResponsiveChart square build={buildMask} />
      </div>
    </FigureFrame>
  )
}
