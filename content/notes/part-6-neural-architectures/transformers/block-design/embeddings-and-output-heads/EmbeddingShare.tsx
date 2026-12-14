import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { headFlopShare, PUBLISHED, vocabularyShare } from '../_shared/vocab-share'

// The x axis is log10 of the vocabulary size, from 1,000 to 1,000,000 tokens.
const LOG_V = Array.from({ length: 121 }, (_, i) => 3 + i * 0.025)
const PRESETS = [...PUBLISHED.map((m) => ({ value: m.id, label: m.label })), { value: 'custom', label: 'custom' }]
const tickLabel = (v: number) => {
  const n = 10 ** v
  return n >= 1e6 ? `${formatNumber(n / 1e6)}M` : `${formatNumber(n / 1e3)}k`
}
const percent = (v: number) => `${formatNumber(100 * v)}%`

/** Share of parameters in the vocabulary matrices against the vocabulary size, tied against untied. */
export function EmbeddingShare() {
  const tk = useTokens()
  const { values, set } = useParams({ preset: 'llama3' as string, d: 4096, L: 32, V: 128256 })
  const { d, L, V } = values
  const model = PUBLISHED.find((m) => m.id === values.preset)
  const curves = useMemo(
    () => ({
      tied: LOG_V.map((lv) => vocabularyShare(10 ** lv, d, L, true)),
      untied: LOG_V.map((lv) => vocabularyShare(10 ** lv, d, L, false)),
    }),
    [d, L],
  )

  const build = useCallback(
    (fig: Figure) => {
      const marks: PointSet[] = []
      if (model)
        marks.push(
          {
            name: `${model.label}, published`,
            x: [Math.log10(model.V)],
            y: [model.vocab / model.total],
            colour: tk.fg,
            symbol: 'diamond',
            size: 11,
          },
          {
            name: 'label',
            x: [Math.log10(model.V)],
            y: [model.vocab / model.total],
            symbol: 'none',
            labels: [`${model.label} (${model.tied ? 'tied' : 'untied'})`],
            labelPosition: 'top',
            labelOffset: [0, -6],
          },
        )
      return cartesian(
        [
          lines([
            { name: 'tied: one $V \\times d$ matrix', x: LOG_V, y: curves.tied, colour: tk.tab0 },
            { name: 'untied: two $V \\times d$ matrices', x: LOG_V, y: curves.untied, colour: tk.tab1 },
          ]),
          ...(marks.length > 0 ? [points(marks)] : []),
        ],
        {
          figure: fig,
          x: { label: 'vocabulary size $V$', limits: [3, 6], ticks: { interval: 1 }, format: tickLabel },
          y: { label: 'share of parameters in vocabulary matrices', limits: [0, 1], format: 'percent' },
        },
      )
    },
    [curves, model, tk],
  )

  const pick = (id: string) => {
    const m = PUBLISHED.find((p) => p.id === id)
    set(m ? { preset: id, d: m.d, L: m.L, V: m.V } : { preset: id })
  }
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Parameters in the embedding and the output head"
      purpose="Change the vocabulary size, width and depth to see how much of a model its vocabulary matrices hold, tied and untied."
      caption="The share of all parameters held by the vocabulary matrices, for a model of width $d$ and $L$ blocks of about $12d^2$ parameters each, with one shared matrix (tied) or separate input and output matrices (untied). The share rises with $V$ and falls with $d$ and $L$, because the blocks grow as $Ld^2$ and the vocabulary matrices as $Vd$. The diamond marks the published share of the selected model; the curves use the $12d^2$ approximation, so a model with a wider feed-forward layer or grouped-query attention sits a little off its curve. Drag the vertical line to change $V$."
      controls={
        <>
          <Select label="model" value={values.preset} options={PRESETS} onChange={pick} />
          <NumberField
            label="width $d$"
            value={d}
            onChange={(v) => set({ d: v, preset: 'custom' })}
            min={64}
            max={16384}
            step={64}
            integer
            ladder={[768, 2304, 4096, 8192]}
          />
          <NumberField
            label="blocks $L$"
            value={L}
            onChange={(v) => set({ L: v, preset: 'custom' })}
            min={1}
            max={128}
            step={1}
            integer
            ladder={[12, 26, 32, 80]}
          />
          <NumberField
            label="vocabulary $V$"
            value={V}
            onChange={(v) => set({ V: v, preset: 'custom' })}
            min={1000}
            max={1000000}
            step={1}
            integer
            ladder={[32000, 50257, 128256, 256128]}
          />
        </>
      }
      readouts={[
        { label: '$V \\times d$, one matrix', value: `${formatNumber((V * d) / 1e6)} M` },
        { label: 'share, tied', value: percent(vocabularyShare(V, d, L, true)) },
        { label: 'share, untied', value: percent(vocabularyShare(V, d, L, false)) },
        { label: 'head share of forward FLOPs per token', value: percent(headFlopShare(V, d, L)) },
        ...(model ? [{ label: `${model.label}, published`, value: percent(model.vocab / model.total) }] : []),
      ]}
    >
      <ResponsiveChart
        aspect={720 / 300}
        narrowAspect={1.3}
        build={build}
        overlay={
          <DraggableLine
            axis="x"
            value={Math.log10(V)}
            onChange={(lv) => set({ V: Math.round(10 ** Math.min(6, Math.max(3, lv))), preset: 'custom' })}
            min={3}
            max={6}
            step={0.005}
            label="$V$"
            colour={tk.tab2}
          />
        }
      />
    </FigureFrame>
  )
}
