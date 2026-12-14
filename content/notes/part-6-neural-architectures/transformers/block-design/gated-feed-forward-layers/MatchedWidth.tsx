import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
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
import { ffnParameters, matchedWidth } from '../_shared/glu-units'

const RATIOS = Array.from({ length: 101 }, (_, i) => 1 + i * 0.05)
const MULTIPLES = [1, 64, 128, 256].map((m) => ({ value: String(m), label: m === 1 ? 'none' : String(m) }))
const millions = (v: number) => `${formatNumber(v / 1e6)} M`

/** Parameters of a ReLU and a gated feed-forward layer against the hidden width, and the width that matches them. */
export function MatchedWidth() {
  const tk = useTokens()
  const { values, set } = useParams({ d: 4096, multiple: '256', ratio: 8 / 3 })
  const d = values.d
  const m = Number(values.multiple)
  const matchedH = matchedWidth(d, m)
  const relu4 = ffnParameters(d, 4 * d, false)
  const chosenH = Math.round(values.ratio * d)
  const chosen = ffnParameters(d, chosenH, true)
  const curves = useMemo(() => ({ relu: RATIOS.map((r) => 2 * r), gated: RATIOS.map((r) => 3 * r) }), [])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'ReLU layer, two matrices', x: RATIOS, y: curves.relu, colour: tk.tab0 },
            { name: 'gated layer, three matrices', x: RATIOS, y: curves.gated, colour: tk.tab1 },
            { name: 'ReLU layer at $4d$', x: [1, 6], y: [8, 8], colour: tk.muted, dash: 'dashed' },
          ]),
          points([{ name: 'equal parameters', x: [4, 8 / 3], y: [8, 8], colour: tk.fg, symbol: 'diamond', size: 10 }]),
        ],
        {
          figure: fig,
          x: { label: 'hidden width / $d$', limits: [1, 6] },
          y: { label: 'parameters / $d^2$', limits: [0, 18] },
        },
      ),
    [curves, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The parameter-matched hidden width"
      purpose="Move the gated layer's hidden width to compare its parameters with the standard 4d ReLU layer; change d and the rounding to see the widths models use."
      caption="Parameters of one feed-forward layer, in units of $d^2$, against its hidden width in units of $d$. The ReLU layer has two matrices and grows as $2 \times$ (width$/d$); the gated layer has three and grows as $3 \times$ (width$/d$). The diamonds mark equal parameters: a gated layer of width $8d/3$ has the $8d^2$ parameters of a ReLU layer of width $4d$, and the same FLOPs per token. Drag the vertical line to choose a gated width; the readouts give the exact counts at the chosen $d$, and the matched width rounded up to the chosen multiple."
      controls={
        <>
          <NumberField
            label="model width $d$"
            value={values.d}
            onChange={(v) => set({ d: v })}
            min={64}
            max={16384}
            step={64}
            integer
            ladder={[768, 2048, 4096, 8192]}
          />
          <Select
            label="round hidden width up to a multiple of"
            value={values.multiple}
            options={MULTIPLES}
            onChange={(v) => set({ multiple: v })}
          />
        </>
      }
      readouts={[
        { label: 'ReLU layer, width $4d$', value: millions(relu4) },
        { label: 'matched gated width', value: `${matchedH} ($8d/3$ = ${formatNumber((8 * d) / 3)})` },
        { label: 'gated layer at matched width', value: millions(ffnParameters(d, matchedH, true)) },
        { label: 'chosen gated width', value: String(chosenH) },
        { label: 'chosen gated layer / ReLU $4d$', value: formatNumber(chosen / relu4) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine
            axis="x"
            value={values.ratio}
            onChange={(v) => set({ ratio: Math.min(6, Math.max(1, v)) })}
            min={1}
            max={6}
            step={1 / 24}
            label="gated width / $d$"
            colour={tk.tab1}
          />
        }
      />
    </FigureFrame>
  )
}
