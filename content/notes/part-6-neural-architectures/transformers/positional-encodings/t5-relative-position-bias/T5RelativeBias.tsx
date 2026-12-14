import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { fitRange } from 'omai-render/figure'
import { causalMask } from 'omai-engine/nn'
import { toFlat } from 'omai-engine/tensor'
import { t5RelativeBuckets } from '../_shared/t5-bucket'

const BIAS_T = 24
const range = (n: number) => Array.from({ length: n }, (_, i) => i)
const POS = range(BIAS_T)

export function T5RelativeBias() {
  const tk = useTokens()
  const { values, set } = useParams({ buckets: 32, maxDistance: 128, bidirectional: true as boolean })
  const { buckets, maxDistance, bidirectional } = values
  const options = useMemo(() => ({ buckets, maxDistance, bidirectional }), [buckets, maxDistance, bidirectional])

  const grid = useMemo(() => {
    const b = t5RelativeBuckets(
      POS.flatMap((p) => POS.map((q) => q - p)),
      options,
    )
    const mask = options.bidirectional ? null : toFlat(causalMask(BIAS_T))
    return range(BIAS_T)
      .map((i) => range(BIAS_T).map((j) => (!mask || mask[i * BIAS_T + j] ? b[i * BIAS_T + j] : NaN)))
      .reverse()
  }, [options])

  const offsets = useMemo(() => {
    const span = Math.min(128, maxDistance + 16)
    return range(2 * span + 1).map((r) => r - span)
  }, [maxDistance])

  const curve = useMemo(() => {
    const b = t5RelativeBuckets(offsets, options)
    return offsets.map((r, i) => (!options.bidirectional && r > 0 ? NaN : b[i]))
  }, [offsets, options])

  const [atMinus1, atMinus10, atMinus100] = t5RelativeBuckets([-1, -10, -100], options)
  const exactHalf = Math.floor((bidirectional ? Math.floor(buckets / 2) : buckets) / 2)

  const matrix = useCallback(
    (fig: Figure) =>
      cartesian([heatmap(grid, { x: POS, y: POS, smooth: 'cells', ramp: palette.sequential, label: 'bucket' })], {
        figure: fig,
        aspect: 'equal',
        x: { label: 'key position $j$', limits: [-0.5, BIAS_T - 0.5] },
        y: {
          label: 'query position $i$ (top: 0)',
          limits: [-0.5, BIAS_T - 0.5],
          format: (v) => String(BIAS_T - 1 - v),
        },
      }),
    [grid],
  )
  const steps = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: 'bucket index', x: offsets, y: curve, colour: tk.tab0 }])], {
        figure: fig,
        legend: false,
        x: { label: 'relative offset (key − query)', limits: fitRange(offsets, [0, 1], 0.02) },
        y: { label: 'bucket index $\\beta(j - i)$', limits: [0, buckets] },
      }),
    [offsets, curve, buckets, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="T5 relative position bucketing"
      purpose="T5 assigns relative offsets to discrete buckets: small offsets are exact (1 bucket per integer shift), medium offsets are pooled logarithmically (wider buckets further out), and all offsets beyond the max distance share the final bucket."
      controls={
        <ControlPanel title="Buckets" columns={3} collapsible={false}>
          <NumberField
            label="buckets $B$"
            value={buckets}
            onChange={(v) => set({ buckets: v })}
            min={8}
            max={64}
            step={8}
            integer
          />
          <NumberField
            label="max distance"
            value={maxDistance}
            onChange={(v) => set({ maxDistance: v })}
            min={16}
            max={256}
            step={16}
            integer
          />
          <Toggle label="bidirectional (encoder)" value={bidirectional} onChange={(v) => set({ bidirectional: v })} />
        </ControlPanel>
      }
      readouts={[
        { label: 'exact bucket threshold', value: `|r| < ${exactHalf}` },
        { label: 'logarithmic range', value: `${exactHalf} ≤ |r| < ${maxDistance}` },
        { label: 'bucket at offset −1', value: String(atMinus1) },
        { label: 'bucket at offset −10', value: String(atMinus10) },
        { label: 'bucket at offset −100', value: String(atMinus100) },
      ]}
      caption="Left: Toeplitz bucket assignment matrix over 24 tokens. Each diagonal has constant relative distance, mapping to identical bucket indices. With bidirectional off (causal), the upper triangle $j > i$ is omitted. Right: bucket index against the relative offset $j - i$. Near zero each offset has its own bucket (a 1:1 staircase); further out the buckets widen logarithmically, and every offset beyond the max distance shares the last bucket."
    >
      <div className="grid gap-4 lg:grid-cols-2">
        <ResponsiveChart className="min-w-0" square build={matrix} />
        <ResponsiveChart className="min-w-0" aspect={1} build={steps} />
      </div>
    </FigureFrame>
  )
}
