import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { Choice, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'
import { bars, plotAspect, segmentCurve } from '../../../_shared/figure-helpers'

const N = 20000
const LO = -50
const HI = 30
const BIN = 1

type Format = 'fp16' | 'bf16'
const FORMATS = [
  { value: 'fp16', label: 'fp16' },
  { value: 'bf16', label: 'bf16' },
] as { value: Format; label: string }[]

/** log2 of the smallest subnormal, smallest normal and largest finite value. */
const LIMITS: Record<Format, { sub: number; normal: number; max: number }> = {
  fp16: { sub: -24, normal: -14, max: Math.log2(65504) },
  bf16: { sub: -133, normal: -126, max: 128 },
}

/** Illustrative gradient magnitudes: log2 |g| roughly normal around 2^-22, as for activation gradients deep in a net. */
const LOG_G = toFlat(new Generator(3).normal([N], -22, 5))

export function LossScaling() {
  const t = useTokens()
  const { values, set } = useParams({ format: 'fp16' as Format, k: 0 })
  const lim = LIMITS[values.format]

  const { xs, counts, under, sub, over } = useMemo(() => {
    const bins = Math.round((HI - LO) / BIN)
    const counts = [0, 1, 2].map(() => new Array<number>(bins).fill(0))
    let under = 0
    let sub = 0
    let over = 0
    for (const v of LOG_G) {
      const x = v + values.k
      // Magnitudes below half the smallest subnormal round to zero.
      const cls = x < lim.sub - 1 ? 0 : x > lim.max ? 2 : 1
      if (cls === 0) under++
      else if (cls === 2) over++
      else if (x < lim.normal) sub++
      const i = Math.floor((Math.min(Math.max(x, LO), HI - 1e-9) - LO) / BIN)
      counts[cls][i]++
    }
    const xs = counts[0].map((_, i) => LO + (i + 0.5) * BIN)
    return { xs, counts: counts.map((c) => c.map((k) => k / N)), under: under / N, sub: sub / N, over: over / N }
  }, [values.k, lim])

  const bounds = useMemo(
    () =>
      segmentCurve(
        [lim.sub, lim.normal, lim.max]
          .filter((v) => v > LO && v < HI)
          .map((v) => ({ from: [v, 0] as const, to: [v, 0.09] as const })),
      ),
    [lim],
  )

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...bars({ name: 'rounds to zero', x: xs, y: counts[0], width: BIN, colour: t.muted }),
          ...bars({ name: 'representable', x: xs, y: counts[1], width: BIN, colour: t.tab0 }),
          ...bars({ name: 'overflows to inf', x: xs, y: counts[2], width: BIN, colour: t.tab1 }),
          lines([{ name: 'format limits', ...bounds, colour: t.muted, width: 1 }]),
        ],
        {
          figure: fig,
          x: { label: 'log2 |scaled gradient|', limits: [LO, HI] },
          y: { label: 'fraction of values', limits: [0, 0.1] },
        },
      ),
    [xs, counts, bounds, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Loss scaling shifts gradients into the representable range"
      purpose="Change the loss scale and the number format to see which scaled gradients underflow, lose precision or overflow."
      controls={
        <>
          <Choice label="format" value={values.format} options={FORMATS} onChange={(v) => set({ format: v })} />
          <NumberField
            label="loss scale exponent k (scale 2^k)"
            value={values.k}
            onChange={(v) => set({ k: v })}
            min={0}
            max={32}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'round to zero', value: `${formatNumber(100 * under)}%` },
        { label: 'subnormal (reduced precision)', value: `${formatNumber(100 * sub)}%` },
        { label: 'overflow', value: `${formatNumber(100 * over)}%` },
      ]}
      caption="A histogram of 20,000 illustrative gradient magnitudes on a log2 scale, after multiplying the loss by 2^k. Grey lines mark the smallest subnormal, the smallest normal and the largest finite number of the format. In fp16 many unscaled gradients round to zero; a scale of about 2^8 to 2^16 rescues them without overflow. bf16 has the exponent range of fp32 and needs no scaling."
    >
      <ResponsiveChart aspect={plotAspect(300)} narrowAspect={1.6} build={build} />
    </FigureFrame>
  )
}
