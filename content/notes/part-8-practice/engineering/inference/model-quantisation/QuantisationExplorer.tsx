import { useCallback, useMemo } from 'react'
import { cartesian, columns, segments } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Button } from '@/components/ui/button'
import { bestClip as searchClip, clippingError, sampleWeights, type WeightShape } from '../_shared/clipping-study'

const N = 5000
const BINS = 70
const RANGE = 6

type Shape = WeightShape
const SHAPES = [
  { value: 'gauss', label: 'Gaussian' },
  { value: 'laplace', label: 'Laplace' },
  { value: 'outliers', label: 'Gaussian + outliers' },
] as { value: Shape; label: string }[]

const CLIP = { min: 0.2, max: RANGE, step: 0.05 }

export function QuantisationExplorer() {
  const t = useTokens()
  const { values, set } = useParams({ shape: 'gauss' as Shape, bits: 4, clip: 3 })
  const weights = useMemo(() => sampleWeights(values.shape, N), [values.shape])
  const res = useMemo(() => clippingError(weights, values.bits, values.clip), [weights, values.bits, values.clip])

  const histogram = useMemo(() => {
    const width = (2 * RANGE) / BINS
    const counts = new Array<number>(BINS).fill(0)
    for (const x of weights) {
      const i = Math.floor((x + RANGE) / width)
      if (i >= 0 && i < BINS) counts[i]++
    }
    return {
      width,
      x: counts.map((_, i) => -RANGE + (i + 0.5) * width),
      y: counts.map((k) => k / (N * width)),
    }
  }, [weights])

  // One vertical tick per representable value; at 7 or 8 bits they merge into a band.
  const levels = useMemo(() => {
    const out: { from: readonly [number, number]; to: readonly [number, number] }[] = []
    for (let q = -res.qmax; q <= res.qmax; q++) out.push({ from: [q * res.s, 0], to: [q * res.s, 0.62] })
    return out
  }, [res.qmax, res.s])

  const bestClip = () => set({ clip: searchClip(weights, values.bits, CLIP.min, CLIP.max, CLIP.step) })

  const mse = res.total
  const setClip = (x: number) => set({ clip: Math.min(CLIP.max, Math.max(CLIP.min, Math.abs(x))) })

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          columns([
            {
              name: 'weights',
              x: histogram.x,
              height: histogram.y,
              width: histogram.width,
              colour: t.tab0,
              opacity: 0.75,
            },
          ]),
          segments(levels, { name: 'representable values', colour: t.muted, width: 1 }),
        ],
        {
          figure: fig,
          x: { label: 'weight value (standard deviations)', limits: [-RANGE, RANGE] },
          y: { label: 'density', limits: [0, 0.75] },
        },
      ),
    [histogram, levels, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Quantising 5,000 unit-variance weights"
      purpose="Change the bit width and drag the clipping range to trade clipping error against rounding error."
      caption="Grey ticks are the representable values of a symmetric $b$-bit quantiser with clipping range $[-c, c]$. Drag either dashed line to move $c$. A wide range keeps outliers but spaces the levels far apart; a narrow range packs the levels together but clips the tails. The best $c$ shrinks as the bit width falls."
      controls={
        <>
          <Choice
            label="weight distribution"
            value={values.shape}
            options={SHAPES}
            onChange={(v) => set({ shape: v })}
          />
          <NumberField
            label="bits $b$"
            value={values.bits}
            onChange={(v) => set({ bits: v })}
            min={2}
            max={8}
            step={1}
            integer
          />
          <NumberField
            label="clipping range $c$ (standard deviations)"
            value={values.clip}
            onChange={(v) => set({ clip: v })}
            min={CLIP.min}
            max={CLIP.max}
            step={CLIP.step}
          />
          <Button variant="outline" size="sm" onClick={bestClip}>
            Minimise MSE over c
          </Button>
        </>
      }
      readouts={[
        { label: '$s = c / (2^{b-1} - 1)$', value: formatNumber(res.s) },
        { label: 'rounding MSE inside $[-c, c]$', value: formatNumber(res.rounding) },
        { label: '$s^2/12$ prediction', value: formatNumber((res.s * res.s) / 12) },
        { label: 'clipping MSE per weight', value: formatNumber(res.clipping) },
        { label: 'total MSE', value: formatNumber(mse) },
        { label: 'SQNR', value: `${formatNumber(res.sqnr)} dB` },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 300}
        narrowAspect={1.6}
        build={build}
        overlay={
          <>
            <DraggableLine
              colour={t.tab1}
              axis="x"
              value={values.clip}
              onChange={setClip}
              min={0}
              max={RANGE}
              label="$+c$"
            />
            <DraggableLine
              colour={t.tab1}
              axis="x"
              value={-values.clip}
              onChange={setClip}
              min={-RANGE}
              max={0}
              label="$-c$"
            />
          </>
        }
      />
    </FigureFrame>
  )
}
