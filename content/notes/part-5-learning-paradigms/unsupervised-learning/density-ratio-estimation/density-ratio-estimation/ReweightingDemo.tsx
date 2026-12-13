import { useCallback, useMemo } from 'react'
import { cartesian, histogram as barsLayer, lines, rug } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  onGraph,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { normal } from 'omai-engine/dists'
import { histogram } from 'omai-engine/stats'
import { item, linspace, toFlat } from 'omai-engine/tensor'
import { drawSamples, logP, logPAt, logQAt, logRatioAt, type Shift } from '../_shared/ratio'

const LO = -4
const HI = 5
const X = toFlat(linspace(LO, HI, 361))
const EDGES = toFlat(linspace(LO, HI, 37))
const MIDS = EDGES.slice(1).map((e, i) => (e + EDGES[i]) / 2)

/** The quantity whose average under p the weighted q sample estimates. */
const TARGETS = {
  x: { label: '$x$', f: (x: number) => x },
  square: { label: '$x^2$', f: (x: number) => x * x },
  tail: { label: '$\\mathbb{1}\\{x > 1.5\\}$', f: (x: number) => (x > 1.5 ? 1 : 0) },
} as const
type Target = keyof typeof TARGETS
const TARGET_OPTIONS = (Object.keys(TARGETS) as Target[]).map((value) => ({ value, label: TARGETS[value].label }))

/** Snap to the old slider's step of 0.05 and keep the mean in [−2, 3]. */
const snapMean = (x: number) => Number((Math.round(Math.min(3, Math.max(-2, x)) / 0.05) * 0.05).toFixed(2))

/** E_p[f] for p = N(m, s²), from omai's normal distribution. */
function expectation(target: Target, s: Shift) {
  const p = normal(s.mean, s.sd)
  if (target === 'x') return item(p.mean())
  if (target === 'square') return item(p.variance()) + item(p.mean()) ** 2
  return 1 - item(p.cdf(1.5))
}

/**
 * A sample from q = N(0, 1), weighted by the true ratio r(x) = p(x)/q(x), stands in for a sample from
 * p = N(m, s²): its weighted histogram follows p, and weighted averages estimate expectations under p.
 */
export function ReweightingDemo() {
  const t = useTokens()
  const { values, set } = useParams({ mean: 1, sd: 0.6, n: 300, target: 'x' as Target, seed: 1 })
  const { mean, sd, target } = values
  const shift: Shift = useMemo(() => ({ mean, sd }), [mean, sd])

  const xq = useMemo(() => drawSamples(values.seed, 1, values.n, { mean: 0, sd: 1 }).xq, [values.seed, values.n])
  const weights = useMemo(() => logRatioAt(xq, shift).map(Math.exp), [xq, shift])

  const curves = useMemo(
    () => ({
      p: logPAt(X, shift).map(Math.exp),
      q: logQAt(X).map(Math.exp),
      r: logRatioAt(X, shift).map(Math.exp),
    }),
    [shift],
  )

  const bars = useMemo(() => {
    const plain = histogram(xq, { bins: EDGES, density: true })
    const weighted = histogram(xq, { bins: EDGES, weights, density: true })
    return { plain: toFlat(plain.counts), weighted: toFlat(weighted.counts) }
  }, [xq, weights])

  const f = TARGETS[target].f
  const n = xq.length
  const sumW = weights.reduce((a, w) => a + w, 0)
  const sumW2 = weights.reduce((a, w) => a + w * w, 0)
  const plainMean = xq.reduce((a, x) => a + f(x), 0) / n
  const weightedMean = xq.reduce((a, x, i) => a + weights[i] * f(x), 0) / n
  const selfNormalised = xq.reduce((a, x, i) => a + weights[i] * f(x), 0) / sumW
  const ess = (sumW * sumW) / sumW2

  // Each point's weight as a stem from 0 to r(x), one curve broken by NaN.
  const stems = useMemo(
    () => ({
      x: xq.flatMap((x) => [x, x, Number.NaN]),
      y: xq.flatMap((_, i) => [0, weights[i], Number.NaN]),
    }),
    [xq, weights],
  )
  const peak = Math.exp(logP(mean, shift))

  const buildDensities = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          barsLayer(MIDS, { bins: EDGES, weights: bars.plain, name: '$q$ sample', colour: t.tab0, opacity: 0.25 }),
          barsLayer(MIDS, {
            bins: EDGES,
            weights: bars.weighted,
            name: '$q$ sample weighted by $r$',
            colour: t.tab1,
            opacity: 0.35,
          }),
          lines([
            { name: '$q(x)$', x: X, y: curves.q, colour: t.tab0, width: 2 },
            { name: '$p(x)$', x: X, y: curves.p, colour: t.tab1, width: 2 },
          ]),
        ],
        {
          figure: fig,
          x: { label: '$x$', limits: [LO, HI] },
          y: { label: 'density', limits: { kind: 'auto', includeZero: true } },
        },
      ),
    [bars, curves, t],
  )

  const buildWeights = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'weight of each point', x: stems.x, y: stems.y, colour: t.tab1, width: 1 },
            { name: '$r(x)$', x: X, y: curves.r, colour: t.fg, width: 2 },
          ]),
          rug(xq, { name: '$q$ sample', colour: t.tab0 }),
        ],
        {
          figure: fig,
          x: { label: '$x$', limits: [LO, HI] },
          y: { label: '$r(x) = p(x) / q(x)$', limits: { kind: 'auto', includeZero: true } },
        },
      ),
    [stems, curves, xq, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Reweighting a sample from q into a sample from p"
      caption="Left: the denominator $q = \mathcal{N}(0, 1)$, the numerator $p$, a histogram of the sample from $q$, and the same histogram with each point weighted by $r(x)$. The weighted histogram follows $p$. Drag the peak of $p$ to move it. Right: the ratio $r(x)$ and the weight it gives each point of the sample, as a stem. When $p$ is narrower than $q$ the weights are bounded; when $p$ is wider, or moved far from $q$, a few points in the tail of $q$ carry most of the weight and the effective sample size collapses."
      controls={
        <>
          <NumberField
            label="standard deviation of $p$"
            value={sd}
            onChange={(v) => set({ sd: v })}
            min={0.3}
            max={1.6}
            step={0.05}
          />
          <NumberField
            label="points drawn from $q$"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={20}
            max={2000}
            integer
            ladder={[50, 300, 2000]}
          />
          <Select label="average of" value={target} options={TARGET_OPTIONS} onChange={(v) => set({ target: v })} />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={[
        { label: `$\\mathbb{E}_p$[${TARGETS[target].label}], exact`, value: formatNumber(expectation(target, shift)) },
        { label: 'plain average over the $q$ sample', value: formatNumber(plainMean) },
        { label: 'weighted average $(1/n) \\sum r f$', value: formatNumber(weightedMean) },
        { label: 'self-normalised $\\sum r f / \\sum r$', value: formatNumber(selfNormalised) },
        { label: 'effective sample size', value: `${formatNumber(ess)} of ${n}` },
        { label: 'largest weight', value: formatNumber(Math.max(...weights)) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 300}
          narrowAspect={350 / 300}
          build={buildDensities}
          overlay={
            <DraggablePoints
              points={[[mean, peak]]}
              colour={t.tab1}
              labels={['p']}
              constrain={onGraph(() => peak, [-2, 3])}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ mean: snapMean(p[0]) })
              }}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={720 / 300} narrowAspect={350 / 300} build={buildWeights} />
      </div>
    </FigureFrame>
  )
}
