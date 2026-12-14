import { useCallback, useMemo } from 'react'
import { cartesian, lines, columns } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { binomial as binomialLaw } from 'omai-engine/dists'
import { normalPdf } from 'omai-engine/numerics/special'
import { binomial, keyFromPath } from 'omai-engine/random'
import { arange, toFlat } from 'omai-engine/tensor'
import { twoProportionZ } from '../../_shared/ab'
import { zeroRange } from '../../_shared/figure-helpers'

const P_BINS = 20
const D_BINS = 30

/** The central 95% range of Binomial(N, α): how many A/A tests should come out significant. */
function expectedRange(experiments: number, alpha: number): [number, number] {
  // P(S ≤ k) for S ~ Binomial(N, α), at every k = 0, …, N.
  const cdf = toFlat(binomialLaw(experiments, alpha).cdf(arange(0, experiments + 1)))
  let lo = 0
  while (cdf[lo] < 0.025) lo++
  let hi = lo
  while (cdf[hi] < 0.975) hi++
  return [lo, hi]
}

/**
 * Many A/A experiments: both arms convert at the same rate, and each is analysed with the two-proportion z-test. The
 * p-values should be uniform, about α of them significant, and the observed differences spread as the formula says.
 */
export function AaSimulator() {
  const t = useTokens()
  const { values, set } = useParams({ n: 10000, rate: 0.05, experiments: 1000, alpha: 0.05, seed: 1 })
  const { n, rate, experiments, alpha, seed } = values

  const r = useMemo(() => {
    // Conversions in arms A and B of every experiment, one exact Binomial(n, p) draw each.
    const conversions = toFlat(binomial(keyFromPath(0, seed), n, rate, [experiments, 2]))
    const pValues: number[] = []
    const diffs: number[] = []
    let significant = 0
    let covered = 0
    for (let e = 0; e < experiments; e++) {
      const test = twoProportionZ(conversions[2 * e], n, conversions[2 * e + 1], n, alpha)
      pValues.push(test.p)
      diffs.push(test.diff)
      if (test.p < alpha) significant++
      if (test.ci[0] <= 0 && test.ci[1] >= 0) covered++
    }
    const sdTheory = Math.sqrt((2 * rate * (1 - rate)) / n)
    const meanDiff = diffs.reduce((s, d) => s + d, 0) / experiments
    const sdObserved = Math.sqrt(diffs.reduce((s, d) => s + (d - meanDiff) ** 2, 0) / (experiments - 1))

    const pCounts = new Array<number>(P_BINS).fill(0)
    for (const p of pValues) pCounts[Math.min(P_BINS - 1, Math.floor(p * P_BINS))]++
    const pBars = {
      x: pCounts.map((_, i) => (i + 0.5) / P_BINS),
      y: pCounts.map((c) => (c * P_BINS) / experiments),
    }

    // Differences in percentage points, against the normal curve the formula predicts.
    const span = 4 * sdTheory
    const width = (2 * span) / D_BINS
    const dCounts = new Array<number>(D_BINS).fill(0)
    for (const d of diffs) {
      const i = Math.floor((d + span) / width)
      if (i >= 0 && i < D_BINS) dCounts[i]++
    }
    const grid = Array.from({ length: 81 }, (_, i) => -span + (2 * span * i) / 80)
    const dBars = {
      x: dCounts.map((_, i) => 100 * (-span + (i + 0.5) * width)),
      y: dCounts.map((c) => c / (experiments * width * 100)),
      width: 100 * width,
    }
    const dCurve = {
      x: grid.map((d) => 100 * d),
      y: Array.from(toFlat(normalPdf(grid.map((d) => d / sdTheory))), (f) => f / (sdTheory * 100)),
    }
    return { significant, covered, sdTheory, sdObserved, pBars, dBars, dCurve }
  }, [n, rate, experiments, alpha, seed])

  const [lo, hi] = useMemo(() => expectedRange(experiments, alpha), [experiments, alpha])

  const pY = useHeldRange(zeroRange([...r.pBars.y, 1]))
  const buildP = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          columns([
            { x: r.pBars.x, height: r.pBars.y, width: 1 / P_BINS, name: 'A/A p-values', colour: t.tab0, opacity: 0.75 },
          ]),
          lines([{ name: 'uniform', x: [0, 1], y: [1, 1], colour: t.tab2, dash: 'dashed', width: 2 }]),
        ],
        { figure: fig, x: { label: 'p-value', limits: [0, 1] }, y: { label: 'density', limits: pY } },
      ),
    [r.pBars, pY, t],
  )
  const dX = useHeldRange(fitRange(r.dCurve.x, [0, 1], 0.04))
  const dY = useHeldRange(zeroRange([...r.dBars.y, ...r.dCurve.y]))
  const buildD = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          columns([
            {
              x: r.dBars.x,
              height: r.dBars.y,
              width: r.dBars.width,
              name: 'observed B − A',
              colour: t.tab0,
              opacity: 0.75,
            },
          ]),
          lines([{ name: '$\\mathcal{N}(0, 2p(1 - p)/n)$', ...r.dCurve, colour: t.tab1, width: 2 }]),
        ],
        {
          figure: fig,
          x: { label: 'observed B − A (percentage points)', limits: dX },
          y: { label: 'density', limits: dY },
        },
      ),
    [r.dBars, r.dCurve, dX, dY, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A thousand experiments with nothing to find"
      caption="Each experiment splits $n$ users per arm, both converting at the same rate $p$, and runs a two-sided two-proportion $z$-test. Left: the p-values are close to uniform, so the share below $\alpha$ is about $\alpha$; drag the line labelled $\alpha$. Right: the observed differences B − A, in percentage points, against the normal curve with standard deviation $\sqrt{2p(1 - p)/n}$. Differences of this size are what chance alone produces."
      controls={
        <>
          <NumberField
            label="users per arm $n$"
            value={n}
            onChange={(v) => set({ n: v })}
            min={500}
            max={50000}
            step={500}
            integer
          />
          <NumberField
            label="conversion rate $p$"
            value={rate}
            onChange={(v) => set({ rate: v })}
            min={0.01}
            max={0.5}
            step={0.01}
          />
          <NumberField
            label="experiments"
            value={experiments}
            onChange={(v) => set({ experiments: v })}
            min={100}
            max={2000}
            step={100}
            integer
          />
          <NumberField
            label="significance level $\alpha$"
            value={alpha}
            onChange={(v) => set({ alpha: v })}
            min={0.01}
            max={0.2}
            step={0.01}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} step={1} integer />
        </>
      }
      readouts={[
        { label: 'significant', value: `${r.significant} of ${experiments}` },
        { label: 'expected (95% range)', value: `${Math.round(alpha * experiments)} (${lo}–${hi})` },
        { label: 'intervals covering 0', value: `${((100 * r.covered) / experiments).toFixed(1)}%` },
        { label: 'sd of B − A, observed', value: `${formatNumber(100 * r.sdObserved)} pp` },
        { label: 'sd of B − A, formula', value: `${formatNumber(100 * r.sdTheory)} pp` },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          aspect={360 / 280}
          build={buildP}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={alpha}
              onChange={(v) => set({ alpha: Math.min(0.2, Math.max(0.01, Math.round(v * 100) / 100)) })}
              min={0.01}
              max={0.2}
              step={0.01}
              label="$\alpha$"
            />
          }
        />
        <ResponsiveChart aspect={360 / 280} build={buildD} />
      </div>
    </FigureFrame>
  )
}
