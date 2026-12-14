import { useCallback, useMemo } from 'react'
import { cartesian, lines, rug } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  onGraph,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'
import { drawSamples, kdeLogDensity, kdeLogRatio, logP, logQ, logRatio, type Shift } from '../_shared/ratio'

const LO = -4
const HI = 5
const X = toFlat(linspace(LO, HI, 241))
const Y_RANGE: [number, number] = [-10, 6]
const clampY = (v: number) => Math.min(Y_RANGE[1] + 2, Math.max(Y_RANGE[0] - 2, v))

/** Many draws as one curve broken by NaN, so they share a legend entry and a colour. */
function joined(lines: readonly number[][]) {
  const x: number[] = []
  const y: number[] = []
  for (const line of lines) {
    x.push(...X, NaN)
    y.push(...line.map(clampY), NaN)
  }
  return { x, y }
}

/** Snap to the old slider's step of 0.05 and keep the mean in [−2, 3]. */
const snapMean = (x: number) => Number((Math.round(Math.min(3, Math.max(-2, x)) / 0.05) * 0.05).toFixed(2))

/**
 * The plug-in estimate log p̂ − log q̂ from two kernel density estimates, over repeated draws of both samples, against
 * the true log ratio. Inside the bulk of q the quotient is close; where either sample runs out, the two estimated tails
 * divide into a ratio set by the bandwidth and the last few points, not by p and q.
 */
export function DividingDensities() {
  const t = useTokens()
  const { values, set } = useParams({ mean: 1, sd: 0.6, n: 200, scale: 1, draws: 8, seed: 1 })
  const { mean, sd, n, scale, draws, seed } = values
  const shift: Shift = useMemo(() => ({ mean, sd }), [mean, sd])

  const truth = useMemo(
    () => ({
      logR: X.map((x) => logRatio(x, shift)),
      logP: X.map((x) => logP(x, shift)),
      logQ: X.map((x) => logQ(x)),
    }),
    [shift],
  )

  // One pair of samples per draw; the first is also shown as rugs and as its two density estimates.
  const runs = useMemo(
    () =>
      Array.from({ length: draws }, (_, k) => {
        const { xp, xq } = drawSamples(seed * 1000 + k, n, n, shift)
        return { xp, xq, logR: kdeLogRatio(xp, xq, X, scale) }
      }),
    [draws, seed, n, scale, shift],
  )
  const first = runs[0]
  const estimates = useMemo(
    () => ({ logP: kdeLogDensity(first.xp, X, scale), logQ: kdeLogDensity(first.xq, X, scale) }),
    [first, scale],
  )

  const joinedLines = useMemo(() => joined(runs.map((r) => r.logR)), [runs])

  // Mean absolute error of log r̂, inside the central 95% of q (|x| ≤ 1.96) and outside it, over the draws.
  const errors = useMemo(() => {
    let inner = 0
    let outer = 0
    let ni = 0
    let no = 0
    for (const r of runs)
      X.forEach((x, i) => {
        const e = Math.abs(r.logR[i] - truth.logR[i])
        if (Math.abs(x) <= 1.96) {
          inner += e
          ni++
        } else {
          outer += e
          no++
        }
      })
    return { inner: inner / ni, outer: outer / no }
  }, [runs, truth])

  // The marker sits on the true log ratio at x = mean of p, which moves with the mean: log r(m) = m²/2 − log s.
  const peakAt = useCallback((x: number) => logRatio(x, { mean: x, sd }), [sd])
  const peak = peakAt(mean)

  const buildDensities = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: '$\\log q(x)$', x: X, y: truth.logQ, colour: t.tab0, width: 2, dash: 'dashed' },
            { name: '$\\log p(x)$', x: X, y: truth.logP, colour: t.tab1, width: 2, dash: 'dashed' },
            { name: '$\\log \\hat{q}(x)$', x: X, y: estimates.logQ, colour: t.tab0, width: 2 },
            { name: '$\\log \\hat{p}(x)$', x: X, y: estimates.logP, colour: t.tab1, width: 2 },
          ]),
          rug(first.xq, { name: '$q$ sample', colour: t.tab0 }),
          rug(first.xp, { name: '$p$ sample', colour: t.tab1 }),
        ],
        { figure: fig, x: { label: 'x', limits: [LO, HI] }, y: { label: 'log density', limits: [-12, 1] } },
      ),
    [truth, estimates, first, t],
  )

  const buildRatios = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: '$\\log \\hat{p} - \\log \\hat{q}$, one per draw',
              x: joinedLines.x,
              y: joinedLines.y,
              colour: t.tab2,
              width: 1,
              opacity: 0.45,
            },
            { name: '$\\log r(x)$', x: X, y: truth.logR, colour: t.fg, width: 2 },
          ]),
        ],
        { figure: fig, x: { label: 'x', limits: [LO, HI] }, y: { label: '$\\log r(x)$', limits: Y_RANGE } },
      ),
    [joinedLines, truth, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Dividing two density estimates"
      caption="Left: for one draw, the kernel density estimates of $p$ (orange) and $q$ (blue) on a log scale, with the true log densities dashed and each sample as a rug. Each estimate follows its density near its sample and falls off as a Gaussian of the bandwidth beyond it. Right: the log of their quotient for each repeated draw (thin green lines) against the true log ratio (ink). Drag the marker on the true curve to move the mean of $p$. In the bulk of $q$ the quotient is close; in the tails it is the ratio of two kernel tails, set by the bandwidth and the last few points of each sample, and it swings by orders of magnitude from draw to draw."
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
            label="points in each sample"
            value={n}
            onChange={(v) => set({ n: v })}
            min={20}
            max={2000}
            integer
            ladder={[50, 200, 2000]}
          />
          <NumberField
            label="bandwidth (× Scott's rule)"
            value={scale}
            onChange={(v) => set({ scale: v })}
            min={0.25}
            max={3}
            step={0.05}
          />
          <NumberField
            label="repeated draws"
            value={draws}
            onChange={(v) => set({ draws: v })}
            min={1}
            max={40}
            integer
            ladder={[1, 8, 40]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={[
        { label: 'mean $|\\text{error}|$ of $\\log \\hat{r}$, $|x| \\le 1.96$', value: formatNumber(errors.inner) },
        { label: 'mean $|\\text{error}|$ of $\\log \\hat{r}$, $|x| > 1.96$', value: formatNumber(errors.outer) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / 300} narrowAspect={350 / 300} build={buildDensities} />
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 300}
          narrowAspect={350 / 300}
          build={buildRatios}
          overlay={
            <DraggablePoints
              points={[[mean, peak]]}
              colour={t.tab3}
              labels={['p']}
              constrain={onGraph(peakAt, [-2, 3])}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ mean: snapMean(p[0]) })
              }}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
