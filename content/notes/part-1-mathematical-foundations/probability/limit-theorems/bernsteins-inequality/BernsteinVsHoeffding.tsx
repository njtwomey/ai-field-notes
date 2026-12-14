import { useCallback, useMemo, useState } from 'react'
import { bernoulli } from 'omai-engine/dists'
import { binomial, keyFromPath } from 'omai-engine/random'
import { bernsteinBound, chernoffKlBound, hoeffdingBound } from 'omai-engine/stats'
import { div, item, toFlat } from 'omai-engine/tensor'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const STEP = 0.005
/** The deviations t at which the tails are read: 0.005, 0.010, …, 0.300. */
const THRESHOLDS = Array.from({ length: 60 }, (_, i) => Number(((i + 1) * STEP).toFixed(3)))
const FLOOR = 1e-6
const TRIALS = 20_000
const fmt = (v: number | undefined) =>
  v !== undefined && Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—'
const floored = (a: ArrayLike<number>) => Array.from(a, (v) => Math.max(FLOOR, v))
/**
 * The two-sided relative-entropy Chernoff bound on P(|X̄ₙ − p| ≥ t): the upper and lower one-sided bounds added (a side
 * beyond [0, 1] contributes nothing), capped at 1.
 */
const chernoff = (n: number, p: number, t: number) =>
  Math.min(1, (p + t <= 1 ? chernoffKlBound(n, p, p + t) : 0) + (p - t >= 0 ? chernoffKlBound(n, p, p - t) : 0))

/** The study the figure reads: the trial means and the empirical two-sided tail at each t. */
type Study = { readonly t: number[]; readonly empirical: number[] }

/**
 * TRIALS means of n Bernoulli(p) draws, as Binomial(n, p) counts over n (the law of the sum), and the share of them at
 * least t from p, at each t.
 */
function simulate(p: number, n: number): Study {
  const means = toFlat(div(binomial(keyFromPath(0, 'bernstein-vs-hoeffding'), n, p, [TRIALS]), n))
  const dev = means.map((m) => Math.abs(m - p))
  const empirical = THRESHOLDS.map((t) => dev.filter((d) => d >= t - 1e-12).length / TRIALS)
  return { t: THRESHOLDS, empirical }
}

/**
 * The simulated two-sided tail of a Bernoulli mean against Hoeffding's and Bernstein's bounds (and the relative-entropy
 * Chernoff bound).
 */
export function BernsteinVsHoeffding() {
  const tk = useTokens()
  const { values: state, set } = useParams({ p: 0.02, n: 200, t: 0.05 })
  const { p, n, t } = state

  // The simulation reruns when p or n changes; the last finished one stays drawn meanwhile.
  const stages = useMemo(() => [{ name: 'simulating', run: () => simulate(p, n) }], [p, n])
  const job = useJob<Study>({ stages, inputs: [p, n] })
  const [study, setStudy] = useState<Study | undefined>(undefined)
  if (job.phase === 'done' && job.result !== undefined && job.result !== study) setStudy(job.result)
  const stale = job.phase === 'running'

  const bounds = useMemo(() => {
    const variance = item(bernoulli({ probs: p }).variance())
    return {
      variance,
      hoeffding: THRESHOLDS.map((v) => hoeffdingBound(n, v)),
      bernstein: THRESHOLDS.map((v) => bernsteinBound(n, variance, 1, v)),
      chernoff: THRESHOLDS.map((v) => chernoff(n, p, v)),
    }
  }, [p, n])

  const at = Math.min(THRESHOLDS.length - 1, Math.max(0, Math.round(t / STEP) - 1))
  const empiricalAt = study?.empirical[at]

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            ...(study
              ? [
                  {
                    name: 'simulated',
                    x: study.t,
                    y: study.empirical.map((v) => (v > 0 ? v : NaN)),
                    colour: tk.fg,
                    markers: true,
                    opacity: stale ? 0.4 : 1,
                  },
                ]
              : []),
            { name: 'Bernstein', x: THRESHOLDS, y: floored(bounds.bernstein), colour: tk.tab0 },
            { name: 'Hoeffding', x: THRESHOLDS, y: floored(bounds.hoeffding), colour: tk.tab1 },
            { name: 'Chernoff (KL)', x: THRESHOLDS, y: floored(bounds.chernoff), colour: tk.tab2, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'deviation $t$', limits: [0, 0.3] },
          y: { label: '$P(|\\bar{X}_n - p| \\ge t)$', scale: 'log', limits: [FLOOR, 1] },
        },
      ),
    [study, stale, bounds, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Bernstein against Hoeffding"
      controls={
        <>
          <NumberField
            label="Bernoulli $p$"
            value={p}
            onChange={(v) => set({ p: v })}
            min={0.01}
            max={0.5}
            step={0.01}
          />
          <NumberField
            label="$n$ (variables per mean)"
            value={n}
            onChange={(v) => set({ n: v })}
            min={10}
            max={5000}
            integer
            ladder={[50, 200, 1000, 5000]}
          />
          <NumberField
            label="deviation $t$"
            value={t}
            onChange={(v) => set({ t: v })}
            min={STEP}
            max={0.3}
            step={STEP}
          />
        </>
      }
      readouts={[
        { label: 'variance $p(1 - p)$', value: fmt(bounds.variance) },
        {
          label: `simulated at $t$ = ${fmt(THRESHOLDS[at])}`,
          value: empiricalAt === undefined ? '…' : empiricalAt > 0 ? fmt(empiricalAt) : `< ${fmt(1 / TRIALS)}`,
        },
        { label: 'Bernstein', value: fmt(bounds.bernstein[at]) },
        { label: 'Hoeffding', value: fmt(bounds.hoeffding[at]) },
        { label: 'Hoeffding ÷ Bernstein', value: fmt((bounds.hoeffding[at] ?? NaN) / (bounds.bernstein[at] ?? NaN)) },
      ]}
      caption="The probability that the mean of $n$ Bernoulli($p$) draws misses $p$ by at least $t$, on a log scale. The simulated tail (20,000 means) stops where no trial deviated that far. Hoeffding's bound $2e^{-2nt^2}$ ignores the variance; Bernstein's $2e^{-nt^2/(2p(1-p) + 2t/3)}$ uses it, and the Chernoff bound uses the whole law. Lower $p$ to shrink the variance and watch Bernstein pull away from Hoeffding; raise $p$ to 0.5 and Hoeffding is slightly tighter. Drag $t$ on the chart. Bounds are floored at $10^{-6}$."
    >
      <ResponsiveChart
        aspect={720 / 320}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine
            colour={tk.tab3}
            axis="x"
            value={THRESHOLDS[at] ?? t}
            onChange={(v) => set({ t: Math.max(STEP, Math.min(0.3, v)) })}
            min={STEP}
            max={0.3}
            step={STEP}
            label="$t$"
          />
        }
      />
    </FigureFrame>
  )
}
