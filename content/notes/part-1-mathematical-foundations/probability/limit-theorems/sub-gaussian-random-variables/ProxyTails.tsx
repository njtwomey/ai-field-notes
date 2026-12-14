import { useCallback, useMemo, useState } from 'react'
import { bernoulli, beta, uniform as uniformLaw } from 'omai-engine/dists'
import { binomial, keyFromPath, uniform } from 'omai-engine/random'
import { bernsteinBound, hoeffdingBound } from 'omai-engine/stats'
import { div, item, mean, mul, sin, square, toFlat } from 'omai-engine/tensor'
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
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const fmt = (v: number) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—')
const FLOOR = 1e-5
// The two bounds for the mean of n variables in [0, 1]: Hoeffding's needs only the range, Bernstein's the variance σ²
// and the bound |X − μ| ≤ 1.
const hoeffding = (n: number, t: number) => hoeffdingBound(n, t)
const bernstein = (n: number, variance: number, t: number) => bernsteinBound(n, variance, 1, t)
const TRIALS = 20_000
const LAWS = [
  { value: 'bernoulli', label: 'Bernoulli($p$)' },
  { value: 'uniform', label: 'uniform on $[0, 1]$' },
  { value: 'arcsine', label: 'arcsine on $[0, 1]$' },
] as const

type Law = (typeof LAWS)[number]['value']
/** The deviations t at which the simulated tail is read: 60 even points on (0, 0.5]. */
const THRESHOLDS = Array.from({ length: 60 }, (_, i) => (0.5 * (i + 1)) / 60)
/** Uniform draws per slice of the simulation. */
const CHUNK = 2_000_000

/** Each law on [0, 1]; the arcsine law is Beta(1/2, 1/2). */
const lawOf = (law: Law, p: number) =>
  law === 'bernoulli' ? bernoulli({ probs: p }) : law === 'uniform' ? uniformLaw(0, 1) : beta(0.5, 0.5)

/** The study the figure reads: the trial means, their law's mean, and the empirical two-sided tail at each t. */
type Study = { readonly t: number[]; readonly empirical: number[]; readonly means: number[]; readonly mean: number }

/** Means of n draws a slice at a time, so the page paints between slices (a generator stage of useJob). */
function* simulate(
  law: Law,
  p: number,
  n: number,
  trials: number,
  thresholds: readonly number[],
): Generator<number, Study, undefined> {
  const mu = item(lawOf(law, p).mean())
  const means: number[] = []
  if (law === 'bernoulli') {
    // The sum of n Bernoulli(p) draws is Binomial(n, p): one draw per trial.
    means.push(...toFlat(div(binomial(keyFromPath(0, 'sub-gaussian/proxy', 'bernoulli'), n, p, [trials]), n)))
  } else {
    const rows = Math.max(1, Math.floor(CHUNK / n))
    for (let r = 0; r < trials; r += rows) {
      const shape = [Math.min(rows, trials - r), n]
      const u = uniform(keyFromPath(0, 'sub-gaussian/proxy', law, r), shape)
      // The arcsine law on [0, 1] is the law of sin²(πU/2).
      const draws = law === 'uniform' ? u : square(sin(mul(u, Math.PI / 2)))
      means.push(...toFlat(mean(draws, 1)))
      yield r / trials
    }
  }
  const dev = means.map((m) => Math.abs(m - mu))
  const empirical = thresholds.map((t) => dev.filter((d) => d >= t - 1e-12).length / trials)
  return { t: [...thresholds], empirical, means, mean: mu }
}

/**
 * The tail of the mean of n variables in [0, 1], simulated, beside the sub-Gaussian (Hoeffding) bound, whose variance
 * proxy 1/4 is the same for every law on [0, 1], and Bernstein's bound, which uses the law's variance.
 */
export function ProxyTails() {
  const tk = useTokens()
  const { values: state, set } = useParams({ law: 'bernoulli' as Law, p: 0.1, n: 100, t: 0.1 })
  const { law } = state

  // The simulation runs in slices of a frame and is replaced when the law, p or n changes; the last
  // finished study stays drawn meanwhile.
  const stages = useMemo(
    () => [{ name: 'simulating', run: () => simulate(law, state.p, state.n, TRIALS, THRESHOLDS) }],
    [law, state.p, state.n],
  )
  const job = useJob<Study>({ stages, inputs: [law, state.p, state.n] })
  const [study, setStudy] = useState<Study | undefined>(undefined)
  if (job.phase === 'done' && job.result !== undefined && job.result !== study) setStudy(job.result)
  const stale = job.phase === 'running'

  const variance = item(lawOf(law, state.p).variance())
  const bounds = useMemo(
    () => ({
      hoeffding: THRESHOLDS.map((t) => Math.max(FLOOR, hoeffding(state.n, t))),
      bernstein: THRESHOLDS.map((t) => Math.max(FLOOR, bernstein(state.n, variance, t))),
    }),
    [variance, state.n],
  )
  // The share of simulated means at least t from μ, read at the handle (the study's curve is on a fixed grid).
  const simulatedAt = useMemo(() => {
    if (!study) return undefined
    let k = 0
    for (const v of study.means) if (Math.abs(v - study.mean) >= state.t - 1e-12) k++
    return k / study.means.length
  }, [study, state.t])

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
            { name: 'sub-Gaussian, proxy $1/4$ (Hoeffding)', x: THRESHOLDS, y: bounds.hoeffding, colour: tk.tab0 },
            {
              name: 'Bernstein, variance $\\sigma^2$',
              x: THRESHOLDS,
              y: bounds.bernstein,
              colour: tk.tab1,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'deviation $t$', limits: [0, 0.5] },
          y: { label: '$P(|\\bar{X} - \\mu| \\ge t)$', scale: 'log', limits: [FLOOR, 1] },
        },
      ),
    [study, stale, bounds, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="One variance proxy for every law on [0, 1]"
      caption="The probability that the mean of $n$ independent variables in $[0, 1]$ misses its mean $\mu$ by at least $t$, on a log scale. The simulated tail (ink, 20,000 means) sits under the sub-Gaussian bound $2e^{-2nt^2}$, whose variance proxy $1/4$ is the same for every law on $[0, 1]$, and under Bernstein's bound, which uses the law's variance $\sigma^2$. A fair coin ($p = 0.5$) has variance 1/4 and the sub-Gaussian bound tracks its tail. A Bernoulli law with $p$ near 0 or 1, the uniform law ($\sigma^2 = 1/12$) and the arcsine law ($\sigma^2 = 1/8$) have smaller variances; their tails fall faster than the proxy allows, and Bernstein's bound pulls ahead for small $t$. The simulated tail stops where no simulated mean deviated that far; bounds are floored at $10^{-5}$. Drag the deviation $t$ on the chart."
      controls={
        <>
          <Choice
            label="law of each variable"
            value={law}
            onChange={(v) => set({ law: v })}
            options={LAWS}
            width="auto"
          />
          {law === 'bernoulli' && (
            <NumberField
              label="Bernoulli $p$"
              value={state.p}
              onChange={(p) => set({ p })}
              min={0.02}
              max={0.98}
              step={0.01}
            />
          )}
          <NumberField
            label="variables averaged $n$"
            value={state.n}
            onChange={(n) => set({ n })}
            min={1}
            max={2000}
            integer
            ladder={[10, 100, 500]}
          />
          <NumberField
            label="deviation $t$"
            value={state.t}
            onChange={(t) => set({ t })}
            min={0.01}
            max={0.4}
            step={0.005}
          />
        </>
      }
      readouts={[
        { label: 'variance $\\sigma^2$', value: fmt(variance) },
        { label: 'sub-Gaussian proxy', value: '0.25' },
        { label: `simulated at $t$ = ${fmt(state.t)}`, value: simulatedAt === undefined ? '…' : fmt(simulatedAt) },
        { label: 'sub-Gaussian bound', value: fmt(hoeffding(state.n, state.t)) },
        { label: 'Bernstein bound', value: fmt(bernstein(state.n, variance, state.t)) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 340}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine
            colour={tk.tab2}
            axis="x"
            value={state.t}
            onChange={(t) => set({ t })}
            min={0.01}
            max={0.4}
            step={0.005}
            label="$t$"
          />
        }
      />
    </FigureFrame>
  )
}
