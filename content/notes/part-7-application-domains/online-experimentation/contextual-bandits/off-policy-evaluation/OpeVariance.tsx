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
  useHeldRange,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { Generator, keyFromPath } from 'omai-engine/random'
import { BEST_VALUE, bestPolicy, estimate, logData, type Estimates, type RewardModel } from '../_shared/ope'
import { decadeRange } from '../../_shared/held'

const EPS_GRID = [0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.45, 0.6, 0.8, 1]
const REPS = 120
const SIZES = ['200', '1000', '5000'] as const
type Size = (typeof SIZES)[number]
type Key = 'ips' | 'snips' | 'dm' | 'dr'
const SIZE_OPTIONS: { value: Size; label: string }[] = SIZES.map((v) => ({
  value: v,
  label: Number(v).toLocaleString(),
}))
const MODELS: { value: RewardModel; label: string }[] = [
  { value: 'constant', label: 'constant per arm (wrong)' },
  { value: 'linear', label: 'linear in $x$ (right)' },
]
const ESTIMATORS: { key: Key; label: string; short: string; slot: number }[] = [
  { key: 'ips', label: 'IPS', short: 'IPS', slot: 0 },
  { key: 'snips', label: 'SNIPS', short: 'SNIPS', slot: 1 },
  { key: 'dm', label: 'direct method', short: 'DM', slot: 2 },
  { key: 'dr', label: 'doubly robust', short: 'DR', slot: 3 },
]

/** REPS independent logs of size n at exploration rate ε, each reduced to the four estimates. */
function replicate(n: number, eps: number, model: RewardModel, seed: number): Estimates[] {
  return Array.from({ length: REPS }, (_, j) =>
    estimate(logData(n, eps, new Generator(keyFromPath(0, seed * 7919 + j * 31 + 1))), bestPolicy, model),
  )
}

const rmse = (xs: number[]) => Math.sqrt(xs.reduce((acc, v) => acc + (v - BEST_VALUE) ** 2, 0) / xs.length)
const meanOf = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length

/**
 * Sampling distributions of IPS, SNIPS, the direct method and doubly robust estimates of a target policy's value, as
 * the logging policy's overlap with the target shrinks.
 */
export function OpeVariance() {
  const tk = useTokens()
  const { values: state, set } = useParams({
    eps: 0.1,
    size: '1000' as Size,
    model: 'constant' as RewardModel,
    seed: 1,
  })
  const n = Number(state.size)

  const curves = useMemo(
    () =>
      EPS_GRID.map((e) => {
        const reps = replicate(n, e, state.model, state.seed)
        return Object.fromEntries(ESTIMATORS.map(({ key }) => [key, rmse(reps.map((r) => r[key]))])) as Record<
          Key,
          number
        >
      }),
    [n, state.model, state.seed],
  )
  const reps = useMemo(
    () => replicate(n, state.eps, state.model, state.seed + 1000),
    [n, state.eps, state.model, state.seed],
  )

  const rmseRange = useHeldRange(decadeRange(curves.flatMap((c) => ESTIMATORS.map(({ key }) => c[key]))))
  const stripRange = useHeldRange(
    fitRange([BEST_VALUE, ...reps.flatMap((r) => ESTIMATORS.map(({ key }) => r[key]))], [0, 1], 0.04),
  )

  const buildRmse = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            ESTIMATORS.map(({ key, label, slot }) => ({
              name: label,
              x: EPS_GRID,
              y: curves.map((c) => c[key]),
              colour: [tk.tab0, tk.tab1, tk.tab2, tk.tab3][slot],
              width: 2,
            })),
          ),
        ],
        {
          figure: fig,
          x: { label: 'logging exploration $\\varepsilon$', limits: [0, 1] },
          y: { label: 'RMSE', scale: 'log', limits: rmseRange },
        },
      ),
    [curves, rmseRange, tk],
  )
  // Strip plot: each replicate's estimate, spread horizontally around its estimator's position.
  const buildStrip = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points(
            ESTIMATORS.map(({ key, label, slot }, i) => ({
              name: label,
              x: reps.map((_, j) => i + 1 + 0.6 * (((j * 0.618034) % 1) - 0.5)),
              y: reps.map((r) => r[key]),
              colour: [tk.tab0, tk.tab1, tk.tab2, tk.tab3][slot],
            })),
          ),
          lines([
            {
              name: 'true value $V(\\pi)$',
              x: [0.5, 4.5],
              y: [BEST_VALUE, BEST_VALUE],
              colour: tk.fg,
              width: 2,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          x: {
            label: 'estimator',
            limits: [0.5, 4.5],
            ticks: { interval: 1 },
            format: (v) => (Number.isInteger(v) ? (ESTIMATORS[v - 1]?.short ?? '') : ''),
          },
          y: { label: 'estimate of $V(\\pi)$', limits: stripRange },
        },
      ),
    [reps, stripRange, tk],
  )
  const ess = meanOf(reps.map((r) => r.ess))

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Estimator error and overlap"
      caption="A target policy (the best policy for three arms whose mean reward is linear in a context $x$) is evaluated from logs of a policy that plays a poor arm with probability $1 - \varepsilon$ and a uniformly random arm otherwise. With small $\varepsilon$ the target's actions are rarely logged, so importance weights reach $3/\varepsilon$. Left: root-mean-squared error of each estimator over 120 simulated logs, on a log scale; drag the guide to set $\varepsilon$. Right: the 120 estimates at that $\varepsilon$ against the true value. IPS is unbiased but its spread explodes as overlap shrinks, and it can exceed 1. SNIPS trades a small bias for much less spread. The direct method (DM) with a constant-per-arm model is stable but biased whatever $\varepsilon$; with the correct linear model it is nearly exact. Doubly robust (DR) corrects the model's bias with weighted residuals, so it inherits IPS's variance only in proportion to the residuals."
      controls={
        <>
          <NumberField
            label="logging exploration $\varepsilon$"
            value={state.eps}
            onChange={(v) => set({ eps: v })}
            min={0.02}
            max={1}
            step={0.01}
          />
          <Select
            label="logged rows $n$"
            value={state.size}
            options={SIZE_OPTIONS}
            onChange={(v) => set({ size: v })}
          />
          <Select
            label="reward model (DM, DR)"
            value={state.model}
            options={MODELS}
            onChange={(v) => set({ model: v })}
          />
          <NumberField
            label="seed"
            value={state.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={30}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'true value $V(\\pi)$', value: formatNumber(BEST_VALUE) },
        ...ESTIMATORS.map(({ key, label }) => {
          const xs = reps.map((r) => r[key])
          const m = meanOf(xs)
          const sd = Math.sqrt(meanOf(xs.map((v) => (v - m) ** 2)))
          return { label: `${label}: bias, sd`, value: `${formatNumber(m - BEST_VALUE)}, ${formatNumber(sd)}` }
        }),
        { label: 'effective sample size (mean)', value: `${formatNumber(ess)} of ${n}` },
        { label: 'largest weight $3/\\varepsilon$', value: formatNumber(3 / state.eps) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 280}
          narrowAspect={350 / 280}
          build={buildRmse}
          overlay={
            <DraggableLine
              colour={tk.tab4}
              axis="x"
              value={state.eps}
              onChange={(v) => set({ eps: v })}
              min={0.02}
              max={1}
              step={0.01}
              label="$\varepsilon$"
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={350 / 280} build={buildStrip} />
      </div>
    </FigureFrame>
  )
}
