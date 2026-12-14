import { useCallback, useEffect, useMemo, type ReactNode } from 'react'
import { band, cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Toggle,
  usePlayback,
  useParams,
  useTokens,
  type ReadoutItem,
  useHeldRange,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { iterate } from 'omai-engine/trace'
import { bayesianOptimisationAlgorithm, type BayesianOptimisationState, type LoopAcquisition } from 'omai-engine/tune'
import {
  FORRESTER_BOX,
  FORRESTER_KERNEL,
  FORRESTER_MIN,
  forresterCurve,
  forresterObjective,
} from '../../_shared/forrester'

/** The objective: Forrester, Sóbester and Keane's function on [0, 1], minimum −6.0207 at 0.7572. */
const F_MIN = FORRESTER_MIN
/** Evaluations in the initial design (scrambled Sobol' points drawn from the run's seed). */
export const INIT = 3
/** Candidates the acquisition is maximised over: a regular grid of 201 points on [0, 1]. */
export const GRID = 201
/** The vertical range of the surrogate panel, wide enough for the ±2 sd band. */
const Y_RANGE = [-12, 20] as const

type RunSpec = {
  acquisition: LoopAcquisition
  seed: number
  budget: number
  xi?: number
  beta?: number | 'srinivas'
  maxValues?: number
}

type Run = { grid: number[]; truth: number[]; states: readonly BayesianOptimisationState[] }

/** One Bayesian optimisation run on the Forrester function, every state kept so a Player can scrub it. */
function useBoRun(spec: RunSpec): Run {
  const { acquisition, seed, budget, xi, beta, maxValues } = spec
  return useMemo(() => {
    const alg = bayesianOptimisationAlgorithm(forresterObjective, FORRESTER_BOX, {
      acquisition,
      init: INIT,
      grid: GRID,
      xi: xi ?? 0,
      beta: beta ?? 4,
      maxValues: maxValues ?? 10,
      kernel: FORRESTER_KERNEL,
    })
    const states = Array.from(iterate(alg, { maxSteps: budget, seed }), (s) => s.state)
    const grid = states[0].grid.map((p) => p[0])
    return { grid, truth: forresterCurve(grid), states }
  }, [acquisition, seed, budget, xi, beta, maxValues])
}

type ViewProps = {
  title: string
  caption: ReactNode
  controls: ReactNode
  run: Run
  runKey: string
  /** What the lowest panel shows: the best value so far, or the cumulative regret. */
  bottom: 'best' | 'regret'
  acquisitionLabel: string
  extraReadouts?: (s: BayesianOptimisationState) => readonly ReadoutItem[]
}

/** The three panels: surrogate and evaluations, the acquisition, and progress by evaluation. */
function BoRunView({ title, caption, controls, run, runKey, bottom, acquisitionLabel, extraReadouts }: ViewProps) {
  const t = useTokens()
  const pb = usePlayback(run.states.length, { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [runKey, pause, seek])
  const at = Math.min(pb.frame, run.states.length - 1)
  const s = run.states[at]

  const p = useMemo(() => {
    const upper = s.mean.map((m, i) => m + 2 * s.sd[i])
    const lower = s.mean.map((m, i) => m - 2 * s.sd[i])
    const xs = s.x.map((v) => v[0])
    const lastIndex = xs.length - 1
    return {
      upper,
      lower,
      acq: [...s.acquisition],
      acqFloor: Math.min(0, ...s.acquisition),
      xs,
      ys: [...s.y],
      nx: s.next[0],
      draw: s.draw ? [...s.draw] : null,
      minima: s.maxValues ? [...s.maxValues] : [],
      lastIndex,
    }
  }, [s])

  const progress = useMemo(() => {
    const ys = run.states[run.states.length - 1].y
    const n = INIT + at
    const evals = Array.from({ length: n }, (_, i) => i + 1)
    let best = Infinity
    const bestSoFar = ys.slice(0, n).map((v) => (best = Math.min(best, v)))
    let total = 0
    const cumulative = ys.slice(0, n).map((v, i) => (i < INIT ? 0 : (total += v - F_MIN)))
    return { evals, bestSoFar, cumulative, total }
  }, [run, at])

  const aRange = useHeldRange(fitRange([p.acqFloor, ...p.acq], [0, 1], 0.05), runKey)
  const pRange = useHeldRange(
    fitRange(bottom === 'best' ? [F_MIN, ...progress.bestSoFar] : progress.cumulative, [0, 1], 0.05),
    runKey,
  )
  const lamAxis = { label: 'hyperparameter $\\lambda$', limits: [0, 1] as const }

  const buildSurrogate = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band([
            {
              name: '$\\mu_t \\pm 2\\sigma_t$',
              x: run.grid,
              lower: p.lower,
              upper: p.upper,
              colour: t.tab0,
              opacity: 0.18,
            },
          ]),
          lines([
            {
              name: 'objective $f$',
              x: run.grid,
              y: run.truth,
              colour: t.muted,
              width: 1,
              opacity: 0.7,
              dash: 'dashed',
            },
            { name: 'posterior mean $\\mu_t$', x: run.grid, y: s.mean, colour: t.tab0, width: 2 },
            ...(p.draw ? [{ name: 'posterior draw', x: run.grid, y: p.draw, colour: t.tab2, width: 1.5 }] : []),
            ...(p.minima.length > 0
              ? [
                  {
                    name: 'samples of $\\min f$',
                    x: p.minima.flatMap(() => [0, 1, NaN]),
                    y: p.minima.flatMap((v) => [v, v, NaN]),
                    colour: t.tab2,
                    width: 1,
                    dash: 'dashed' as const,
                  },
                ]
              : []),
            {
              name: 'next $\\lambda$',
              x: [p.nx, p.nx],
              y: [Y_RANGE[0], Y_RANGE[1]],
              colour: t.fg,
              width: 1,
              dash: 'dashed',
            },
          ]),
          points([
            ...(p.lastIndex > 0
              ? [
                  {
                    name: 'evaluations',
                    x: p.xs.slice(0, p.lastIndex),
                    y: p.ys.slice(0, p.lastIndex),
                    colour: t.tab1,
                    size: 7,
                  },
                ]
              : []),
            { name: 'latest evaluation', x: [p.xs[p.lastIndex]], y: [p.ys[p.lastIndex]], colour: t.tab1, size: 11 },
          ]),
        ],
        { figure: fig, title: 'surrogate', x: lamAxis, y: { label: '$f(\\lambda)$', limits: Y_RANGE } },
      ),
    [run, p, s, t],
  )
  const buildAcquisition = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band([
            {
              name: acquisitionLabel,
              x: run.grid,
              lower: run.grid.map(() => p.acqFloor),
              upper: p.acq,
              colour: t.tab3,
              opacity: 0.25,
            },
          ]),
          lines([{ x: run.grid, y: p.acq, colour: t.tab3, width: 2 }]),
          points([{ name: 'its maximum', x: [p.nx], y: [p.acq[s.nextIndex]], colour: t.fg, size: 9 }]),
        ],
        { figure: fig, title: 'acquisition', x: lamAxis, y: { label: acquisitionLabel, limits: aRange } },
      ),
    [run, p, s, aRange, acquisitionLabel, t],
  )
  const last = INIT + run.states.length - 1
  const buildProgress = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            bottom === 'best'
              ? [
                  {
                    name: 'true minimum',
                    x: [1, last],
                    y: [F_MIN, F_MIN],
                    colour: t.muted,
                    width: 1,
                    opacity: 0.7,
                    dash: 'dashed',
                  },
                  {
                    name: 'best value so far',
                    x: progress.evals,
                    y: progress.bestSoFar,
                    colour: t.tab1,
                    width: 2,
                    markers: true,
                  },
                ]
              : [
                  {
                    name: 'cumulative regret $\\sum (y_i - \\min f)$',
                    x: progress.evals,
                    y: progress.cumulative,
                    colour: t.tab1,
                    width: 2,
                    markers: true,
                  },
                ],
          ),
        ],
        {
          figure: fig,
          title: bottom === 'best' ? 'progress' : 'regret',
          x: { label: 'evaluations', limits: [1, last], format: (v) => (Number.isInteger(v) ? String(v) : '') },
          y: { label: bottom === 'best' ? 'best value so far' : 'cumulative regret', limits: pRange },
        },
      ),
    [bottom, last, progress, pRange, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={pb}
      title={title}
      caption={caption}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">{controls}</div>
          <Player controller={pb} stamp={(f) => `${INIT + f} evaluations`} />
        </div>
      }
      readouts={[
        { label: 'evaluations $t$', value: String(s.evaluations) },
        { label: 'incumbent $f^*_t$', value: formatNumber(s.best) },
        { label: 'at $\\lambda$', value: formatNumber(s.bestX[0]) },
        { label: 'next $\\lambda$', value: formatNumber(p.nx) },
        { label: 'true minimum', value: `${formatNumber(F_MIN)} at 0.757` },
        { label: 'cumulative regret', value: formatNumber(progress.total) },
        { label: 'length-scale (unit box, fixed)', value: formatNumber(s.hyper.lengthScales[0]) },
        ...(extraReadouts?.(s) ?? []),
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={720 / 283} narrowAspect={1.6} build={buildSurrogate} />
        <ResponsiveChart aspect={720 / 189} narrowAspect={2.4} build={buildAcquisition} />
        <ResponsiveChart aspect={720 / 189} narrowAspect={2.4} build={buildProgress} />
      </div>
    </FigureFrame>
  )
}

const ACQUISITIONS: { value: LoopAcquisition; label: string }[] = [
  { value: 'ei', label: 'expected improvement' },
  { value: 'pi', label: 'probability of improvement' },
  { value: 'ucb', label: 'confidence bound, $\\beta = 4$' },
  { value: 'thompson', label: 'Thompson sampling' },
  { value: 'mes', label: 'max-value entropy search' },
]
const ACQUISITION_LABEL: Record<LoopAcquisition, string> = {
  ei: 'EI',
  pi: 'PI',
  ucb: 'negated lower bound',
  thompson: 'negated draw',
  mes: 'MES',
}

/** The budget and seed fields every walk-through shares. */
function BudgetAndSeed({
  budget,
  seed,
  onBudget,
  onSeed,
}: {
  budget: number
  seed: number
  onBudget: (v: number) => void
  onSeed: (v: number) => void
}) {
  return (
    <>
      <NumberField
        label="evaluations after the initial design"
        value={budget}
        onChange={onBudget}
        min={1}
        max={40}
        integer
        ladder={[10, 15, 25, 40]}
      />
      <NumberField
        label="seed (initial design)"
        value={seed}
        onChange={onSeed}
        min={0}
        max={99}
        integer
        ladder={[1, 2, 3, 4]}
      />
    </>
  )
}

function CompareWalkthrough() {
  const { values, set } = useParams({ acquisition: 'pi' as LoopAcquisition, budget: 15, seed: 1 })
  const run = useBoRun({ acquisition: values.acquisition, seed: values.seed, budget: values.budget })
  return (
    <BoRunView
      title="Bayesian optimisation, one evaluation at a time"
      controls={
        <>
          <Select
            label="acquisition"
            value={values.acquisition}
            options={ACQUISITIONS}
            onChange={(v) => set({ acquisition: v })}
          />
          <BudgetAndSeed
            budget={values.budget}
            seed={values.seed}
            onBudget={(v) => set({ budget: v })}
            onSeed={(v) => set({ seed: v })}
          />
        </>
      }
      run={run}
      runKey={`${values.acquisition}|${values.seed}|${values.budget}`}
      bottom="best"
      acquisitionLabel={ACQUISITION_LABEL[values.acquisition]}
      caption="Top: the Forrester objective (grey dashed), the Gaussian-process posterior mean and its ±2 sd band (blue), the evaluations so far (orange) and the next one (ink dashed vertical line); Thompson sampling also shows its posterior draw (green). Middle: the acquisition (yellow) over the grid of 201 candidates; its maximum (ink dot) is the next evaluation. Bottom: the best value observed (orange) against the number of evaluations. Step through with the player, then switch the acquisition with the same seed: probability of improvement creeps a grid step at a time, the confidence bound and Thompson sampling visit the ends of the interval, and expected improvement balances the two. Change the seed to start from another initial design."
    />
  )
}

function EiWalkthrough() {
  const { values, set } = useParams({ xi: 0, budget: 15, seed: 0 })
  const run = useBoRun({ acquisition: 'ei', seed: values.seed, budget: values.budget, xi: values.xi })
  return (
    <BoRunView
      title="Expected improvement with a margin"
      controls={
        <>
          <NumberField
            label="margin $\xi$ (units of $f$)"
            value={values.xi}
            onChange={(v) => set({ xi: v })}
            min={0}
            max={5}
            ladder={[0, 0.01, 0.1, 0.5, 1, 2]}
          />
          <BudgetAndSeed
            budget={values.budget}
            seed={values.seed}
            onBudget={(v) => set({ budget: v })}
            onSeed={(v) => set({ seed: v })}
          />
        </>
      }
      run={run}
      runKey={`ei|${values.xi}|${values.seed}|${values.budget}`}
      bottom="best"
      acquisitionLabel="EI"
      caption="Expected improvement on the Forrester function, with the margin $\xi$ subtracted from the incumbent before the improvement is computed. Top: objective (grey dashed), posterior mean with ±2 sd band (blue), evaluations (orange) and the next one (ink dashed vertical line). Middle: EI over the 201 candidates (yellow). Bottom: best value so far (orange). With seed 0 and $\xi = 0$, evaluations 4 to 8 stay around the shallow minimum near $\lambda = 0.15$ before the search moves on and finds the global one. With $\xi = 0.5$ it leaves the shallow well after one evaluation, but it refines the global minimum less and ends further from it. The margin trades early escape against late precision."
    />
  )
}

function UcbWalkthrough() {
  const { values, set } = useParams({ schedule: false as boolean, beta: 4, budget: 20, seed: 4 })
  const beta = values.schedule ? ('srinivas' as const) : values.beta
  const run = useBoRun({ acquisition: 'ucb', seed: values.seed, budget: values.budget, beta })
  return (
    <BoRunView
      title="The confidence bound and its exploration weight"
      controls={
        <>
          <Toggle
            label="Srinivas schedule $\beta_t$ ($\delta = 0.1$)"
            value={values.schedule}
            onChange={(v) => set({ schedule: v })}
          />
          {!values.schedule && (
            <NumberField
              label="exploration weight $\beta$"
              value={values.beta}
              onChange={(v) => set({ beta: v })}
              min={0}
              max={100}
              ladder={[0, 1, 4, 16, 36]}
            />
          )}
          <BudgetAndSeed
            budget={values.budget}
            seed={values.seed}
            onBudget={(v) => set({ budget: v })}
            onSeed={(v) => set({ seed: v })}
          />
        </>
      }
      run={run}
      runKey={`ucb|${String(beta)}|${values.seed}|${values.budget}`}
      bottom="regret"
      acquisitionLabel="$-(\mu_t - \sqrt{\beta}\,\sigma_t)$"
      extraReadouts={(s) => [{ label: '$\\beta$ used', value: formatNumber(s.beta ?? values.beta) }]}
      caption="The confidence-bound acquisition $-(\mu_t - \sqrt{\beta}\,\sigma_t)$ on the Forrester function. Top: objective (grey dashed), posterior mean with ±2 sd band (blue), evaluations (orange) and the next one (ink dashed vertical line). Middle: the acquisition (yellow). Bottom: the cumulative regret (orange), the sum over evaluations after the initial design of how far each value was above the true minimum. With seed 4, $\beta = 0$ and $\beta = 1$ settle in the shallow minimum near $\lambda = 0.14$ and the regret grows linearly; $\beta = 4$ escapes. The Srinivas schedule ($\beta$ from 16 to 29 here) never stops exploring the ends, so its regret keeps growing, but more and more slowly."
    />
  )
}

function MesWalkthrough() {
  const { values, set } = useParams({ samples: 10, budget: 15, seed: 1 })
  const run = useBoRun({ acquisition: 'mes', seed: values.seed, budget: values.budget, maxValues: values.samples })
  return (
    <BoRunView
      title="Max-value entropy search, one evaluation at a time"
      controls={
        <>
          <NumberField
            label="samples $K$ of $\min f$"
            value={values.samples}
            onChange={(v) => set({ samples: v })}
            min={1}
            max={100}
            integer
            ladder={[1, 3, 10, 30]}
          />
          <BudgetAndSeed
            budget={values.budget}
            seed={values.seed}
            onBudget={(v) => set({ budget: v })}
            onSeed={(v) => set({ seed: v })}
          />
        </>
      }
      run={run}
      runKey={`mes|${values.samples}|${values.seed}|${values.budget}`}
      bottom="best"
      acquisitionLabel="MES (nats)"
      caption="Max-value entropy search on the Forrester function. Top: objective (grey dashed), posterior mean with ±2 sd band (blue), evaluations (orange), the next one (ink dashed vertical line), and the $K$ samples of the minimum value $\min f$ drawn from the posterior by the Gumbel approximation (green dashed horizontal lines). Middle: the acquisition (yellow), the expected information an evaluation gives about $\min f$, in nats. It is largest where the predictive distribution reaches down to the sampled minima. Bottom: best value so far (orange). Watch the samples tighten under the incumbent as the search proceeds; with $K = 1$ the rule is a probability of improvement with a random target."
    />
  )
}

/** A Bayesian optimisation run on the Forrester function, in one of four teaching modes. */
export function BoWalkthrough({ mode }: { mode: 'compare' | 'ei' | 'ucb' | 'mes' }) {
  if (mode === 'ei') return <EiWalkthrough />
  if (mode === 'ucb') return <UcbWalkthrough />
  if (mode === 'mes') return <MesWalkthrough />
  return <CompareWalkthrough />
}
