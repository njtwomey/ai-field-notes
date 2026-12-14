import { useCallback, useEffect, useMemo } from 'react'
import { band, cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  usePlayback,
  useParams,
  useTokens,
  useHeldRange,
  useSettled,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { linspace, toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { FORRESTER_KERNEL, forresterAt, forresterCurve, forresterLow } from '../../_shared/forrester'
import { constrainedBayesianOptimisation } from '../_shared/constrainedLoop'

/**
 * The constrained quantity c(λ): the low-fidelity Forrester function, 0.5 f(λ) + 10(λ − 0.5) + 5, standing in for a
 * cost measured with each evaluation, such as memory. It is large where f has its global minimum.
 */
const C = forresterLow()
const GRID = toFlat(linspace(0, 1, 201))
const TRUTH = { f: forresterCurve(GRID), c: C.curve(GRID) }
const F_RANGE = [-12, 20] as const
const C_RANGE = [-6, 20] as const
const snap = (v: number) => Math.min(16, Math.max(-4, Number((Math.round(v / 0.1) * 0.1).toFixed(1))))

const bandOf = (m: readonly number[], s: readonly number[]) => ({
  mean: [...m],
  upper: m.map((v, i) => v + 2 * s[i]),
  lower: m.map((v, i) => v - 2 * s[i]),
})

/**
 * A constrained Bayesian optimisation run: one Gaussian process for f and one for c, expected improvement over the best
 * feasible evaluation weighted by the probability that c ≤ τ, one evaluation per step.
 */
export function FeasibleImprovement() {
  const t = useTokens()
  const { values, set } = useParams({ tau: 3, init: 6, budget: 10, seed: 2 })
  const { init, budget, seed } = values
  const tau = useSettled(values.tau, 150)
  const stale = tau !== values.tau

  const states = useMemo(
    () =>
      Array.from(
        iterate(
          constrainedBayesianOptimisation((x) => ({ value: forresterAt(x), constraint: C.at(x) }), {
            init,
            grid: GRID,
            threshold: tau,
            kernel: FORRESTER_KERNEL,
          }),
          { maxSteps: budget, seed },
        ),
        (s) => s.state,
      ),
    [tau, init, budget, seed],
  )

  const key = `${tau}|${init}|${budget}|${seed}`
  const pb = usePlayback(states.length, { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [key, pause, seek])
  const at = Math.min(pb.frame, states.length - 1)
  const s = states[at]

  const v = useMemo(() => {
    const feasible = s.c.map((c) => c <= tau)
    const pick = (vals: readonly number[], keep: boolean) => ({
      x: s.x.filter((_, i) => feasible[i] === keep),
      y: vals.filter((_, i) => feasible[i] === keep),
    })
    const eiChoice = s.ei ? s.ei.reduce((arg, e, i, a) => (e > a[arg] ? i : arg), 0) : -1
    return {
      ok: pick(s.y, true),
      bad: pick(s.y, false),
      f: bandOf(s.mean, s.sd),
      c: bandOf(s.constraintMean, s.constraintSd),
      eiChoice,
      lastX: s.x[s.x.length - 1],
      lastY: s.y[s.y.length - 1],
    }
  }, [s, tau])

  const aRange = useHeldRange(fitRange([0, ...s.acquisition, ...(s.ei ?? [])], [0, 1], 0.05), key)
  const opacity = stale ? 0.4 : 1
  const lam = { label: 'hyperparameter $\\lambda$', limits: [0, 1] as const }

  const buildObjective = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band([
            {
              name: '$\\mu_t \\pm 2\\sigma_t$',
              x: GRID,
              lower: v.f.lower,
              upper: v.f.upper,
              colour: t.tab0,
              opacity: 0.18,
            },
          ]),
          lines([
            { name: 'objective $f$', x: GRID, y: TRUTH.f, colour: t.muted, width: 1, opacity: 0.7, dash: 'dashed' },
            { name: 'posterior mean', x: GRID, y: v.f.mean, colour: t.tab0, width: 2, opacity },
            {
              name: 'next $\\lambda$',
              x: [s.next, s.next],
              y: [F_RANGE[0], F_RANGE[1]],
              colour: t.fg,
              width: 1,
              dash: 'dashed',
            },
          ]),
          points([
            ...(v.ok.x.length > 0
              ? [{ name: 'feasible evaluation', x: v.ok.x, y: v.ok.y, colour: t.tab2, size: 8 }]
              : []),
            ...(v.bad.x.length > 0
              ? [{ name: 'infeasible evaluation', x: v.bad.x, y: v.bad.y, colour: t.tab7, size: 8 }]
              : []),
            ...(at > 0 ? [{ name: 'latest evaluation', x: [v.lastX], y: [v.lastY], colour: t.fg, size: 12 }] : []),
          ]),
        ],
        { figure: fig, title: 'objective', x: lam, y: { label: '$f(\\lambda)$', limits: F_RANGE } },
      ),
    [v, s, at, opacity, t],
  )
  const buildConstraint = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band([
            {
              name: '$\\mu \\pm 2\\sigma$ of $c$',
              x: GRID,
              lower: v.c.lower,
              upper: v.c.upper,
              colour: t.tab5,
              opacity: 0.18,
            },
          ]),
          lines([
            {
              name: 'constrained quantity $c$',
              x: GRID,
              y: TRUTH.c,
              colour: t.muted,
              width: 1,
              opacity: 0.7,
              dash: 'dashed',
            },
            { name: 'posterior mean of $c$', x: GRID, y: v.c.mean, colour: t.tab5, width: 2, opacity },
          ]),
          points([{ name: 'evaluations of $c$', x: s.x, y: s.c, colour: t.tab5, size: 7 }]),
        ],
        { figure: fig, title: 'constraint', x: lam, y: { label: '$c(\\lambda)$', limits: C_RANGE } },
      ),
    [v, s, opacity, t],
  )
  const buildFeasibility = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band([
            {
              name: '$P(c \\le \\tau)$',
              x: GRID,
              lower: GRID.map(() => 0),
              upper: s.feasibility,
              colour: t.tab5,
              opacity: 0.25,
            },
          ]),
          lines([{ x: GRID, y: s.feasibility, colour: t.tab5, width: 2 }]),
        ],
        {
          figure: fig,
          title: 'probability of feasibility',
          x: lam,
          y: { label: '$P(c \\le \\tau)$', limits: [0, 1.05] },
        },
      ),
    [s, t],
  )
  const buildAcquisition = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band([
            {
              name: 'EI $\\times$ $P$(feasible)',
              x: GRID,
              lower: GRID.map(() => 0),
              upper: s.acquisition,
              colour: t.tab3,
              opacity: 0.25,
            },
          ]),
          lines([
            ...(s.ei
              ? [
                  {
                    name: 'EI over best feasible',
                    x: GRID,
                    y: s.ei,
                    colour: t.muted,
                    width: 1,
                    opacity: 0.7,
                    dash: 'dashed' as const,
                  },
                ]
              : []),
            { x: GRID, y: s.acquisition, colour: t.tab3, width: 2 },
          ]),
          points([{ name: 'its maximum', x: [s.next], y: [s.acquisition[s.nextIndex]], colour: t.fg, size: 9 }]),
        ],
        { figure: fig, title: 'acquisition', x: lam, y: { label: 'score', limits: aRange } },
      ),
    [s, aRange, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={pb}
      title="Constrained Bayesian optimisation, one evaluation at a time"
      caption="Panel 1: the objective $f$ (grey dashed), its Gaussian-process posterior (mean and ±2 sd band, blue) and the evaluations so far, green where the constraint held and red where it failed; the ink dashed vertical line is the next evaluation. Panel 2: the constrained quantity $c$ (grey dashed), its own posterior and evaluations (dark green) and the threshold $\tau$; drag the horizontal line to move $\tau$, and the run is recomputed when you let go. Panel 3: the posterior probability that $c(\lambda) \le \tau$ (dark green). Panel 4: expected improvement over the best feasible evaluation (grey dashed) and the acquisition the run maximises, EI times the probability of feasibility (yellow, filled), with its maximum as an ink dot. Step through with the player. At $\tau = 3$ the global minimum of $f$ near $\lambda = 0.76$ is infeasible: plain EI keeps choosing it, while the constrained run settles on the local minimum near 0.14. With no feasible evaluation the acquisition is the probability of feasibility alone."
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <NumberField
              label="initial design"
              value={init}
              onChange={(x) => set({ init: x })}
              min={2}
              max={12}
              integer
              ladder={[3, 6, 8]}
            />
            <NumberField
              label="evaluations after the design"
              value={budget}
              onChange={(x) => set({ budget: x })}
              min={1}
              max={30}
              integer
              ladder={[5, 10, 20]}
            />
            <NumberField
              label="seed (design)"
              value={seed}
              onChange={(x) => set({ seed: x })}
              min={0}
              max={99}
              integer
              ladder={[1, 2, 3, 4]}
            />
          </div>
          <Player controller={pb} stamp={(f) => `${init + f} evaluations`} />
        </div>
      }
      readouts={[
        { label: 'feasible evaluations', value: `${v.ok.x.length} of ${s.evaluations}` },
        {
          label: 'best feasible $f^*_t$',
          value: Number.isFinite(s.feasibleBest) ? formatNumber(s.feasibleBest) : 'none yet',
        },
        { label: 'at $\\lambda$', value: s.feasibleBestIndex >= 0 ? formatNumber(s.x[s.feasibleBestIndex]) : '—' },
        { label: 'EI alone would choose $\\lambda$', value: v.eiChoice >= 0 ? formatNumber(GRID[v.eiChoice]) : '—' },
        { label: 'EI $\\times$ $P$(feasible) chooses $\\lambda$', value: formatNumber(s.next) },
        { label: '$P$(feasible) there', value: formatNumber(s.feasibility[s.nextIndex]) },
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={720 / 252} narrowAspect={1.6} build={buildObjective} />
        <ResponsiveChart
          aspect={720 / 252}
          narrowAspect={1.6}
          build={buildConstraint}
          overlay={
            <DraggableLine
              colour={t.tab1}
              axis="y"
              value={values.tau}
              onChange={(x) => set({ tau: snap(x) })}
              min={-4}
              max={16}
              step={0.1}
              label="$\tau$"
            />
          }
        />
        <ResponsiveChart aspect={720 / 168} narrowAspect={2.4} build={buildFeasibility} />
        <ResponsiveChart aspect={720 / 168} narrowAspect={2.4} build={buildAcquisition} />
      </div>
    </FigureFrame>
  )
}
