import { useCallback, useEffect, useMemo, useState } from 'react'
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
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { FORRESTER_KERNEL, forresterAt, forresterCurve, forresterLow } from '../../_shared/forrester'
import { constrainedBayesianOptimisation } from '../_shared/constrainedLoop'
import { useHeldRange } from '../_shared/held'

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

/** The value a while after it last changed, so the run is recomputed when the handle is let go. */
function useSettled<T>(value: T, ms = 150): T {
  const [settled, setSettled] = useState(value)
  useEffect(() => {
    const id = setTimeout(() => setSettled(value), ms)
    return () => clearTimeout(id)
  }, [value, ms])
  return settled
}

/**
 * A constrained Bayesian optimisation run: one Gaussian process for f and one for c, expected improvement over the best
 * feasible evaluation weighted by the probability that c ≤ τ, one evaluation per step.
 */
export function FeasibleImprovement() {
  const t = useTokens()
  const { values, set } = useParams({ tau: 3, init: 6, budget: 10, seed: 2 })
  const { init, budget, seed } = values
  const tau = useSettled(values.tau)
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

  const aRange = useHeldRange([0, ...s.acquisition, ...(s.ei ?? [])], key)
  const opacity = stale ? 0.4 : 1
  const lam = { label: 'hyperparameter λ', limits: [0, 1] as const }

  const buildObjective = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band([{ name: 'μₜ ± 2σₜ', x: GRID, lower: v.f.lower, upper: v.f.upper, colour: t.tab0, opacity: 0.18 }]),
          lines([
            { name: 'objective f', x: GRID, y: TRUTH.f, colour: t.muted, width: 1, opacity: 0.7, dash: 'dashed' },
            { name: 'posterior mean', x: GRID, y: v.f.mean, colour: t.tab0, width: 2, opacity },
            {
              name: 'next λ',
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
        { figure: fig, title: 'objective', x: lam, y: { label: 'f(λ)', limits: F_RANGE } },
      ),
    [v, s, at, opacity, t],
  )
  const buildConstraint = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band([{ name: 'μ ± 2σ of c', x: GRID, lower: v.c.lower, upper: v.c.upper, colour: t.tab5, opacity: 0.18 }]),
          lines([
            {
              name: 'constrained quantity c',
              x: GRID,
              y: TRUTH.c,
              colour: t.muted,
              width: 1,
              opacity: 0.7,
              dash: 'dashed',
            },
            { name: 'posterior mean of c', x: GRID, y: v.c.mean, colour: t.tab5, width: 2, opacity },
          ]),
          points([{ name: 'evaluations of c', x: s.x, y: s.c, colour: t.tab5, size: 7 }]),
        ],
        { figure: fig, title: 'constraint', x: lam, y: { label: 'c(λ)', limits: C_RANGE } },
      ),
    [v, s, opacity, t],
  )
  const buildFeasibility = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band([
            {
              name: 'P(c ≤ τ)',
              x: GRID,
              lower: GRID.map(() => 0),
              upper: s.feasibility,
              colour: t.tab5,
              opacity: 0.25,
            },
          ]),
          lines([{ x: GRID, y: s.feasibility, colour: t.tab5, width: 2 }]),
        ],
        { figure: fig, title: 'probability of feasibility', x: lam, y: { label: 'P(c ≤ τ)', limits: [0, 1.05] } },
      ),
    [s, t],
  )
  const buildAcquisition = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band([
            {
              name: 'EI × P(feasible)',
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
      caption="Panel 1: the objective f (dashed), its Gaussian-process posterior (mean and ±2 sd band) and the evaluations so far, green where the constraint held and red where it failed; the dashed vertical line is the next evaluation. Panel 2: the constrained quantity c, its own posterior and the threshold τ; drag the horizontal line to move τ, and the run is recomputed when you let go. Panel 3: the posterior probability that c(λ) ≤ τ. Panel 4: expected improvement over the best feasible evaluation (dashed) and the acquisition the run maximises, EI times the probability of feasibility (filled). Step through with the player. At τ = 3 the global minimum of f near λ = 0.76 is infeasible: plain EI keeps choosing it, while the constrained run settles on the local minimum near 0.14. With no feasible evaluation the acquisition is the probability of feasibility alone."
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
              slider={false}
              ladder={[3, 6, 8]}
            />
            <NumberField
              label="evaluations after the design"
              value={budget}
              onChange={(x) => set({ budget: x })}
              min={1}
              max={30}
              integer
              slider={false}
              ladder={[5, 10, 20]}
            />
            <NumberField
              label="seed (design)"
              value={seed}
              onChange={(x) => set({ seed: x })}
              min={0}
              max={99}
              integer
              slider={false}
              ladder={[1, 2, 3, 4]}
            />
          </div>
          <Player controller={pb} stamp={(f) => `${init + f} evaluations`} />
        </div>
      }
      readouts={[
        { label: 'feasible evaluations', value: `${v.ok.x.length} of ${s.evaluations}` },
        {
          label: 'best feasible f*ₜ',
          value: Number.isFinite(s.feasibleBest) ? formatNumber(s.feasibleBest) : 'none yet',
        },
        { label: 'at λ', value: s.feasibleBestIndex >= 0 ? formatNumber(s.x[s.feasibleBestIndex]) : '—' },
        { label: 'EI alone would choose λ', value: v.eiChoice >= 0 ? formatNumber(GRID[v.eiChoice]) : '—' },
        { label: 'EI × P(feasible) chooses λ', value: formatNumber(s.next) },
        { label: 'P(feasible) there', value: formatNumber(s.feasibility[s.nextIndex]) },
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
              axis="y"
              value={values.tau}
              onChange={(x) => set({ tau: snap(x) })}
              min={-4}
              max={16}
              step={0.1}
              label="τ"
            />
          }
        />
        <ResponsiveChart aspect={720 / 168} narrowAspect={2.4} build={buildFeasibility} />
        <ResponsiveChart aspect={720 / 168} narrowAspect={2.4} build={buildAcquisition} />
      </div>
    </FigureFrame>
  )
}
