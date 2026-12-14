import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, type Curve, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
  useHeldRange,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { iterate, linkage, mixture, rate, type EmProblem } from './problems'
import { linspace, toFlat } from 'omai-engine/tensor'

const PROBLEMS = { linkage, mixture }
type Name = keyof typeof PROBLEMS
/** Iterations precomputed from the start; the player walks through their half-steps. */
const ITERATIONS = 40
const GRID_POINTS = 241
/** Previous bounds kept on screen, faintly, so the sequence toward the limit stays visible. */
const TRAIL = 6

const PROBLEM_OPTIONS: { value: Name; label: string }[] = [
  { value: 'linkage', label: 'genetic linkage' },
  { value: 'mixture', label: 'symmetric mixture' },
]

/** Iteration ticks: whole iterations only. */
const wholeIteration = (v: number) => (Number.isInteger(v) ? String(v) : '')

const fitOf = (ys: readonly number[]): Range =>
  niceRange(padRange(extentOf(ys.filter(Number.isFinite)) ?? [0, 1], 0.04))

/**
 * The EM bound picture. Half-steps alternate: an E-step draws the bound 𝓛(q_t, θ), which touches ℓ at θ_t; an M-step
 * moves to the bound's maximum θ_{t+1}. Half-step k shows θ_{⌊k/2⌋} and the bounds built at θ₀ … θ_{⌈k/2⌉−1}.
 */
export function EmBound() {
  const tk = useTokens()
  const { values: state, set } = useParams({ problem: 'linkage' as Name })
  const name = state.problem
  const problem: EmProblem = PROBLEMS[name]
  // The dragged start belongs to its problem; another problem opens at its own start.
  const [picked, setPicked] = useState({ name, start: linkage.start })
  const start = picked.name === name ? picked.start : problem.start
  // The walk-through restarts at half-step 0 whenever the problem or the start changes.
  const walk = `${name}:${start}`
  const playback = usePlayback(2 * ITERATIONS + 1, { fps: 60 })
  const { reset } = playback
  useEffect(() => reset(), [walk, reset])
  const k = playback.frame

  const thetas = useMemo(() => iterate(problem, start, ITERATIONS), [problem, start])
  // The limit from this start: run on until the iterates stop moving (a start exactly at a stationary point stays).
  const limit = useMemo(() => iterate(problem, start, 2000).at(-1)!, [problem, start])
  const convergenceRate = rate(problem, limit)

  const t = Math.floor(k / 2)
  const bounds = Math.ceil(k / 2)
  const theta = thetas[t]
  const current = bounds > 0 ? thetas[bounds - 1] : undefined

  const grid = useMemo(() => toFlat(linspace(problem.range[0], problem.range[1], GRID_POINTS)), [problem])
  const llGrid = useMemo(() => grid.map(problem.ll), [grid, problem])
  const top = Math.max(...llGrid)

  const curves = useMemo((): Curve[] => {
    const out: Curve[] = []
    // Older bounds first, muted, under one legend entry; the current bound on top in colour.
    const older: { x: number[]; y: number[] }[] = []
    for (let b = Math.max(0, bounds - 1 - TRAIL); b < bounds - 1; b++) {
      const q = thetas[b]
      older.push({ x: grid, y: grid.map((g) => problem.ll(g) - problem.gap(q, g)) })
    }
    if (older.length)
      out.push({
        name: 'earlier bounds',
        x: older.flatMap((o) => [...o.x, NaN]),
        y: older.flatMap((o) => [...o.y, NaN]),
        colour: tk.muted,
        width: 1,
        opacity: 0.7,
      })
    out.push({ name: 'log-likelihood $\\ell$', x: grid, y: llGrid, colour: tk.tab0 })
    if (current !== undefined) {
      out.push({
        name: 'current bound $\\mathcal{L}(q, \\cdot)$',
        x: grid,
        y: grid.map((g) => problem.ll(g) - problem.gap(current, g)),
        colour: tk.tab1,
      })
    }
    return out
  }, [bounds, thetas, grid, llGrid, problem, current, tk])

  const history = thetas.slice(0, t + 1)
  const trace = useMemo(() => {
    const iters = history.map((_, i) => i)
    const floor = 1e-16
    const err = history.map((v) => Math.log10(Math.max(Math.abs(v - limit), floor)))
    const e0 = Math.abs(history[0] - limit)
    const ll: Curve[] = [
      {
        name: `$\\ell(${problem.parameter}_t)$`,
        x: iters,
        y: history.map(problem.ll),
        colour: tk.tab0,
        markers: true,
      },
    ]
    const error: Curve[] = [
      { name: 'observed', x: iters, y: err, colour: tk.tab0, markers: true },
      ...(e0 > floor && convergenceRate > 0
        ? [
            {
              name: `rate ${formatNumber(convergenceRate)} per step`,
              x: iters,
              y: iters.map((i) => Math.log10(e0) + i * Math.log10(convergenceRate)),
              colour: tk.tab1,
              dash: 'dashed' as const,
            },
          ]
        : []),
    ]
    return { ll, error, iters }
  }, [history, limit, problem, convergenceRate, tk])

  const gap = current !== undefined ? problem.gap(current, theta) : undefined
  const stage =
    k === 0
      ? 'start'
      : k % 2 === 1
        ? 'E-step: bound tight at the current value'
        : 'M-step: moved to the bound’s maximum'

  // At least four iterations wide, so the ticks fall on whole iterations from the start.
  const iterRange = useHeldRange([0, Math.max(4, t)], walk)
  const llRange = useHeldRange(fitOf(trace.ll.flatMap((c) => Array.from(c.y as readonly number[]))), walk)
  const errRange = useHeldRange(fitOf(trace.error.flatMap((c) => Array.from(c.y as readonly number[]))), walk)

  const buildBound = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(curves),
          points([{ name: `current $${problem.parameter}$`, x: [theta], y: [problem.ll(theta)], colour: tk.fg }]),
        ],
        {
          figure: fig,
          x: { label: `$${problem.parameter}$`, limits: problem.range },
          y: { label: 'log-likelihood', limits: [top - problem.span, top + 2] },
        },
      ),
    [curves, problem, theta, top, tk],
  )
  const buildLl = useCallback(
    (fig: Figure) =>
      cartesian([lines(trace.ll)], {
        figure: fig,
        x: { label: 'iteration', limits: iterRange, format: wholeIteration },
        y: { label: '$\\ell$', limits: llRange },
      }),
    [trace, iterRange, llRange],
  )
  const buildError = useCallback(
    (fig: Figure) =>
      cartesian([lines(trace.error)], {
        figure: fig,
        x: { label: 'iteration', limits: iterRange, format: wholeIteration },
        y: { label: '$\\log_{10}$ error', limits: errRange },
      }),
    [trace, iterRange, errRange],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The bound and its limit"
      playback={playback}
      caption="Step alternates the two halves of EM. The E-step draws the lower bound $\mathcal{L}(q, \cdot)$ that touches the log-likelihood at the current value; the M-step jumps to that bound's maximum, where the likelihood is at least as high. Faint lines are earlier bounds. Genetic linkage has one maximum. The symmetric mixture has two, at $\pm\hat{\mu}$, and a stationary point at 0: drag the start to see the limit change sides, and to 0 to see EM stay put. The right-hand chart shows the error shrinking by a constant factor per step, the fraction of missing information."
      controls={
        <>
          <Choice label="problem" value={name} options={PROBLEM_OPTIONS} onChange={(v) => set({ problem: v })} />
          <div className="w-full">
            <Player
              controller={playback}
              stamp={(v) => (v === 0 ? 'start' : `${Math.ceil(v / 2)}${v % 2 ? ' E' : ' M'}`)}
            />
          </div>
        </>
      }
      readouts={[
        { label: 'stage', value: stage },
        { label: 'iteration $t$', value: String(t) },
        { label: `$${problem.parameter}_t$`, value: formatNumber(theta) },
        { label: `$\\ell(${problem.parameter}_t)$`, value: formatNumber(problem.ll(theta)) },
        ...(gap !== undefined
          ? [
              { label: 'bound at the current value', value: formatNumber(problem.ll(theta) - gap) },
              { label: 'gap $\\mathrm{KL}(q \\,\\|\\, \\text{posterior})$', value: formatNumber(gap) },
            ]
          : []),
        { label: `limit $\\hat{${problem.parameter}}$`, value: formatNumber(limit) },
        { label: 'convergence rate per step', value: formatNumber(convergenceRate) },
      ]}
    >
      <div className="flex flex-col gap-4">
        <ResponsiveChart
          aspect={720 / 340}
          narrowAspect={1.3}
          build={buildBound}
          overlay={
            <DraggableLine
              colour={tk.tab2}
              axis="x"
              value={start}
              min={problem.range[0]}
              max={problem.range[1]}
              step={0.01}
              label={`start $${problem.parameter}_0$`}
              onChange={(v) => {
                const [lo, hi] = problem.range
                setPicked({ name, start: Math.round(Math.min(hi, Math.max(lo, v)) * 100) / 100 })
              }}
            />
          }
        />
        <div className="grid gap-4 md:grid-cols-2">
          <ResponsiveChart aspect={350 / 220} narrowAspect={1.6} build={buildLl} />
          <ResponsiveChart aspect={350 / 220} narrowAspect={1.6} build={buildError} />
        </div>
      </div>
    </FigureFrame>
  )
}
