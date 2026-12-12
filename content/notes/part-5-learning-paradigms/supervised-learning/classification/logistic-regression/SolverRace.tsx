import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  chain,
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  onGrid,
  ResponsiveChart,
  Select,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { SOLVER_DATASETS as DATASETS, type SolverDatasetName as DatasetName, solverData } from './datasets'
import { descend, hessianCondition, loss, newtonPath, problemOf, sgd, smoothness, type Vec } from './logistic'

/** Passes over the data. Each is one gradient step, one Newton step, or n / B SGD steps. */
const PASSES = 20
const BOX = 6
/** Floor for the log-scale gap once a solver has converged to machine precision. */
const FLOOR = 1e-12

/** The path up to its first point outside the plotted box, so a diverging run does not stretch the heatmap. */
function clip(path: Vec[]): { x: number[]; y: number[] } {
  const inside: Vec[] = []
  for (const p of path) {
    if (Math.abs(p[0]) > BOX || Math.abs(p[1]) > BOX) break
    inside.push(p)
  }
  return { x: inside.map((p) => p[0]), y: inside.map((p) => p[1]) }
}

/** Several curves as one, joined by NaN breaks, so the SGD runs share one legend entry. */
function joined(curves: readonly { x: number[]; y: number[] }[]): { x: number[]; y: number[] } {
  return {
    x: curves.flatMap((c) => [...c.x, Number.NaN]),
    y: curves.flatMap((c) => [...c.y, Number.NaN]),
  }
}

/** Independent SGD runs from the same start, differing only in the order the examples are visited. */
const SGD_RUNS = 10
const LOSS_RANGE: [number, number] = [0, 3]
const GAP_RANGE: [number, number] = [FLOOR, 10]
const OPTIONS: { value: DatasetName; label: string }[] = DATASETS.map((d) => ({ value: d, label: d }))
/** Starting weights per dataset, chosen away from the minimum so the paths differ. */
const STARTS: Record<DatasetName, Vec> = {
  overlapping: [-3, 1],
  correlated: [-4, -2],
  'noisy labels': [-3, 1],
  separable: [-3, 1],
}
const snap = (v: number) => Number((Math.round(Math.min(BOX, Math.max(-BOX, v)) / 0.1) * 0.1).toFixed(1))

/** The decision boundary w·x = 0 (bias fixed at 0) across a square of half-width r, or nothing when w = 0. */
function boundary([a, b]: Vec, r: number): { x: number[]; y: number[] } {
  const norm = Math.hypot(a, b)
  if (norm < 1e-9) return { x: [], y: [] }
  const [u, v] = [(-b / norm) * 2 * r, (a / norm) * 2 * r]
  return { x: [-u, u], y: [-v, v] }
}

/** The value once it has stopped changing for `ms` (a heavy computation runs once a drag stops, not per frame). */
function useSettled<T>(value: T, ms = 200): T {
  const [settled, setSettled] = useState(value)
  useEffect(() => {
    const id = setTimeout(() => setSettled(value), ms)
    return () => clearTimeout(id)
  }, [value, ms])
  return settled
}

/**
 * Gradient descent, Newton's method and 10 runs of mini-batch SGD on four datasets with two features and the bias
 * fixed at 0. The data and the unpenalised loss surface of the chosen dataset come from `solverData`, the solvers from
 * `logistic.ts` (engine optimisers on the engine's cross-entropy). Gradient descent and Newton rerun live while the start
 * is dragged; the ten SGD runs (about 0.1 s at B = 10) rerun once the inputs settle.
 */
export function SolverRace() {
  const t = useTokens()
  const { values: state, set } = useParams({
    dataset: 'overlapping' as DatasetName,
    w1: STARTS.overlapping[0],
    w2: STARTS.overlapping[1],
    pass: PASSES,
    eta: 1,
    lambda: 0,
    batch: 10,
    decay: true as boolean,
    damped: true as boolean,
  })

  const name = state.dataset
  // A new dataset starts every solver from that dataset's start point (not on first render: the URL may set one).
  const shown = useRef(name)
  useEffect(() => {
    if (shown.current === name) return
    shown.current = name
    const [a, b] = STARTS[name]
    set({ w1: a, w2: b })
  }, [name, set])

  const dataset = useMemo(() => solverData(name), [name])
  const problem = useMemo(() => problemOf(dataset.data, state.lambda), [dataset, state.lambda])
  // Without a penalty, separable data has no minimum: the loss falls towards 0 as ‖w‖ grows.
  const hasMinimum = !dataset.separable || state.lambda > 0

  // The minimum (by damped Newton from the origin), its Hessian's condition number and the smoothness constant
  // depend on the data and λ only.
  const reference = useMemo(() => {
    const optimum = hasMinimum ? newtonPath(problem, [0, 0], true, 50).at(-1) : undefined
    return {
      optimum,
      best: optimum ? loss(problem, optimum) : 0,
      condition: optimum ? hessianCondition(problem, optimum) : undefined,
      // L = λmax(XᵀX)/(4n) + λ bounds the curvature everywhere, since p(1 − p) ≤ 1/4.
      smoothness: smoothness(problem),
    }
  }, [problem, hasMinimum])
  const full = useMemo(() => {
    const s: Vec = [state.w1, state.w2]
    return { gd: descend(problem, s, state.eta, PASSES), nt: newtonPath(problem, s, state.damped, PASSES) }
  }, [problem, state.w1, state.w2, state.eta, state.damped])
  const sgdInputs = useMemo(
    () => ({ problem, w1: state.w1, w2: state.w2, eta: state.eta, batch: state.batch, decay: state.decay }),
    [problem, state.w1, state.w2, state.eta, state.batch, state.decay],
  )
  const settled = useSettled(sgdInputs)
  const sg = useMemo(
    () =>
      Array.from({ length: SGD_RUNS }, (_, r) =>
        sgd(settled.problem, [settled.w1, settled.w2], settled.eta, settled.batch, settled.decay, 7 + 101 * r, PASSES),
      ),
    [settled],
  )
  // The SGD runs belong to the settled problem; until it catches up they are drawn against the current one.
  const runs = useMemo(() => ({ ...reference, ...full, sg }), [reference, full, sg])

  const raster = useMemo(() => {
    const { axis, z } = dataset.surface
    const total = z.map((row, i) => row.map((v, j) => v + 0.5 * state.lambda * (axis[j] ** 2 + axis[i] ** 2)))
    return heatmap(total, { x: axis, y: axis, ramp: palette.sequential, range: LOSS_RANGE, label: 'loss' })
  }, [dataset, state.lambda])

  // Half-width of the data panel: the largest coordinate, rounded up.
  const reach = useMemo(
    () => Math.ceil(Math.max(...dataset.data.x.map(Math.abs), ...dataset.data.y.map(Math.abs))),
    [dataset],
  )

  const k = state.pass
  const at = (path: Vec[], i: number) => path[Math.min(i, path.length - 1)]

  const buildData = useCallback(
    (fig: Figure) => {
      const sgdAt = (run: { steps: Vec[]; ends: number[] }, i: number) =>
        run.steps[run.ends[Math.min(i, run.ends.length - 1)]]
      const d = dataset.data
      return cartesian(
        [
          points(
            [0, 1].map((c) => ({
              name: `y = ${c}`,
              x: d.x.filter((_, i) => d.group[i] === c),
              y: d.y.filter((_, i) => d.group[i] === c),
              colour: c === 1 ? t.tab1 : t.tab0,
            })),
          ),
          lines([
            { name: 'gradient descent', ...boundary(at(runs.gd, k), reach), colour: t.tab2 },
            { name: 'Newton', ...boundary(at(runs.nt, k), reach), colour: t.tab3 },
            { name: 'SGD', ...joined(runs.sg.map((run) => boundary(sgdAt(run, k), reach))), colour: t.tab4 },
            ...(runs.optimum
              ? [{ name: 'minimum', ...boundary(runs.optimum, reach), colour: t.fg, dash: 'dashed' as const }]
              : []),
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'x₁', limits: [-reach, reach] },
          y: { label: 'x₂', limits: [-reach, reach] },
        },
      )
    },
    [dataset, runs, k, reach, t],
  )

  const buildSurface = useCallback(
    (fig: Figure) => {
      const upto = <T,>(xs: T[], n: number) => xs.slice(0, n + 1)
      return cartesian(
        [
          raster,
          lines([
            { name: 'gradient descent', ...clip(upto(runs.gd, k)), colour: t.tab2, markers: true },
            { name: 'Newton', ...clip(upto(runs.nt, k)), colour: t.tab3, markers: true },
            {
              name: 'SGD',
              ...joined(runs.sg.map((run) => clip(run.steps.slice(0, (run.ends[k] ?? run.steps.length) + 1)))),
              colour: t.tab4,
            },
          ]),
          ...(runs.optimum
            ? [
                points([
                  {
                    name: 'minimum',
                    x: [runs.optimum[0]],
                    y: [runs.optimum[1]],
                    colour: t.fg,
                    symbol: 'diamond',
                    size: 16,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'w₁', limits: [-BOX, BOX] },
          y: { label: 'w₂', limits: [-BOX, BOX] },
        },
      )
    },
    [raster, runs, k, t],
  )

  const buildGap = useCallback(
    (fig: Figure) => {
      const gap = (path: Vec[]) => path.map((w) => Math.max(loss(problem, w) - runs.best, FLOOR))
      const passes = (m: number) => Array.from({ length: m }, (_, i) => i)
      return cartesian(
        [
          lines([
            { name: 'gradient descent', x: passes(runs.gd.length), y: gap(runs.gd), colour: t.tab2 },
            { name: 'Newton', x: passes(runs.nt.length), y: gap(runs.nt), colour: t.tab3 },
            {
              name: 'SGD',
              ...joined(
                runs.sg.map((run) => {
                  const atPass = run.ends.map((e) => run.steps[e])
                  return { x: passes(atPass.length), y: gap(atPass) }
                }),
              ),
              colour: t.tab4,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'pass over the data', limits: [0, PASSES], ticks: { interval: 2 } },
          y: { label: hasMinimum ? 'loss − minimum' : 'loss (no minimum)', scale: 'log', limits: GAP_RANGE },
        },
      )
    },
    [runs, problem, hasMinimum, t],
  )

  const gapAt = (path: Vec[], i: number) =>
    i < path.length ? formatNumber(loss(problem, path[i]) - runs.best) : 'diverged'
  const sgdGaps = runs.sg.flatMap((run) =>
    run.ends[k] !== undefined ? [loss(problem, run.steps[run.ends[k]]) - runs.best] : [],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Three solvers on four datasets"
      caption="Top left: the data and the decision boundary of each solver after the chosen pass; the dashed ink line is the boundary at the minimum. Top right: the mean cross-entropy plus (λ/2)‖w‖² over (w₁, w₂), bias fixed at 0, with each solver's path from the same start; the diamond is the minimum. Drag the start dot anywhere on the surface. Bottom: each solver's loss above the minimum after every pass over the data, on a log scale. One pass is one gradient step, one Newton step, or n/B SGD steps on mini-batches of B examples. SGD runs 10 times from the same start, each visiting the examples in a different random order; the spread of the paths and boundaries is its stochasticity, and a smaller batch, a larger step or no decay widens it. Newton's gap falls faster with each step; gradient descent's falls by a steady factor, and on the correlated data it stalls after a few passes: the valley is narrow, the Hessian's condition number is about 40, and a step size safe across the valley is tiny along it. On the separable data there is no minimum without a penalty: every solver keeps growing ‖w‖, and the bottom panel shows the loss itself. Switch backtracking off to see pure Newton overshoot. Drag the vertical line at the bottom, or step the pass slider, to walk through the passes."
      controls={
        <>
          <Select label="dataset" value={name} options={OPTIONS} onChange={(v) => set({ dataset: v })} />
          <NumberField
            label="start w₁"
            value={state.w1}
            onChange={(v) => set({ w1: v })}
            min={-BOX}
            max={BOX}
            step={0.1}
            slider={false}
          />
          <NumberField
            label="start w₂"
            value={state.w2}
            onChange={(v) => set({ w2: v })}
            min={-BOX}
            max={BOX}
            step={0.1}
            slider={false}
          />
          <NumberField
            label="pass"
            value={state.pass}
            onChange={(v) => set({ pass: v })}
            min={0}
            max={PASSES}
            step={1}
            integer
            format={(v) => v.toFixed(0)}
          />
          <NumberField
            label="step size η (GD, SGD)"
            value={state.eta}
            onChange={(v) => set({ eta: v })}
            min={0.001}
            max={3}
            log
            ladder={[0.1, 0.3, 1, 3]}
            slider={false}
          />
          <NumberField
            label="L2 penalty λ"
            value={state.lambda}
            onChange={(v) => set({ lambda: v })}
            min={0}
            max={0.5}
            step={0.01}
            slider={false}
          />
          <NumberField
            label="SGD batch B"
            value={state.batch}
            onChange={(v) => set({ batch: v })}
            min={1}
            max={200}
            integer
            ladder={[1, 10, 50]}
            slider={false}
          />
          <Toggle label="SGD step decays as η/(1 + pass)" value={state.decay} onChange={(v) => set({ decay: v })} />
          <Toggle label="Newton with backtracking" value={state.damped} onChange={(v) => set({ damped: v })} />
        </>
      }
      readouts={[
        { label: 'GD gap', value: gapAt(runs.gd, k) },
        { label: 'Newton gap', value: gapAt(runs.nt, k) },
        {
          label: `SGD gap, ${SGD_RUNS} runs`,
          value:
            sgdGaps.length === SGD_RUNS
              ? `${formatNumber(Math.min(...sgdGaps))} to ${formatNumber(Math.max(...sgdGaps))}`
              : `${SGD_RUNS - sgdGaps.length} diverged`,
        },
        { label: '1/L, safe GD step', value: formatNumber(1 / runs.smoothness) },
        {
          label: 'condition number of H at minimum',
          value: runs.condition === undefined ? 'no minimum' : formatNumber(runs.condition),
        },
      ]}
    >
      <p className="text-xs text-muted-foreground">{dataset.description}</p>
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" square build={buildData} />
        <ResponsiveChart
          className="min-w-0"
          square
          build={buildSurface}
          overlay={
            <DraggablePoints
              points={[[state.w1, state.w2]]}
              constrain={chain(onGrid(0.1), inBox([-BOX, BOX], [-BOX, BOX]))}
              colour={t.fg}
              labels={['start']}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ w1: snap(p[0]), w2: snap(p[1]) })
              }}
            />
          }
        />
        <div className="md:col-span-2">
          <ResponsiveChart
            aspect={720 / 260}
            narrowAspect={1.4}
            build={buildGap}
            overlay={
              <DraggableLine
                axis="x"
                value={k}
                min={0}
                max={PASSES}
                step={1}
                label="pass"
                onChange={(v) => set({ pass: Math.round(Math.min(PASSES, Math.max(0, v))) })}
              />
            }
          />
        </div>
      </div>
    </FigureFrame>
  )
}
