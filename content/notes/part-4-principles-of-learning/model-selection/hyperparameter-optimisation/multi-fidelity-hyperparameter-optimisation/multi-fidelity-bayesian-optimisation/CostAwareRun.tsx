import { useCallback, useEffect, useMemo } from 'react'
import { band, cartesian, lines, points, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useJob,
  useParams,
  usePlayback,
  useTokens,
  useHeldRange,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { keyFromPath } from 'omai-engine/random'
import { useLastResult } from '../../../_shared/figureHooks'
import { FORRESTER_MIN, forresterAt, forresterCurve, forresterLow } from '../../_shared/forrester'
import { costAwareRun, type CostAwareAcquisition, type CostAwareState } from '../_shared/costAwareLoop'

const LOW = forresterLow()
const F_MIN = FORRESTER_MIN
/** The objective at fidelity 0 (cheap) or 1 (full). */
const objective = (x: number, z: 0 | 1) => (z === 0 ? LOW.at(x) : forresterAt(x))
const Y_RANGE: [number, number] = [-12, 20]

const ACQUISITIONS: { value: CostAwareAcquisition; label: string }[] = [
  { value: 'mf-mes', label: 'max-value entropy search per unit cost' },
  { value: 'mf-gp-ucb', label: 'MF-GP-UCB' },
  { value: 'ei-per-cost', label: 'expected improvement per unit cost' },
]

type Run = { grid: number[]; truthHigh: number[]; truthLow: number[]; states: CostAwareState[]; key: string }

/** A cost-aware run on Forrester's two fidelities, every state kept so a Player can scrub it. */
export function CostAwareRun() {
  const { values: state, set } = useParams({
    acquisition: 'mf-mes' as CostAwareAcquisition,
    cost: 10,
    steps: 12,
    seed: 1,
  })
  const { acquisition, cost, steps, seed } = state
  const key = `${acquisition}|${cost}|${steps}|${seed}`

  const stages = useMemo(
    () => [
      {
        name: 'optimising',
        run: function* () {
          const r = yield* costAwareRun({
            objective,
            acquisition,
            costs: [1, cost],
            steps,
            key: keyFromPath(0, 'cost-aware-run', seed),
          })
          const run: Run = { ...r, truthHigh: forresterCurve(r.grid), truthLow: LOW.curve(r.grid), key }
          return run
        },
      },
    ],
    [acquisition, cost, steps, seed, key],
  )
  const job = useJob<Run>({ stages, inputs: [acquisition, cost, steps, seed] })
  const run = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'

  const count = run?.states.length ?? 1
  const playback = usePlayback(count, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const at = Math.min(playback.frame, count - 1)
  const s = run?.states[at]

  const view = useMemo(() => {
    if (s === undefined) return undefined
    const pick = (z: number) => {
      const i = s.fidelity.flatMap((f, k) => (f === z ? [k] : []))
      return { x: i.map((k) => s.x[k]), y: i.map((k) => s.y[k]) }
    }
    return {
      upper: s.meanHigh.map((m, i) => m + 2 * s.sdHigh[i]),
      lower: s.meanHigh.map((m, i) => m - 2 * s.sdHigh[i]),
      low: pick(0),
      high: pick(1),
    }
  }, [s])

  // The incumbent at full fidelity against the cost spent, over the whole run up to this step.
  const progress = useMemo(() => {
    const shown = run?.states.slice(0, at + 1) ?? []
    return { cost: shown.map((t) => t.cost), best: shown.map((t) => t.best) }
  }, [run, at])

  const acqRange = useHeldRange(fitRange(s ? [...s.acqLow, ...s.acqHigh] : [], [0, 1]), run?.key ?? key)
  const t = useTokens()
  const opacity = stale ? 0.4 : 1
  const buildModel = useCallback(
    (fig: Figure) =>
      cartesian(
        run === undefined || s === undefined || view === undefined
          ? []
          : [
              band([
                {
                  name: 'full fidelity $\\pm$ 2 sd',
                  x: run.grid,
                  lower: view.lower,
                  upper: view.upper,
                  colour: t.tab0,
                  opacity: 0.18,
                },
              ]),
              lines([
                {
                  name: 'cheap version $f_{\\mathrm{lo}}$',
                  x: run.grid,
                  y: run.truthLow,
                  colour: t.muted,
                  width: 1,
                  opacity: 0.45,
                },
                {
                  name: 'full fidelity $f$',
                  x: run.grid,
                  y: run.truthHigh,
                  colour: t.fg,
                  width: 1,
                  opacity: 0.45,
                  dash: 'dashed',
                },
                { name: 'model mean, full', x: run.grid, y: s.meanHigh, colour: t.tab0, width: 2, opacity },
                {
                  name: 'model mean, cheap',
                  x: run.grid,
                  y: s.meanLow,
                  colour: t.tab1,
                  width: 1,
                  opacity: 0.45 * opacity,
                },
              ]),
              points([
                ...(view.low.x.length > 0
                  ? [{ name: 'cheap evaluations', x: view.low.x, y: view.low.y, colour: t.tab1, size: 6 }]
                  : []),
                ...(view.high.x.length > 0
                  ? [{ name: 'full evaluations', x: view.high.x, y: view.high.y, colour: t.fg, size: 8 }]
                  : []),
              ]),
              referenceLines({ x: [{ value: s.next, label: 'next x' }] }, { colour: t.fg, dash: 'dashed' }),
            ],
        {
          figure: fig,
          title: 'model at both fidelities',
          x: { label: 'hyperparameter $x$', limits: [0, 1] },
          y: { label: 'loss', limits: Y_RANGE },
        },
      ),
    [run, s, view, opacity, t],
  )
  const buildAcquisition = useCallback(
    (fig: Figure) =>
      cartesian(
        run === undefined || s === undefined
          ? []
          : [
              lines([
                { name: 'cheap evaluation', x: run.grid, y: s.acqLow, colour: t.tab1, width: 2, opacity },
                { name: 'full evaluation', x: run.grid, y: s.acqHigh, colour: t.tab0, width: 2, opacity },
              ]),
              points([
                {
                  name: 'chosen',
                  x: [s.next],
                  y: [(s.nextFidelity === 0 ? s.acqLow : s.acqHigh)[s.nextIndex]],
                  colour: t.fg,
                  size: 9,
                },
              ]),
            ],
        {
          figure: fig,
          title: 'acquisition',
          x: { label: 'hyperparameter $x$', limits: [0, 1] },
          y: { label: 'acquisition', limits: acqRange },
        },
      ),
    [run, s, acqRange, opacity, t],
  )
  const first = run?.states[0]?.cost ?? 0
  const last = run?.states[run.states.length - 1]?.cost ?? 1
  const buildProgress = useCallback(
    (fig: Figure) =>
      cartesian(
        run === undefined
          ? []
          : [
              lines([
                {
                  name: 'minimum of $f$',
                  x: [first, last],
                  y: [F_MIN, F_MIN],
                  colour: t.muted,
                  width: 1,
                  opacity: 0.7,
                  dash: 'dashed',
                },
                {
                  name: 'best full-fidelity loss',
                  x: progress.cost,
                  y: progress.best,
                  colour: t.tab2,
                  width: 2,
                  markers: true,
                  opacity,
                },
              ]),
              // The current incumbent as a point of its own: a line of one point (step 0) draws nothing.
              ...(progress.cost.length > 0
                ? [
                    points([
                      {
                        x: progress.cost.slice(-1),
                        y: progress.best.slice(-1),
                        colour: t.tab2,
                        size: 7,
                        opacity,
                      },
                    ]),
                  ]
                : []),
            ],
        {
          figure: fig,
          title: 'progress',
          x: { label: 'cost spent', limits: [first, Math.max(last, first + 1)] },
          // Short: a rotated title longer than the plot runs up into the panel title (the legend names the curve).
          y: { label: 'best loss', limits: [-6.5, 0] },
        },
      ),
    [run, progress, first, last, opacity, t],
  )
  const counts = s ? [s.fidelity.filter((f) => f === 0).length, s.fidelity.filter((f) => f === 1).length] : [0, 0]
  return (
    <FigureFrame
      readouts={[
        { label: 'cost spent', value: s ? formatNumber(s.cost) : '—', group: 'run' },
        { label: 'evaluations, cheap / full', value: `${counts[0]} / ${counts[1]}`, group: 'run' },
        { label: 'best full-fidelity loss', value: s ? formatNumber(s.best) : '—', group: 'run' },
        { label: 'at x', value: s ? formatNumber(s.bestX) : '—', group: 'run' },
        { label: 'fitted $\\rho$ (truth 2)', value: s ? formatNumber(s.rho) : '—', group: 'run' },
        { label: 'x', value: s ? formatNumber(s.next) : '—', group: 'next' },
        { label: 'fidelity', value: s ? (s.nextFidelity === 0 ? 'cheap' : 'full') : '—', group: 'next' },
        { label: 'minimum of f', value: `${formatNumber(F_MIN)} at x = 0.757`, group: 'truth' },
      ]}
      width="fill"
      height="auto"
      title="Choosing the point and the fidelity"
      caption="Multi-fidelity Bayesian optimisation of the Forrester function $f$ (ink, dashed), with its tilted cheap version (grey) available at a cost of 1 against the full evaluation's cost. The run starts from 8 cheap and 4 full evaluations and fits the two-fidelity model $f = \rho f_{\mathrm{lo}} + \delta$ with fixed kernels. Top: the model's mean and two-standard-deviation band at full fidelity (blue), its mean for the cheap version (orange, thin), the cheap evaluations (orange points) and the full ones (ink), and the next point (ink dashed line). Middle: the acquisition of a cheap (orange) and a full (blue) evaluation at each $x$; the run evaluates the pair with the highest score. Bottom: the lowest full-fidelity loss observed (green) against the cost spent, above the minimum of $f$ (grey dashed). Step through the run with the player. Max-value entropy search per unit cost spends most steps on cheap evaluations near the minimum and pays for a full evaluation once the cheap ones have located it; MF-GP-UCB moves to the full fidelity wherever the cheap one is already known to within its threshold, and pays for it; expected improvement per unit cost can spend every step cheaply and never confirm the minimum at full fidelity."
      playback={playback}
      controls={
        <>
          <Select
            label="acquisition"
            value={acquisition}
            options={ACQUISITIONS}
            onChange={(v) => set({ acquisition: v })}
          />
          <NumberField
            label="cost of a full evaluation (cheap = 1)"
            value={cost}
            onChange={(v) => set({ cost: v })}
            min={1}
            max={100}
            ladder={[2, 5, 10, 20]}
          />
          <NumberField
            label="evaluations after the design"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={1}
            max={40}
            integer
            ladder={[6, 12, 20, 30]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
          <div className="w-full">
            <Player controller={playback} stamp={(v) => `${v} evaluations after the design`} />
          </div>
        </>
      }
    >
      <div className="flex flex-col gap-2">
        {job.phase === 'running' && (
          <div className="text-xs text-muted-foreground">
            {job.stageName}… {Math.round(100 * job.progress)}%
          </div>
        )}
        <ResponsiveChart aspect={720 / 300} narrowAspect={1.3} build={buildModel} />
        <ResponsiveChart aspect={720 / 160} narrowAspect={2.4} build={buildAcquisition} />
        <ResponsiveChart aspect={720 / 160} narrowAspect={2.4} build={buildProgress} />
      </div>
    </FigureFrame>
  )
}
