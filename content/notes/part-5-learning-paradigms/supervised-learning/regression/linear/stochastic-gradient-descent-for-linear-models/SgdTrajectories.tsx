import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, lines, type Curve } from 'omai-render/charts'
import { extentOf, niceRange, padRange, type Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  Player,
  ResponsiveChart,
  useJob,
  usePlayback,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { SGD_ALPHA, SGD_EPOCHS, SGD_L1_RATIO, SGD_RUNS, type SgdStudy } from '../_shared/diabetes'
import { featureCurveStyle, slotColour } from '../_shared/featureCurves'
import { HIGHLIGHT } from '../_shared/features'

/** Whole decades around the positive values, for a log axis. */
function decades(values: readonly number[]): [number, number] {
  const [lo, hi] = extentOf(values.filter((v) => v > 0)) ?? [0.01, 100]
  return [10 ** Math.floor(Math.log10(lo)), 10 ** Math.ceil(Math.log10(hi))]
}

/** Player frames per epoch: the paths grow smoothly between the recorded epochs. */
const SUB = 4

/** The curve up to the fractional epoch `pos`, ending on the value interpolated there. */
function upTo(y: readonly number[], pos: number): { x: number[]; y: number[] } {
  const whole = Math.floor(pos)
  const xs = Array.from({ length: whole + 1 }, (_, e) => e)
  const ys = y.slice(0, whole + 1)
  const frac = pos - whole
  if (frac > 0 && whole + 1 < y.length) {
    xs.push(pos)
    ys.push(y[whole] + frac * (y[whole + 1] - y[whole]))
  }
  return { x: xs, y: ys }
}

const STAGES = [
  contentStage<undefined, SgdStudy>({
    name: 'running SGD',
    module: 'stochastic-gradient-descent-for-linear-models/trajectories',
    fn: 'trajectories',
    input: () => undefined,
  }),
]

/**
 * SGD weights per epoch on the diabetes data against the exact solution of the same objective, for several penalties,
 * schedules and averaging: scikit-learn `SGDRegressor` passes composed from omai's `sgd` and `sgdCumulativeL1`,
 * against omai's `linearModel`, computed once in the stage worker.
 */
export function SgdTrajectories() {
  const t = useTokens()
  const job = useJob<SgdStudy>({ stages: STAGES, inputs: [] })
  const data = job.phase === 'done' ? job.result : undefined
  // The run labels are fixed, so the run is chosen by a plain control.
  const [runIndex, setRunIndex] = useState(1)
  const run = data?.runs[runIndex]
  const last = SGD_EPOCHS
  const playback = usePlayback(SGD_EPOCHS * SUB + 1, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [runIndex, data, pause, seek])
  const pos = playback.frame / SUB
  const epochs = useMemo(() => Array.from({ length: SGD_EPOCHS + 1 }, (_, e) => e), [])

  const paths = useMemo((): Curve[] => {
    if (!data || !run) return []
    // The whole path faint, and the path so far drawn over it.
    const faint: Curve[] = data.features.map((name, j) => ({
      x: epochs,
      y: run.coef[j],
      colour: featureCurveStyle(t, name).colour,
      width: 1,
      opacity: 0.2,
    }))
    const weights: Curve[] = data.features.map((name, j) => ({
      ...upTo(run.coef[j], pos),
      ...featureCurveStyle(t, name),
    }))
    // The exact solution of the same objective, as a dashed level for each highlighted feature.
    const exact: Curve[] = data.features
      .filter((name) => name in HIGHLIGHT)
      .map((name) => ({
        name: 'exact solution',
        x: [0, last],
        y: [run.exact[data.features.indexOf(name)], run.exact[data.features.indexOf(name)]],
        colour: slotColour(t, HIGHLIGHT[name]),
        dash: 'dashed',
      }))
    return [...faint, ...weights, ...exact]
  }, [data, run, epochs, last, t, pos])

  // Both charts hold one range for every run, so switching runs keeps the axes.
  const ranges = useMemo(
    () => ({
      coef: data
        ? niceRange(padRange(extentOf(data.runs.flatMap((r) => [...r.coef.flat(), ...r.exact])) ?? [-1, 1], 0.04))
        : [-40, 40],
      gap: data ? decades(data.runs.flatMap((r) => r.gap)) : ([0.001, 1000] as [number, number]),
    }),
    [data],
  )

  const buildPaths = useCallback(
    (fig: Figure) =>
      cartesian(paths.length ? [lines(paths)] : [], {
        figure: fig,
        x: { label: 'epoch', limits: [0, last] },
        y: { label: 'coefficient', limits: [ranges.coef[0], ranges.coef[1]] },
      }),
    [paths, last, ranges],
  )
  const runColours = [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6]
  const buildGaps = useCallback(
    (fig: Figure) =>
      cartesian(
        data
          ? [
              lines(
                data.runs.map((r, k) => ({
                  name: r.label,
                  x: r.gap.map((_, e) => e),
                  y: r.gap,
                  colour: runColours[k] ?? t.fg,
                  width: k === runIndex ? 2.5 : 1.25,
                })),
              ),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'epoch', limits: [0, last] },
          y: { label: 'objective − optimum', scale: 'log', limits: ranges.gap },
        },
      ),
    [data, last, ranges, runIndex, runColours],
  )

  const e = Math.min(Math.round(pos), last)
  const deviation = run ? Math.max(...run.coef.map((row, j) => Math.abs(row[e] - run.exact[j]))) : undefined
  const running = job.phase === 'running' ? ` (Running SGD in the worker: ${Math.round(100 * job.progress)}%.)` : ''
  const failed = job.phase === 'error' ? ` (Failed: ${String(job.error)}.)` : ''
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="SGD against the exact solution"
      playback={playback}
      caption={`SGD on the standardised diabetes data with $\\alpha = ${SGD_ALPHA}$ (elastic net: $\\ell_1$ ratio ${SGD_L1_RATIO}), one point per epoch, against the exact minimiser of the same objective (dashed). Pick a run and play to watch the weights move epoch by epoch (the faint lines are the whole run), or drag the red epoch line. With the decaying invscaling schedule the weights settle near the exact values but keep a small jitter; with a constant step they wander far more. Averaging the iterates of the constant-step ridge run removes most of that wander. Watch the count of exact zeros: the cumulative-penalty $\\ell_1$ update lands on the lasso's zero set from about epoch 50, and plain subgradient descent never produces an exact zero. The right-hand chart compares the objective gap of every run on a log scale, the chosen run drawn thicker.${running}${failed}`}
      controls={
        <>
          <Select
            label="run"
            value={runIndex}
            onChange={setRunIndex}
            options={SGD_RUNS.map((r, k) => ({ value: k, label: r.label }))}
          />
          <div className="w-full">
            <Player controller={playback} stamp={(f) => `epoch ${Math.round(f / SUB)}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'objective − optimum', value: run ? formatNumber(run.gap[e]) : '…' },
        { label: 'largest |w − w*|', value: deviation === undefined ? '…' : formatNumber(deviation) },
        { label: 'exact zeros', value: run ? `${run.zeros[e]} (exact solution: ${run.exactZeros})` : '…' },
      ]}
    >
      <div className="grid gap-4 lg:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 340}
          narrowAspect={350 / 340}
          build={buildPaths}
          overlay={
            <DraggableLine
              colour={t.tab7}
              axis="x"
              value={pos}
              onChange={(x) => seek(Math.round(Math.min(SGD_EPOCHS, Math.max(0, x)) * SUB))}
              min={0}
              max={last}
              step={1}
              label="epoch"
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={720 / 340} narrowAspect={350 / 340} build={buildGaps} />
      </div>
    </FigureFrame>
  )
}
