import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, histogram, points, polygons } from 'omai-render/charts'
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
import { contentStage } from '@/workers/stage'
import type { AdaptResult } from '../_shared/adaptation'
import { cellShapes, grid, percent, pointsOf } from '../_shared/figure-helpers'

type Setting = 'partial' | 'open-set'
const SETTINGS: { value: Setting; label: string }[] = [
  { value: 'partial', label: 'partial: the target lacks class 2' },
  { value: 'open-set', label: 'open set: the target has an unknown class' },
]
const BOX = { x: [-3, 3.5] as const, y: [-3, 3] as const }
const GRID = grid(BOX.x, BOX.y, 40, 37)
const PER_CLASS = 60
const OFFSET: [number, number] = [0.5, 0]
type Run = AdaptResult & { weighted: boolean }
type Result = { xs: number[][]; ys: number[]; xt: number[][]; yt: number[]; runs: Run[] }
const NONE: Result = { xs: [], ys: [], xt: [], yt: [], runs: [] }

/** The last value that was defined, kept while a new one is computed. */
function useLastResult<R>(result: R | undefined, initial: R): R {
  const [held, setHeld] = useState(initial)
  useEffect(() => {
    if (result !== undefined) setHeld(result)
  }, [result])
  return result ?? held
}

const runLabel = (r: Run) =>
  r.method === 'source-only' ? 'source only' : r.weighted ? 'adversarial, class-weighted' : 'adversarial'

/** Share of target rows accepted as known (confidence at least the threshold), among known and unknown rows. */
function acceptance(run: Run | undefined, yt: number[], threshold: number) {
  if (!run) return { known: NaN, unknown: NaN }
  let k = 0
  let kAcc = 0
  let u = 0
  let uAcc = 0
  yt.forEach((c, i) => {
    const accepted = (run.targetConfidence[i] ?? 0) >= threshold
    if (c === 3) {
      u++
      if (accepted) uAcc++
    } else {
      k++
      if (accepted) kAcc++
    }
  })
  return { known: kAcc / Math.max(1, k), unknown: uAcc / Math.max(1, u) }
}

/** One network's predicted regions for the three source classes, with the target points by their hidden class. */
function RegionPanel(props: { run: Run | undefined; data: Result; stale: boolean }) {
  const t = useTokens()
  const { run, data, stale } = props
  const build = useCallback(
    (fig: Figure) => {
      const colours = [t.tab0, t.tab1, t.tab2]
      const styles = Object.fromEntries(
        colours.map((colour, c) => [c, { name: 'predicted ' + c, colour, opacity: stale ? 0.08 : 0.16 }]),
      )
      const sets = [
        {
          name: 'source',
          x: data.xs.map((p) => p[0] ?? 0),
          y: data.xs.map((p) => p[1] ?? 0),
          colour: t.muted,
          size: 3,
          opacity: 0.5,
        },
        ...colours.map((colour, c) => ({
          name: 'target, class ' + c,
          ...pointsOf(data.xt, data.yt, c),
          colour,
          size: 5,
        })),
        {
          name: 'target, unknown',
          ...pointsOf(data.xt, data.yt, 3),
          colour: t.fg,
          size: 6,
          symbol: 'diamond' as const,
        },
      ].filter((s) => s.x.length > 0)
      return cartesian([...(run ? [polygons(cellShapes(run.gridClass, GRID, styles))] : []), points(sets)], {
        figure: fig,
        aspect: 'equal',
        legend: false,
        title: run ? runLabel(run) + ': ' + percent(run.targetAccuracy) : '…',
        x: { limits: [BOX.x[0], BOX.x[1]], show: false },
        y: { limits: [BOX.y[0], BOX.y[1]], show: false },
      })
    },
    [run, data, stale, t],
  )
  return <ResponsiveChart square build={build} />
}

/**
 * Three source classes and a target whose label set differs from the source's: the predicted regions of a network
 * trained on the source alone, with adversarial alignment and, in the partial setting, with class-weighted alignment;
 * in the open-set setting, the confidence of each network on known and unknown target points.
 */
export function LabelSpaceShift() {
  const t = useTokens()
  const { values, set } = useParams({
    setting: 'partial' as Setting,
    weight: 3,
    steps: 300,
    seed: 1,
    threshold: 0.95,
    shown: 'adversarial' as 'source only' | 'adversarial',
  })
  const { setting, weight, steps, seed, threshold, shown } = values

  const stages = useMemo(
    () => [
      contentStage<undefined, Result>({
        name: 'training',
        module: 'domain-adaptation/_shared/adapt-runs',
        fn: 'labelSpaceRuns',
        input: () => ({
          setting,
          offset: OFFSET,
          n: PER_CLASS,
          weight,
          steps,
          rate: 0.01,
          seed,
          grid: GRID.points,
        }),
      }),
    ],
    [setting, weight, steps, seed],
  )
  const job = useJob<Result>({ stages, inputs: [stages] })
  const data = useLastResult(job.phase === 'done' ? job.result : undefined, NONE)
  const openSet = data.yt.includes(3)
  const stale = job.phase === 'running'
  const shownRun = data.runs[shown === 'source only' ? 0 : 1]

  const buildHistogram = useCallback(
    (fig: Figure) => {
      const conf = (unknown: boolean) =>
        (shownRun?.targetConfidence ?? []).filter((_, i) => (data.yt[i] === 3) === unknown)
      const known = conf(false)
      const unknown = conf(true)
      return cartesian(
        [
          ...(known.length
            ? [histogram(known, { bins: 20, range: [1 / 3, 1], name: 'known classes', colour: t.tab0, opacity: 0.5 })]
            : []),
          ...(unknown.length
            ? [histogram(unknown, { bins: 20, range: [1 / 3, 1], name: 'unknown class', colour: t.fg, opacity: 0.5 })]
            : []),
        ],
        {
          figure: fig,
          x: { label: 'largest predicted class probability', limits: [1 / 3, 1] },
          y: { label: 'target points' },
        },
      )
    },
    [shownRun, data, t],
  )

  const accept = data.runs.slice(0, 2).map((r) => acceptance(r, data.yt, threshold))

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="When the label sets differ"
      caption="Three Gaussian source classes; the target is the same classes moved by (0.5, 0), with class 2 missing (partial) or with a fourth, unknown class added below (open set, ink diamonds). Shaded regions are the predicted classes (class 0 blue, class 1 orange, class 2 green); target points are coloured by their hidden labels in the same colours; grey points are the source. Panel titles give target accuracy on the known classes. In the open-set setting, drag the threshold on the histogram of largest class probabilities (known classes blue, unknown class ink): a target point is called unknown when its largest class probability is below it."
      controls={
        <>
          <Choice
            label="setting"
            value={setting}
            options={SETTINGS}
            onChange={(v) => set({ setting: v })}
            width="auto"
          />
          <NumberField
            label="adversarial weight $\lambda$"
            value={weight}
            onChange={(v) => set({ weight: v })}
            min={0}
            max={20}
            step={0.5}
            ladder={[1, 3, 6]}
          />
          <NumberField
            label="training steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={20}
            max={1000}
            step={10}
            integer
            ladder={[100, 300, 600]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={99} step={1} integer />
          {openSet ? (
            <Choice
              label="histogram of"
              value={shown}
              options={[
                { value: 'source only', label: 'source only' },
                { value: 'adversarial', label: 'adversarial' },
              ]}
              onChange={(v) => set({ shown: v })}
              width="auto"
            />
          ) : null}
        </>
      }
      readouts={
        openSet
          ? [
              { label: 'unknown rejected, source only', value: percent(1 - (accept[0]?.unknown ?? NaN)) },
              { label: 'known accepted, source only', value: percent(accept[0]?.known) },
              { label: 'unknown rejected, adversarial', value: percent(1 - (accept[1]?.unknown ?? NaN)) },
              { label: 'known accepted, adversarial', value: percent(accept[1]?.known) },
            ]
          : data.runs.map((r) => ({
              label: 'class weights, ' + runLabel(r),
              value: r.classWeights.map((v) => v.toFixed(2)).join(', '),
            }))
      }
    >
      <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
        {data.runs.map((r, i) => (
          <RegionPanel key={i} run={r} data={data} stale={stale} />
        ))}
      </div>
      {openSet ? (
        <ResponsiveChart
          aspect={720 / 240}
          narrowAspect={1.4}
          build={buildHistogram}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={threshold}
              onChange={(x) => set({ threshold: Math.min(1, Math.max(0.34, Math.round(x * 100) / 100)) })}
              min={0.34}
              max={1}
              step={0.01}
              label="threshold"
            />
          }
        />
      ) : null}
    </FigureFrame>
  )
}
