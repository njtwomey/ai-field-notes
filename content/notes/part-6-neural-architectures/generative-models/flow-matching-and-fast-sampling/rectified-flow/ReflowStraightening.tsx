import { useCallback, useMemo } from 'react'
import { cartesian, type Curve, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Select, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { slicedWasserstein } from 'omai-engine/losses'
import { keyFromPath, normal } from 'omai-engine/random'
import { item, toArray } from 'omai-engine/tensor'
import { contentStage } from '@/workers/stage'
import { jobReadouts, useLastResult } from '../_shared/figure-hooks'
import type { FlowTrainInput, FlowTrainResult } from '../_shared/flow-training.stage'
import { DATASETS, eulerPaths, type FlowDataset, pathCurves, unpackParams, velocityOf } from '../_shared/velocity-net'

const BOX = 3.5
const PATHS = 40
const STEP_COUNTS = [1, 2, 3, 4, 6, 8, 12, 16, 32]
const NOISE = toArray(normal(keyFromPath(0, 61), [400, 2])) as number[][]
const NAMES = ['1-rectified flow (flow matching)', '2-rectified flow (one reflow)', '3-rectified flow (two reflows)']

/** Straightness: the mean of ‖(x₁ − x₀) − ẋ_t‖² along 32-step Euler paths (zero for straight paths). */
function straightness(paths: number[][][]): number {
  const n = paths.length - 1
  const first = paths[0] ?? []
  const last = paths[n] ?? []
  let total = 0
  let count = 0
  for (let k = 0; k < n; k++) {
    const a = paths[k] ?? []
    const b = paths[k + 1] ?? []
    a.forEach((p, i) => {
      const chord = [(last[i]?.[0] ?? 0) - (first[i]?.[0] ?? 0), (last[i]?.[1] ?? 0) - (first[i]?.[1] ?? 0)]
      const velocity = [n * ((b[i]?.[0] ?? 0) - (p[0] ?? 0)), n * ((b[i]?.[1] ?? 0) - (p[1] ?? 0))]
      total += ((velocity[0] ?? 0) - (chord[0] ?? 0)) ** 2 + ((velocity[1] ?? 0) - (chord[1] ?? 0)) ** 2
      count++
    })
  }
  return count ? total / count : 0
}

/** Trajectories and sample quality of a flow-matching model before and after reflow, trained in the worker. */
export function ReflowStraightening() {
  const t = useTokens()
  const { values, set } = useParams({
    dataset: 'moons' as FlowDataset,
    steps: 1200,
    rate: 0.01,
    rounds: 1,
    reflowSteps: 600,
    shown: 1,
    euler: 1,
  })
  const { dataset, steps, rate, rounds, reflowSteps } = values
  const stages = useMemo(() => {
    const input: FlowTrainInput = { dataset, steps, rate, reflowRounds: rounds, reflowSteps }
    return [
      contentStage<undefined, FlowTrainResult>({
        name: 'training and reflowing',
        module: 'flow-matching-and-fast-sampling/_shared/flow-training',
        fn: 'trainFlows',
        input: () => input,
      }),
    ]
  }, [dataset, steps, rate, rounds, reflowSteps])
  const job = useJob<FlowTrainResult>({ stages, inputs: [dataset, steps, rate, rounds, reflowSteps] })
  const run = useLastResult(job.phase === 'done' ? job.result : undefined)

  const fields = useMemo(() => (run ? run.models.map((m) => velocityOf(unpackParams(m.params))) : []), [run])
  const data = useMemo(() => run?.data ?? [], [run])
  const shown = Math.min(Math.max(0, Math.round(values.shown)), Math.max(0, fields.length - 1))
  const n = Math.max(1, Math.round(values.euler))

  // Sample quality against Euler steps for every model, and each model's straightness.
  const study = useMemo(
    () =>
      fields.map((v) => ({
        distance: STEP_COUNTS.map((k) => {
          const end = eulerPaths(v, NOISE, k).at(-1) ?? []
          return item(
            slicedWasserstein(end, data.slice(0, end.length), keyFromPath(0, 62), { projections: 64, root: true }),
          )
        }),
        straightness: straightness(eulerPaths(v, NOISE.slice(0, 100), 32)),
      })),
    [fields, data],
  )

  const paths = useMemo(() => {
    const v = fields[shown]
    return v ? pathCurves(eulerPaths(v, NOISE.slice(0, PATHS), n)) : []
  }, [fields, shown, n])

  const colours = useMemo(() => [t.tab0, t.tab1, t.tab2], [t])

  const buildPaths = useCallback(
    (fig: Figure) => {
      const curves = paths.map((p): Curve => ({
        name: `paths with ${n} Euler steps`,
        x: p.x,
        y: p.y,
        colour: colours[shown] ?? t.tab0,
        width: 1.2,
      }))
      const ends = paths.map((p) => [p.x.at(-1) ?? 0, p.y.at(-1) ?? 0])
      return cartesian(
        [
          ...(data.length
            ? [
                points([
                  {
                    name: 'data',
                    x: data.map((p) => p[0] ?? 0),
                    y: data.map((p) => p[1] ?? 0),
                    colour: t.muted,
                    size: 3,
                  },
                ]),
              ]
            : []),
          ...(curves.length ? [lines(curves)] : []),
          ...(ends.length
            ? [
                points([
                  {
                    name: 'samples',
                    x: ends.map((p) => p[0] ?? 0),
                    y: ends.map((p) => p[1] ?? 0),
                    colour: t.fg,
                    symbol: 'diamond',
                    size: 8,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          title: NAMES[shown] ?? '',
          aspect: 'equal',
          legend: false,
          x: { label: 'coordinate 1', limits: [-BOX, BOX] },
          y: { label: 'coordinate 2', limits: [-BOX, BOX] },
        },
      )
    },
    [paths, data, shown, n, colours, t],
  )

  const buildQuality = useCallback(
    (fig: Figure) => {
      const curves = study.map((s, i): Curve => ({
        name: NAMES[i] ?? '',
        x: STEP_COUNTS,
        y: s.distance,
        colour: colours[i] ?? t.tab0,
        width: 2,
        markers: true,
      }))
      const current = study[shown]
      const at = STEP_COUNTS.indexOf(n)
      return cartesian(
        [
          ...(curves.length ? [lines(curves)] : []),
          ...(current && at >= 0
            ? [
                points([
                  { name: 'shown', x: [n], y: [current.distance[at] ?? 0], colour: t.fg, symbol: 'diamond', size: 12 },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          title: 'Sample quality against Euler steps',
          x: { label: 'Euler steps (network evaluations)', scale: 'log', limits: [1, 32] },
          y: { label: 'sliced Wasserstein distance to data', limits: { kind: 'auto', includeZero: true } },
        },
      )
    },
    [study, shown, n, colours, t],
  )

  const current = study[shown]
  const models = Array.from({ length: Math.max(1, fields.length) }, (_, i) => ({ value: i, label: NAMES[i] ?? '' }))

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Reflow straightens the paths of a flow"
      controls={
        <>
          <Select label="Dataset" value={values.dataset} options={DATASETS} onChange={(v) => set({ dataset: v })} />
          <NumberField
            label="Flow-matching steps"
            value={values.steps}
            onChange={(v) => set({ steps: v })}
            min={100}
            max={4000}
            step={100}
            integer
            ladder={[600, 1200, 2400]}
          />
          <NumberField
            label="Reflow rounds"
            value={values.rounds}
            onChange={(v) => set({ rounds: v })}
            min={1}
            max={2}
            step={1}
            integer
            ladder={[1, 2]}
          />
          <NumberField
            label="Steps per reflow"
            value={values.reflowSteps}
            onChange={(v) => set({ reflowSteps: v })}
            min={100}
            max={2000}
            step={100}
            integer
            ladder={[300, 600, 1200]}
          />
          <NumberField
            label="Learning rate"
            value={values.rate}
            onChange={(v) => set({ rate: v })}
            min={0.0005}
            max={0.05}
            step={0.0005}
            ladder={[0.003, 0.01]}
          />
          <Select label="Model shown" value={shown} options={models} onChange={(v) => set({ shown: v })} />
          <NumberField
            label="Euler steps"
            value={values.euler}
            onChange={(v) => set({ euler: v })}
            min={1}
            max={32}
            step={1}
            integer
            ladder={[1, 2, 4, 8, 32]}
          />
        </>
      }
      readouts={[
        { label: 'straightness of the shown model', value: current ? formatNumber(current.straightness) : '—' },
        {
          label: 'distance at these steps',
          value: current && STEP_COUNTS.includes(n) ? formatNumber(current.distance[STEP_COUNTS.indexOf(n)] ?? 0) : '—',
        },
        ...jobReadouts(job),
      ]}
      caption="Left: forty trajectories of the chosen model, integrated from fixed noise with the chosen number of Euler steps; diamonds are the samples. The flow-matching model (1-rectified flow) bends its paths, so one Euler step lands every sample near the middle of the data. One reflow round retrains the network on pairs of noise and its own samples; its paths are nearly straight and one step already gives a recognisable data set. Right: sliced Wasserstein distance between 400 samples and the data, against the number of Euler steps, for every model. Straightness is the mean squared gap between the velocity along a path and the straight chord from its start to its end. A second reflow straightens further but compounds the errors of the first."
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" square build={buildPaths} />
        <ResponsiveChart className="min-w-0" aspect={1} build={buildQuality} />
      </div>
    </FigureFrame>
  )
}
