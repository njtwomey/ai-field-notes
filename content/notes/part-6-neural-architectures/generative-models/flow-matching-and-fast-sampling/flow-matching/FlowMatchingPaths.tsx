import { useCallback, useMemo, useState } from 'react'
import { cartesian, type Curve, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  Player,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { slicedWasserstein } from 'omai-engine/losses'
import { keyFromPath, normal } from 'omai-engine/random'
import { item, toArray } from 'omai-engine/tensor'
import { contentStage } from '@/workers/stage'
import { useTracePlayback } from '@/components/widgets/trace-playback'
import { jobReadouts, useLastResult } from '../_shared/figure-hooks'
import type { FlowTrainInput, FlowTrainResult } from '../_shared/flow-training.stage'
import { DATASETS, eulerPaths, type FlowDataset, pathCurves, unpackParams, velocityOf } from '../_shared/velocity-net'

const BOX = 3.5
const PAIRS = 40
const keep = inBox([-BOX, BOX], [-BOX, BOX])
/** Fixed noise: the first 40 points start the paths, all 400 make the sample cloud. */
const NOISE = toArray(normal(keyFromPath(0, 51), [400, 2])) as number[][]
/** Points a fraction `f` of the way from `a` to `b`, row by row. */
const lerpRows = (a: number[][], b: number[][] | undefined, f: number) =>
  a.map((p, j) => {
    const q = b?.[j]
    return q && f > 0 ? [p[0] + f * (q[0] - p[0]), p[1] + f * (q[1] - p[1])] : p
  })

/** Conditional straight paths against the learned marginal flow of a flow-matching model trained in the worker. */
export function FlowMatchingPaths() {
  const t = useTokens()
  const { values, set } = useParams({ dataset: 'moons' as FlowDataset, steps: 1200, rate: 0.01, euler: 8 })
  const [start, setStart] = useState<[number, number]>([-1.5, 1.5])

  const { dataset, steps, rate } = values
  const stages = useMemo(() => {
    const input: FlowTrainInput = { dataset, steps, rate, reflowRounds: 0, reflowSteps: 0 }
    return [
      contentStage<undefined, FlowTrainResult>({
        name: 'training the velocity field',
        module: 'flow-matching-and-fast-sampling/_shared/flow-training',
        fn: 'trainFlows',
        input: () => input,
      }),
    ]
  }, [dataset, steps, rate])
  const job = useJob<FlowTrainResult>({ stages, inputs: [dataset, steps, rate] })
  const run = useLastResult(job.phase === 'done' ? job.result : undefined)

  const velocity = useMemo(() => (run?.models[0] ? velocityOf(unpackParams(run.models[0].params)) : undefined), [run])
  const data = useMemo(() => run?.data ?? [], [run])
  const n = Math.max(1, Math.round(values.euler))

  // The whole cloud at every Euler step, played from noise (t = 0) to samples (t = 1); a new field or step count
  // returns to t = 0.
  const cloudTrace = useMemo(() => (velocity ? eulerPaths(velocity, NOISE, n) : []), [velocity, n])
  const { playback, index, frac, sampleAt } = useTracePlayback(n + 1, cloudTrace)
  const cloudNow = useMemo(
    () => (cloudTrace.length ? lerpRows(cloudTrace[index] ?? [], cloudTrace[index + 1], frac) : []),
    [cloudTrace, index, frac],
  )
  const tNow = (index + frac) / n

  const learned = useMemo(() => {
    if (!velocity) return { paths: [] as Curve[], cloud: [] as number[][], mine: [] as number[][] }
    const paths = pathCurves(eulerPaths(velocity, NOISE.slice(0, PAIRS), n))
    const cloud = cloudTrace.at(-1) ?? []
    const mine = eulerPaths(velocity, [start], n).map((step) => step[0] ?? [0, 0])
    return {
      paths: paths.map((p): Curve => ({
        name: 'learned paths',
        x: p.x,
        y: p.y,
        colour: t.tab1,
        width: 1,
        opacity: 0.6,
      })),
      cloud,
      mine,
    }
  }, [velocity, cloudTrace, n, start, t])

  const distance = useMemo(
    () =>
      learned.cloud.length && data.length
        ? item(
            slicedWasserstein(learned.cloud, data.slice(0, learned.cloud.length), keyFromPath(0, 52), {
              projections: 64,
              root: true,
            }),
          )
        : undefined,
    [learned.cloud, data],
  )

  const buildConditional = useCallback(
    (fig: Figure) => {
      const pairs: Curve[] = data.length
        ? NOISE.slice(0, PAIRS).map((z, i) => {
            const x1 = data[(i * 13) % data.length] ?? [0, 0]
            return {
              name: 'straight conditional paths',
              x: [z[0] ?? 0, x1[0] ?? 0],
              y: [z[1] ?? 0, x1[1] ?? 0],
              colour: t.tab0,
              width: 1,
              opacity: 0.6,
            }
          })
        : []
      return cartesian(
        [
          ...(data.length
            ? [
                points([
                  {
                    name: 'data $\\mathbf{x}_1$',
                    x: data.map((p) => p[0] ?? 0),
                    y: data.map((p) => p[1] ?? 0),
                    colour: t.muted,
                    size: 3,
                  },
                ]),
              ]
            : []),
          ...(pairs.length ? [lines(pairs)] : []),
          points([
            {
              name: 'noise $\\mathbf{x}_0$',
              x: NOISE.slice(0, PAIRS).map((p) => p[0] ?? 0),
              y: NOISE.slice(0, PAIRS).map((p) => p[1] ?? 0),
              colour: t.tab0,
              size: 5,
            },
          ]),
          ...(pairs.length
            ? [
                points([
                  {
                    name: '$\\mathbf{x}_t$ on its line',
                    x: NOISE.slice(0, PAIRS).map((z, i) => {
                      const x1 = data[(i * 13) % data.length] ?? [0, 0]
                      return (z[0] ?? 0) + tNow * ((x1[0] ?? 0) - (z[0] ?? 0))
                    }),
                    y: NOISE.slice(0, PAIRS).map((z, i) => {
                      const x1 = data[(i * 13) % data.length] ?? [0, 0]
                      return (z[1] ?? 0) + tNow * ((x1[1] ?? 0) - (z[1] ?? 0))
                    }),
                    colour: t.fg,
                    size: 4,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          title: 'Training targets: straight lines from $\\mathbf{x}_0$ to $\\mathbf{x}_1$',
          aspect: 'equal',
          x: { label: '$\\mathbf{x}_1$ coordinate 1', limits: [-BOX, BOX] },
          y: { label: 'coordinate 2', limits: [-BOX, BOX] },
        },
      )
    },
    [data, tNow, t],
  )

  const buildLearned = useCallback(
    (fig: Figure) => {
      const mine = learned.mine
      const end = mine.at(-1)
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
          ...(learned.paths.length ? [lines(learned.paths)] : []),
          ...(cloudNow.length
            ? [
                points([
                  {
                    name: `samples, ${n} Euler steps`,
                    x: cloudNow.map((p) => p[0] ?? 0),
                    y: cloudNow.map((p) => p[1] ?? 0),
                    colour: t.tab1,
                    size: 3,
                  },
                ]),
              ]
            : []),
          ...(mine.length > 1
            ? [
                lines([
                  {
                    name: 'dragged start',
                    x: mine.map((p) => p[0] ?? 0),
                    y: mine.map((p) => p[1] ?? 0),
                    colour: t.fg,
                    width: 2.5,
                  },
                ]),
              ]
            : []),
          ...(end
            ? [
                points([
                  { name: 'its sample', x: [end[0] ?? 0], y: [end[1] ?? 0], colour: t.fg, symbol: 'diamond', size: 11 },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          title: 'The learned flow $\\mathbf{v}_\\theta$, integrated by Euler',
          aspect: 'equal',
          x: { label: 'coordinate 1', limits: [-BOX, BOX] },
          y: { label: 'coordinate 2', limits: [-BOX, BOX] },
        },
      )
    },
    [learned, cloudNow, data, n, t],
  )

  const finalLoss = run?.models[0]?.loss.value.at(-1)

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Flow matching: straight training targets, curved learned paths"
      controls={
        <>
          <Select label="Dataset" value={values.dataset} options={DATASETS} onChange={(v) => set({ dataset: v })} />
          <NumberField
            label="Training steps"
            value={values.steps}
            onChange={(v) => set({ steps: v })}
            min={100}
            max={4000}
            step={100}
            integer
            ladder={[300, 1200, 2400]}
          />
          <NumberField
            label="Learning rate"
            value={values.rate}
            onChange={(v) => set({ rate: v })}
            min={0.0005}
            max={0.05}
            step={0.0005}
            ladder={[0.003, 0.01, 0.02]}
          />
          <NumberField
            label="Euler steps"
            value={values.euler}
            onChange={(v) => set({ euler: v })}
            min={1}
            max={64}
            step={1}
            integer
            ladder={[1, 2, 4, 8, 32]}
          />
          <Player controller={playback} stamp={(f) => `$t$ = ${formatNumber(sampleAt(f) / n)}`} />
        </>
      }
      playback={playback}
      readouts={[
        { label: 'final training loss', value: finalLoss === undefined ? '—' : formatNumber(finalLoss) },
        { label: 'sliced Wasserstein to data', value: distance === undefined ? '—' : formatNumber(distance) },
        { label: 'network evaluations per sample', value: String(n) },
        ...jobReadouts(job),
      ]}
      caption="Left: the regression targets of flow matching. Each noise point $\mathbf{x}_0$ is joined to a data point $\mathbf{x}_1$ drawn independently, and the network is trained to output $\mathbf{x}_1 - \mathbf{x}_0$ at every point of the line. The lines cross, so one point $\mathbf{x}_t$ has many targets, and the loss cannot reach zero. Right: the trained field integrated from noise with the chosen number of Euler steps. Its paths are the average of the crossing lines and bend instead of crossing. Drag the green point to start a path anywhere; its diamond is the sample it produces. With one Euler step every sample lands near the data mean; with 8 or more the samples fill the data. Play to watch time run from $t = 0$ to 1: the ink points slide along the straight training lines (left) while the 400 orange samples follow the learned field from noise to data (right)."
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" square build={buildConditional} />
        <ResponsiveChart
          className="min-w-0"
          square
          build={buildLearned}
          overlay={
            <DraggablePoints
              points={[start]}
              onChange={([p]) => p && setStart([p[0], p[1]])}
              constrain={keep}
              colour={t.tab2}
              labels={['start of the ink path']}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
