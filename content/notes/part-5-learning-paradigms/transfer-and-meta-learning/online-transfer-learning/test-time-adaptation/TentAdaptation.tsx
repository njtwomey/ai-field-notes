import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Select,
  useJob,
  useParams,
  useTokens,
} from 'omai-render/react'
import { contentStage } from '@/workers/stage'
import { SEVERITIES, type Shift, SHIFTS, type StreamOrder, type TtaStudy } from '../_shared/test-time-adaptation'
import type { TtaInput } from './tta.stage'

const ORDERS: { value: StreamOrder; label: string }[] = [
  { value: 'shuffled', label: 'shuffled' },
  { value: 'sorted', label: 'sorted by digit' },
]

/** The last finished result, kept while a new one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

const percent = (v: number | undefined) => (v === undefined ? '…' : `${(100 * v).toFixed(1)}%`)
const snap = (v: number) => Math.round(Math.min(5, Math.max(0, v)) * 2) / 2

/** Source, batch-statistics and Tent accuracy on corrupted digits, and the prediction entropy along the stream. */
export function TentAdaptation() {
  const t = useTokens()
  const { values, set } = useParams({
    shift: 'blur' as Shift,
    severity: 5,
    order: 'shuffled' as StreamOrder,
    batchSize: 64,
    rate: 0.03,
    passes: 3,
    seed: 1,
  })
  const { shift, severity, order, batchSize, rate, passes, seed } = values

  const stages = useMemo(
    () => [
      contentStage<undefined, TtaStudy>({
        name: 'training the source network and adapting it',
        module: 'test-time-adaptation/tta',
        fn: 'study',
        input: (): TtaInput => ({ shift, order, batchSize, rate, passes, seed }),
      }),
    ],
    [shift, order, batchSize, rate, passes, seed],
  )
  const job = useJob<TtaStudy>({ stages, inputs: [stages] })
  const study = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'
  const run = study?.runs[SEVERITIES.indexOf(snap(severity))]

  const buildAccuracy = useCallback(
    (fig: Figure) => {
      const x = study ? study.severities : []
      const series = (m: 'source' | 'bn' | 'tent') => (study ? study.runs.map((r) => r[m].accuracy) : [])
      const opacity = stale ? 0.4 : 1
      return cartesian(
        [
          lines([
            { name: 'source statistics', x, y: series('source'), colour: t.tab0, markers: true, opacity },
            { name: 'test-batch statistics', x, y: series('bn'), colour: t.tab1, markers: true, opacity },
            { name: 'Tent', x, y: series('tent'), colour: t.tab2, markers: true, opacity },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'corruption severity', limits: [0, 5] },
          y: { label: 'test accuracy (last pass)', limits: [0, 1] },
        },
      )
    },
    [study, stale, t],
  )

  const buildEntropy = useCallback(
    (fig: Figure) => {
      const trace = (m: 'source' | 'bn' | 'tent') => {
        const h = run ? run[m].batchEntropy : []
        return { x: h.map((_, i) => i + 1), y: h }
      }
      const n = run ? run.tent.batchEntropy.length : 1
      const opacity = stale ? 0.4 : 1
      return cartesian(
        [
          lines([
            { name: 'source statistics', ...trace('source'), colour: t.tab0, opacity },
            { name: 'test-batch statistics', ...trace('bn'), colour: t.tab1, opacity },
            { name: 'Tent', ...trace('tent'), colour: t.tab2, opacity },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'batch in the stream (all passes)', limits: [1, Math.max(2, n)] },
          y: { label: 'mean prediction entropy (nats)', limits: [0, 1] },
        },
      )
    },
    [run, stale, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Adapting a digit classifier to corrupted test images"
      caption="A 64-32-32-10 network with batch normalisation after each hidden layer (omai-engine Sequential, trained by fit with Adam for 30 epochs) learns 1,258 clean 8×8 digits; the other 539 are corrupted and arrive as a stream of batches. Source statistics: the running statistics from training. Test-batch statistics: each batch normalised with its own mean and variance. Tent: test-batch statistics plus one Adam step per batch on the normalisation scales and shifts (128 numbers) to lower the mean entropy of the batch's predictions, carried over from batch to batch and from pass to pass. Left: accuracy over the last pass against the severity of the corruption; drag the vertical line or type a severity. Right: the mean entropy of each batch's predicted class probabilities along the stream at that severity. At the defaults (blur, severity 5, batches of 64, rate 0.03, three passes) the source network scores 41%, test-batch statistics 73% and Tent 76%. Contrast and brightness is an affine map of every pixel, which batch statistics undo exactly (97% at every severity). Gaussian noise is not a change of statistics: no method recovers it, and Tent lowers the entropy while its accuracy falls. Sorting the stream by digit gives every batch the statistics of one or two classes, and both adaptive methods fall to about a third."
      controls={
        <>
          <Select label="corruption" value={shift} options={SHIFTS} onChange={(v) => set({ shift: v })} />
          <NumberField
            label="severity"
            value={severity}
            onChange={(v) => set({ severity: snap(v) })}
            min={0}
            max={5}
            step={0.5}
          />
          <Select label="stream order" value={order} options={ORDERS} onChange={(v) => set({ order: v })} />
          <NumberField
            label="batch size"
            value={batchSize}
            onChange={(v) => set({ batchSize: v })}
            min={4}
            max={256}
            step={1}
            integer
            ladder={[8, 32, 64, 128]}
            slider={false}
          />
          <NumberField
            label="Tent learning rate"
            value={rate}
            onChange={(v) => set({ rate: v })}
            min={0.0001}
            max={1}
            log
            ladder={[0.01, 0.03, 0.1]}
            slider={false}
          />
          <NumberField
            label="passes over the stream"
            value={passes}
            onChange={(v) => set({ passes: v })}
            min={1}
            max={10}
            step={1}
            integer
            ladder={[1, 3, 10]}
            slider={false}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={99}
            integer
            slider={false}
          />
        </>
      }
      readouts={[
        { label: `source, severity ${snap(severity)}`, value: percent(run?.source.accuracy) },
        { label: 'test-batch statistics', value: percent(run?.bn.accuracy) },
        { label: 'Tent', value: percent(run?.tent.accuracy) },
        { label: 'Tent: share of the most predicted digit', value: percent(run?.tent.topClassShare) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 420}
          narrowAspect={360 / 280}
          build={buildAccuracy}
          overlay={
            <DraggableLine
              axis="x"
              value={severity}
              min={0}
              max={5}
              step={0.5}
              label="severity"
              onChange={(v) => set({ severity: snap(v) })}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={720 / 420} narrowAspect={360 / 280} build={buildEntropy} />
      </div>
    </FigureFrame>
  )
}
