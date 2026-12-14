import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { ProbingInput, ProbingResult, ProbingRow } from '../_shared/probing'

/** The probes in order of capacity: the token vector alone, then with 16 to 256 random ReLU features. */
const LABELS = ['linear', '+16', '+32', '+64', '+128', '+256']
const INDEX = LABELS.map((_, i) => i)
const NONE: ProbingRow[] = []
const tick = (v: number) => LABELS[Math.round(v)] ?? ''

/** The last finished result of a job, kept while a new one runs. */
function useLastResult<R>(result: R | undefined, initial: R): R {
  const [held, setHeld] = useState(initial)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * Probes of growing capacity on synthetic token vectors that encode a three-class property and the identity of their
 * word type. Left: held-out accuracy on the property and on a control task that gives each type a random class, with
 * the selectivity between them. Right: the online codelength of the same labels in bits per token.
 */
export function ProbeCapacity() {
  const t = useTokens()
  const { values, set } = useParams({
    strength: 1,
    identity: 1,
    noise: 0.4,
    alpha: 0.1,
    steps: 100,
    seed: 1,
    capacity: 0,
  })
  const { strength, identity, noise, alpha, steps, seed } = values
  const input = useMemo<ProbingInput>(
    () => ({ strength, identity, noise, alpha, steps, seed }),
    [strength, identity, noise, alpha, steps, seed],
  )
  const stages = useMemo(
    () => [
      contentStage<undefined, ProbingResult>({
        name: 'training the probes',
        module: 'evaluating-representations/_shared/probing',
        fn: 'probing',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<ProbingResult>({ stages, inputs: [input] })
  const done = job.phase === 'done' ? job.result : undefined
  const rows = useLastResult(done?.rows, NONE)
  const baseline = useLastResult(done?.baseline, 1 / 3)
  const uniformBits = useLastResult(done?.uniformBits, Math.log2(3))
  const stale = job.phase === 'running'
  const opacity = stale ? 0.4 : 1
  const k = Math.min(Math.max(0, Math.round(values.capacity)), LABELS.length - 1)
  const row = rows[k]
  const x = rows.length === LABELS.length ? INDEX : []

  const buildAccuracy = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          referenceLines({ y: [{ value: baseline, label: 'majority class' }] }, { colour: t.muted, dash: 'dashed' }),
          lines([
            { name: 'property', x, y: x.map((i) => rows[i].task), colour: t.tab0, width: 2.5, opacity },
            { name: 'control task', x, y: x.map((i) => rows[i].control), colour: t.tab1, width: 2.5, opacity },
            {
              name: 'selectivity',
              x,
              y: x.map((i) => rows[i].task - rows[i].control),
              colour: t.tab2,
              dash: 'dashed',
              opacity,
            },
          ]),
          points([
            { x, y: x.map((i) => rows[i].task), colour: t.tab0, size: 7, opacity },
            { x, y: x.map((i) => rows[i].control), colour: t.tab1, size: 7, opacity },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'probe (random ReLU features added)', limits: [-0.3, 5.3], format: tick, ticks: { interval: 1 } },
          y: { label: 'held-out accuracy', limits: [0, 1.02] },
        },
      ),
    [baseline, opacity, rows, t, x],
  )

  const buildBits = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          referenceLines(
            { y: [{ value: uniformBits, label: 'uniform code' }], x: [k] },
            { colour: t.muted, dash: 'dashed' },
          ),
          lines([
            { name: 'property', x, y: x.map((i) => rows[i].taskBits), colour: t.tab0, width: 2.5, opacity },
            { name: 'control task', x, y: x.map((i) => rows[i].controlBits), colour: t.tab1, width: 2.5, opacity },
          ]),
          points([
            { x, y: x.map((i) => rows[i].taskBits), colour: t.tab0, size: 7, opacity },
            { x, y: x.map((i) => rows[i].controlBits), colour: t.tab1, size: 7, opacity },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'probe (random ReLU features added)', limits: [-0.3, 5.3], format: tick, ticks: { interval: 1 } },
          y: { label: 'online codelength (bits per token)', limits: [0, 2.5] },
        },
      ),
    [k, opacity, rows, t, uniformBits, x],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Probe capacity, control tasks and codelength"
      caption={`Sixty word types occur eight times each; a token's 12-dimensional vector is the strength times its type's class mean (three classes), plus the identity strength times a vector of its own type, plus Gaussian noise. The control task gives each type a random class, so it can only be learnt by memorising types. Each probe is softmax regression with a ridge penalty, on the vector alone (linear) or with 16 to 256 random ReLU features of it appended. Left: accuracy on 144 held-out tokens; the selectivity is the property's accuracy minus the control's. The linear probe reads the property at about 0.95 and the control at about 0.5; with 256 features the control climbs above 0.9 and the selectivity nearly vanishes, although the vectors have not changed. Right: the online codelength, the bits needed to send the labels when each block of tokens is coded by a probe trained on the blocks before it. The property stays near 0.2 to 0.35 bits per token at every capacity and the control stays above 1.1, close to the uniform code's 1.58, because a type first seen late cannot be predicted. Drag the vertical line to pick a probe.${
        stale ? ` (Training: ${Math.round(100 * job.progress)}%.)` : ''
      }${job.phase === 'error' ? ` (The run failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <NumberField
            label="property strength"
            value={strength}
            onChange={(v) => set({ strength: v })}
            min={0}
            max={3}
            step={0.1}
          />
          <NumberField
            label="type identity strength"
            value={identity}
            onChange={(v) => set({ identity: v })}
            min={0}
            max={3}
            step={0.1}
          />
          <NumberField
            label="token noise"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={2}
            step={0.1}
          />
          <NumberField
            label="ridge weight $\alpha$"
            value={alpha}
            onChange={(v) => set({ alpha: v })}
            min={0.0001}
            max={10}
            log
            ladder={[0.001, 0.01, 0.1, 1]}
          />
          <NumberField
            label="L-BFGS iterations"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={5}
            max={400}
            integer
            ladder={[25, 50, 100, 200]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
        </>
      }
      readouts={[
        { label: 'probe', value: LABELS[k] },
        { label: 'property accuracy', value: row ? formatNumber(row.task) : '—' },
        { label: 'control accuracy', value: row ? formatNumber(row.control) : '—' },
        { label: 'selectivity', value: row ? formatNumber(row.task - row.control) : '—' },
        { label: 'property bits per token', value: row ? formatNumber(row.taskBits) : '—' },
        { label: 'control bits per token', value: row ? formatNumber(row.controlBits) : '—' },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          aspect={1.2}
          narrowAspect={1.3}
          build={buildAccuracy}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={k}
              onChange={(v) => set({ capacity: Math.round(v) })}
              min={0}
              max={LABELS.length - 1}
              step={1}
              label="probe"
            />
          }
        />
        <ResponsiveChart aspect={1.2} narrowAspect={1.3} build={buildBits} />
      </div>
    </FigureFrame>
  )
}
