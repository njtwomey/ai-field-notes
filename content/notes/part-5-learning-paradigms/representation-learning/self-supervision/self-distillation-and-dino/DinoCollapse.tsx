import { useCallback, useMemo, useState } from 'react'
import { cartesian, histogram, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Toggle, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { type DinoInput, type DinoResult, PROTOTYPES } from '../_shared/dino-toy'

const UNIFORM = Math.log(PROTOTYPES)
const PER_BLOB = Math.log(4)
const EDGES = Array.from({ length: PROTOTYPES + 1 }, (_, k) => k - 0.5)
const INDEX = Array.from({ length: PROTOTYPES }, (_, k) => k)

/** The last finished result, kept while a new one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * DINO on four blobs: switch centring off or raise the teacher temperature, and watch the teacher's output entropy go
 * to zero (one prototype for every point) or to log K (the uniform output).
 */
export function DinoCollapse() {
  const t = useTokens()
  const { values, set } = useParams({
    centring: true as boolean,
    teacherTemperature: 0.04,
    momentum: 0.99,
    steps: 400,
    learningRate: 0.01,
    seed: 1,
  })
  const { centring, teacherTemperature, momentum, steps, learningRate, seed } = values
  const stages = useMemo(
    () => [
      contentStage<undefined, DinoResult>({
        name: 'training student and teacher',
        module: 'self-supervision/_shared/dino-toy',
        fn: 'dinoToy',
        input: (): DinoInput => ({ centring, teacherTemperature, momentum, steps, learningRate, seed }),
      }),
    ],
    [centring, teacherTemperature, momentum, steps, learningRate, seed],
  )
  const job = useJob<DinoResult>({
    stages,
    inputs: [centring, teacherTemperature, momentum, steps, learningRate, seed],
  })
  const run = useLastResult(job.phase === 'done' ? job.result : undefined)
  const made = run?.input
  const stale =
    made === undefined ||
    made.centring !== centring ||
    made.teacherTemperature !== teacherTemperature ||
    made.momentum !== momentum ||
    made.steps !== steps ||
    made.learningRate !== learningRate ||
    made.seed !== seed
  const opacity = stale ? 0.4 : 1
  const cps = run?.checkpoints ?? []
  const last = cps[cps.length - 1]

  const shares = useMemo(() => {
    const counts = INDEX.map(() => 0)
    for (const k of run?.prototype ?? []) counts[k] += 1
    const n = run?.prototype.length ?? 1
    return counts.map((c) => c / n)
  }, [run])
  const confidence = run ? run.confidence.reduce((a, b) => a + b, 0) / run.confidence.length : NaN
  const pending = job.phase === 'error' ? 'failed' : 'training…'

  const buildEntropy = useCallback(
    (fig: Figure) => {
      const at = cps.map((c) => c.step)
      const end = Math.max(steps, 1)
      return cartesian(
        [
          lines([
            {
              name: 'uniform output, log K',
              x: [0, end],
              y: [UNIFORM, UNIFORM],
              colour: t.muted,
              dash: 'dashed',
              width: 1,
            },
            {
              name: 'one prototype per blob, log 4',
              x: [0, end],
              y: [PER_BLOB, PER_BLOB],
              colour: t.muted,
              dash: 'dotted',
              width: 1,
            },
            {
              name: 'teacher entropy per point',
              x: at,
              y: cps.map((c) => c.entropy),
              colour: t.tab0,
              opacity,
            },
            {
              name: 'entropy of the mean output',
              x: at,
              y: cps.map((c) => c.entropyOfMean),
              colour: t.tab1,
              opacity,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'teacher output during training',
          x: { label: 'training step', limits: [0, end] },
          y: { label: 'entropy (nats)', limits: [0, 2.3] },
        },
      )
    },
    [cps, steps, opacity, t],
  )

  const buildUsage = useCallback(
    (fig: Figure) =>
      cartesian(
        run
          ? [histogram(INDEX, { bins: EDGES, weights: shares, name: 'share of points', colour: t.tab2, opacity })]
          : [],
        {
          figure: fig,
          title: 'prototype picked by the final teacher',
          x: { label: 'prototype k', limits: [-0.5, PROTOTYPES - 0.5] },
          y: { label: 'share of points', limits: [0, 1] },
          legend: false,
        },
      ),
    [run, shares, opacity, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Centring and sharpening keep DINO from collapsing"
      caption={`256 points in four Gaussian blobs. Student and teacher are the same network (two hidden layers of 32 ReLU units, ${PROTOTYPES} outputs); each training step jitters every point twice (Gaussian noise of sd 0.4) to make two views, and the student is trained with Adam to match, on one view, the teacher's centred and sharpened softmax on the other. The student temperature is 0.1; the teacher follows the student as a moving average with rate λ. Left: the mean entropy of the teacher's output per point, and the entropy of its output averaged over all points. Right: how the points split among the outputs under the final teacher. With centring and a teacher temperature of 0.04 the four blobs take four different outputs: each point's output is nearly one-hot (entropy near 0) and the average output is spread over four (entropy near log 4). Without centring every point takes the same output and both entropies fall to 0. With centring but a teacher temperature of 0.2, above the student's, every output becomes uniform and the per-point entropy rises to log 8.`}
      controls={
        <>
          <Toggle label="centring" value={centring} onChange={(v) => set({ centring: v })} />
          <NumberField
            label="teacher temperature τ_t"
            value={teacherTemperature}
            onChange={(v) => set({ teacherTemperature: v })}
            min={0.01}
            max={1}
            ladder={[0.04, 0.1, 0.2]}
            slider={false}
          />
          <NumberField
            label="teacher momentum λ"
            value={momentum}
            onChange={(v) => set({ momentum: v })}
            min={0}
            max={0.999}
            ladder={[0.9, 0.99, 0.996]}
            slider={false}
          />
          <NumberField
            label="training steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={20}
            max={2000}
            integer
            ladder={[200, 400, 800]}
            slider={false}
          />
          <NumberField
            label="Adam step size"
            value={learningRate}
            onChange={(v) => set({ learningRate: v })}
            min={1e-4}
            max={0.1}
            ladder={[0.003, 0.01, 0.03]}
            slider={false}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
        </>
      }
      readouts={[
        { label: 'outputs in use (≥ 2% of points)', value: run ? `${run.used} of ${PROTOTYPES}` : pending },
        { label: 'teacher entropy per point', value: last ? formatNumber(last.entropy) : pending },
        { label: 'entropy of the mean output', value: last ? formatNumber(last.entropyOfMean) : pending },
        {
          label: 'mean largest teacher probability',
          value: Number.isFinite(confidence) ? formatNumber(confidence) : pending,
        },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={480 / 300} narrowAspect={360 / 280} build={buildEntropy} />
        <ResponsiveChart className="min-w-0" aspect={480 / 300} narrowAspect={360 / 280} build={buildUsage} />
      </div>
    </FigureFrame>
  )
}
