import { useCallback, useEffect, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { cartesian, contours, heatmap, lines, points } from 'omai-render/charts'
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
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { generate } from 'omai-engine/data'
import { moons } from 'omai-engine/datasets'
import { keyFromPath } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'
import { centredField, predictionGrid, randomFeatureLogistic } from '../_shared/models'
import { featureDropout, inputJitter, labelPerClass, selfTraining, type SelfTrainingState } from '../_shared/wrappers'

const N = 200
const N_TEST = 1000
const NX = 41
const NY = 31
const X_RANGE: [number, number] = [-1.5, 2.5]
const Y_RANGE: [number, number] = [-1, 1.5]
const GRID = predictionGrid(X_RANGE, Y_RANGE, NX, NY)
// Teacher: logistic regression on 40 random Fourier features. Students: 80 features at a shorter lengthscale.
const TEACHER = randomFeatureLogistic({ components: 40, lengthscale: 0.6, l2: 0.01, seed: 1 })
const STUDENT = { components: 80, lengthscale: 0.45, l2: 0.01, seed: 2 }
const PLAIN_STUDENT = randomFeatureLogistic(STUDENT)

/** The two runs the figure draws: the noisy student's states and the test accuracy of both by generation. */
interface Runs {
  readonly noisy: SelfTrainingState[]
  readonly noisyAcc: number[]
  readonly plainAcc: number[]
  readonly plainStopped: number
}

/** The last value that was defined, kept while a new one is computed. */
function useLastResult<R>(result: R | undefined, initial: R): R {
  const [held, setHeld] = useState(initial)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/** Accuracy of the arg max over rows `from` onwards of row-major two-class probabilities. */
function tailAccuracy(probs: Float64Array, from: number, truth: readonly number[]): number {
  let right = 0
  for (let i = 0; i < truth.length; i++) {
    const r = from + i
    if ((probs[2 * r + 1] > probs[2 * r] ? 1 : 0) === truth[i]) right++
  }
  return right / truth.length
}

/**
 * Noisy Student generations on two moons: a teacher fitted to a few labels pseudo-labels the rest; a larger student is
 * fitted to labels and pseudo-labels with input jitter and feature dropout, and becomes the next teacher. The same
 * student without noise runs beside it.
 */
export function NoisyStudentGenerations() {
  const { values: fig, set } = useParams({ jitter: 0.15, dropout: 0.3, generations: 5, perClass: 4, seed: 7 })
  const { jitter, dropout, generations, perClass, seed } = fig
  const t = useTokens()

  const data = useMemo(() => {
    const d = generate(moons, { knobs: { n: N, noise: 0.15, spacing: 'random' }, key: keyFromPath(0, seed) }).data
    const test = generate(moons, {
      knobs: { n: N_TEST, noise: 0.15, spacing: 'random' },
      key: keyFromPath(0, seed, 'test'),
    }).data
    const x = toArray(d.x) as number[][]
    const y = toFlat(d.y)
    const split = labelPerClass(y, perClass, keyFromPath(0, seed, 'split'))
    return {
      x,
      y,
      split,
      // The grid rows first, then the test set: one prediction pass per generation gives the field and the accuracy.
      evaluate: [...GRID.points, ...(toArray(test.x) as number[][])],
      testY: toFlat(test.y),
      px: x.map((r) => r[0]),
      py: x.map((r) => r[1]),
    }
  }, [seed, perClass])

  // Both runs, one per slice of the main thread (a few hundred milliseconds together).
  const stages = useMemo(
    () => [
      {
        name: 'training students',
        run: function* () {
          const problem = { x: data.x, labels: data.split.labels, classes: 2, truth: data.y, evaluate: data.evaluate }
          const key = keyFromPath(0, seed, 'noisy-student')
          const accuracy = (p: Float64Array) => tailAccuracy(p, NX * NY, data.testY)
          const plain = selfTraining(problem, { base: TEACHER, student: PLAIN_STUDENT, threshold: 0 }, generations, key)
          yield 0.4
          const noisy = selfTraining(
            problem,
            {
              base: TEACHER,
              student: randomFeatureLogistic({ ...STUDENT, featureNoise: featureDropout(dropout, 2) }),
              ...(jitter > 0 ? { augment: inputJitter(jitter, 3) } : {}),
              threshold: 0,
            },
            generations,
            key,
          )
          // A run that stops early (its pseudo-labels no longer change) keeps its last accuracy.
          const padded = (acc: number[]) =>
            Array.from({ length: generations + 1 }, (_, g) => acc[Math.min(g, acc.length - 1)])
          const runs: Runs = {
            noisy,
            noisyAcc: padded(noisy.map((s) => accuracy(s.evaluateProbs))),
            plainAcc: padded(plain.map((s) => accuracy(s.evaluateProbs))),
            plainStopped: plain[plain.length - 1].t,
          }
          return runs
        },
      },
    ],
    [data, jitter, dropout, generations, seed],
  )
  const job = useJob<Runs>({ stages, inputs: [stages] })
  const run = useLastResult<Runs | null>(job.phase === 'done' ? job.result : undefined, null)
  const stale = job.phase === 'running'

  const count = run?.noisy.length ?? 1
  const walk = usePlayback(count, { fps: 60 })
  const { pause, seek } = walk
  useEffect(() => {
    pause()
    seek(0)
  }, [seed, perClass, jitter, dropout, generations, pause, seek])
  const at = Math.min(walk.frame, count - 1)
  const s = run?.noisy[at]

  const field = useMemo(() => (s ? centredField(s.evaluateProbs, NX, NY) : null), [s])
  const surface = useMemo(
    () =>
      field
        ? [
            heatmap(field, {
              x: GRID.gx,
              y: GRID.gy,
              ramp: [...palette.diverging.negative, palette.diverging.midpoint[t.mode], ...palette.diverging.positive],
              centre: 0,
              range: [-0.5, 0.5],
              label: '$P(\\text{class } 1) - \\tfrac{1}{2}$',
              opacity: stale ? 0.25 : 0.5,
            }),
            contours(field, { x: GRID.gx, y: GRID.gy, levels: [0], colour: t.fg, labels: false, width: 1.5 }),
          ]
        : [],
    [field, stale, t.mode, t.fg],
  )
  const buildData = useCallback(
    (f: Figure) => {
      const U = data.split.unlabelled
      const at = (rows: number[]) => ({ x: rows.map((i) => data.px[i]), y: rows.map((i) => data.py[i]) })
      const right = s ? [0, 1].map((k) => U.filter((i) => s.proposed[i] === k && data.y[i] === k)) : [[], []]
      const wrong = s ? U.filter((i) => s.proposed[i] >= 0 && s.proposed[i] !== data.y[i]) : []
      return cartesian(
        [
          ...surface,
          points(
            [
              ...right.map((rows, k) => ({
                name: `pseudo-label ${k}`,
                ...at(rows),
                colour: k === 0 ? t.tab0 : t.tab1,
                size: 4,
                opacity: 0.6,
              })),
              { name: 'wrong pseudo-label', ...at(wrong), colour: t.tab7, size: 6 },
              { name: 'labelled', ...at(data.split.labelled), colour: t.fg, size: 9 },
            ].filter((p) => p.x.length > 0),
          ),
        ],
        { figure: f, aspect: 'equal', x: { label: '$x_1$', limits: X_RANGE }, y: { label: '$x_2$', limits: Y_RANGE } },
      )
    },
    [surface, data, s, t],
  )
  const buildCurves = useCallback(
    (f: Figure) => {
      if (!run)
        return cartesian([], {
          figure: f,
          x: { label: 'generation', limits: [0, generations] },
          y: { label: 'test accuracy' },
        })
      const gens = run.noisyAcc.map((_, g) => g)
      const lo = Math.min(...run.noisyAcc, ...run.plainAcc)
      const hi = Math.max(...run.noisyAcc, ...run.plainAcc)
      return cartesian(
        [
          lines([
            {
              name: 'noisy student',
              x: gens,
              y: run.noisyAcc,
              colour: t.tab0,
              width: 2,
              markers: true,
              opacity: stale ? 0.4 : 1,
            },
            {
              name: 'student without noise',
              x: gens,
              y: run.plainAcc,
              colour: t.tab1,
              width: 2,
              markers: true,
              dash: 'dashed',
              opacity: stale ? 0.4 : 1,
            },
            {
              name: 'current generation',
              x: [at, at],
              y: [lo - 0.01, hi + 0.01],
              colour: t.muted,
              width: 1,
              opacity: 0.7,
            },
          ]),
        ],
        {
          figure: f,
          x: { label: 'generation', limits: [0, Math.max(1, gens.length - 1)] },
          y: { label: 'test accuracy' },
        },
      )
    },
    [run, at, stale, generations, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Noisy Student, generation by generation"
      caption="Left: two moons with a few labelled points (ink). Generation 0 is the teacher, fitted to the labels alone; each later generation is a larger student fitted to the labels and to the previous model's pseudo-labels on every unlabelled point, with input noise (jittered copies) and dropout on its features, and it then labels the data for the next student. The shading is the current model's $P(\text{class } 1) - \tfrac{1}{2}$ with its boundary in ink; coloured points show the pseudo-labels it hands on, red ones wrong. Right: test accuracy by generation for the noisy student and for the same student trained without noise. Step through the generations with the player. Without noise the student reproduces the teacher's pseudo-labels and the loop stops after one generation; with moderate noise the boundary moves into the gap between the moons; too much noise blurs it."
      controls={
        <>
          <NumberField
            label="input noise sd"
            value={jitter}
            onChange={(v) => set({ jitter: v })}
            min={0}
            max={0.5}
            step={0.01}
          />
          <NumberField
            label="feature dropout rate"
            value={dropout}
            onChange={(v) => set({ dropout: v })}
            min={0}
            max={0.8}
            step={0.05}
          />
          <NumberField
            label="generations"
            value={generations}
            onChange={(v) => set({ generations: v })}
            min={1}
            max={10}
            step={1}
            integer
            ladder={[1, 3, 5, 10]}
          />
          <NumberField
            label="labels per class"
            value={perClass}
            onChange={(v) => set({ perClass: v })}
            min={1}
            max={20}
            step={1}
            integer
            ladder={[2, 4, 8]}
          />
          <NumberField
            label="data seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            step={1}
            integer
          />
          <div className="w-full">
            <Player controller={walk} stamp={(k) => `generation ${k}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'generation', value: s ? s.t : '…' },
        { label: 'test accuracy, noisy student', value: run ? formatNumber(run.noisyAcc[at]) : '…' },
        { label: 'without noise', value: run ? formatNumber(run.plainAcc[at]) : '…' },
        { label: 'teacher', value: run ? formatNumber(run.noisyAcc[0]) : '…' },
        { label: 'wrong pseudo-labels', value: s ? formatNumber(s.pseudoLabelError) : '…' },
        { label: 'noiseless run stops at', value: run ? `generation ${run.plainStopped}` : '…' },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildData} />
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildCurves} />
      </div>
    </FigureFrame>
  )
}
