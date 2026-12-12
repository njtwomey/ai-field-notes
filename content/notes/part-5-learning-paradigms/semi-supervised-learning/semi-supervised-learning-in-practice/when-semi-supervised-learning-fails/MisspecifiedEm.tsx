import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, lines, points, rug } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Select,
  useJob,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { normal } from 'omai-engine/dists'
import { toFlat } from 'omai-engine/tensor'
import {
  bayesError,
  drawLineSample,
  type LineMixtureProblem,
  mixtureDensities,
  ruleBoundaries,
  ruleError,
} from '../_shared/line-mixtures'
import { lineRule, semiSupervisedEm } from '../_shared/semi-supervised-em'
import type { EmCurveInput, emErrorCurve } from './em-curve.stage'

type ProblemKey = 'correct' | 'bimodal' | 'skewed'
/** Three problems on the line, equal priors; the model always fits one Gaussian per class. */
const PROBLEMS: Record<ProblemKey, LineMixtureProblem> = {
  correct: { classes: [[[1, -1, 1]], [[1, 1.5, 1]]] },
  bimodal: {
    classes: [
      [
        [0.5, -2.5, 0.6],
        [0.5, 2.0, 0.6],
      ],
      [[1, 0.5, 0.6]],
    ],
  },
  skewed: {
    classes: [
      [
        [0.7, -1.5, 0.6],
        [0.3, 1.2, 1.2],
      ],
      [[1, 2.5, 0.7]],
    ],
  },
}
const PROBLEM_OPTIONS: { value: ProblemKey; label: string }[] = [
  { value: 'correct', label: 'each class one Gaussian (model correct)' },
  { value: 'bimodal', label: 'class 0 has two modes' },
  { value: 'skewed', label: 'class 0 is skewed' },
]
const U_GRID = [10, 30, 100, 300, 1000, 3000]
const REPEATS = 12
const MAX_STEPS = 300
const X_RANGE: [number, number] = [-6, 6]
const XS = Array.from({ length: 241 }, (_, i) => X_RANGE[0] + ((X_RANGE[1] - X_RANGE[0]) * i) / 240)
/** w · N(x | m, v) over XS, one vector call. */
const weightedGauss = (w: number, m: number, v: number) => toFlat(normal(m, Math.sqrt(v)).prob(XS)).map((p) => w * p)
type Curve = ReturnType<typeof emErrorCurve>

/** The last finished result, kept while a new one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * Semi-supervised EM with one Gaussian per class, on a problem where that model is right and on two where it is wrong:
 * the fitted densities and boundary as EM runs, and the error against the number of unlabelled points.
 */
export function MisspecifiedEm() {
  const t = useTokens()
  const { values, set } = useParams({ problem: 'bimodal' as ProblemKey, perClass: 4, lambda: 1, u: 300, seed: 9 })
  const { problem: key, perClass, lambda, u, seed } = values
  const problem = PROBLEMS[key]
  const bayes = useMemo(() => bayesError(problem), [problem])

  // Mean error over repeats for every unlabelled count, and the supervised error (λ = 0), in the stage worker.
  const curveTag = `${key}/${perClass}/${lambda}/${seed}`
  const stages = useMemo(
    () => [
      contentStage<undefined, Curve>({
        name: 'running EM',
        module: 'when-semi-supervised-learning-fails/em-curve',
        fn: 'emErrorCurve',
        input: (): EmCurveInput => ({
          tag: curveTag,
          problem,
          perClass,
          lambda,
          seed,
          uGrid: U_GRID,
          repeats: REPEATS,
          maxSteps: MAX_STEPS,
        }),
      }),
    ],
    [problem, perClass, lambda, seed, curveTag],
  )
  const job = useJob<Curve>({ stages, inputs: [problem, perClass, lambda, seed] })
  const curve = useLastResult(job.phase === 'done' ? job.result : undefined)
  const curveStale = curve === undefined || curve.input.tag !== curveTag

  // One sample at the chosen u, traced through EM.
  const sample = useMemo(() => drawLineSample(problem, [seed, 'shown'], perClass, u), [problem, seed, perClass, u])
  const states = useMemo(
    () =>
      semiSupervisedEm(
        { x: sample.x.map((v) => [v]), labels: sample.labels, classes: 2 },
        { unlabelledWeight: lambda, varianceFloor: 0.01, tolerance: 1e-7 },
        MAX_STEPS,
      ).map((st) => {
        const rule = lineRule(st)
        return { t: st.t, ...rule, error: ruleError(problem, rule), boundaries: ruleBoundaries(rule) }
      }),
    [sample, lambda, problem],
  )
  // The walk-through opens at iteration 0 and goes back there when the settings change.
  const settings = `${key}/${perClass}/${lambda}/${u}/${seed}`
  const pb = usePlayback(states.length, { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [settings, pause, seek])
  const s = states[Math.min(pb.frame, states.length - 1)]

  const truth = useMemo(
    () => [0, 1].map((k) => mixtureDensities(problem.classes[k], XS).map((p) => 0.5 * p)),
    [problem],
  )

  const buildFit = useCallback(
    (fig: Figure) => {
      const slots = [t.tab0, t.tab1]
      const labelled = [0, 1].map((k) => sample.x.filter((_, i) => sample.labels[i] === k))
      const unlabelled = sample.x.filter((_, i) => sample.labels[i] < 0)
      const cuts = s.boundaries.filter((b) => b > X_RANGE[0] && b < X_RANGE[1])
      return cartesian(
        [
          lines([
            ...[0, 1].map((k) => ({
              name: `class ${k}, true`,
              x: XS,
              y: truth[k],
              colour: slots[k],
              dash: 'dashed' as const,
              width: 1,
              opacity: 0.45,
            })),
            ...[0, 1].map((k) => ({
              name: `class ${k}, fitted`,
              x: XS,
              y: weightedGauss(s.weights[k], s.means[k], s.covariances[k]),
              colour: slots[k],
            })),
            ...(cuts.length > 0
              ? [
                  {
                    name: 'fitted boundary',
                    x: cuts.flatMap((b) => [b, b, Number.NaN]),
                    y: cuts.flatMap(() => [0, 0.45, Number.NaN]),
                    colour: t.fg,
                  },
                ]
              : []),
          ]),
          ...(unlabelled.length > 0 ? [rug(unlabelled, { name: 'unlabelled', colour: t.muted, length: 6 })] : []),
          ...(labelled.some((l) => l.length > 0)
            ? [
                points(
                  [0, 1]
                    .filter((k) => labelled[k].length > 0)
                    .map((k) => ({
                      name: `labelled class ${k}`,
                      x: labelled[k],
                      y: labelled[k].map(() => 0.02),
                      colour: slots[k],
                      size: 9,
                    })),
                ),
              ]
            : []),
        ],
        { figure: fig, x: { label: 'x', limits: X_RANGE }, y: { label: 'density × prior', limits: [0, 0.45] } },
      )
    },
    [sample, s, truth, t],
  )

  const buildCurve = useCallback(
    (fig: Figure) => {
      const sup = curve?.supervised
      return cartesian(
        [
          lines([
            {
              name: `semi-supervised EM, λ = ${formatNumber(lambda)}`,
              x: curve ? U_GRID : [],
              y: curve?.ssl ?? [],
              colour: t.tab2,
              markers: true,
              opacity: curveStale ? 0.4 : 1,
            },
            ...(sup !== undefined
              ? [
                  {
                    name: 'labels alone',
                    x: [8, 4000],
                    y: [sup, sup],
                    colour: t.muted,
                    dash: 'dashed' as const,
                    width: 1,
                    opacity: 0.7,
                  },
                ]
              : []),
            {
              name: 'Bayes error',
              x: [8, 4000],
              y: [bayes, bayes],
              colour: t.muted,
              dash: 'dotted',
              width: 1,
              opacity: 0.7,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'unlabelled points', scale: 'log', limits: [8, 4000] },
          y: { label: 'test error', limits: [0, 0.45] },
        },
      )
    },
    [curve, curveStale, lambda, bayes, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Unlabelled data pull a wrong model further from the truth"
      caption="A two-class problem on the line with equal priors, fitted by semi-supervised EM with one Gaussian per class. Left: the true class densities times ½ (dashed), the fitted ones (solid) and the fitted boundary (ink), for one sample with the chosen numbers of labelled (dots) and unlabelled points (ticks). The player steps through EM from iteration 0, the fit to the labels alone. Right: the exact test error after EM, averaged over 12 samples, against the number of unlabelled points; the dashed line is the labels alone and the dotted one the Bayes error. Drag the vertical line to set the number of unlabelled points. When each class is one Gaussian, more unlabelled points move the error towards the Bayes error. When class 0 has two modes, EM spends one Gaussian on each cluster of the input density, names the right-hand cluster class 1 and misclassifies class 0's right mode: with 4 labels per class the error rises from 0.22 to about 0.26, and with 30 labels per class from 0.12 to about 0.26. When class 0 is skewed, a few hundred unlabelled points help with 4 labels per class and more of them hurt. A small λ delays the rise; it does not stop it."
      playback={pb}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <Select label="true classes" value={key} options={PROBLEM_OPTIONS} onChange={(v) => set({ problem: v })} />
            <NumberField
              label="labels per class"
              value={perClass}
              onChange={(v) => set({ perClass: v })}
              min={1}
              max={50}
              integer
              ladder={[2, 4, 10, 30]}
              slider={false}
            />
            <NumberField
              label="weight λ of the unlabelled data"
              value={lambda}
              onChange={(v) => set({ lambda: v })}
              min={0}
              max={1}
              step={0.05}
              slider={false}
            />
            <NumberField
              label="data seed"
              value={seed}
              onChange={(v) => set({ seed: v })}
              min={1}
              max={999}
              integer
              slider={false}
            />
          </div>
          <Player controller={pb} stamp={(f) => `EM iteration ${states[Math.min(f, states.length - 1)].t}`} />
        </div>
      }
      readouts={[
        { label: 'EM iteration', value: String(s.t) },
        { label: 'error of this fit', value: formatNumber(s.error) },
        {
          label: 'labels alone (mean)',
          value: curve ? formatNumber(curve.supervised) : job.phase === 'error' ? 'failed' : 'running…',
        },
        { label: 'Bayes error', value: formatNumber(bayes) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={360 / 280} build={buildFit} />
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 280}
          narrowAspect={360 / 280}
          build={buildCurve}
          overlay={
            <DraggableLine
              axis="x"
              value={u}
              min={1}
              max={3000}
              label="unlabelled"
              onChange={(v) => set({ u: Math.round(Math.min(3000, Math.max(1, v))) })}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
