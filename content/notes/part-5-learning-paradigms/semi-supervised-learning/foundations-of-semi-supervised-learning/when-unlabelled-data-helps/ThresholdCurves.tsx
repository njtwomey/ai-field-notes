import { useCallback, useMemo, useState } from 'react'
import { keyFromPath } from 'omai-engine/random'
import { band, cartesian, lines, points } from 'omai-render/charts'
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
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import {
  clustersProblem,
  DENSITY_POINTS,
  drawLine,
  fitBoth,
  uniformProblem,
  unlabelledDensity,
  type LineProblem,
} from '../_shared/threshold-problems'
import type { Curves, CurveInput } from './learning-curve.stage'

const SIZES = [1, 2, 4, 8, 16, 32, 64]
type Kind = 'clusters' | 'uniform'
const PROBLEMS: { value: Kind; label: string }[] = [
  { value: 'clusters', label: 'two Gaussian classes' },
  { value: 'uniform', label: 'uniform inputs' },
]
const NONE: Curves = {
  input: { spec: { kind: 'clusters', separation: 4 }, perClass: SIZES, unlabelled: 0, repeats: 0, seed: 0 },
  supervised: [],
  semiSupervised: [],
}

/** The last finished result, kept while a new one runs. */
function useLastResult<R>(result: R | undefined, initial: R): R {
  const [held, setHeld] = useState(initial)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * Learning a threshold on the line with and without unlabelled data, on a problem whose classes are separated by a
 * density trough and on one whose input density is flat.
 */
export function ThresholdCurves() {
  const t = useTokens()
  const { values, set } = useParams({
    problem: 'clusters' as Kind,
    separation: 4,
    boundary: 0.3,
    unlabelled: 200,
    perClass: 1,
    repeats: 100,
    seed: 1,
  })
  const { problem: kind, separation, boundary, unlabelled, perClass, repeats, seed } = values

  const problem: LineProblem = useMemo(
    () => (kind === 'clusters' ? clustersProblem(separation) : uniformProblem(boundary)),
    [kind, separation, boundary],
  )

  // The first repeat of the experiment, shown on the left.
  const shown = useMemo(() => {
    const draw = drawLine(keyFromPath(0, 'threshold-curves/shown', seed), problem, unlabelled, Math.max(...SIZES))
    const density = unlabelledDensity(draw.unlabelled, problem.domain)
    const fit = fitBoth(problem, draw, perClass, density)
    return { draw, density, fit }
  }, [problem, unlabelled, perClass, seed])

  // The learning curves over repeated draws, computed in the stage worker.
  const input = useMemo<CurveInput>(
    () => ({
      spec: kind === 'clusters' ? { kind, separation } : { kind, boundary },
      perClass: SIZES,
      unlabelled,
      repeats,
      seed,
    }),
    [kind, separation, boundary, unlabelled, repeats, seed],
  )
  const stages = useMemo(
    () => [
      contentStage<undefined, Curves>({
        name: 'learning curves',
        module: 'when-unlabelled-data-helps/learning-curve',
        fn: 'learningCurve',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<Curves>({ stages, inputs: [input] })
  const curves = useLastResult(job.phase === 'done' ? job.result : undefined, NONE)
  const stale = JSON.stringify(curves.input) !== JSON.stringify(input)

  const [a, b] = problem.domain
  const xs = useMemo(
    () => Array.from({ length: DENSITY_POINTS }, (_, j) => a + (j * (b - a)) / (DENSITY_POINTS - 1)),
    [a, b],
  )
  const truth = useMemo(() => problem.density(xs), [problem, xs])
  const top = Math.max(...truth, ...(shown.density?.f ?? [0])) * 1.15
  const rug = -0.04 * top

  const buildDraw = useCallback(
    (fig: Figure) => {
      const m = shown.draw.class0.slice(0, perClass)
      const n = shown.draw.class1.slice(0, perClass)
      const vline = (v: number) => ({ x: [v, v], y: [0, top] })
      return cartesian(
        [
          lines([
            { name: 'true input density', x: xs, y: truth, colour: t.muted, dash: 'dashed', width: 1, opacity: 0.7 },
            ...(shown.density
              ? [{ name: 'estimated density', x: shown.density.x, y: shown.density.f, colour: t.tab0, width: 1 }]
              : []),
          ]),
          points([
            ...(shown.draw.unlabelled.length > 0
              ? [
                  {
                    name: 'unlabelled',
                    x: shown.draw.unlabelled,
                    y: shown.draw.unlabelled.map(() => rug),
                    colour: t.muted,
                    size: 4,
                    opacity: 0.7,
                  },
                ]
              : []),
            { name: 'class 0', x: m, y: m.map(() => 0), colour: t.tab0, size: 10 },
            { name: 'class 1', x: n, y: n.map(() => 0), colour: t.tab1, size: 10 },
          ]),
          lines([
            { name: 'supervised threshold', ...vline(shown.fit.supervised), colour: t.tab2 },
            { name: 'semi-supervised threshold', ...vline(shown.fit.semiSupervised), colour: t.tab3 },
            ...(kind === 'clusters'
              ? [
                  {
                    name: 'Bayes threshold',
                    ...vline(problem.bayes),
                    colour: t.muted,
                    dash: 'dashed' as const,
                    width: 1,
                  },
                ]
              : []),
          ]),
        ],
        { figure: fig, x: { label: 'x', limits: [a, b] }, y: { label: 'density', limits: [2 * rug, top] } },
      )
    },
    [shown, perClass, top, rug, xs, truth, kind, problem, a, b, t],
  )

  const c = curves
  const riskTop = useMemo(() => {
    const ends = [...c.supervised, ...c.semiSupervised].map((p) => p.mean + 2 * p.se).filter(Number.isFinite)
    return Math.max(problem.bayesRisk, ...ends, 0.01) * 1.08
  }, [c, problem])
  const buildCurves = useCallback(
    (fig: Figure) => {
      const has = c.supervised.length === SIZES.length
      const opacity = stale ? 0.4 : 1
      return cartesian(
        [
          ...(has
            ? [
                band([
                  {
                    name: 'supervised ± 2 se',
                    x: SIZES,
                    upper: c.supervised.map((p) => p.mean + 2 * p.se),
                    lower: c.supervised.map((p) => Math.max(0, p.mean - 2 * p.se)),
                    colour: t.tab2,
                    opacity: 0.2 * opacity,
                  },
                  {
                    name: 'semi-supervised ± 2 se',
                    x: SIZES,
                    upper: c.semiSupervised.map((p) => p.mean + 2 * p.se),
                    lower: c.semiSupervised.map((p) => Math.max(0, p.mean - 2 * p.se)),
                    colour: t.tab3,
                    opacity: 0.2 * opacity,
                  },
                ]),
                lines([
                  {
                    name: 'supervised',
                    x: SIZES,
                    y: c.supervised.map((p) => p.mean),
                    colour: t.tab2,
                    markers: true,
                    opacity,
                  },
                  {
                    name: 'semi-supervised',
                    x: SIZES,
                    y: c.semiSupervised.map((p) => p.mean),
                    colour: t.tab3,
                    markers: true,
                    opacity,
                  },
                ]),
              ]
            : []),
          lines([
            {
              name: 'Bayes risk',
              x: [1, 64],
              y: [problem.bayesRisk, problem.bayesRisk],
              colour: t.muted,
              dash: 'dashed',
              width: 1,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'labels per class m', scale: 'log', limits: [1, 64] },
          y: { label: 'risk of the threshold', limits: [0, riskTop] },
        },
      )
    },
    [c, stale, problem, riskTop, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Learning a threshold with and without unlabelled data"
      caption="Left: one draw. Grey ticks are the unlabelled inputs, the curve through them their kernel density estimate, and the dashed curve the true input density; coloured markers are the m labelled points per class. The supervised threshold is the midpoint of the interval of thresholds with the fewest training errors; the semi-supervised threshold is the density trough with the fewest training errors. Right: the risk of each threshold, averaged over repeated draws (bands are ± 2 standard errors), against the number of labels per class; the dashed line is the Bayes risk. Drag the vertical line on the right to set m, and on the uniform problem drag the true boundary on the left. With two separated classes one label per class and a few hundred unlabelled points reach the Bayes risk. With uniform inputs the troughs are noise, the right threshold is not among them, and the semi-supervised learner stays wrong however many labels it gets."
      controls={
        <>
          <Select label="problem" value={kind} options={PROBLEMS} onChange={(v) => set({ problem: v })} />
          {kind === 'clusters' && (
            <NumberField
              label="separation s (sd)"
              value={separation}
              onChange={(v) => set({ separation: v })}
              min={0}
              max={8}
              ladder={[1, 2, 3, 4, 6]}
              slider={false}
            />
          )}
          <NumberField
            label="unlabelled points u"
            value={unlabelled}
            onChange={(v) => set({ unlabelled: v })}
            min={0}
            max={2000}
            integer
            ladder={[0, 20, 200, 1000]}
            slider={false}
          />
          <NumberField
            label="labels per class m (left)"
            value={perClass}
            onChange={(v) => set({ perClass: v })}
            min={1}
            max={64}
            integer
            ladder={[1, 2, 4, 16, 64]}
            slider={false}
          />
          <NumberField
            label="repeats"
            value={repeats}
            onChange={(v) => set({ repeats: v })}
            min={10}
            max={400}
            integer
            ladder={[50, 100, 200]}
            slider={false}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
        </>
      }
      readouts={[
        { label: 'Bayes risk', value: formatNumber(problem.bayesRisk) },
        { label: 'supervised risk (this draw)', value: formatNumber(problem.risk(shown.fit.supervised)) },
        { label: 'semi-supervised risk (this draw)', value: formatNumber(problem.risk(shown.fit.semiSupervised)) },
        ...(job.phase === 'running' ? [{ label: 'learning curves', value: 'computing…' }] : []),
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 280}
          narrowAspect={350 / 280}
          build={buildDraw}
          overlay={
            kind === 'uniform' ? (
              <DraggableLine
                axis="x"
                value={boundary}
                onChange={(v) => set({ boundary: Math.round(Math.min(0.95, Math.max(0.05, v)) * 100) / 100 })}
                min={0.05}
                max={0.95}
                step={0.01}
                label="t*"
              />
            ) : undefined
          }
        />
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 280}
          narrowAspect={350 / 280}
          build={buildCurves}
          overlay={
            <DraggableLine
              axis="x"
              value={perClass}
              onChange={(v) => set({ perClass: Math.round(Math.min(64, Math.max(1, v))) })}
              min={1}
              max={64}
              step={1}
              label="m"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
