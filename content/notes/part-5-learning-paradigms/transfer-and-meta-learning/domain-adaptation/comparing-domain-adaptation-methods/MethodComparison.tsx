import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, lines, points, polygons } from 'omai-render/charts'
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
import { contentStage } from '@/workers/stage'
import { METHODS, rotatedMoons } from '../_shared/adaptation'
import type { Summary } from '../_shared/adapt-runs.stage'
import { cellShapes, grid, percent, pointsOf } from '../_shared/figure-helpers'

const BOX = { x: [-1.6, 2.6] as const, y: [-1.6, 2.1] as const }
const GRID = grid(BOX.x, BOX.y, 43, 38)
const N = 120
const ANGLES = [0, 20, 40, 60]
type Sweep = { angles: number[]; accuracy: number[][] }
const NO_SWEEP: Sweep = { angles: [], accuracy: [] }
const NO_RUNS: Summary[] = []

/** The last value that was defined, kept while a new one is computed. */
function useLastResult<R>(result: R | undefined, initial: R): R {
  const [held, setHeld] = useState(initial)
  useEffect(() => {
    if (result !== undefined) setHeld(result)
  }, [result])
  return result ?? held
}

/** One method's decision regions on the rotated moons, with the target points coloured by their hidden class. */
function Panel(props: {
  run: Summary | undefined
  label: string
  target: { x: number[][]; y: number[] }
  source: number[][]
  stale: boolean
}) {
  const t = useTokens()
  const { run, target, source, stale } = props
  const build = useCallback(
    (fig: Figure) => {
      const styles = {
        0: { name: 'predicted class 0', colour: t.tab0, opacity: stale ? 0.08 : 0.18 },
        1: { name: 'predicted class 1', colour: t.tab1, opacity: stale ? 0.08 : 0.18 },
      }
      return cartesian(
        [
          ...(run ? [polygons(cellShapes(run.gridClass, GRID, styles))] : []),
          points(
            [
              {
                name: 'source',
                x: source.map((p) => p[0] ?? 0),
                y: source.map((p) => p[1] ?? 0),
                colour: t.muted,
                size: 3,
                opacity: 0.5,
              },
              ...[0, 1].map((c) => ({
                name: `target, class ${c}`,
                ...pointsOf(target.x, target.y, c),
                colour: c === 0 ? t.tab0 : t.tab1,
                size: 5,
              })),
            ].filter((s) => s.x.length > 0),
          ),
        ],
        {
          figure: fig,
          aspect: 'equal',
          legend: false,
          title: `${props.label}: ${percent(run?.targetAccuracy)}`,
          x: { limits: [BOX.x[0], BOX.x[1]], show: false },
          y: { limits: [BOX.y[0], BOX.y[1]], show: false },
        },
      )
    },
    [run, target, source, stale, props.label, t],
  )
  return <ResponsiveChart square build={build} />
}

/**
 * Five ways to train one network on labelled source moons for a rotated, unlabelled target: decision regions at one
 * angle, and target accuracy against the angle.
 */
export function MethodComparison() {
  const t = useTokens()
  const { values, set } = useParams({ angle: 30, share: 0.5, steps: 250, rate: 0.01, seed: 1 })
  const { angle, share, steps, rate, seed } = values

  const data = useMemo(() => rotatedMoons({ angle, n: N, seed, targetShare: share }), [angle, seed, share])
  const target = useMemo(() => ({ x: data.xt, y: data.yt }), [data])

  const compareStages = useMemo(
    () => [
      contentStage<undefined, Summary[]>({
        name: 'training five networks',
        module: 'domain-adaptation/_shared/adapt-runs',
        fn: 'compareMethods',
        input: () => ({ angle, share, n: N, steps, rate, seed, grid: GRID.points }),
      }),
    ],
    [angle, share, steps, rate, seed],
  )
  const compare = useJob<Summary[]>({ stages: compareStages, inputs: [compareStages] })
  const runs = useLastResult(compare.phase === 'done' ? compare.result : undefined, NO_RUNS)

  const sweepStages = useMemo(
    () => [
      contentStage<undefined, Sweep>({
        name: 'sweeping the angle',
        module: 'domain-adaptation/_shared/adapt-runs',
        fn: 'angleSweep',
        input: () => ({ angles: ANGLES, share, n: N, steps, rate, seed }),
      }),
    ],
    [share, steps, rate, seed],
  )
  const sweepJob = useJob<Sweep>({ stages: sweepStages, inputs: [sweepStages] })
  const sweep = useLastResult(sweepJob.phase === 'done' ? sweepJob.result : undefined, NO_SWEEP)

  const colours = useMemo(() => [t.fg, t.tab2, t.tab3, t.tab4, t.tab6], [t])
  const buildSweep = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            METHODS.map((m, i) => ({
              name: m.label,
              x: sweep.accuracy.length ? sweep.angles : [],
              y: sweep.accuracy[i] ?? [],
              colour: colours[i] ?? t.fg,
              width: 2,
              ...(i === 0 ? { dash: 'dashed' as const } : {}),
            })),
          ),
          ...(sweep.accuracy.length
            ? [
                points(
                  METHODS.map((_, i) => ({
                    x: sweep.angles,
                    y: sweep.accuracy[i] ?? [],
                    colour: colours[i] ?? t.fg,
                    size: 5,
                  })),
                ),
              ]
            : []),
        ],
        {
          figure: fig,
          x: { label: 'rotation of the target (degrees)', limits: [0, 90] },
          y: { label: 'target accuracy', limits: [0, 1] },
        },
      ),
    [sweep, colours, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Five adaptation methods on rotated two moons"
      caption={`The same network (two tanh layers of 16 units) is trained with Adam on ${N} labelled source points and ${N} unlabelled target points, the moons rotated by the chosen angle. Shaded regions are the predicted classes (blue for class 0, orange for class 1); target points are coloured by their hidden labels in the same colours; grey points are the source. Below, target accuracy at four angles for every method (computed in the background): source only (dashed ink), importance weighting (green), CORAL (amber), MMD (pink) and adversarial training (purple). Drag the vertical line or type an angle. Lower the target share of class 1 to add label shift.`}
      controls={
        <>
          <NumberField
            label="rotation (degrees)"
            value={angle}
            onChange={(v) => set({ angle: v })}
            min={0}
            max={90}
            step={5}
          />
          <NumberField
            label="target share of class 1"
            value={share}
            onChange={(v) => set({ share: v })}
            min={0.1}
            max={0.9}
            step={0.05}
          />
          <NumberField
            label="training steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={20}
            max={1000}
            step={10}
            integer
            ladder={[100, 250, 500]}
          />
          <NumberField
            label="learning rate"
            value={rate}
            onChange={(v) => set({ rate: v })}
            min={0.001}
            max={0.1}
            step={0.001}
            ladder={[0.003, 0.01, 0.03]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={99} step={1} integer />
        </>
      }
      readouts={METHODS.map((m, i) => ({
        label: `target accuracy, ${m.label}`,
        value: percent(runs[i]?.targetAccuracy),
      }))}
    >
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
        {METHODS.map((m, i) => (
          <Panel
            key={m.value}
            run={runs[i]}
            label={m.label}
            target={target}
            source={data.xs}
            stale={compare.phase === 'running'}
          />
        ))}
      </div>
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.4}
        build={buildSweep}
        overlay={
          <DraggableLine
            colour={t.tab5}
            axis="x"
            value={angle}
            onChange={(x) => set({ angle: Math.min(90, Math.max(0, Math.round(x / 5) * 5)) })}
            min={0}
            max={90}
            step={5}
            label="rotation"
          />
        }
      />
    </FigureFrame>
  )
}
