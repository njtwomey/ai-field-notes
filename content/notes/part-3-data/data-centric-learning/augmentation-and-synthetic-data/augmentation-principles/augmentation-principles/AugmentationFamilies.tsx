import { useCallback, useMemo, useState } from 'react'
import { cartesian, contours, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  onCircle,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import {
  FACTOR,
  LADDERS,
  VIEW,
  type Family,
  type FamilyInput,
  type FamilyStudy,
} from '../_shared/augmentation-families'

const FAMILIES: { value: Family; label: string }[] = [
  { value: 'rotation', label: 'rotation' },
  { value: 'jitter', label: 'jitter' },
  { value: 'scaling', label: 'radial scaling' },
]

/** The strength each family opens at, its largest value and its unit. */
const STRENGTH: Record<Family, { start: number; max: number; step: number; label: string }> = {
  rotation: { start: 90, max: 180, step: 5, label: 'largest rotation (degrees)' },
  jitter: { start: 0.3, max: 0.6, step: 0.01, label: 'jitter standard deviation $\\sigma$' },
  scaling: { start: 0.6, max: 0.95, step: 0.01, label: 'largest change of radius $s$' },
}

const HANDLE_RADIUS = 1.25
const ARC_STEPS = 64

/** The training arc in degrees from the angle of a dragged point: a full turn when dragged just short of 0°. */
function arcFrom(q: readonly [number, number]): number {
  let deg = (Math.atan2(q[1], q[0]) * 180) / Math.PI
  if (deg < 0) deg += 360
  if (deg < 10) return 360
  return Math.round(deg)
}

/**
 * Three augmentation families on two concentric circles whose label depends on the radius alone: rotation preserves
 * every label, jitter and radial scaling change some. A network learns from one arc of the circles.
 */
export function AugmentationFamilies() {
  const t = useTokens()
  const { values, set } = useParams({
    family: 'rotation' as Family,
    strength: 90,
    arc: 90,
    epochs: 300,
    learningRate: 0.02,
    seed: 1,
  })
  const spec = STRENGTH[values.family]
  const input = useMemo((): FamilyInput => ({ ...values }), [values])
  const stages = useMemo(
    () => [
      contentStage<undefined, FamilyStudy>({
        name: 'training',
        module: 'augmentation-principles/_shared/augmentation-families',
        fn: 'augmentationFamilies',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<FamilyStudy>({ stages, inputs: [input] })
  const [last, setLast] = useState<FamilyStudy | undefined>(undefined)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  const result = finished ?? last
  const status =
    job.phase === 'running'
      ? `training… ${Math.round(100 * job.progress)}%`
      : job.phase === 'error'
        ? `training failed: ${String(job.error)}`
        : 'done'

  const arcLine = useMemo(() => {
    const a = (values.arc * Math.PI) / 180
    const th = Array.from({ length: ARC_STEPS + 1 }, (_, k) => (a * k) / ARC_STEPS)
    return { x: th.map((v) => HANDLE_RADIUS * Math.cos(v)), y: th.map((v) => HANDLE_RADIUS * Math.sin(v)) }
  }, [values.arc])
  const handle = useMemo((): [number, number] => {
    const a = (values.arc * Math.PI) / 180
    return [HANDLE_RADIUS * Math.cos(a), HANDLE_RADIUS * Math.sin(a)]
  }, [values.arc])

  const buildPlane = useCallback(
    (fig: Figure) => {
      const layers = [lines([{ name: 'training arc', x: arcLine.x, y: arcLine.y, colour: t.muted, width: 3 }])]
      if (result) {
        const { copies, train, grid } = result
        const kept = (c: number) =>
          copies.label.map((l, i) => (l === c && !copies.changed[i] ? i : -1)).filter((i) => i >= 0)
        const changed = copies.changed.map((ch, i) => (ch ? i : -1)).filter((i) => i >= 0)
        const own = (c: number) => train.label.map((l, i) => (l === c ? i : -1)).filter((i) => i >= 0)
        const sets = [
          ...[0, 1].map((c) => ({
            name: c === 0 ? 'copies of outer points' : 'copies of inner points',
            x: kept(c).map((i) => copies.x[i] ?? 0),
            y: kept(c).map((i) => copies.y[i] ?? 0),
            colour: c === 0 ? t.tab0 : t.tab1,
            size: 3,
            opacity: 0.45,
          })),
          {
            name: 'copies whose true label changed',
            x: changed.map((i) => copies.x[i] ?? 0),
            y: changed.map((i) => copies.y[i] ?? 0),
            colour: t.fg,
            symbol: 'diamond' as const,
            size: 5,
          },
          ...[0, 1].map((c) => ({
            name: c === 0 ? 'outer class (training)' : 'inner class (training)',
            x: own(c).map((i) => train.x[i] ?? 0),
            y: own(c).map((i) => train.y[i] ?? 0),
            colour: c === 0 ? t.tab0 : t.tab1,
            size: 7,
          })),
        ].filter((s) => s.x.length > 0)
        layers.push(
          contours(grid.truth, {
            x: grid.axis,
            y: grid.axis,
            levels: [0.5],
            colour: t.muted,
            dash: 'dashed',
            labels: false,
            width: 1.5,
            name: 'Bayes boundary',
          }),
          contours(grid.model, {
            x: grid.axis,
            y: grid.axis,
            levels: [0.5],
            colour: t.fg,
            labels: false,
            width: 2,
            name: 'network boundary',
          }),
          points(sets),
        )
      }
      return cartesian(layers, {
        figure: fig,
        aspect: 'equal',
        x: { label: '$x_1$', limits: VIEW },
        y: { label: '$x_2$', limits: VIEW },
      })
    },
    [result, arcLine, t],
  )

  const buildSweep = useCallback(
    (fig: Figure) =>
      cartesian(
        result
          ? [
              lines([
                {
                  name: 'test accuracy',
                  x: result.sweep.strengths,
                  y: result.sweep.accuracy,
                  colour: t.tab2,
                  markers: true,
                },
                {
                  name: 'label-change rate of the copies',
                  x: result.sweep.strengths,
                  y: result.sweep.changeRate,
                  colour: t.tab3,
                  dash: 'dashed',
                  markers: true,
                },
                {
                  name: 'chosen strength',
                  x: [values.strength, values.strength],
                  y: [0, 1],
                  colour: t.muted,
                  dash: 'dotted',
                },
              ]),
            ]
          : [],
        {
          figure: fig,
          x: { label: spec.label, limits: [0, Math.max(...LADDERS[values.family], values.strength)] },
          y: { label: 'share', limits: [0, 1] },
        },
      ),
    [result, values.strength, values.family, spec.label, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Which transformations preserve the label"
      caption={`Two noisy concentric circles of radii 1 and ${FACTOR}; the class depends only on the radius. A network with two hidden layers of 16 tanh units learns from the points on one arc (grey), with every training point transformed afresh at each step: rotated about the centre by up to the chosen angle, jittered by Gaussian noise of standard deviation $\\sigma$, or scaled from the centre by a factor between $1 - s$ and $1 + s$. Left: the training points, four transformed copies of each, the copies whose true (Bayes) label differs from the label they carry as ink diamonds, the network's boundary (ink) and the Bayes boundary (dashed). Drag the grey handle to change the arc. Right: test accuracy on the whole circles, and the share of copies whose label changed, at each strength of the family. Rotation changes no label and fills the circles in. Jitter and scaling change labels at similar rates, but only jitter moves the boundary, once $\\sigma$ passes about 0.4.`}
      controls={
        <>
          <Choice
            label="augmentation family"
            value={values.family}
            options={FAMILIES}
            onChange={(v) => set({ family: v, strength: STRENGTH[v].start })}
            width="auto"
          />
          <NumberField
            label={spec.label}
            value={values.strength}
            onChange={(v) => set({ strength: v })}
            min={0}
            max={spec.max}
            step={spec.step}
            ladder={LADDERS[values.family].slice(1)}
          />
          <NumberField
            label="training arc (degrees)"
            value={values.arc}
            onChange={(v) => set({ arc: v })}
            min={10}
            max={360}
            integer
            ladder={[45, 90, 180, 360]}
          />
          <NumberField
            label="epochs"
            value={values.epochs}
            onChange={(v) => set({ epochs: v })}
            min={20}
            max={2000}
            integer
            ladder={[100, 300, 1000]}
          />
          <NumberField
            label="learning rate"
            value={values.learningRate}
            onChange={(v) => set({ learningRate: v })}
            min={1e-4}
            max={0.3}
            log
            ladder={[0.005, 0.02, 0.05]}
          />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={[
        {
          label: 'test accuracy (stored points / augmented)',
          value: result ? `${formatNumber(result.plainAccuracy)} / ${formatNumber(result.accuracy)}` : '…',
        },
        { label: 'label-change rate of the copies', value: result ? formatNumber(result.changeRate) : '…' },
        { label: 'affinity', value: result ? formatNumber(result.affinity) : '…' },
        { label: 'diversity (final training loss)', value: result ? formatNumber(result.diversity) : '…' },
        { label: 'Bayes accuracy', value: result ? formatNumber(result.bayesAccuracy) : '…' },
        { label: 'status', value: status },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <div className="min-w-0">
          <ResponsiveChart
            square
            build={buildPlane}
            overlay={
              <DraggablePoints
                points={[handle]}
                labels={['end of the training arc']}
                colour={t.muted}
                constrain={onCircle([0, 0], HANDLE_RADIUS)}
                onChange={(pts) => {
                  const q = pts[0]
                  if (q !== undefined) set({ arc: arcFrom([q[0], q[1]]) })
                }}
              />
            }
          />
        </div>
        <div className="min-w-0">
          <ResponsiveChart square build={buildSweep} />
        </div>
      </div>
    </FigureFrame>
  )
}
