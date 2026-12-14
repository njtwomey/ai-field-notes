import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  NumberField,
  onCircle,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
  Choice,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { canonicalFrame, type Frame, framesOf, rotateCloud, type SignRule, type Vec2 } from '../_shared/frames'
import {
  ANGLES,
  backboneInputs,
  EXAMPLES,
  examples,
  METHODS,
  type Method,
  POINTS,
  SHAPES,
  type StudyInput,
  type StudyResult,
  TEST,
  TRAIN,
  WIDTH,
} from '../_shared/symmetrisation'

/** Half-width of the two outline panels. */
const LIMIT = 1.75
/** Radius of the rotation handle's track. */
const KNOB = 1.55
const TRACK = Array.from({ length: 97 }, (_, k) => (2 * Math.PI * k) / 96)
/** Degrees between the angles at which the study evaluates each example. */
const STEP = ANGLES[1] - ANGLES[0]
const RULES: { value: SignRule; label: string }[] = [
  { value: 'moment', label: 'third moment (equivariant)' },
  { value: 'solver', label: "solver's sign convention (not equivariant)" },
]
const EXAMPLE = examples()
const snap = (deg: number) => Math.min(360, Math.max(0, Math.round(deg / STEP) * STEP))
const perp = ([a, b]: Vec2): Vec2 => [-b, a]
const along = (p: Vec2, v: Vec2, k: number): Vec2 => [p[0] + k * v[0], p[1] + k * v[1]]

/** The last finished result, kept on screen while the next one is computed. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(undefined)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * One small PointNet trained on upright outlines four ways (as it is, with rotated copies, on canonical poses, and
 * averaged over PCA frames), and the probability of an example's true shape as the example turns through a circle.
 */
export function SymmetrisedClassifier() {
  const t = useTokens()
  const { values, set } = useParams({
    angle: 150,
    example: 2,
    shown: 'canonical' as Method,
    rule: 'moment' as SignRule,
    copies: 4,
    steps: 150,
    rate: 0.02,
    seed: 1,
  })
  const { angle, example, shown, rule, copies, steps, rate, seed } = values
  const colour = useMemo<Record<Method, string>>(
    () => ({ none: t.tab7, augment: t.tab1, canonical: t.tab2, frames: t.tab0 }),
    [t],
  )

  const stages = useMemo(() => {
    const input: StudyInput = { steps, rate, copies, rule, seed }
    return [
      contentStage<undefined, StudyResult>({
        name: 'training four backbones',
        module: 'canonicalisation-and-frame-averaging/symmetrisation',
        fn: 'symmetrisationStudy',
        input: () => input,
      }),
    ]
  }, [steps, rate, copies, rule, seed])
  const job = useJob<StudyResult>({ stages, inputs: [steps, rate, copies, rule, seed] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'

  const label = EXAMPLE.labels[example] ?? 0
  const cloud = useMemo(() => rotateCloud(EXAMPLE.clouds[example] ?? [], (angle * Math.PI) / 180), [example, angle])
  const pca = useMemo(() => (cloud.length > 1 ? framesOf([cloud])[0] : undefined), [cloud])
  const frames: Frame[] = useMemo(() => {
    if (!pca || shown === 'none' || shown === 'augment') return []
    return shown === 'canonical' ? [canonicalFrame(pca, rule)] : pca.frames
  }, [pca, shown, rule])
  const seen = useMemo(() => backboneInputs(cloud, shown, rule), [cloud, shown, rule])
  const k = Math.round(angle / STEP)
  const spread = (m: Method) => {
    const curve = result?.curves[m][example]
    return curve ? Math.max(...curve) - Math.min(...curve) : Number.NaN
  }

  const buildInput = useCallback(
    (fig: Figure) => {
      const principal = pca?.frames[0]
      const axisLine = principal
        ? [along(principal.origin, principal.axis, -1.6), along(principal.origin, principal.axis, 1.6)]
        : ([] as Vec2[])
      return cartesian(
        [
          lines([
            {
              name: 'rotation track',
              x: TRACK.map((a) => KNOB * Math.cos(a)),
              y: TRACK.map((a) => KNOB * Math.sin(a)),
              colour: t.muted,
              dash: 'dotted',
            },
            ...(frames.length > 0
              ? [
                  {
                    name: 'principal axis',
                    x: axisLine.map((p) => p[0]),
                    y: axisLine.map((p) => p[1]),
                    colour: t.muted,
                    dash: 'dashed' as const,
                  },
                ]
              : []),
          ]),
          points([{ name: 'outline', x: cloud.map((p) => p[0]), y: cloud.map((p) => p[1]), colour: t.fg, size: 7 }]),
          ...(frames.length > 0
            ? [
                vectorField(
                  frames.map((f) => ({ from: f.origin, to: along(f.origin, f.axis, 1.1), magnitude: 1 })),
                  { colour: colour[shown], width: 2.5, head: 10 },
                ),
                vectorField(
                  frames.map((f) => ({ from: f.origin, to: along(f.origin, perp(f.axis), 0.55), magnitude: 1 })),
                  { colour: colour[shown], width: 1.2, head: 7 },
                ),
              ]
            : []),
        ],
        {
          figure: fig,
          title: `${SHAPES[label]} turned by ${angle}°`,
          aspect: 'equal',
          legend: false,
          x: { show: false, splitLine: false, limits: [-LIMIT, LIMIT] },
          y: { show: false, splitLine: false, limits: [-LIMIT, LIMIT] },
        },
      )
    },
    [cloud, pca, frames, shown, label, angle, colour, t],
  )

  const buildSeen = useCallback(
    (fig: Figure) => {
      const symbols = ['circle', 'triangle']
      const title =
        shown === 'canonical'
          ? 'backbone input: the canonical pose'
          : shown === 'frames'
            ? 'backbone inputs: one copy per frame'
            : 'backbone input: the outline as given'
      return cartesian(
        [
          lines([
            { name: 'first axis', x: [-LIMIT, LIMIT], y: [0, 0], colour: t.muted, dash: 'dashed' },
            { name: 'second axis', x: [0, 0], y: [-LIMIT, LIMIT], colour: t.muted, dash: 'dashed' },
          ]),
          points(
            seen.map((c, j) => ({
              name: shown === 'frames' ? `frame ${j + 1}` : 'backbone input',
              x: c.map((p) => p[0]),
              y: c.map((p) => p[1]),
              colour: colour[shown],
              symbol: symbols[j] ?? 'circle',
              size: 8,
            })),
          ),
        ],
        {
          figure: fig,
          title,
          aspect: 'equal',
          legend: false,
          x: { show: false, splitLine: false, limits: [-LIMIT, LIMIT] },
          y: { show: false, splitLine: false, limits: [-LIMIT, LIMIT] },
        },
      )
    },
    [seen, shown, colour, t],
  )

  const buildCurves = useCallback(
    (fig: Figure) => {
      const now = result?.curves[shown][example]?.[k]
      return cartesian(
        result
          ? [
              lines(
                METHODS.map((m) => ({
                  name: m.label,
                  x: ANGLES,
                  y: result.curves[m.value][example] ?? [],
                  colour: colour[m.value],
                  width: m.value === shown ? 3 : 1.5,
                  opacity: stale ? 0.5 : 1,
                })),
              ),
              ...(now === undefined
                ? []
                : [points([{ name: 'now', x: [k * STEP], y: [now], colour: t.fg, symbol: 'diamond', size: 12 }])]),
            ]
          : [],
        {
          figure: fig,
          title: `probability of "${SHAPES[label]}"`,
          x: { label: 'rotation (degrees)', limits: [0, 360], ticks: { interval: 90 } },
          y: { label: 'probability', limits: [0, 1.02] },
        },
      )
    },
    [result, shown, example, k, label, stale, colour, t],
  )

  const knob: Vec2 = [KNOB * Math.cos((angle * Math.PI) / 180), KNOB * Math.sin((angle * Math.PI) / 180)]
  const percent = (v: number) => `${Math.round(100 * v)}%`
  const status =
    job.phase === 'error'
      ? ` (Training failed: ${String(job.error)}.)`
      : stale
        ? ` (Training: ${Math.round(100 * job.progress)}%.)`
        : ''

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Four ways to make a point-cloud classifier ignore rotation"
      controls={
        <>
          <Choice
            label="method shown"
            value={shown}
            options={METHODS.map((m) => ({ value: m.value, label: m.label }))}
            onChange={(v) => set({ shown: v })}
            width="auto"
          />
          <NumberField
            label="example outline"
            value={example}
            onChange={(v) => set({ example: v })}
            min={0}
            max={EXAMPLES - 1}
            step={1}
            integer
          />
          <NumberField
            label="rotation (degrees)"
            value={angle}
            onChange={(v) => set({ angle: snap(v) })}
            min={0}
            max={360}
            step={STEP}
            integer
          />
          <Select label="sign of the canonical axis" value={rule} options={RULES} onChange={(v) => set({ rule: v })} />
          <NumberField
            label="augmented copies"
            value={copies}
            onChange={(v) => set({ copies: v })}
            min={1}
            max={16}
            step={1}
            integer
            ladder={[1, 4, 16]}
          />
          <NumberField
            label="Adam steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={20}
            max={1000}
            step={1}
            integer
            ladder={[50, 150, 400]}
          />
          <NumberField
            label="learning rate"
            value={rate}
            onChange={(v) => set({ rate: v })}
            min={1e-3}
            max={0.2}
            log
            ladder={[0.005, 0.02, 0.05]}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        {
          label: 'covariance eigenvalues',
          value: pca ? `${formatNumber(pca.spread[0])}, ${formatNumber(pca.spread[1])}` : '…',
        },
        ...METHODS.map((m) => ({
          label: m.label,
          value: result
            ? `${percent(result.accuracy[m.value])} of turned test outlines; spread ${formatNumber(spread(m.value))}`
            : '…',
        })),
      ]}
      caption={`A PointNet with a shared per-point network of width ${WIDTH}, a max pool and a classifier learns to tell bars, ellipses and pins apart from ${TRAIN} upright outlines of ${POINTS} points. It is trained four times by full-batch Adam, once per way of handling rotation: on the outlines as they are (no symmetry); on ${copies} copies of each outline turned by random angles (augmentation); on each outline turned into its canonical pose, principal axis along the first coordinate (canonicalisation); and on both of each outline's PCA frames with the two logit vectors averaged (frame averaging). The readouts give each method's accuracy on ${TEST} test outlines at random angles, and the spread, largest minus smallest, of its line on the right. Left: the example outline, turned by the angle of the round handle, with its principal axis (dashed) and the frame axes the shown method uses (arrows). Middle: what the shown method feeds the backbone. Right: the probability of the example's true shape as the outline turns through a full circle, one line per method, the shown one thickest; drag the vertical line or the round handle to turn the outline. The canonicalisation and frame-averaging lines are flat to rounding error, because their backbone inputs do not change as the outline turns. The augmentation line dips at angles the copies did not cover, and the line without symmetry falls once the outline leaves the upright pose. With the solver's sign convention, the canonical pose of a pin turns by 180° near 136° and 316°, because the sign no longer turns with the outline, and the canonicalisation line jumps there; frame averaging keeps both signs and does not change.${status}`}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <ResponsiveChart
          className="min-w-0"
          square
          build={buildInput}
          overlay={
            <DraggablePoints
              points={[knob]}
              labels={['rotation of the outline']}
              colour={t.tab3}
              constrain={onCircle([0, 0], KNOB)}
              onChange={(pts) => {
                const p = pts[0]
                if (p === undefined) return
                const deg = (Math.atan2(p[1], p[0]) * 180) / Math.PI
                set({ angle: snap(deg < 0 ? deg + 360 : deg) })
              }}
            />
          }
        />
        <ResponsiveChart className="min-w-0" square build={buildSeen} />
        <ResponsiveChart
          className="min-w-0"
          square
          build={buildCurves}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={angle}
              onChange={(v) => set({ angle: snap(v) })}
              min={0}
              max={360}
              step={STEP}
              label={`rotation ${angle}°`}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
