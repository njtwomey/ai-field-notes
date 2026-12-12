import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Select,
  useParams,
  useTokens,
} from 'omai-render/react'
import { BLOB_NAMES, BoundaryMap, classColour } from '../_shared/BoundaryMap'
import type { ConfidenceThresholdRule } from '../_shared/consistency-training'
import {
  BLOBS_BOX,
  BLOBS_GRID,
  blobsProblem,
  byClass,
  classAccuracy,
  classifier,
  consistencyRun,
  field,
  percent,
  type RunSetup,
} from '../_shared/consistency-runs'
import { useCheckpointPlayer, useSlicedRun } from '../_shared/figure-helpers'

const EVERY = 5
const PANEL = 250
const RULES: { value: ConfidenceThresholdRule; label: string }[] = [
  { value: 'fixed', label: 'fixed threshold (FixMatch)' },
  { value: 'flexmatch', label: 'FlexMatch' },
  { value: 'freematch', label: 'FreeMatch' },
  { value: 'softmatch', label: 'SoftMatch' },
]
type Sizes = 'balanced' | 'imbalanced'
const SIZES: { value: Sizes; label: string }[] = [
  { value: 'balanced', label: 'balanced: 80, 80, 80' },
  { value: 'imbalanced', label: 'imbalanced: 150, 60, 30' },
]
const CLASS_SIZES: Record<Sizes, [number, number, number]> = { balanced: [80, 80, 80], imbalanced: [150, 60, 30] }

/**
 * FixMatch with a fixed threshold against FlexMatch, FreeMatch and SoftMatch on three Gaussian blobs with two labels
 * per class: the per-class thresholds and the pseudo-labels each class receives over training.
 */
export function ThresholdTrajectories() {
  const t = useTokens()
  const { values, set } = useParams({
    rule: 'flexmatch' as ConfidenceThresholdRule,
    sizes: 'balanced' as Sizes,
    tau: 0.95,
    momentum: 0.99,
    steps: 300,
    rate: 0.01,
    seed: 2,
  })
  const { rule, sizes, tau, momentum, steps, rate, seed } = values
  const problem = useMemo(() => blobsProblem(CLASS_SIZES[sizes], seed), [sizes, seed])
  const setup = useMemo<RunSetup>(
    () => ({
      problem,
      method: { kind: 'fixmatch', threshold: tau, thresholds: rule, momentum },
      steps,
      rate,
      weight: 1,
      weak: 0.1,
      strong: 0.5,
      seed,
      every: EVERY,
    }),
    [problem, tau, rule, momentum, steps, rate, seed],
  )
  const run = useSlicedRun(setup, consistencyRun)
  const { playback, at } = useCheckpointPlayer(setup, run.checkpoints.length)
  const cp = run.checkpoints[at]
  const net = useMemo(() => classifier(3), [])

  const view = useMemo(() => {
    if (!cp) return null
    const has = cp.step > 0
    const used = Int32Array.from(cp.state.pseudo, (c, i) => (has && cp.state.mask[i] > 0.5 ? c : -1))
    const unused = Int32Array.from(cp.state.pseudo, (_, i) => (has && cp.state.mask[i] <= 0.5 ? 0 : -1))
    return {
      has,
      used,
      unused,
      values: field(net, cp.state.params, BLOBS_GRID, 3),
      accuracy: classAccuracy(net, cp.state.params, problem),
    }
  }, [cp, net, problem])

  const history = useMemo(() => {
    const kept = run.checkpoints.filter((c) => c.step > 0)
    const step = kept.map((c) => c.step)
    const thresholds = [0, 1, 2].map((k) => kept.map((c) => c.state.thresholds[k] ?? NaN))
    const counts = [0, 1, 2].map((k) =>
      kept.map((c) => {
        let n = 0
        c.state.pseudo.forEach((p, i) => (n += p === k ? c.state.mask[i] : 0))
        return n
      }),
    )
    return { step, thresholds, counts }
  }, [run.checkpoints])
  const topCount = Math.max(10, ...history.counts.flat())
  const stepNow = cp?.step ?? 0
  const acc = view?.accuracy

  const layers = useMemo(
    () =>
      view?.has
        ? [
            points([
              {
                name: 'not used',
                ...byClass(problem.unlabelled, view.unused, 0),
                colour: t.muted,
                size: 4,
                opacity: 0.7,
              },
              ...[0, 1, 2].map((c) => ({
                name: `pseudo-label: ${BLOB_NAMES[c]}`,
                ...byClass(problem.unlabelled, view.used, c),
                colour: classColour(t, c),
                size: 5,
              })),
            ]),
          ]
        : [],
    [view, problem, t],
  )

  const buildThresholds = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            ...[0, 1, 2].map((k) => ({
              name: BLOB_NAMES[k],
              x: history.step,
              y: history.thresholds[k],
              colour: classColour(t, k),
            })),
            { x: [stepNow, stepNow], y: [0, 1], colour: t.muted, dash: 'dashed', width: 1 },
          ]),
        ],
        {
          figure: fig,
          title: 'thresholds',
          x: { label: 'step', limits: [0, steps] },
          y: { label: 'threshold', limits: [0, 1] },
        },
      ),
    [history, stepNow, steps, t],
  )
  const buildCounts = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            ...[0, 1, 2].map((k) => ({
              name: BLOB_NAMES[k],
              x: history.step,
              y: history.counts[k],
              colour: classColour(t, k),
            })),
            { x: [stepNow, stepNow], y: [0, 1.05 * topCount], colour: t.muted, dash: 'dashed', width: 1 },
          ]),
        ],
        {
          figure: fig,
          title: 'pseudo-labels per class',
          x: { label: 'step', limits: [0, steps] },
          y: { label: 'pseudo-labels used (weighted)', limits: [0, 1.05 * topCount] },
        },
      ),
    [history, stepNow, steps, topCount, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Fixed and adaptive confidence thresholds"
      caption={`Three Gaussian blobs (sd 0.8, centres on a triangle of side 3) with 2 labelled points per class (large marks); two hidden layers of 32 tanh units, trained full batch with Adam. Each step is FixMatch: Gaussian jitter of sd 0.1 for the weak view and 0.5 for the strong view, cross-entropy on the strong view against the weak view's arg max, weighted by the threshold rule. Left: the predicted class at the player's checkpoint, with the unlabelled points used in the last step coloured by their pseudo-label and the rest grey. Middle: each class's threshold over training (SoftMatch's single curve is the mean confidence μ below which its weight falls off); drag the dashed line to set the base threshold τ. Right: the pseudo-labels each class receives, counted with their weights. On the default balanced data, the fixed threshold leaves class A almost unlabelled and the network ends up worse than with the labels alone; FlexMatch and FreeMatch lower class A's threshold and recover it. With the imbalanced sizes FlexMatch reads the small classes as poorly learnt, lowers their thresholds, and they absorb points of the large class.`}
      playback={playback}
      controls={
        <>
          <Select label="threshold rule" value={rule} options={RULES} onChange={(v) => set({ rule: v })} />
          <Select label="class sizes" value={sizes} options={SIZES} onChange={(v) => set({ sizes: v })} />
          <NumberField
            label="EMA momentum (FreeMatch, SoftMatch)"
            value={momentum}
            onChange={(v) => set({ momentum: v })}
            min={0}
            max={0.9999}
            ladder={[0.9, 0.99, 0.999]}
            slider={false}
          />
          <NumberField
            label="training steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={10}
            max={2000}
            integer
            ladder={[100, 300, 600]}
            slider={false}
          />
          <NumberField
            label="Adam step size"
            value={rate}
            onChange={(v) => set({ rate: v })}
            min={1e-4}
            max={0.1}
            ladder={[0.003, 0.01, 0.03]}
            slider={false}
          />
          <NumberField label="data seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
          <div className="w-full">
            <Player controller={playback} stamp={(a) => `step ${run.checkpoints[a]?.step ?? 0}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'step', value: cp ? `${cp.step}${run.done ? '' : ', training…'}` : '…' },
        { label: 'accuracy on unlabelled points', value: percent(cp?.accuracy) },
        ...BLOB_NAMES.map((n, k) => ({ label: `${n} accuracy`, value: percent(acc?.[k]) })),
        { label: 'pseudo-labels correct', value: percent(cp?.state.pseudoAccuracy) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <BoundaryMap
          problem={problem}
          grid={BLOBS_GRID}
          box={BLOBS_BOX}
          values={view?.values ?? null}
          hideUnlabelled={Boolean(view?.has)}
          title="pseudo-labels on the plane"
          layers={layers}
        />
        <ResponsiveChart
          className="min-w-0"
          aspect={300 / PANEL}
          narrowAspect={1}
          build={buildThresholds}
          overlay={
            <DraggableLine
              axis="y"
              value={tau}
              onChange={(y) => set({ tau: Math.round(Math.min(0.999, Math.max(0.5, y)) * 1000) / 1000 })}
              min={0.5}
              max={0.999}
              step={0.001}
              label="τ"
              colour={t.fg}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={300 / PANEL} narrowAspect={1} build={buildCounts} />
      </div>
    </FigureFrame>
  )
}
