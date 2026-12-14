import { useCallback, useMemo } from 'react'
import { cartesian, histogram, lines, MARKERS, points, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'
import { useSlicedRun } from '../_shared/figure-helpers'
import {
  CLOUD_SHAPES,
  cloudModel,
  exampleCloud,
  pointNetRun,
  TEST,
  TRAIN,
  WIDTH,
  type Checkpoint,
  type Setup,
} from './pointnet-run'

/** Points in the inspected cloud: twice the training clouds' 32, to show the network runs on any number of points. */
const SHOWN = 64
const COUNTS = Array.from({ length: SHOWN + 1 }, (_, k) => k)
type Order = 'others' | 'random' | 'critical'

/** The order in which points are removed: non-critical first, a random order, or critical first. */
function removalOrder(order: Order, critical: readonly number[], seed: number): number[] {
  const random = Array.from(toFlat(new Generator(keyFromPath(0, 'pointnet/removal', seed)).permutation(SHOWN)))
  if (order === 'random') return random
  const isCritical = new Set(critical)
  const crit = random.filter((i) => isCritical.has(i))
  const rest = random.filter((i) => !isCritical.has(i))
  return order === 'others' ? [...rest, ...crit] : [...crit, ...rest]
}

const CLASSES = [0, 1, 2]
const ORDERS: { value: Order; label: string }[] = [
  { value: 'others', label: 'non-critical points first' },
  { value: 'random', label: 'random order' },
  { value: 'critical', label: 'critical points first' },
]

/** A PointNet trained on 2-D outlines; its critical points, and what happens to its output as points are removed. */
export function PointNetCriticalPoints() {
  const { values: state, set } = useParams({
    rotate: false as boolean,
    steps: 100,
    rate: 0.01,
    seed: 1,
    example: 0,
    order: 'others' as Order,
    removed: 0,
  })
  const { rotate, steps, rate, seed, example, order, removed } = state
  const t = useTokens()
  const setup = useMemo<Setup>(() => ({ rotate, steps, rate, seed }), [rotate, steps, rate, seed])
  const run = useSlicedRun(setup, pointNetRun)
  const last: Checkpoint | undefined = run.checkpoints.at(-1)
  const { cloud, label } = useMemo(() => exampleCloud(rotate, example, SHOWN), [rotate, example])

  const view = useMemo(() => {
    if (!last) return null
    const model = cloudModel(last.params, cloud)
    const sequence = removalOrder(order, model.critical, example)
    const keptAfter = (k: number) => {
      const gone = new Set(sequence.slice(0, k))
      return cloud.map((_, i) => i).filter((i) => !gone.has(i))
    }
    const gFull = model.pooled(cloud.map((_, i) => i))
    const curve = COUNTS.slice(0, SHOWN).map((k) => model.probabilities(model.pooled(keptAfter(k)))[label])
    const kept = keptAfter(removed)
    const gKept = model.pooled(kept)
    return {
      critical: new Set(model.critical),
      kept: new Set(kept),
      full: model.probabilities(gFull),
      now: model.probabilities(gKept),
      change: Math.max(...gFull.map((v, c) => Math.abs(v - gKept[c]))),
      curve,
      criticalGone: model.critical.filter((i) => !kept.includes(i)).length,
    }
  }, [last, cloud, label, order, example, removed])
  const predicted = view ? view.now.indexOf(Math.max(...view.now)) : -1

  const buildCloud = useCallback(
    (fig: Figure) => {
      const pick = (keep: (i: number) => boolean) => cloud.map((_, i) => i).filter(keep)
      const layer = (idx: number[]) => ({ x: idx.map((i) => cloud[i][0]), y: idx.map((i) => cloud[i][1]) })
      const sets: (PointSet & { x: number[] })[] = view
        ? [
            { name: 'removed', ...layer(pick((i) => !view.kept.has(i))), colour: t.muted, symbol: MARKERS[3], size: 6 },
            {
              name: 'point',
              ...layer(pick((i) => view.kept.has(i) && !view.critical.has(i))),
              colour: t.tab0,
              size: 7,
            },
            {
              name: 'critical point',
              ...layer(pick((i) => view.kept.has(i) && view.critical.has(i))),
              colour: t.fg,
              size: 11,
            },
          ]
        : [{ name: 'point', ...layer(pick(() => true)), colour: t.tab0, size: 7 }]
      return cartesian([points(sets.filter((s) => s.x.length > 0))], {
        figure: fig,
        title: `${CLOUD_SHAPES[label]}, ${SHOWN - removed} points left`,
        aspect: 'equal',
        legend: false,
        x: { show: false, splitLine: false, limits: [-1.45, 1.45] },
        y: { show: false, splitLine: false, limits: [-1.45, 1.45] },
      })
    },
    [cloud, view, label, removed, t],
  )
  const buildCurve = useCallback(
    (fig: Figure) =>
      cartesian(
        view
          ? [lines([{ name: `P(${CLOUD_SHAPES[label]})`, x: COUNTS.slice(0, SHOWN), y: view.curve, colour: t.tab0 }])]
          : [],
        {
          figure: fig,
          title: 'true-class probability',
          legend: false,
          x: { label: 'points removed', limits: [0, SHOWN] },
          y: { label: `P(${CLOUD_SHAPES[label]})`, limits: [0, 1.02] },
        },
      ),
    [view, label, t],
  )
  const buildBars = useCallback(
    (fig: Figure) =>
      cartesian(
        view
          ? [
              // Bars at the class positions 0, 1, 2 on a numeric axis, so the full-cloud dots sit on them.
              histogram(CLASSES, {
                name: 'reduced cloud',
                bins: CLASSES.flatMap((k) => [k - 0.3, k + 0.3]),
                weights: view.now,
                colour: t.tab0,
                opacity: 1,
              }),
              points([{ name: 'full cloud', x: CLASSES, y: view.full, colour: t.fg, symbol: 'diamond', size: 12 }]),
            ]
          : [],
        {
          figure: fig,
          title: 'class probabilities',
          x: {
            limits: [-0.5, 2.5],
            ticks: { interval: 1 },
            format: (v: number) => (Number.isInteger(v) ? (CLOUD_SHAPES[v] ?? '') : ''),
          },
          y: { label: 'probability', limits: [0, 1.02] },
        },
      ),
    [view, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The critical points decide a max-pooled output"
      controls={
        <>
          <Toggle label="shapes at random angles" value={rotate} onChange={(v) => set({ rotate: v })} />
          <NumberField
            label="Adam steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={20}
            max={2000}
            step={1}
            integer
            ladder={[50, 100, 400]}
          />
          <NumberField
            label="learning rate"
            value={rate}
            onChange={(v) => set({ rate: v })}
            min={1e-4}
            max={0.2}
            log
            ladder={[0.003, 0.01, 0.03]}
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
          <NumberField
            label="test cloud (shape cycles)"
            value={example}
            onChange={(v) => set({ example: v })}
            min={0}
            max={99}
            step={1}
            integer
          />
          <Select label="removal order" value={order} options={ORDERS} onChange={(v) => set({ order: v })} />
          <NumberField
            label="points removed"
            value={removed}
            onChange={(v) => set({ removed: v })}
            min={0}
            max={SHOWN - 1}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'train accuracy', value: last ? `${Math.round(100 * last.train)}%` : '…' },
        { label: 'test accuracy', value: last ? `${Math.round(100 * last.test)}%` : '…' },
        { label: 'step', value: last ? `${last.step}${run.done ? '' : ', training…'}` : '…' },
        { label: 'critical points', value: view ? `${view.critical.size} of ${SHOWN}` : '…' },
        { label: 'critical points removed', value: view ? String(view.criticalGone) : '…' },
        { label: 'max change in pooled feature', value: view ? formatNumber(view.change) : '…' },
        {
          label: 'prediction',
          value: view ? `${CLOUD_SHAPES[predicted]} (${formatNumber(view.now[predicted])})` : '…',
        },
      ]}
      caption={`A PointNet with a shared per-point network of width ${WIDTH}, a max pool and a classifier is trained by full-batch Adam on ${TRAIN} noisy outlines of 32 points (circles, squares and triangles) and tested on ${TEST} more. It is then applied to a fresh cloud of ${SHOWN} points. Left: the cloud. Large ink points are the critical points, the points that win the maximum in at least one of the ${WIDTH} pooled features; there are at most ${WIDTH} of them. Small grey marks are removed points. Middle: the probability of the true shape as points are removed in the chosen order; drag the vertical handle to set how many are removed. Right: class probabilities of the reduced cloud (bars) and of the full cloud (ink diamonds). Removing non-critical points leaves the pooled feature, and so the output, exactly unchanged until the first critical point goes. Removing critical points first changes the output at once. Turn on random angles to train on rotated shapes: with ${TRAIN} training clouds the network does not learn rotation invariance and test accuracy falls.`}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <ResponsiveChart className="min-w-0" aspect={240 / 260} build={buildCloud} />
        <ResponsiveChart
          className="min-w-0"
          aspect={240 / 260}
          build={buildCurve}
          overlay={
            <DraggableLine
              colour={t.tab1}
              axis="x"
              value={removed}
              onChange={(v) => set({ removed: Math.min(SHOWN - 1, Math.max(0, Math.round(v))) })}
              min={0}
              max={SHOWN - 1}
              step={1}
              label={`${removed} removed`}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={240 / 260} build={buildBars} />
      </div>
    </FigureFrame>
  )
}
