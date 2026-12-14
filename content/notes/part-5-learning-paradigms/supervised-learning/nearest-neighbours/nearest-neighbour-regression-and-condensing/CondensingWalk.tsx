import { useCallback, useEffect, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, contours, heatmap, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Toggle,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { grid2, hartWalk, moonsData, oneNnLabels, rowOrder, wilsonEdit, type Vec2 } from '../_shared/neighbours'

const X_RANGE: Vec2 = [-1.5, 2.5]
const Y_RANGE: Vec2 = [-1, 1.5]
const NX = 61
const NY = 41
const GRID = grid2(X_RANGE, Y_RANGE, NX, NY)
const NOISE = 0.2

const asGrid = (labels: number[]) =>
  Array.from({ length: NY }, (_, r) => labels.slice(r * NX, (r + 1) * NX).map((v) => v - 0.5))

/**
 * Hart's condensed nearest neighbour on two moons, one examined point per frame: the store grows with the points the
 * current store misclassifies, until a full pass adds none. Optionally Wilson editing removes noisy points first.
 */
export function CondensingWalk() {
  const t = useTokens()
  const { values, set } = useParams({ n: 200, edit: false as boolean, seed: 1 })
  const { n, edit, seed } = values

  const world = useMemo(() => {
    const train = moonsData(n, NOISE, seed, 0)
    const test = moonsData(1000, NOISE, seed, 1)
    const all = train.y.map((_, i) => i)
    const used = edit ? wilsonEdit(train, 3) : all
    const sub = { x: used.map((i) => train.x[i]), y: used.map((i) => train.y[i]) }
    const { steps } = hartWalk(sub, rowOrder(used.length, seed))
    // Steps and additions in the rows of the full training set.
    const trace = steps.map((s) => ({ row: used[s.row], added: s.added, pass: s.pass }))
    const additions = trace.filter((s) => s.added).map((s) => s.row)
    let count = 0
    const sizeAt = trace.map((s) => (count += s.added ? 1 : 0))
    const accuracy = (rows: number[]) =>
      oneNnLabels(train, rows, test.x).reduce((a, v, i) => a + (v === test.y[i] ? 1 : 0), 0) / test.y.length
    const fullField = asGrid(oneNnLabels(train, all, GRID.pts))
    const removed = all.filter((i) => !used.includes(i))
    return { train, test, used, removed, trace, additions, sizeAt, fullField, fullAccuracy: accuracy(all), accuracy }
  }, [n, edit, seed])

  const walk = usePlayback(world.trace.length, { fps: 60 })
  const { pause, seek } = walk
  useEffect(() => {
    pause()
    seek(0)
  }, [n, edit, seed, pause, seek])
  const frame = Math.min(walk.frame, world.trace.length - 1)
  const step = world.trace[frame]
  const size = world.sizeAt[frame]

  // The store changes only when a point is added, so everything about it is keyed on its size.
  const store = useMemo(() => {
    const rows = world.additions.slice(0, size)
    const field = asGrid(oneNnLabels(world.train, rows, GRID.pts))
    const usedX = world.used.map((i) => world.train.x[i])
    const wrong = oneNnLabels(world.train, rows, usedX).filter((v, j) => v !== world.train.y[world.used[j]]).length
    return { rows, field, wrong, accuracy: world.accuracy(rows) }
  }, [world, size])

  const build = useCallback(
    (fig: Figure) => {
      const { train } = world
      const inStore = new Set(store.rows)
      const at = (rows: number[]) => ({ x: rows.map((i) => train.x[i][0]), y: rows.map((i) => train.x[i][1]) })
      const others = world.used.filter((i) => !inStore.has(i))
      const kept = [0, 1].map((c) => store.rows.filter((i) => train.y[i] === c))
      const layers = [
        { name: 'not stored', ...at(others), colour: t.muted, size: 3, opacity: 0.7 },
        { name: 'removed by editing', ...at(world.removed), colour: t.muted, size: 6, symbol: 'cross' as const },
        { name: 'stored, class 0', ...at(kept[0]), colour: t.tab0, size: 7 },
        { name: 'stored, class 1', ...at(kept[1]), colour: t.tab1, size: 7, symbol: 'rect' as const },
        { name: 'examined', ...at([step.row]), colour: t.fg, size: 11, symbol: 'diamond' as const },
      ].filter((p) => p.x.length > 0)
      return cartesian(
        [
          heatmap(store.field, {
            x: GRID.gx,
            y: GRID.gy,
            ramp: [...palette.diverging.negative, palette.diverging.midpoint[t.mode], ...palette.diverging.positive],
            range: [-1, 1],
            centre: 0,
            label: '1-NN class on the store (class 1 positive)',
            opacity: 0.35,
          }),
          contours(world.fullField, {
            x: GRID.gx,
            y: GRID.gy,
            levels: [0],
            colour: t.muted,
            dash: 'dashed',
            labels: false,
            width: 1.5,
          }),
          contours(store.field, { x: GRID.gx, y: GRID.gy, levels: [0], colour: t.fg, labels: false, width: 1.5 }),
          points(layers),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$x_1$', limits: X_RANGE },
          y: { label: '$x_2$', limits: Y_RANGE },
        },
      )
    },
    [world, store, step, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Hart's condensed nearest neighbour, one point at a time"
      caption="Two moons with noise 0.2. The store starts with one point. Each frame examines one training point (ink diamond) with the 1-nearest-neighbour rule on the current store; a point the store misclassifies joins it (blue dots for class 0, orange squares for class 1). Passes repeat until one adds nothing. The ink line is the 1-NN boundary of the store, the dashed grey line that of the whole training set. At the end the store classifies every training point it was built from correctly, with a small fraction of them. With editing on, Wilson's rule (3 neighbours, majority) first removes the points its neighbours outvote (grey crosses), and condensing then keeps fewer points. Step or play with the player."
      controls={
        <>
          <NumberField
            label="training points"
            value={n}
            onChange={(v) => set({ n: v })}
            min={40}
            max={400}
            step={1}
            integer
            ladder={[100, 200, 400]}
          />
          <Toggle label="edit first (Wilson)" value={edit} onChange={(v) => set({ edit: v })} />
          <NumberField
            label="data seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={50}
            step={1}
            integer
          />
          <div className="w-full">
            <Player controller={walk} stamp={(k) => `step ${k}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'pass', value: String(step.pass) },
        { label: 'stored points', value: `${size} of ${world.used.length}` },
        { label: 'training points the store misclassifies', value: String(store.wrong) },
        { label: 'test accuracy, store', value: formatNumber(store.accuracy) },
        { label: 'test accuracy, all points', value: formatNumber(world.fullAccuracy) },
      ]}
    >
      <ResponsiveChart aspect={720 / 450} build={build} />
    </FigureFrame>
  )
}
