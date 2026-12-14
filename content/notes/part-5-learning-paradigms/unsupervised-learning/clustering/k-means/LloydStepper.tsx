import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, points as pointLayer, type PointSet } from 'omai-render/charts'
import { extentOf, niceRange, padRange, type Figure, type Range } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { CENTRE_INIT_OPTIONS, initialCentres, type CentreInit, type Vec2 as Point } from '../_shared/centres'
import { blobData } from './blobs'
import { assign, step, type State } from './lloyd'

/** Every iteration from the starting centroids to convergence (at most 100 steps). */
function trace(points: Point[], centroids: Point[]): State[] {
  let s: State = { centroids, ...assign(points, centroids), iteration: 0, done: false }
  const out = [s]
  for (let i = 0; i < 100 && !s.done; i++) out.push((s = step(points, s)))
  return out
}

/** Palette slot k of the site's categorical palette. */
const slotColour = (t: Tokens, k: number): string =>
  [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k % 8] ?? t.fg

/** Fixed axis limits around the data, so the view does not move as the run goes on. */
const limitsOf = (v: number[]): Range => niceRange(padRange(extentOf(v) ?? [-1, 1], 0.04))

/** Lloyd's algorithm one step at a time on three Gaussian blobs (`blobs.ts`). */
export function LloydStepper() {
  const t = useTokens()
  const data = blobData()
  const { points } = data
  const { values, set } = useParams({ k: 3, seed: 3, init: 'random' as CentreInit })
  const { k, seed, init } = values
  // Hand-placed starting centroids, stored with the settings they belong to, so that a new k, seed or initialisation
  // starts from the initialiser again.
  const settings = `${k}/${seed}/${init}`
  const [placed, setPlaced] = useState<{ settings: string; centroids: Point[] } | null>(null)
  const start = useMemo(() => {
    if (placed?.settings === settings) return placed.centroids
    return initialCentres(points, k, init, seed)
  }, [placed, settings, points, k, init, seed])
  const states = useMemo(() => trace(points, start), [points, start])

  // Every new run (new settings or a dragged centroid) opens at step 0.
  const pb = usePlayback(states.length, { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [states, pause, seek])
  const state = states[Math.min(pb.frame, states.length - 1)]

  const xLimits = useMemo(() => limitsOf(data.x), [data])
  const yLimits = useMemo(() => limitsOf(data.y), [data])

  const build = useCallback(
    (fig: Figure) => {
      const sets: PointSet[] = state.centroids.flatMap((_, j) => {
        const idx = points.flatMap((_, i) => (state.labels[i] === j ? [i] : []))
        return idx.length > 0
          ? [
              {
                name: `cluster ${j + 1}`,
                x: idx.map((i) => data.x[i]),
                y: idx.map((i) => data.y[i]),
                colour: slotColour(t, j),
                size: 6,
              },
            ]
          : []
      })
      return cartesian(
        [
          pointLayer(sets),
          pointLayer([
            {
              name: 'centroids',
              x: state.centroids.map((c) => c[0]),
              y: state.centroids.map((c) => c[1]),
              colour: t.fg,
              symbol: 'diamond',
              size: 16,
            },
          ]),
        ],
        { figure: fig, x: { label: '$x_1$', limits: xLimits }, y: { label: '$x_2$', limits: yLimits } },
      )
    },
    [state, points, data, t, xLimits, yLimits],
  )

  // Dragging a centroid starts a new run from the edited centroids: points are reassigned and the count restarts,
  // since a hand-placed centroid can raise the inertia and the iterations before it no longer describe this run.
  const onDrag = (pts: [number, number][]) => {
    setPlaced({ settings, centroids: pts.map((p): Point => [p[0], p[1]]) })
  }

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Lloyd's algorithm, step by step"
      caption="Points are coloured by their nearest centroid (ink diamonds). Each step moves every centroid to the mean of its points, then reassigns points to the nearest centroid. Inertia never increases. Step through the iterations with the player. Try random initialisation with different seeds: some runs converge to a worse split. Drag the red handle on a centroid to place it by hand; the run restarts from there."
      playback={pb}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <NumberField
              label="$k$"
              value={k}
              onChange={(v) => set({ k: v })}
              min={1}
              max={6}
              step={1}
              integer
              ladder={[2, 3, 4, 6]}
            />
            <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} integer slider={false} />
            <Select
              label="initialisation"
              value={init}
              options={CENTRE_INIT_OPTIONS}
              onChange={(v) => set({ init: v })}
            />
          </div>
          <Player controller={pb} stamp={(f) => `iteration ${states[Math.min(f, states.length - 1)].iteration}`} />
        </div>
      }
      readouts={[
        { label: 'iteration', value: String(state.iteration) },
        { label: 'inertia', value: formatNumber(state.inertia) },
        { label: 'status', value: state.done ? 'converged' : 'running' },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 380}
        narrowAspect={1.1}
        build={build}
        overlay={
          <DraggablePoints
            points={state.centroids}
            colour={t.tab7}
            labels={state.centroids.map((_, j) => `centroid ${j + 1}`)}
            constrain={inBox(xLimits, yLimits)}
            onChange={(pts) => onDrag(pts.map((p): [number, number] => [p[0], p[1]]))}
          />
        }
      />
    </FigureFrame>
  )
}
