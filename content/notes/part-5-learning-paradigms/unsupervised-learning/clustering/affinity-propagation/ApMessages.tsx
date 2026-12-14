import { useCallback, useEffect, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, lines, matrix, points, vectorField, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { AP_POINTS, apTrace, exemplarCounts, type Vec2 } from '../_shared/exemplars'

const NAMES = AP_POINTS.map((_, i) => String(i + 1))
/** The preferences of the sweep: every integer from −60 to −2, and finer steps near zero. */
const PREFERENCES = [...Array.from({ length: 59 }, (_, i) => -60 + i), -1.5, -1, -0.75, -0.5, -0.25, -0.1]
const BOX: [number, number] = [0, 9]

/**
 * Affinity propagation on ten points, one round of damped messages per frame: the points with an arrow to their current
 * exemplar, the number of exemplars against the preference, and the responsibility and availability matrices.
 */
export function ApMessages() {
  const t = useTokens()
  const { values, set } = useParams({ preference: -25, damping: 0.5, pts: AP_POINTS as Vec2[] })
  const { rounds, median } = useMemo(
    () => apTrace(values.pts, values.preference, values.damping),
    [values.pts, values.preference, values.damping],
  )
  const counts = useMemo(() => exemplarCounts(values.pts, PREFERENCES, values.damping), [values.pts, values.damping])
  const pb = usePlayback(rounds.length, { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [rounds, pause, seek])
  const at = Math.min(pb.frame, rounds.length - 1)
  const round = rounds[at]
  const slots = [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5]
  const ramp = useMemo(
    () => [...palette.diverging.negative, palette.diverging.midpoint[t.mode], ...palette.diverging.positive],
    [t.mode],
  )

  const buildPoints = useCallback(
    (fig: Figure) => {
      const pts = values.pts
      // Arrows stop short of the exemplar so the head is not hidden under its diamond.
      const arrows = round.exemplarOf.flatMap((e, i) => {
        if (e < 0 || e === i) return []
        const to: [number, number] = [
          pts[i][0] + 0.85 * (pts[e][0] - pts[i][0]),
          pts[i][1] + 0.85 * (pts[e][1] - pts[i][1]),
        ]
        return [{ from: pts[i], to, magnitude: 1 }]
      })
      const sets: PointSet[] = []
      round.exemplars.forEach((e, c) => {
        const idx = round.exemplarOf.flatMap((x, i) => (x === e ? [i] : []))
        if (idx.length)
          sets.push({
            name: `cluster of point ${e + 1}`,
            x: idx.map((i) => pts[i][0]),
            y: idx.map((i) => pts[i][1]),
            colour: slots[c % slots.length],
            size: 10,
          })
      })
      const free = round.exemplarOf.flatMap((e, i) => (e < 0 ? [i] : []))
      if (free.length)
        sets.push({
          name: 'no exemplar yet',
          x: free.map((i) => pts[i][0]),
          y: free.map((i) => pts[i][1]),
          colour: t.muted,
          size: 10,
        })
      return cartesian(
        [
          ...(arrows.length ? [vectorField(arrows, { colour: t.muted })] : []),
          ...(sets.length ? [points(sets)] : []),
          points([
            ...(round.exemplars.length
              ? [
                  {
                    name: 'exemplars',
                    x: round.exemplars.map((e) => pts[e][0]),
                    y: round.exemplars.map((e) => pts[e][1]),
                    colour: t.fg,
                    symbol: 'diamond',
                    size: 18,
                  },
                ]
              : []),
            {
              name: 'names',
              x: pts.map((p) => p[0]),
              y: pts.map((p) => p[1]),
              labels: NAMES,
              labelOffset: [6, -10],
              symbol: 'none',
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          legend: false,
          x: { label: 'x₁', limits: BOX },
          y: { label: 'x₂', limits: BOX },
        },
      )
    },
    [values.pts, round, slots, t],
  )

  const buildCounts = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'exemplars at convergence', x: PREFERENCES, y: counts, colour: t.tab0, width: 2, step: 'middle' },
          ]),
          points([{ name: 'median similarity', x: [median], y: [0], colour: t.muted, symbol: 'triangle', size: 10 }]),
        ],
        {
          figure: fig,
          legend: false,
          title: 'exemplars against the preference',
          x: { label: 'preference s(k, k)', limits: [-60, 0] },
          y: { label: 'exemplars', limits: [0, 10.5] },
        },
      ),
    [counts, median, t],
  )

  const buildMatrix = useCallback(
    (fig: Figure, z: number[][], title: string) => {
      const m = Math.max(1, ...z.flat().map(Math.abs))
      return cartesian(
        [matrix(z, { rowLabels: NAMES, colLabels: NAMES, ramp, centre: 0, range: [-m, m], annotate: false })],
        { figure: fig, title, legend: false, x: { label: 'candidate exemplar $k$' }, y: { label: 'point $i$' } },
      )
    },
    [ramp],
  )
  const buildR = useCallback(
    (fig: Figure) => buildMatrix(fig, round.r, 'responsibility $r(i, k)$'),
    [buildMatrix, round],
  )
  const buildA = useCallback((fig: Figure) => buildMatrix(fig, round.a, 'availability $a(i, k)$'), [buildMatrix, round])

  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={pb}
      title="Affinity propagation, round by round"
      caption={`Ten points with similarity $s(i, k) = -\\lVert \\mathbf{x}_i - \\mathbf{x}_k \\rVert^2$ and every self-similarity $s(k, k)$ set to the preference. Each frame is one round of damped messages. Top left: a grey arrow from each point to its current exemplar, the points coloured by cluster and the exemplars as ink diamonds. Bottom: the responsibility matrix (how well suited $k$ is to be $i$'s exemplar, given $i$'s other options) and the availability matrix (how much support $k$ has from the points that chose it), blue negative and red positive; the diagonals decide who is an exemplar. Top right: the number of exemplars at convergence against the preference (blue); the grey triangle marks the median similarity (${median.toFixed(1)} here), scikit-learn's default. Drag the points, or drag the vertical line to set the preference.`}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <NumberField
              label="preference $s(k, k)$"
              value={values.preference}
              onChange={(v) => set({ preference: v })}
              min={-60}
              max={0}
              step={0.5}
              ladder={[-50, -25, -10, -2, -0.5]}
            />
            <NumberField
              label="damping $\lambda$"
              value={values.damping}
              onChange={(v) => set({ damping: v })}
              min={0.5}
              max={0.95}
              step={0.05}
              ladder={[0.5, 0.7, 0.9]}
            />
          </div>
          <Player controller={pb} stamp={(f) => `round ${Math.min(f, rounds.length - 1)} of ${rounds.length - 1}`} />
        </div>
      }
      readouts={[
        { label: 'round', value: String(at) },
        {
          label: 'exemplars',
          value: round.exemplars.length ? round.exemplars.map((e) => e + 1).join(', ') : 'none yet',
        },
        { label: 'rounds to converge', value: String(rounds.length - 1) },
      ]}
    >
      <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          square
          build={buildPoints}
          overlay={
            <DraggablePoints
              points={values.pts}
              constrain={inBox(BOX, BOX)}
              colour={t.tab6}
              labels={NAMES.map((n) => `point ${n}`)}
              onChange={(pts) =>
                set({ pts: pts.map((p): Vec2 => [Math.round(p[0] * 10) / 10, Math.round(p[1] * 10) / 10]) })
              }
            />
          }
        />
        <ResponsiveChart
          className="min-w-0"
          square
          build={buildCounts}
          overlay={
            <DraggableLine
              colour={t.tab6}
              axis="x"
              value={values.preference}
              onChange={(x) => set({ preference: Math.min(0, Math.max(-60, Math.round(x * 2) / 2)) })}
              min={-60}
              max={0}
              step={0.5}
              label="preference"
            />
          }
        />
        <ResponsiveChart className="min-w-0" square build={buildR} />
        <ResponsiveChart className="min-w-0" square build={buildA} />
      </div>
    </FigureFrame>
  )
}
