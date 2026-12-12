import { useCallback, useMemo } from 'react'
import { generate } from 'omai-engine/data'
import { moons } from 'omai-engine/datasets'
import { keyFromPath } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'
import { cartesian, contours, heatmap, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import palette from '@design/palette.json'
import { harmonicExtension, harmonicScores, pointAffinity, predictionGrid } from '../_shared/models'

const N = 150
const NX = 41
const NY = 31
const X_RANGE: [number, number] = [-1.8, 1.8]
const Y_RANGE: [number, number] = [-1.3, 1.3]
const GRID = predictionGrid(X_RANGE, Y_RANGE, NX, NY)
const IN_BOX = inBox(X_RANGE, Y_RANGE)
/** Two labelled points per class: the points nearest these positions (the tips and middles of the moons). */
const ANCHORS: [number, number, 0 | 1][] = [
  [-1.5, -0.25, 0],
  [-0.5, 0.75, 0],
  [1.5, 0.25, 1],
  [0.5, -0.75, 1],
]

/** Class-1 scores of harmonic label propagation on a k-NN graph; null when the system is singular. */
function propagate(rows: number[][], labels: number[], gamma: number, k: number): number[] | null {
  try {
    const f = harmonicScores(pointAffinity(rows, gamma, k), labels).map((r) => r[1])
    return f.every(Number.isFinite) ? f : null
  } catch {
    return null
  }
}

/**
 * Label propagation on two moons with one new point: refitting the transductive solution with the point in the graph,
 * against the inductive extension that scores the point from the existing scores without refitting.
 */
export function RefitOrExtend() {
  const t = useTokens()
  const { values, set } = useParams({ tx: 0.6, ty: -0.4, width: 0.15, k: 8, seed: 3 })
  const { tx, ty, width, k, seed } = values
  const gamma = 1 / (2 * width * width)

  const data = useMemo(() => {
    const d = generate(moons, { knobs: { n: N, noise: 0.1 }, key: keyFromPath(0, seed) }).data
    const rows = (toArray(d.x) as number[][]).map(([a, b]) => [a - 0.5, b - 0.25])
    const y = toFlat(d.y)
    const labels = y.map(() => -1)
    for (const [ax, ay, c] of ANCHORS) {
      let best = -1
      let bestD = Infinity
      rows.forEach((r, i) => {
        if (y[i] !== c || labels[i] >= 0) return
        const dd = (r[0] - ax) ** 2 + (r[1] - ay) ** 2
        if (dd < bestD) {
          bestD = dd
          best = i
        }
      })
      labels[best] = c
    }
    return { rows, y, labels, px: rows.map((r) => r[0]), py: rows.map((r) => r[1]) }
  }, [seed])

  // The transductive solution on the original points, and the inductive rule it defines everywhere.
  const base = useMemo(() => {
    const f = propagate(data.rows, data.labels, gamma, k)
    if (!f) return null
    const scores = f.map((p) => [1 - p, p])
    const ext = harmonicExtension(data.rows, scores, GRID.points, gamma, k)
    return {
      f,
      scores,
      field: Array.from({ length: NY }, (_, r) => Array.from({ length: NX }, (_, c) => ext[r * NX + c][1] - 0.5)),
    }
  }, [data, gamma, k])

  // Refit with the new point in the graph, against the extension formula at the new point.
  const refit = useMemo(() => {
    if (!base) return null
    const f = propagate([...data.rows, [tx, ty]], [...data.labels, -1], gamma, k)
    if (!f) return null
    const extended = harmonicExtension(data.rows, base.scores, [[tx, ty]], gamma, k)[0][1]
    const unlabelled = data.labels.map((l, i) => (l < 0 ? i : -1)).filter((i) => i >= 0)
    const flipped = unlabelled.filter((i) => f[i] > 0.5 !== base.f[i] > 0.5)
    let largest = 0
    for (const i of unlabelled) largest = Math.max(largest, Math.abs(f[i] - base.f[i]))
    return { refitted: f[N], extended, flipped, largest, f }
  }, [data, base, tx, ty, gamma, k])

  const surface = useMemo(
    () =>
      base
        ? [
            heatmap(base.field, {
              x: GRID.gx,
              y: GRID.gy,
              ramp: [...palette.diverging.negative, palette.diverging.midpoint[t.mode], ...palette.diverging.positive],
              centre: 0,
              range: [-0.5, 0.5],
              label: 'inductive P(class 1) − ½',
              opacity: 0.45,
            }),
            contours(base.field, { x: GRID.gx, y: GRID.gy, levels: [0], colour: t.fg, labels: false }),
          ]
        : [],
    [base, t],
  )

  const r = refit
  const build = useCallback(
    (fig: Figure) => {
      const flippedSet = new Set(r?.flipped ?? [])
      const shownF = r?.f ?? base?.f ?? null
      const rest = data.y
        .map((_, i) => i)
        .filter((i) => data.labels[i] < 0 && !flippedSet.has(i) && shownF !== null && shownF[i] !== 0.5)
      const byClass = [0, 1].map((c) => rest.filter((i) => (shownF !== null && shownF[i] > 0.5 ? 1 : 0) === c))
      const slot = [t.tab0, t.tab1]
      const sets = [
        ...byClass.flatMap((rows, c) =>
          rows.length > 0
            ? [
                {
                  name: `class ${c} after refit`,
                  x: rows.map((i) => data.px[i]),
                  y: rows.map((i) => data.py[i]),
                  colour: slot[c],
                  size: 5,
                },
              ]
            : [],
        ),
        ...(flippedSet.size > 0
          ? [
              {
                name: 'relabelled by the new point',
                x: [...flippedSet].map((i) => data.px[i]),
                y: [...flippedSet].map((i) => data.py[i]),
                colour: t.tab7,
                size: 9,
              },
            ]
          : []),
        ...[0, 1].map((c) => {
          const rows = data.y.map((_, i) => i).filter((i) => data.labels[i] === c)
          return {
            name: `class ${c}, labelled`,
            x: rows.map((i) => data.px[i]),
            y: rows.map((i) => data.py[i]),
            colour: slot[c],
            symbol: 'diamond',
            size: 14,
          }
        }),
      ]
      return cartesian([...surface, points(sets)], {
        figure: fig,
        aspect: 'equal',
        x: { label: 'x₁', limits: X_RANGE },
        y: { label: 'x₂', limits: Y_RANGE },
      })
    },
    [surface, r, base, data, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Refit or extend: a new point for label propagation"
      caption="One hundred and fifty points on two moons, two labelled per class (large markers). Label propagation on a k-nearest-neighbour graph is transductive: it scores only the points in the graph. The shading is the inductive rule obtained from it without refitting, the kernel-weighted average of the neighbours' scores at every position, with its boundary in ink. Drag the new point. The transductive answer adds the point to the graph and solves the whole system again; the readouts compare its score with the inductive extension's. Small markers show each old point's class after the refit, and red markers are old points whose class the new point changed. In the gap between the moons a new point joins both moons, and refitting can move the labels of points already scored."
      controls={
        <>
          <NumberField
            label="kernel width σ"
            value={width}
            onChange={(v) => set({ width: v })}
            min={0.01}
            max={1}
            ladder={[0.1, 0.15, 0.25, 0.4]}
            slider={false}
          />
          <NumberField
            label="neighbours k"
            value={k}
            onChange={(v) => set({ k: v })}
            min={2}
            max={40}
            integer
            ladder={[4, 8, 16]}
            slider={false}
          />
          <NumberField label="data seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
        </>
      }
      readouts={[
        { label: 'refit P(class 1) at the new point', value: r ? formatNumber(r.refitted) : '—' },
        { label: 'extension P(class 1)', value: r ? formatNumber(r.extended) : '—' },
        { label: 'old points relabelled', value: r ? String(r.flipped.length) : '—' },
        { label: 'largest change of an old score', value: r ? formatNumber(r.largest) : '—' },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 380}
        narrowAspect={1.3}
        build={build}
        overlay={
          <DraggablePoints
            points={[[tx, ty]]}
            labels={['new point']}
            colour={t.fg}
            constrain={IN_BOX}
            onChange={(p) => {
              const q = p[0]
              if (q) set({ tx: q[0], ty: q[1] })
            }}
          />
        }
      />
    </FigureFrame>
  )
}
