import { useCallback, useMemo, useState } from 'react'
import { cdist, orthogonalProcrustes } from 'omai-engine/numerics/geometry'
import { Generator } from 'omai-engine/random'
import { argmin, item, matmul, mean, norm, sub, toArray, toFlat } from 'omai-engine/tensor'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Button } from '@/components/ui/button'

type Vec2 = [number, number]

const N = 10
const RANGE = 3

/** N points from a seeded standard normal, centred so translation plays no part in the alignment. */
function seedPoints(seed: number, scale: number): Vec2[] {
  const pts = new Generator(seed).normal([N, 2], 0, scale)
  return toArray(sub(pts, mean(pts, 0))) as Vec2[]
}

// Fixed once at module load: the "old" embedding and a set of unit-scale noise directions for the "new" one.
const OLD_POINTS = seedPoints(7, 1.15)
const BASE_NOISE = seedPoints(13, 1)

const rotate = ([x, y]: Vec2, deg: number): Vec2 => {
  const t = (deg * Math.PI) / 180
  const [c, s] = [Math.cos(t), Math.sin(t)]
  return [c * x - s * y, s * x + c * y]
}
const add = ([ax, ay]: Vec2, [bx, by]: Vec2, k = 1): Vec2 => [ax + k * bx, ay + k * by]

/**
 * Orthogonal Procrustes: the orthogonal R minimising ‖new · R − old‖ over the rows (points), from the SVD of newᵀ old.
 * Row points map as p ↦ p R, which is the column form Rᵀ p = V Uᵀ p.
 */
function fitRotation(newPts: Vec2[], oldPts: Vec2[]) {
  return orthogonalProcrustes(newPts, oldPts).rotation
}

/** The fraction of shown points whose nearest old-space point is the same item. */
function agreement(shown: Vec2[], oldPts: Vec2[]): number {
  const nearest = toFlat(argmin(cdist(shown, oldPts), 1))
  return nearest.filter((j, i) => j === i).length / shown.length
}

/**
 * A shared set of items in an old embedding and a newly retrained one, the second an unknown rotation of the first
 * plus per-item noise. Aligning fits R from all the items and applies it to all of them; dragging the highlighted
 * item (with alignment off) gives it real drift instead, which alignment cannot remove.
 */
export function EmbeddingCompatibility() {
  const tk = useTokens()
  const { values, set } = useParams({ theta: 130, noise: 0.12, aligned: false as boolean })
  const { theta, noise, aligned } = values
  const [drift, setDrift] = useState<Vec2 | null>(null)

  const newRaw = useMemo<Vec2[]>(
    () =>
      OLD_POINTS.map((p, i) => {
        if (i === 0 && drift) return drift
        return add(rotate(p, theta), BASE_NOISE[i], noise)
      }),
    [theta, noise, drift],
  )

  const rotation = useMemo(() => fitRotation(newRaw, OLD_POINTS), [newRaw])
  const shown = useMemo(
    () => (aligned ? (toArray(matmul(newRaw, rotation)) as Vec2[]) : newRaw),
    [aligned, newRaw, rotation],
  )
  const nnAgreement = useMemo(() => agreement(shown, OLD_POINTS), [shown])
  const meanGap = useMemo(() => item(mean(norm(sub(shown, OLD_POINTS), 2, 1))), [shown])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            { name: 'old model', x: OLD_POINTS.map((p) => p[0]), y: OLD_POINTS.map((p) => p[1]), colour: tk.tab0 },
            {
              name: aligned ? 'new model, aligned' : 'new model, raw',
              x: shown.map((p) => p[0]),
              y: shown.map((p) => p[1]),
              colour: tk.tab1,
            },
          ]),
          // aifn Segments: thin muted lines from each old point to its new position, one NaN-broken curve.
          lines([
            {
              x: OLD_POINTS.flatMap((p, i) => [p[0], shown[i][0], Number.NaN]),
              y: OLD_POINTS.flatMap((p, i) => [p[1], shown[i][1], Number.NaN]),
              colour: tk.muted,
              width: 1,
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { limits: [-RANGE, RANGE], show: false, splitLine: false },
          y: { limits: [-RANGE, RANGE], show: false, splitLine: false },
        },
      ),
    [aligned, shown, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Realigning a retrained embedding"
      caption="Ten shared items in an old embedding (blue) and a newly retrained one (orange), related by an unknown rotation plus small per-item noise; grey lines join each item's two positions. Toggle alignment to fit the rotation $R$ from all ten and watch it snap into place. With alignment off, drag the green handle on one item to give it real drift instead of noise: alignment still realigns everything else, but that item's gap does not close."
      controls={
        <>
          <NumberField
            label="rotation of the new space"
            value={theta}
            onChange={(v) => set({ theta: v })}
            min={0}
            max={360}
            step={1}
            format={(v) => `${Math.round(v)}°`}
          />
          <NumberField
            label="ordinary noise"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={0.6}
            step={0.01}
          />
          <Toggle label="align to the old space" value={aligned} onChange={(v) => set({ aligned: v })} />
          <Button variant="outline" size="sm" onClick={() => setDrift(null)} disabled={!drift}>
            Undrift item
          </Button>
        </>
      }
      readouts={[
        { label: 'nearest-neighbour agreement', value: `${Math.round(nnAgreement * 100)}%` },
        { label: 'mean gap to old position', value: formatNumber(meanGap) },
      ]}
    >
      <div className="mx-auto w-full max-w-lg">
        <ResponsiveChart
          square
          build={build}
          overlay={
            aligned ? undefined : (
              <DraggablePoints
                points={[newRaw[0]]}
                constrain={inBox([-RANGE, RANGE], [-RANGE, RANGE])}
                onChange={(pts) => {
                  const p = pts[0]
                  if (p) setDrift([p[0], p[1]])
                }}
                colour={tk.tab2}
                labels={['drifted item']}
              />
            )
          }
        />
      </div>
    </FigureFrame>
  )
}
