import { useCallback, useMemo } from 'react'
import { Generator } from 'omai-engine/random'
import { item, linspace, toFlat } from 'omai-engine/tensor'
import { cartesian, lines, points, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  NumberField,
  onCircle,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { costMatrix, hungarian, wass1dSamples, type Pt } from '../_shared/ot'

const N = 30
const RANGE: [number, number] = [-3, 3]
const TIP = 2.6
const ANGLES = toFlat(linspace(0, 179, 180))

/** Two elongated clouds with the same centre: one stretched along x₁, the other along x₂. */
const CLOUDS = (() => {
  const r = new Generator(3)
  const src: Pt[] = Array.from({ length: N }, () => [1.2 * item(r.normal([])), 0.35 * item(r.normal([]))])
  const tgt: Pt[] = Array.from({ length: N }, () => [0.35 * item(r.normal([])), 1.2 * item(r.normal([]))])
  return { src, tgt }
})()

const project = (pts: Pt[], deg: number) => {
  const c = Math.cos((deg * Math.PI) / 180)
  const s = Math.sin((deg * Math.PI) / 180)
  return pts.map(([x, y]) => x * c + y * s)
}
const sliceCost = (deg: number) => wass1dSamples(project(CLOUDS.src, deg), project(CLOUDS.tgt, deg), 2)

const PROFILE = ANGLES.map(sliceCost)
const SW2 = PROFILE.reduce((s, v) => s + v, 0) / PROFILE.length
const W2 = (() => {
  const C = costMatrix(CLOUDS.src, CLOUDS.tgt, 2)
  return hungarian(C).reduce((s, j, i) => s + C[i][j], 0) / N
})()

const PROFILE_TOP = 1.05 * Math.max(...PROFILE)

/**
 * Projecting two 2-D samples onto a direction reduces transport to sorting. The sliced distance averages the 1-D
 * costs over directions; here the clouds differ in orientation, so some directions see no difference at all.
 */
export function SlicedProjection() {
  const tokens = useTokens()
  const { values: state, set } = useParams({ angle: 20 })
  const setAngle = (v: number) => set({ angle: Math.round(v) })
  const dir = useMemo((): Pt => {
    const rad = (state.angle * Math.PI) / 180
    return [Math.cos(rad), Math.sin(rad)]
  }, [state.angle])

  const buildClouds = useCallback(
    (fig: Figure) => {
      // Each point joined to its foot on the projection line, as one broken line.
      const feet = { x: [] as number[], y: [] as number[] }
      for (const p of [...CLOUDS.src, ...CLOUDS.tgt]) {
        const t = p[0] * dir[0] + p[1] * dir[1]
        feet.x.push(p[0], t * dir[0], NaN)
        feet.y.push(p[1], t * dir[1], NaN)
      }
      return cartesian(
        [
          lines([
            {
              name: 'direction θ',
              x: [-TIP * dir[0], TIP * dir[0]],
              y: [-TIP * dir[1], TIP * dir[1]],
              colour: tokens.muted,
            },
            { ...feet, colour: tokens.muted, width: 1 },
          ]),
          points([
            { name: 'source', x: CLOUDS.src.map((p) => p[0]), y: CLOUDS.src.map((p) => p[1]), colour: tokens.tab0 },
            { name: 'target', x: CLOUDS.tgt.map((p) => p[0]), y: CLOUDS.tgt.map((p) => p[1]), colour: tokens.tab1 },
          ]),
          vectorField([{ from: [0, 0], to: [TIP * dir[0], TIP * dir[1]], magnitude: 1 }], {
            colour: tokens.fg,
            head: 10,
            width: 2,
          }),
        ],
        { figure: fig, aspect: 'equal', x: { label: 'x₁', limits: RANGE }, y: { label: 'x₂', limits: RANGE } },
      )
    },
    [dir, tokens],
  )

  const buildProfile = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'W₂² of the projections', x: ANGLES, y: PROFILE, colour: tokens.tab2 },
            { name: 'average = SW₂²', x: [0, 179], y: [SW2, SW2], colour: tokens.muted, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'direction θ (degrees)', limits: [0, 179] },
          y: { label: '1-D transport cost', limits: [0, PROFILE_TOP] },
        },
      ),
    [tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Slicing two point clouds"
      caption="Drag the arrow tip to choose a direction $\theta$, or drag the vertical line on the right. Every point is projected onto the line; in one dimension the optimal plan pairs the sorted projections, so each slice costs one sort. The clouds share a centre but are stretched along different axes. Near 45° and 135° their projections have similar spreads and the slice cost is smallest. The sliced distance averages the slices and is smaller than the exact $W_2^2$."
      controls={
        <NumberField label="direction θ (degrees)" value={state.angle} onChange={setAngle} min={0} max={179} step={1} />
      }
      readouts={[
        { label: 'W₂² along θ', value: formatNumber(PROFILE[Math.round(state.angle)]) },
        { label: 'SW₂² (180 directions)', value: formatNumber(SW2) },
        { label: 'exact W₂² (assignment)', value: formatNumber(W2) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          square
          build={buildClouds}
          overlay={
            <DraggablePoints
              points={[[TIP * dir[0], TIP * dir[1]]]}
              constrain={onCircle([0, 0], TIP)}
              onChange={(pts) => {
                const p = pts[0]
                if (!p) return
                // A direction and its opposite give the same slice, so fold the angle into [0°, 180°).
                let deg = (Math.atan2(p[1], p[0]) * 180) / Math.PI
                if (deg < 0) deg += 180
                setAngle(deg >= 179.5 ? 0 : deg)
              }}
              colour={tokens.tab3}
              labels={['θ']}
            />
          }
        />
        <ResponsiveChart
          aspect={1.1}
          build={buildProfile}
          overlay={
            <DraggableLine
              colour={tokens.tab3}
              axis="x"
              value={state.angle}
              onChange={setAngle}
              min={0}
              max={179}
              step={1}
              label="θ"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
