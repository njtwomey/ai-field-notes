import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  onCircle,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'
import { SIDE, traversal } from '../_shared/blob-factors'

/** Code values of the traversal, one image each. */
const VALUES = [-2, -1.33, -0.67, 0, 0.67, 1.33, 2]
const RADIUS = 2.5
const LIMIT = 3.2

/**
 * One data distribution, two codes. The latent z is standard Gaussian; z1 sets a blob's position and z2 its width. A
 * model whose code is z rotated by theta generates exactly the same images. Left: latent samples, the true axes and
 * the code's axes. Right: traversals of each code coordinate.
 */
export function RotatedTraversal() {
  const t = useTokens()
  const { values, set } = useParams({ theta: 0.52, seed: 1 })
  const { theta, seed } = values

  const cloud = useMemo(() => {
    const g = new Generator(keyFromPath(seed, 51))
    return { x: toFlat(g.normal([400])), y: toFlat(g.normal([400])) }
  }, [seed])

  // Both strips stacked into one image: c1 on top, a blank row, c2 below (heatmap row 0 is at the bottom).
  const strip = useMemo(() => {
    const top = traversal(0, VALUES, theta)
    const bottom = traversal(1, VALUES, theta)
    const blank = top[0].map(() => Number.NaN)
    return [...bottom.slice().reverse(), blank, ...top.slice().reverse()]
  }, [theta])

  const [u1, u2] = useMemo(
    (): [[number, number], [number, number]] => [
      [Math.cos(theta), Math.sin(theta)],
      [-Math.sin(theta), Math.cos(theta)],
    ],
    [theta],
  )
  const share = Math.cos(theta) ** 2

  const buildLatent = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'latent draws', x: cloud.x, y: cloud.y, colour: t.tab0, size: 3, opacity: 0.35 }]),
          lines([
            { name: 'true axes $z_1$, $z_2$', x: [-LIMIT, LIMIT], y: [0, 0], colour: t.muted, dash: 'dashed' },
            { x: [0, 0], y: [-LIMIT, LIMIT], colour: t.muted, dash: 'dashed' },
            {
              name: 'code axis $c_1$',
              x: [-RADIUS * u1[0], RADIUS * u1[0]],
              y: [-RADIUS * u1[1], RADIUS * u1[1]],
              colour: t.fg,
              width: 2.5,
            },
            {
              name: 'code axis $c_2$',
              x: [-RADIUS * u2[0], RADIUS * u2[0]],
              y: [-RADIUS * u2[1], RADIUS * u2[1]],
              colour: t.fg,
              width: 2.5,
              dash: 'dotted',
            },
          ]),
          points([
            {
              x: [RADIUS * u1[0] * 1.15, RADIUS * u2[0] * 1.15],
              y: [RADIUS * u1[1] * 1.15, RADIUS * u2[1] * 1.15],
              symbol: 'none',
              labels: ['$c_1$', '$c_2$'],
              colour: t.fg,
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$z_1$ (sets position)', limits: [-LIMIT, LIMIT] },
          y: { label: '$z_2$ (sets width)', limits: [-LIMIT, LIMIT] },
        },
      ),
    [cloud, t, u1, u2],
  )

  const buildStrip = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(strip, {
            x: [-2.4, 2.4],
            y: [0, 2 * SIDE],
            ramp: palette.sequential,
            range: [0, 1],
            colourBar: false,
            name: 'images',
          }),
        ],
        {
          figure: fig,
          x: {
            label: 'code value along the traversal',
            limits: [-2.4, 2.4],
          },
          y: { label: '$c_2$ (lower) · $c_1$ (upper)', limits: [0, 2 * SIDE] },
        },
      ),
    [strip],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A rotated code fits the data equally well and is entangled"
      caption={`The latent $z$ is standard Gaussian in two dimensions. A 16 by 16 image shows a blob whose horizontal position is set by $z_1$ and whose width is set by $z_2$. A model with code $c$, where $z = c_1 u_1 + c_2 u_2$ for the unit vectors $u_1$ and $u_2$ at angle $\\theta$ and $\\theta$ + 90°, has the same standard Gaussian prior and generates exactly the same images, so its likelihood equals the disentangled model's. Left: latent draws, the true axes (dashed) and the code's axes. Right: the upper strip traverses $c_1$ from −2 to 2 with $c_2 = 0$, and the lower strip traverses $c_2$. At $\\theta = 0$ each strip changes one factor; at other angles both strips change position and width together. Drag the point at the end of the $c_1$ axis to rotate the code.`}
      controls={<NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />}
      readouts={[
        { label: 'angle $\\theta$', value: `${formatNumber((theta * 180) / Math.PI)}°` },
        { label: 'share of $c_1$ traversal spent on position, $\\cos^2\\theta$', value: formatNumber(share) },
        { label: 'share spent on width, $\\sin^2\\theta$', value: formatNumber(1 - share) },
        {
          label: 'code coordinates moved by a position-only change',
          value: Math.abs(Math.sin(theta)) < 1e-6 || Math.abs(Math.cos(theta)) < 1e-6 ? 1 : 2,
        },
        { label: 'change in likelihood', value: '0' },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <ResponsiveChart
          square
          build={buildLatent}
          overlay={
            <DraggablePoints
              points={[[RADIUS * u1[0], RADIUS * u1[1]]]}
              labels={['code axis c₁']}
              colour={t.tab1}
              constrain={onCircle([0, 0], RADIUS)}
              onChange={(pts) => {
                const p = pts[0]
                if (p !== undefined) set({ theta: Math.round(Math.atan2(p[1], p[0]) * 100) / 100 })
              }}
            />
          }
        />
        <div className="md:col-span-2">
          <ResponsiveChart aspect={720 / 300} narrowAspect={1.6} build={buildStrip} />
        </div>
      </div>
    </FigureFrame>
  )
}
