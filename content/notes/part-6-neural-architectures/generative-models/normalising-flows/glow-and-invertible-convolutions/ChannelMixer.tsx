import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggablePoints, FigureFrame, inBox, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { bijectors } from 'omai-engine/dists'
import { slogdet } from 'omai-engine/numerics/linalg'
import { keyFromPath, normal } from 'omai-engine/random'
import { item, toArray, toFlat } from 'omai-engine/tensor'

type Col = [number, number]
type Preset = 'rotation' | 'reverse' | 'stretch'
const PRESETS: Record<Preset, [Col, Col]> = {
  rotation: [
    [0.8, 0.6],
    [-0.6, 0.8],
  ],
  reverse: [
    [0, 1],
    [1, 0],
  ],
  stretch: [
    [1.6, 0.4],
    [0.9, 1.2],
  ],
}
const PRESET_OPTIONS: { value: Preset; label: string }[] = [
  { value: 'rotation', label: 'a rotation (Glow’s initialisation)' },
  { value: 'reverse', label: 'reverse the channels (RealNVP)' },
  { value: 'stretch', label: 'a general matrix' },
]
const BOX: [number, number] = [-3, 3]
const PIXELS = 160
const MAP_SIZE = 32 * 32

/**
 * A 1 × 1 convolution on a two-channel feature map, read as one 2 × 2 matrix W applied at every pixel: the pixels'
 * channel vectors before and after, the unit square and its image, and W's LU parameterisation (the engine's
 * `bijectors.luParameters`) whose diagonal gives log |det W| without a determinant.
 */
export function ChannelMixer() {
  const { values, set } = useParams({ preset: 'stretch' as Preset, cols: PRESETS.stretch })
  const t = useTokens()
  const [c1, c2] = values.cols
  const w = useMemo(
    () => [
      [c1[0], c2[0]],
      [c1[1], c2[1]],
    ],
    [c1, c2],
  )
  // The channel vectors of 160 pixels, correlated as neighbouring channels of an image often are.
  const pixels = useMemo(() => {
    const z = toArray(normal(keyFromPath(0, 41, 1), [PIXELS, 2])) as number[][]
    return z.map(([a = 0, b = 0]) => [0.9 * a, 0.75 * a + 0.45 * b] as Col)
  }, [])
  const mixed = useMemo(
    () =>
      pixels.map(([a, b]) => [
        (w[0]?.[0] ?? 0) * a + (w[0]?.[1] ?? 0) * b,
        (w[1]?.[0] ?? 0) * a + (w[1]?.[1] ?? 0) * b,
      ]),
    [pixels, w],
  )
  const det = c1[0] * c2[1] - c2[0] * c1[1]
  const singular = Math.abs(det) < 1e-6
  const lu = useMemo(() => {
    if (singular) return null
    const p = bijectors.luParameters(w)
    const lower = toArray(p.lower) as number[][]
    const upper = toArray(p.upper) as number[][]
    const logDiag = Array.from(toFlat(p.logDiagonal))
    const signs = Array.from(toFlat(p.signs))
    return {
      swapped: p.permutation[0] === 1,
      l21: lower[1]?.[0] ?? 0,
      u12: upper[0]?.[1] ?? 0,
      diag: logDiag.map((v, i) => (signs[i] ?? 1) * Math.exp(v)),
      logAbsDet: logDiag.reduce((s, v) => s + v, 0),
    }
  }, [w, singular])
  const direct = useMemo(() => (singular ? null : item(slogdet(w).logabsdet)), [w, singular])

  const build = useCallback(
    (fig: Figure) => {
      const corner = [c1[0] + c2[0], c1[1] + c2[1]]
      return cartesian(
        [
          lines([
            { name: 'unit square', x: [0, 1, 1, 0, 0], y: [0, 0, 1, 1, 0], colour: t.muted, dash: 'dashed', width: 1 },
            {
              name: 'its image under $W$',
              x: [0, c1[0], corner[0] ?? 0, c2[0], 0],
              y: [0, c1[1], corner[1] ?? 0, c2[1], 0],
              colour: t.tab1,
              width: 2,
            },
            { name: '$We_1$', x: [0, c1[0]], y: [0, c1[1]], colour: t.fg, width: 2 },
            { name: '$We_2$', x: [0, c2[0]], y: [0, c2[1]], colour: t.fg, width: 2 },
          ]),
          points([
            { name: 'pixels before', x: pixels.map((p) => p[0]), y: pixels.map((p) => p[1]), colour: t.muted, size: 4 },
            {
              name: 'pixels after',
              x: mixed.map((p) => p[0] ?? 0),
              y: mixed.map((p) => p[1] ?? 0),
              colour: t.tab0,
              size: 4,
            },
            {
              name: 'column labels',
              x: [c1[0], c2[0]],
              y: [c1[1], c2[1]],
              symbol: 'none',
              labels: ['$We_1$', '$We_2$'],
              labelOffset: [8, -10],
              labelColour: t.fg,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'Channel vectors of every pixel, mixed by W',
          aspect: 'equal',
          legend: false,
          x: { label: 'channel 1', limits: BOX },
          y: { label: 'channel 2', limits: BOX },
        },
      )
    },
    [c1, c2, pixels, mixed, t],
  )

  const f = (v: number) => formatNumber(Number(v.toFixed(3)))
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="An invertible $1 \times 1$ convolution is one matrix per pixel"
      controls={
        <Select
          label="start from"
          value={values.preset}
          options={PRESET_OPTIONS}
          onChange={(v) => set({ preset: v, cols: PRESETS[v] })}
        />
      }
      readouts={[
        {
          label: '$W$',
          value: `[[${f(w[0]?.[0] ?? 0)}, ${f(w[0]?.[1] ?? 0)}], [${f(w[1]?.[0] ?? 0)}, ${f(w[1]?.[1] ?? 0)}]]`,
        },
        { label: '$\\det W$', value: f(det) },
        {
          label: 'LU: $P$, $l_{21}$, $u_{12}$, $\\mathrm{diag}\\, U$',
          value: lu
            ? `${lu.swapped ? 'swap' : 'identity'}, ${f(lu.l21)}, ${f(lu.u12)}, (${lu.diag.map(f).join(', ')})`
            : 'singular',
        },
        { label: '$\\log |\\det W| = \\sum \\log |u_{ii}|$', value: lu ? f(lu.logAbsDet) : '−∞' },
        { label: 'by slogdet', value: direct === null ? '−∞' : f(direct) },
        { label: 'log-det over a $32 \\times 32$ map', value: lu ? f(MAP_SIZE * lu.logAbsDet) : '−∞' },
      ]}
      caption="A two-channel feature map: every grey point is the channel vector of one pixel, and the blue points are the same pixels after the $1 \times 1$ convolution, which multiplies each by the same matrix $W$. Drag the tips of the columns $We_1$ and $We_2$ (ink). The orange parallelogram is the image of the dashed unit square; its signed area is $\det W$, and the layer adds $\log |\det W|$ to the log-density once per pixel. The LU factors $W = PLU$, from the engine's luParameters, give the same number as the sum of $\log |u_{ii}|$ over the diagonal of $U$, which Glow trains directly. Reversing the channels is the permutation matrix with $\det = -1$, so it changes no volume; a rotation also has $|\det W| = 1$. When the columns line up, $\det W = 0$ and the layer is no longer invertible."
    >
      <div className="mx-auto w-full max-w-md">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              colour={t.tab2}
              points={[c1, c2]}
              labels={['tip of the first column of W', 'tip of the second column of W']}
              constrain={inBox(BOX, BOX)}
              onChange={(pts) => {
                const a = pts[0]
                const b = pts[1]
                if (a && b)
                  set({
                    cols: [
                      [Number(a[0].toFixed(2)), Number(a[1].toFixed(2))],
                      [Number(b[0].toFixed(2)), Number(b[1].toFixed(2))],
                    ],
                  })
              }}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
