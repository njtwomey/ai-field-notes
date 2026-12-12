import { useCallback, useMemo } from 'react'
import type { Figure } from 'omai-render/figure'
import { Choice, FigureFrame, NumberField, ResponsiveChart, Select, useParams, useTokens } from 'omai-render/react'
import { image } from 'omai-engine/signal'
import { Generator } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'
import { SIZE, type Image } from '../_shared/image'
import { IMAGE_ASPECT, imageChart, imageLayer } from '../_shared/image-chart'

type Op = 'erode' | 'dilate' | 'open' | 'close' | 'open-close' | 'gradient'
type Shape = 'square' | 'disk'

/** Binary shapes with a one-pixel line, a narrow gap and salt-and-pepper noise (2% of pixels flipped). */
const INPUT: Image = (() => {
  const flips = toFlat(new Generator(11).uniform([SIZE, SIZE]))
  return Array.from({ length: SIZE }, (_, r) =>
    Array.from({ length: SIZE }, (_, c) => {
      let v = 0
      if (r >= 8 && r <= 27 && c >= 6 && c <= 25) v = 1
      // A two-pixel gap splits the rectangle.
      if (c >= 15 && c <= 16 && r >= 8 && r <= 27) v = 0
      if ((r - 46) ** 2 + (c - 18) ** 2 <= 12 ** 2) v = 1
      if (r >= 40 && r <= 52 && c >= 38 && c <= 58) v = 1
      // A one-pixel line.
      if (r === 20 && c >= 32 && c <= 58) v = 1
      return flips[r * SIZE + c] < 0.02 ? 1 - v : v
    }),
  )
})()

/** The structuring element: a (2r + 1) square, or the disk of pixels within r + ½ of the centre. */
function footprint(shape: Shape, radius: number): number[][] {
  return Array.from({ length: 2 * radius + 1 }, (_, i) =>
    Array.from({ length: 2 * radius + 1 }, (_, j) => {
      const dr = i - radius
      const dc = j - radius
      return shape === 'square' || dr * dr + dc * dc <= radius * radius + 0.5 ? 1 : 0
    }),
  )
}

function apply(op: Op, se: number[][]): Image {
  // Pixels outside the image are ignored: they count as foreground for erosion and background for dilation.
  const erode = (x: Image) => toArray(image.greyErosion(x, { footprint: se, mode: 'constant', cval: 1 })) as Image
  const dilate = (x: Image) => toArray(image.greyDilation(x, { footprint: se, mode: 'constant', cval: 0 })) as Image
  switch (op) {
    case 'erode':
      return erode(INPUT)
    case 'dilate':
      return dilate(INPUT)
    case 'open':
      return dilate(erode(INPUT))
    case 'close':
      return erode(dilate(INPUT))
    case 'open-close':
      return erode(dilate(dilate(erode(INPUT))))
    case 'gradient': {
      const d = dilate(INPUT)
      const e = erode(INPUT)
      return d.map((row, r) => row.map((v, c) => v - e[r][c]))
    }
  }
}

const area = (img: Image) => img.reduce((a, row) => a + row.reduce((s, v) => s + v, 0), 0)

const OPS: { value: Op; label: string }[] = [
  { value: 'erode', label: 'erode' },
  { value: 'dilate', label: 'dilate' },
  { value: 'open', label: 'open' },
  { value: 'close', label: 'close' },
  { value: 'open-close', label: 'open, close' },
  { value: 'gradient', label: 'gradient' },
]
const SHAPES: { value: Shape; label: string }[] = [
  { value: 'square', label: 'square' },
  { value: 'disk', label: 'disk' },
]

/** Binary erosion, dilation, opening and closing of a noisy image with a square or disk structuring element. */
export function MorphologyExplorer() {
  const tk = useTokens()
  const { values, set } = useParams({ op: 'open' as Op, shape: 'square' as Shape, radius: 1 })
  const se = useMemo(() => footprint(values.shape, values.radius), [values.shape, values.radius])
  const out = useMemo(() => apply(values.op, se), [values.op, se])
  const elementSize = se.flat().filter((v) => v > 0).length

  const inputLayer = useMemo(() => imageLayer(INPUT, { range: [0, 1], label: 'pixel', mode: tk.mode }), [tk.mode])
  const outputLayer = useMemo(() => imageLayer(out, { range: [0, 1], label: 'pixel', mode: tk.mode }), [out, tk.mode])
  const left = useCallback((fig: Figure) => imageChart(fig, [inputLayer]), [inputLayer])
  const right = useCallback((fig: Figure) => imageChart(fig, [outputLayer]), [outputLayer])

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Erosion, dilation, opening and closing"
      caption="Left: a binary image with a one-pixel line, a two-pixel gap and salt-and-pepper noise. Right: the result. Erosion shrinks shapes and deletes anything thinner than the structuring element; dilation grows them and fills small holes. Opening (erode, then dilate) removes specks and thin lines but restores the shapes that survive. Closing (dilate, then erode) fills holes and gaps. The gradient, dilation minus erosion, outlines the shapes."
      controls={
        <>
          <Select label="operation" value={values.op} options={OPS} onChange={(v) => set({ op: v })} />
          <Choice
            label="structuring element"
            value={values.shape}
            options={SHAPES}
            onChange={(v) => set({ shape: v })}
          />
          <NumberField
            label="radius"
            value={values.radius}
            onChange={(v) => set({ radius: v })}
            min={1}
            max={3}
            step={1}
            integer
            format={(v) => `${v} (${2 * v + 1} × ${2 * v + 1})`}
            draftText={(v) => String(v)}
          />
        </>
      }
      readouts={[
        { label: 'element size', value: `${elementSize} pixels` },
        { label: 'foreground before', value: String(area(INPUT)) },
        { label: 'foreground after', value: String(area(out)) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={IMAGE_ASPECT} label="Binary input image" build={left} />
        <ResponsiveChart
          className="min-w-0"
          aspect={IMAGE_ASPECT}
          label="Result of the morphological operation"
          build={right}
        />
      </div>
    </FigureFrame>
  )
}
