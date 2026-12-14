import { useCallback, useMemo } from 'react'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Choice } from 'omai-render/react'
import { SIZE, gradients, testImage, type Image } from '../_shared/image'
import { IMAGE_ASPECT, imageChart, imageLayer } from '../_shared/image-chart'

type Stage = 'magnitude' | 'nms' | 'edges'

const INPUT = testImage(0.06)

function magnitudeAndDirection(sigma: number): { mag: Image; dir: number[][] } {
  const { gx, gy } = gradients(INPUT, sigma)
  const mag = gx.map((row, r) => row.map((v, c) => Math.hypot(v, gy[r][c])))
  // Gradient direction quantised to 0°, 45°, 90° or 135° (index 0 to 3).
  const dir = gx.map((row, r) =>
    row.map((v, c) => {
      const deg = ((Math.atan2(gy[r][c], v) * 180) / Math.PI + 180) % 180
      return Math.round(deg / 45) % 4
    }),
  )
  return { mag, dir }
}

// Neighbour offsets (row, column) along each quantised gradient direction.
const STEP: [number, number][] = [
  [0, 1],
  [1, 1],
  [1, 0],
  [1, -1],
]

function nonMaxSuppress(mag: Image, dir: number[][]): Image {
  const at = (r: number, c: number) => (r >= 0 && r < SIZE && c >= 0 && c < SIZE ? mag[r][c] : 0)
  return mag.map((row, r) =>
    row.map((m, c) => {
      const [dr, dc] = STEP[dir[r][c]]
      return m >= at(r + dr, c + dc) && m > at(r - dr, c - dc) ? m : 0
    }),
  )
}

/** Keep weak pixels (≥ low) only if 8-connected to a strong pixel (≥ high). */
function hysteresis(thin: Image, low: number, high: number): Image {
  const out: Image = thin.map((row) => row.map(() => 0))
  const stack: [number, number][] = []
  thin.forEach((row, r) =>
    row.forEach((m, c) => {
      if (m >= high) {
        out[r][c] = 1
        stack.push([r, c])
      }
    }),
  )
  while (stack.length) {
    const [r, c] = stack.pop()!
    for (let dr = -1; dr <= 1; dr++)
      for (let dc = -1; dc <= 1; dc++) {
        const rr = r + dr
        const cc = c + dc
        if (rr < 0 || rr >= SIZE || cc < 0 || cc >= SIZE || out[rr][cc]) continue
        if (thin[rr][cc] >= low) {
          out[rr][cc] = 1
          stack.push([rr, cc])
        }
      }
  }
  return out
}

const count = (img: Image) => img.reduce((a, row) => a + row.filter((v) => v > 0).length, 0)

const STAGES: { value: Stage; label: string }[] = [
  { value: 'magnitude', label: '1. gradient' },
  { value: 'nms', label: '2. suppression' },
  { value: 'edges', label: '3. hysteresis' },
]

/** The stages of the Canny detector on a noisy test image. */
export function CannyExplorer() {
  const tk = useTokens()
  const { values, set } = useParams({ stage: 'edges' as Stage, sigma: 1.2, high: 0.1, ratio: 0.4 })
  const low = values.high * values.ratio

  const { mag, dir } = useMemo(() => magnitudeAndDirection(values.sigma), [values.sigma])
  const thin = useMemo(() => nonMaxSuppress(mag, dir), [mag, dir])
  const edges = useMemo(() => hysteresis(thin, low, values.high), [thin, low, values.high])
  const strongOnly = useMemo(
    () => count(thin.map((row) => row.map((m) => (m >= values.high ? 1 : 0)))),
    [thin, values.high],
  )
  const shown = values.stage === 'magnitude' ? mag : values.stage === 'nms' ? thin : edges
  const isEdges = values.stage === 'edges'

  const inputLayer = useMemo(() => imageLayer(INPUT, { range: [0, 1], label: 'intensity', mode: tk.mode }), [tk.mode])
  const stageLayer = useMemo(
    () =>
      imageLayer(shown, {
        range: isEdges ? [0, 1] : [0, 0.4],
        label: isEdges ? 'edge' : 'gradient magnitude',
        mode: tk.mode,
      }),
    [shown, isEdges, tk.mode],
  )
  const left = useCallback((fig: Figure) => imageChart(fig, [inputLayer]), [inputLayer])
  const right = useCallback((fig: Figure) => imageChart(fig, [stageLayer]), [stageLayer])

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The stages of the Canny edge detector"
      caption="Left: a test image with Gaussian noise of standard deviation 0.06. Right: one stage of the detector. The gradient magnitude marks edges as ridges several pixels wide. Non-maximum suppression thins each ridge to one pixel. Hysteresis keeps a pixel above the low threshold only if it connects to a pixel above the high threshold. A small $\sigma$ lets noise through; a large $\sigma$ rounds corners and merges nearby edges."
      controls={
        <>
          <Choice label="stage" value={values.stage} options={STAGES} onChange={(v) => set({ stage: v })} />
          <NumberField
            label="smoothing $\sigma$ (pixels)"
            value={values.sigma}
            onChange={(v) => set({ sigma: v })}
            min={0}
            max={3}
            step={0.1}
            format={(v) => v.toFixed(1)}
          />
          <NumberField
            label="high threshold"
            value={values.high}
            onChange={(v) => set({ high: v })}
            min={0.02}
            max={0.3}
            step={0.01}
            format={(v) => v.toFixed(2)}
          />
          <NumberField
            label="low / high"
            value={values.ratio}
            onChange={(v) => set({ ratio: v })}
            min={0.1}
            max={1}
            step={0.05}
            format={(v) => v.toFixed(2)}
          />
        </>
      }
      readouts={[
        { label: 'low threshold', value: low.toFixed(3) },
        { label: 'pixels above high', value: String(strongOnly) },
        { label: 'edge pixels after hysteresis', value: String(count(edges)) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={IMAGE_ASPECT} label="Noisy input image" build={left} />
        <ResponsiveChart className="min-w-0" aspect={IMAGE_ASPECT} label="Canny detector stage" build={right} />
      </div>
    </FigureFrame>
  )
}
