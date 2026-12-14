import { useCallback, useMemo } from 'react'
import { points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Choice } from 'omai-render/react'
import { SIZE, gaussianBlur, gradients, testImage, type Image } from '../_shared/image'
import { IMAGE_ASPECT, imageChart, imageLayer } from '../_shared/image-chart'

type Method = 'harris' | 'shi-tomasi'

const INPUT = testImage(0.02)
// Gradients at a fixed derivative scale of 1 pixel; the integration scale is the slider.
const { gx: GX, gy: GY } = gradients(INPUT, 1)
const products = (f: (a: number, b: number) => number): Image => GX.map((row, r) => row.map((v, c) => f(v, GY[r][c])))
const XX = products((a) => a * a)
const YY = products((_, b) => b * b)
const XY = products((a, b) => a * b)

/** Structure-tensor entries summed over a Gaussian window of width `sigma`. */
function structureTensor(sigma: number) {
  return { a: gaussianBlur(XX, sigma), b: gaussianBlur(XY, sigma), c: gaussianBlur(YY, sigma) }
}

function response(t: { a: Image; b: Image; c: Image }, method: Method, k: number): Image {
  return t.a.map((row, r) =>
    row.map((a, col) => {
      const b = t.b[r][col]
      const c = t.c[r][col]
      const det = a * c - b * b
      const tr = a + c
      if (method === 'harris') return det - k * tr * tr
      // Smaller eigenvalue of [[a, b], [b, c]].
      return tr / 2 - Math.sqrt(((a - c) / 2) ** 2 + b * b)
    }),
  )
}

/** Pixels that are the maximum of their 3 × 3 neighbourhood and exceed `threshold`. */
function peaks(R: Image, threshold: number): { x: number[]; y: number[] } {
  const x: number[] = []
  const y: number[] = []
  for (let r = 1; r < SIZE - 1; r++)
    for (let c = 1; c < SIZE - 1; c++) {
      const v = R[r][c]
      if (v <= threshold) continue
      let isMax = true
      for (let dr = -1; dr <= 1 && isMax; dr++)
        for (let dc = -1; dc <= 1; dc++) if ((dr || dc) && R[r + dr][c + dc] >= v) isMax = false
      if (isMax) {
        x.push(c)
        y.push(r)
      }
    }
  return { x, y }
}

const METHODS: { value: Method; label: string }[] = [
  { value: 'harris', label: 'Harris' },
  { value: 'shi-tomasi', label: 'Shi–Tomasi' },
]

/** Harris (or Shi–Tomasi) corner response on a test image, with detected corners overlaid. */
export function HarrisResponse() {
  const tk = useTokens()
  const { values, set } = useParams({ method: 'harris' as Method, k: 0.05, sigma: 1.5, frac: 0.05 })

  const tensor = useMemo(() => structureTensor(values.sigma), [values.sigma])
  const R = useMemo(() => response(tensor, values.method, values.k), [tensor, values.method, values.k])
  const bound = useMemo(() => R.reduce((m, row) => row.reduce((mm, v) => Math.max(mm, Math.abs(v)), m), 1e-12), [R])
  const corners = useMemo(() => peaks(R, values.frac * bound), [R, values.frac, bound])
  const edgeCount = useMemo(
    () => R.reduce((n, row) => n + row.filter((v) => v < -values.frac * bound).length, 0),
    [R, values.frac, bound],
  )
  const harris = values.method === 'harris'

  const input = useMemo(() => imageLayer(INPUT, { range: [0, 1], label: 'intensity', mode: tk.mode }), [tk.mode])
  const surface = useMemo(
    () =>
      imageLayer(R, {
        range: harris ? [-bound, bound] : [0, bound],
        signed: harris,
        label: 'response',
        mode: tk.mode,
      }),
    [R, harris, bound, tk.mode],
  )
  const marks = useMemo(
    () =>
      corners.x.length
        ? [points([{ name: 'corners', x: corners.x, y: corners.y, colour: tk.fg, symbol: 'diamond', size: 10 }])]
        : [],
    [corners, tk],
  )
  const left = useCallback((fig: Figure) => imageChart(fig, [input, ...marks]), [input, marks])
  const right = useCallback((fig: Figure) => imageChart(fig, [surface, ...marks]), [surface, marks])

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Corner response from the structure tensor"
      caption="Left: the test image. Right: the corner response at every pixel, with detected corners (local maxima above the threshold) as diamonds. Harris's $R = \det M - k (\operatorname{tr} M)^2$ is positive at corners, negative along edges (one large eigenvalue) and near zero on flat regions. Raising $k$ makes the detector stricter: points where one eigenvalue dominates turn negative. Shi–Tomasi uses the smaller eigenvalue, which is never negative. A wider integration window $\sigma$ blurs the response and merges nearby corners."
      controls={
        <>
          <Choice label="response" value={values.method} options={METHODS} onChange={(v) => set({ method: v })} />
          {harris ? (
            <NumberField
              label="Harris $k$"
              value={values.k}
              onChange={(v) => set({ k: v })}
              min={0.01}
              max={0.24}
              step={0.01}
              format={(v) => v.toFixed(2)}
            />
          ) : null}
          <NumberField
            label="window $\sigma$ (pixels)"
            value={values.sigma}
            onChange={(v) => set({ sigma: v })}
            min={0.7}
            max={3}
            step={0.1}
            format={(v) => v.toFixed(1)}
          />
          <NumberField
            label="threshold (fraction of max $|R|$)"
            value={values.frac}
            onChange={(v) => set({ frac: v })}
            min={0.01}
            max={0.3}
            step={0.01}
            format={(v) => v.toFixed(2)}
          />
        </>
      }
      readouts={[
        { label: 'corners detected', value: String(corners.x.length) },
        ...(harris
          ? [
              { label: 'edge pixels (R below −threshold)', value: String(edgeCount) },
              { label: 'largest eigenvalue ratio accepted', value: maxRatio(values.k) },
            ]
          : []),
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={IMAGE_ASPECT}
          label="Test image with detected corners"
          build={left}
        />
        <ResponsiveChart className="min-w-0" aspect={IMAGE_ASPECT} label="Corner response" build={right} />
      </div>
    </FigureFrame>
  )
}

/** R > 0 exactly when the eigenvalue ratio ρ satisfies ρ / (1 + ρ)² > k; return the larger root. */
function maxRatio(k: number): string {
  const q = 1 / k - 2
  const rho = (q + Math.sqrt(q * q - 4)) / 2
  return Number.isFinite(rho) ? rho.toFixed(1) : '—'
}
