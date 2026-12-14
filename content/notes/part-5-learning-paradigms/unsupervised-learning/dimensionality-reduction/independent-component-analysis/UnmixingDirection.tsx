import { useCallback, useMemo } from 'react'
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
import { fitRange } from 'omai-render/figure'
import { eigh } from 'omai-engine/numerics/linalg'
import { cov, kurtosis as sampleKurtosis, pearson } from 'omai-engine/stats'
import { linspace, mean, toArray, toFlat } from 'omai-engine/tensor'
import { Button } from '@/components/ui/button'

const T = 400
const SHOWN = 200
const ARROW = 2

/** Two unit-variance sources: a sine wave and a sawtooth with a different period. */
const SOURCES = (() => {
  const s1 = Array.from({ length: T }, (_, t) => Math.SQRT2 * Math.sin((2 * Math.PI * t) / 50))
  const s2 = Array.from({ length: T }, (_, t) => Math.sqrt(3) * (2 * (((t + 11) / 37) % 1) - 1))
  return [s1, s2]
})()

/** Mixtures x = A s, centred and whitened: z = Λ^(-1/2) Eᵀ x has identity covariance. */
function whitened() {
  const a = [
    [1, 0.6],
    [0.4, 1],
  ]
  const x = SOURCES[0].map((_, t) => [
    a[0][0] * SOURCES[0][t] + a[0][1] * SOURCES[1][t],
    a[1][0] * SOURCES[0][t] + a[1][1] * SOURCES[1][t],
  ])
  const m = toFlat(mean(x, 0))
  const c = x.map((p) => [p[0] - m[0], p[1] - m[1]])
  // omai's eigh is ascending with the eigenvectors as columns; take the larger eigenpair first.
  const { eigenvalues, eigenvectors } = eigh(cov(x, undefined, { rowvar: false, ddof: 0 }))
  const [small, large] = toFlat(eigenvalues)
  const e = toArray(eigenvectors) as number[][]
  const values = [large, small]
  const vectors = [
    [e[0][1], e[1][1]],
    [e[0][0], e[1][0]],
  ]
  return c.map((p) => vectors.map((v, j) => (v[0] * p[0] + v[1] * p[1]) / Math.sqrt(values[j])) as [number, number])
}

const rad = (deg: number) => (deg * Math.PI) / 180
const fold = (deg: number) => ((((deg + 90) % 180) + 180) % 180) - 90

/** Excess kurtosis of the projection yₜ = wᵀzₜ; the projection has unit variance because z is white. */
function kurtosis(z: [number, number][], w: [number, number]) {
  return sampleKurtosis(z.map((p) => w[0] * p[0] + w[1] * p[1]))
}

const corr = (a: number[], b: number[]) => pearson(a, b).statistic

const onTip = onCircle([0, 0], ARROW)
const TS = Array.from({ length: SHOWN }, (_, t) => t)

export function UnmixingDirection() {
  const { values: state, set } = useParams({ angle: 20 })
  const tk = useTokens()
  const data = useMemo(() => {
    const z = whitened()
    const thetas = toFlat(linspace(-90, 90, 181))
    const kurt = thetas.map((t) => kurtosis(z, [Math.cos(rad(t)), Math.sin(rad(t))]))
    const reach = Math.max(...z.map((p) => Math.hypot(p[0], p[1])))
    return { z, thetas, kurt, kurtRange: fitRange(kurt), yRange: fitRange([-reach, reach]) }
  }, [])
  const w: [number, number] = [Math.cos(rad(state.angle)), Math.sin(rad(state.angle))]
  const y = useMemo(() => {
    const [a, b] = [Math.cos(rad(state.angle)), Math.sin(rad(state.angle))]
    return data.z.map((p) => a * p[0] + b * p[1])
  }, [data, state.angle])
  const k = kurtosis(data.z, w)
  const c1 = corr(y, SOURCES[0])
  const c2 = corr(y, SOURCES[1])
  const tip = useMemo(
    (): [number, number] => [ARROW * Math.cos(rad(state.angle)), ARROW * Math.sin(rad(state.angle))],
    [state.angle],
  )

  // One FastICA fixed-point step with the kurtosis contrast: w ← E[z (wᵀz)³] − 3w, then normalise.
  const fastIcaStep = () => {
    const next = [0, 1].map((j) => data.z.reduce((s, p, t) => s + p[j] * y[t] ** 3, 0) / T - 3 * w[j])
    set({ angle: fold((Math.atan2(next[1], next[0]) * 180) / Math.PI) })
  }

  const buildScatter = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            { name: 'whitened mixtures', x: data.z.map((p) => p[0]), y: data.z.map((p) => p[1]), colour: tk.tab0 },
          ]),
          vectorField([{ from: [0, 0], to: tip, magnitude: 1 }], { colour: tk.fg, head: 10, width: 2 }),
          points([
            {
              x: [tip[0]],
              y: [tip[1]],
              labels: ['$\\mathbf{w}$'],
              symbol: 'none',
              labelOffset: [6, -12],
              labelColour: tk.fg,
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$z_1$ (whitened)', limits: [-2.5, 2.5] },
          y: { label: '$z_2$ (whitened)', limits: [-2.5, 2.5] },
        },
      ),
    [data, tip, tk],
  )
  const buildKurtosis = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'kurtosis of $\\mathbf{w}^\\top \\mathbf{z}$',
              x: data.thetas,
              y: data.kurt,
              colour: tk.tab1,
              width: 2,
            },
          ]),
          points([
            { name: 'current $\\mathbf{w}$', x: [state.angle], y: [k], colour: tk.fg, symbol: 'diamond', size: 16 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'direction of $\\mathbf{w}$ (degrees)', limits: [-90, 90] },
          y: { label: 'excess kurtosis', limits: data.kurtRange },
        },
      ),
    [data, state.angle, k, tk],
  )
  const buildSeries = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'projection $\\mathbf{w}^\\top \\mathbf{z}_t$',
              x: TS,
              y: y.slice(0, SHOWN),
              colour: tk.tab2,
              width: 2,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'time', limits: [0, SHOWN - 1] },
          y: { label: '$\\mathbf{w}^\\top \\mathbf{z}$', limits: data.yRange },
        },
      ),
    [data, y, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Finding an independent component by non-Gaussianity"
      caption="A sine wave and a sawtooth are mixed linearly, then whitened, which leaves the scatter (blue, top left) a rotated square. Drag the tip of $\mathbf{w}$, or the line on the kurtosis curve (orange, top right, the current direction an ink diamond), or press FastICA step. The bottom panel draws the projection $\mathbf{w}^\top \mathbf{z}$ over time. The projection $\mathbf{w}^\top \mathbf{z}$ is a single source exactly where its kurtosis is most negative: along the square's sides. Midway between them it is an equal mix, whose kurtosis is closer to the Gaussian value 0."
      controls={
        <>
          <NumberField
            label="direction of $\mathbf{w}$ (degrees)"
            value={state.angle}
            onChange={(angle) => set({ angle })}
            min={-90}
            max={90}
            step={1}
            format={(v) => `${v}°`}
          />
          <Button variant="outline" size="sm" onClick={fastIcaStep}>
            FastICA step
          </Button>
        </>
      }
      readouts={[
        { label: 'excess kurtosis of $\\mathbf{w}^\\top \\mathbf{z}$', value: formatNumber(k) },
        { label: '|corr| with sine', value: formatNumber(Math.abs(c1)) },
        { label: '|corr| with sawtooth', value: formatNumber(Math.abs(c2)) },
      ]}
    >
      <div className="flex flex-col gap-4">
        <div className="grid gap-4 md:grid-cols-2">
          <ResponsiveChart
            className="min-w-0"
            square
            build={buildScatter}
            overlay={
              <DraggablePoints
                points={[tip]}
                constrain={onTip}
                colour={tk.tab3}
                labels={['w']}
                onChange={(pts) => {
                  const p = pts[0]
                  if (p) set({ angle: Math.round(fold((Math.atan2(p[1], p[0]) * 180) / Math.PI)) })
                }}
              />
            }
          />
          <ResponsiveChart
            className="min-w-0"
            aspect={720 / 320}
            narrowAspect={350 / 320}
            build={buildKurtosis}
            overlay={
              <DraggableLine
                colour={tk.tab3}
                axis="x"
                value={state.angle}
                onChange={(angle) => set({ angle })}
                min={-90}
                max={90}
                step={1}
                label="direction"
              />
            }
          />
        </div>
        <ResponsiveChart aspect={720 / 200} narrowAspect={2.2} build={buildSeries} />
      </div>
    </FigureFrame>
  )
}
