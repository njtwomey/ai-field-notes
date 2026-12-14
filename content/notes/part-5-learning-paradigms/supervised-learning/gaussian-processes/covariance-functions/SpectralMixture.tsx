import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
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
import { spectralMixtureDensity, spectralMixtureKernel } from 'omai-engine/kernels'
import { Generator, keyFromPath } from 'omai-engine/random'
import { linspace, toFlat } from 'omai-engine/tensor'
import { priorDraws, priorFactor, type SpectralComponent } from '../_shared/kernels'

const FREQS = toFlat(linspace(0, 1.2, 241))
const LAGS = toFlat(linspace(0, 10, 201))
const GRID = toFlat(linspace(0, 30, 241))
const S_RANGE: [number, number] = [0, 1.2]
const W_RANGE: [number, number] = [0, 1.6]
const MAX_DRAWS = 5
const NORMALS = Array.from({ length: MAX_DRAWS }, (_, k) =>
  toFlat(new Generator(keyFromPath(0, 4200, k)).normal([GRID.length])),
)
const INITIAL: [number, number][] = [
  [0.1, 1],
  [0.5, 0.5],
]

/** Joined draws, broken by NaN, so the legend has one entry for them. */
function joined(draws: number[][]): { x: number[]; y: number[] } {
  const x: number[] = []
  const y: number[] = []
  draws.forEach((d, k) => {
    if (k > 0) {
      x.push(NaN)
      y.push(NaN)
    }
    x.push(...GRID)
    y.push(...d)
  })
  return { x, y }
}

/** A two-component spectral mixture kernel: its spectrum with draggable peaks, the kernel and prior draws. */
export function SpectralMixture() {
  const t = useTokens()
  const [peaks, setPeaks] = useState<[number, number][]>(INITIAL)
  const { values: state, set } = useParams({ scale: 0.02, count: 2 })

  const components = useMemo<SpectralComponent[]>(
    () => peaks.map(([mean, weight]) => ({ mean, weight, scale: state.scale })),
    [peaks, state.scale],
  )
  const r = useMemo(() => {
    const kernel = spectralMixtureKernel({
      weights: components.map((c) => c.weight),
      means: components.map((c) => [c.mean]),
      scales: components.map((c) => [c.scale]),
    })
    // Scaled so that a component's peak has height equal to its weight: S(s) × 2σ√(2π).
    const scaleUp = 2 * state.scale * Math.sqrt(2 * Math.PI)
    return {
      density: Array.from(
        toFlat(
          spectralMixtureDensity(FREQS, {
            weights: components.map((c) => c.weight),
            means: components.map((c) => c.mean),
            scales: components.map((c) => c.scale),
          }),
        ),
        (v) => v * scaleUp,
      ),
      kernel: toFlat(
        kernel.k(
          [0],
          LAGS.map((v) => [v]),
        ),
      ),
      factor: priorFactor(kernel, GRID),
    }
  }, [components, state.scale])
  const draws = useMemo(() => priorDraws(r.factor, NORMALS.slice(0, state.count)), [r, state.count])
  const total = components.reduce((s, c) => s + c.weight, 0)
  const yLimit = 2.5 * Math.sqrt(Math.max(total, 0.05))

  const buildDensity = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'spectral density (scaled)', x: FREQS, y: r.density, colour: t.tab0, area: 0.15 }]),
          points([
            {
              name: 'component peaks (drag)',
              x: peaks.map((p) => p[0]),
              y: peaks.map((p) => p[1]),
              colour: t.fg,
              symbol: 'diamond',
              size: 9,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'frequency s (cycles per unit)', limits: S_RANGE },
          y: { label: 'S(s), peak height = weight w', limits: W_RANGE },
        },
      ),
    [r, peaks, t],
  )
  const buildKernel = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: 'k(τ)', x: LAGS, y: r.kernel, colour: t.tab1 }])], {
        figure: fig,
        x: { label: 'lag τ', limits: [0, 10] },
        y: { label: 'k(τ)' },
      }),
    [r, t],
  )
  const buildDraws = useCallback(
    (fig: Figure) => {
      const many = draws.length > 1
      return cartesian(
        [
          lines([
            {
              name: many ? 'prior draws' : 'prior draw',
              ...joined(draws),
              colour: t.tab2,
              ...(many ? { width: 1, opacity: 0.6 } : {}),
            },
          ]),
        ],
        { figure: fig, x: { label: 'x', limits: [0, 30] }, y: { label: 'f(x)', limits: [-yLimit, yLimit] } },
      )
    },
    [draws, yLimit, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The spectral mixture kernel"
      caption="A spectral mixture kernel with two components. Top left: its spectral density over positive frequencies, scaled so that each component's peak height is its weight $w$; drag the diamond on a peak to move that component's mean frequency $\mu$ and weight. Top right: the kernel $k(\tau)$, a sum of cosines of period $1/\mu$ under Gaussian envelopes. Bottom: functions drawn from the GP prior. A narrow spectral scale $\sigma$ gives long envelopes, so the draws repeat their pattern over many periods; a wide one makes the pattern decay within a period or two. Component frequencies near zero act as a smooth trend."
      controls={
        <>
          <NumberField
            label="spectral scale σ"
            value={state.scale}
            onChange={(scale) => set({ scale })}
            min={0.005}
            max={0.3}
            log
            ladder={[0.005, 0.02, 0.05, 0.1, 0.3]}
          />
          <NumberField
            label="draws"
            value={state.count}
            onChange={(count) => set({ count })}
            min={1}
            max={MAX_DRAWS}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        ...peaks.map(([mean, weight], q) => ({
          label: `component ${q + 1}: period 1/μ, weight`,
          value: `${mean > 0.005 ? formatNumber(Number((1 / mean).toFixed(2))) : '∞'}, ${formatNumber(Number(weight.toFixed(2)))}`,
        })),
        { label: 'envelope length 1/(2πσ)', value: formatNumber(Number((1 / (2 * Math.PI * state.scale)).toFixed(2))) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 260}
          build={buildDensity}
          overlay={
            <DraggablePoints
              points={peaks}
              constrain={inBox([0, 1.2], [0.02, 1.5])}
              onChange={(pts) => setPeaks(pts.map((p) => [p[0], p[1]]))}
              colour={t.tab3}
              labels={['component 1 peak', 'component 2 peak']}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={360 / 260} build={buildKernel} />
      </div>
      <ResponsiveChart aspect={720 / 220} narrowAspect={1.5} build={buildDraws} />
    </FigureFrame>
  )
}
