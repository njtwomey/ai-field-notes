import { useCallback, useMemo, useState } from 'react'
import { normalPdf } from 'omai-engine/numerics/special'
import { item, linspace, toFlat } from 'omai-engine/tensor'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { jsDiv, klDiv, tvDist } from '../_shared/ot'

type Shape = 'uniform' | 'gaussian'

const GRID = toFlat(linspace(-5, 9, 1401))
const DX = GRID[1] - GRID[0]
const THETAS = toFlat(linspace(0, 3, 61))
const DENSITY_X: [number, number] = [-3, 6]
const CURVE_X: [number, number] = [0, 3]

function density(shape: Shape, shift: number): number[] {
  return GRID.map((x) => {
    const z = x - shift
    if (shape === 'uniform') return z >= 0 && z < 1 ? 1 : 0
    return item(normalPdf(z / 0.3)) / 0.3
  })
}

/**
 * Divergences between the base density and its copy shifted by theta. Closed forms for the uniform (overlap 1 − θ);
 * probabilities of grid cells for the Gaussian.
 */
function divergences(shape: Shape, theta: number) {
  if (shape === 'uniform') {
    const gap = Math.min(theta, 1)
    return { tv: gap, js: gap * Math.LN2, kl: theta > 0 ? Infinity : 0 }
  }
  const p = density(shape, 0).map((v) => v * DX)
  const q = density(shape, theta).map((v) => v * DX)
  return { tv: tvDist(p, q), js: jsDiv(p, q), kl: klDiv(p, q) }
}

const THETA = { min: 0, max: 3, step: 0.05 }
const SHAPES: { value: Shape; label: string }[] = [
  { value: 'uniform', label: 'uniform on [0, 1]' },
  { value: 'gaussian', label: 'Gaussian, σ = 0.3' },
]

/** The highest value shown so far, so the density axis does not shrink when the shape changes back. */
function useHeldTop(peak: number): number {
  const [held, setHeld] = useState(peak)
  if (peak > held) setHeld(peak)
  return Math.max(held, peak)
}

/**
 * A distribution and a shifted copy. Every Wasserstein distance between them equals the shift; total variation and
 * Jensen–Shannon saturate once the supports stop overlapping, and KL is infinite as soon as they differ in support.
 */
export function DisjointSupports() {
  const tokens = useTokens()
  const { values: state, set } = useParams({ theta: 0.6, shape: 'uniform' as Shape })

  const curves = useMemo(() => {
    const d = THETAS.map((t) => divergences(state.shape, t))
    return { tv: d.map((v) => v.tv), js: d.map((v) => v.js) }
  }, [state.shape])

  const now = useMemo(() => divergences(state.shape, state.theta), [state.shape, state.theta])

  const densities = useMemo(() => {
    const keep = GRID.map((x, i) => [x, i] as const).filter(([x]) => x >= DENSITY_X[0] && x <= DENSITY_X[1])
    const p = density(state.shape, 0)
    const q = density(state.shape, state.theta)
    return { x: keep.map(([x]) => x), p: keep.map(([, i]) => p[i]), q: keep.map(([, i]) => q[i]) }
  }, [state.shape, state.theta])
  const top = useHeldTop(Math.max(...densities.p, ...densities.q))

  const buildDensities = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'p', x: densities.x, y: densities.p, colour: tokens.tab0, area: true },
            { name: 'q, shifted by θ', x: densities.x, y: densities.q, colour: tokens.tab1, area: true },
          ]),
        ],
        { figure: fig, x: { label: 'x', limits: DENSITY_X }, y: { label: 'density', limits: [0, top * 1.05] } },
      ),
    [densities, top, tokens],
  )

  const buildCurves = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'W₁ = W₂ = θ', x: THETAS, y: THETAS, colour: tokens.tab2 },
            { name: 'total variation', x: THETAS, y: curves.tv, colour: tokens.tab3 },
            { name: 'Jensen–Shannon (nats)', x: THETAS, y: curves.js, colour: tokens.tab4 },
          ]),
        ],
        { figure: fig, x: { label: 'shift θ', limits: CURVE_X }, y: { label: 'distance', limits: [0, 3] } },
      ),
    [curves, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Shifting a distribution: Wasserstein against bin-wise divergences"
      caption="The distribution $q$ is $p$ shifted by $\theta$. Move the slider, or drag the vertical line on the right chart. The Wasserstein distance grows linearly with the shift. For the uniform shape, total variation and Jensen–Shannon stop changing at $\theta = 1$, where the supports separate, and KL is infinite for every $\theta > 0$. For the narrow Gaussian KL is finite, $\theta^2/(2\sigma^2)$, but TV and JS still saturate."
      controls={
        <>
          <NumberField label="shift θ" value={state.theta} onChange={(theta) => set({ theta })} {...THETA} />
          <Choice label="shape" value={state.shape} options={SHAPES} onChange={(shape) => set({ shape })} />
        </>
      }
      readouts={[
        { label: 'W₁', value: formatNumber(state.theta) },
        { label: 'TV', value: formatNumber(now.tv) },
        { label: 'JS (max log 2 = 0.693)', value: formatNumber(now.js) },
        { label: 'KL(p ‖ q)', value: Number.isFinite(now.kl) ? formatNumber(now.kl) : '∞' },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={1.3} build={buildDensities} />
        <ResponsiveChart
          aspect={1.3}
          build={buildCurves}
          overlay={
            <DraggableLine
              colour={tokens.tab5}
              axis="x"
              value={state.theta}
              onChange={(theta) => set({ theta })}
              min={THETA.min}
              max={THETA.max}
              step={THETA.step}
              label="θ"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
