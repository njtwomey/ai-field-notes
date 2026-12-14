import { useCallback, useMemo } from 'react'
import { cartesian, type Curve, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  onGrid,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, linspace, toFlat } from 'omai-engine/tensor'
import { autocorrelation, effectiveSampleSize, splitRhat } from '../../_shared/mcmc'

const PATH_SWEEPS = 25
/** Sample points drawn in all, shared evenly between the chains. */
const SHOWN = 1500
const ANGLES = toFlat(linspace(0, 2 * Math.PI, 121))
const R = 3.6

/** Points on the ellipse x^T Σ^{-1} x = c² for Σ = [[1, ρ], [ρ, 1]], via the eigenvectors (1, ±1)/√2. */
function ellipse(rho: number, c: number) {
  const a = c * Math.sqrt(1 + rho)
  const b = c * Math.sqrt(1 - rho)
  return {
    x: ANGLES.map((t) => (a * Math.cos(t) - b * Math.sin(t)) / Math.SQRT2),
    y: ANGLES.map((t) => (a * Math.cos(t) + b * Math.sin(t)) / Math.SQRT2),
  }
}

/**
 * Gibbs sampling a standard bivariate Gaussian with correlation ρ. Each coordinate is drawn from its full conditional
 * N(ρ × other, 1 − ρ²). The x₁ chain is then AR(1) with coefficient ρ², so τ = (1 + ρ²)/(1 − ρ²).
 */
export function GibbsGaussian() {
  const t = useTokens()
  const { values, set } = useParams({
    rho: 0.9,
    chains: 4,
    sweeps: 1000,
    seed: 1,
    blocked: false as boolean,
    sx: -3,
    sy: 3,
  })

  // Each chain has its own random stream and starts at the common start point.
  const runs = useMemo(
    () =>
      Array.from({ length: values.chains }, (_, k) => {
        const g = new Generator(keyFromPath(0, values.seed * 1000 + k))
        const r = values.rho
        const sd = Math.sqrt(1 - r * r)
        let x = values.sx
        let y = values.sy
        const xs: number[] = []
        const ys: number[] = []
        const px = [x]
        const py = [y]
        for (let t = 0; t < values.sweeps; t++) {
          if (values.blocked) {
            // Joint draw: x₁ ~ N(0, 1), then x₂ | x₁. Independent of the previous values.
            // Joint draw: x₁ ~ N(0, 1), then x₂ | x₁. Independent of the previous values.
            x = item(g.normal([]))
            y = r * x + sd * item(g.normal([]))
            if (t < PATH_SWEEPS) {
              px.push(x)
              py.push(y)
            }
          } else {
            x = r * y + sd * item(g.normal([]))
            if (t < PATH_SWEEPS) {
              px.push(x)
              py.push(y)
            }
            y = r * x + sd * item(g.normal([]))
            if (t < PATH_SWEEPS) {
              px.push(x)
              py.push(y)
            }
          }
          xs.push(x)
          ys.push(y)
        }
        return { xs, ys, px, py }
      }),
    [values.chains, values.rho, values.sweeps, values.seed, values.sx, values.sy, values.blocked],
  )

  const stats = useMemo(() => {
    const half = Math.floor(values.sweeps / 2)
    return {
      lag1: runs.reduce((a, r) => a + (autocorrelation(r.xs, 1)[1] ?? 0), 0) / runs.length,
      ess: runs.reduce((a, r) => a + effectiveSampleSize(r.xs), 0),
      rhat: Math.max(splitRhat(runs.map((r) => r.xs.slice(half))), splitRhat(runs.map((r) => r.ys.slice(half)))),
    }
  }, [runs, values.sweeps])

  const build = useCallback(
    (fig: Figure) => {
      const e1 = ellipse(values.rho, 1)
      const e2 = ellipse(values.rho, 2)
      const many = runs.length > 1
      // About SHOWN sample points in all, taken evenly from every chain.
      const perChain = Math.max(1, Math.floor(SHOWN / runs.length))
      const stride = Math.max(1, Math.ceil(values.sweeps / perChain))
      const sxs: number[] = []
      const sys: number[] = []
      for (const r of runs)
        for (let i = 0; i < r.xs.length; i += stride) {
          sxs.push(r.xs[i])
          sys.push(r.ys[i])
        }
      const curves: Curve[] = [
        { name: '1 standard deviation', x: e1.x, y: e1.y, colour: t.tab0, width: 2 },
        { name: '2 standard deviations', x: e2.x, y: e2.y, colour: t.tab0, width: 2, dash: 'dashed' },
        {
          // Every chain's path as one curve, broken between chains, so the legend lists it once.
          name: many ? `paths, first ${PATH_SWEEPS} sweeps` : `path, first ${PATH_SWEEPS} sweeps`,
          x: runs.flatMap((r) => [...r.px, NaN]),
          y: runs.flatMap((r) => [...r.py, NaN]),
          colour: t.tab1,
          ...(many ? { width: 1, opacity: 0.45 } : { width: 2 }),
        },
      ]
      return cartesian(
        [
          points([{ name: 'samples', x: sxs, y: sys, colour: t.muted, size: 4, opacity: 0.7 }]),
          lines(curves),
          points([{ x: [values.sx], y: [values.sy], symbol: 'none', labels: ['start'], labelOffset: [6, -10] }]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$x_1$', limits: [-R, R] },
          y: { label: '$x_2$', limits: [-R, R] },
        },
      )
    },
    [runs, values.rho, values.sweeps, values.sx, values.sy, t],
  )

  const tau = values.blocked ? 1 : (1 + values.rho ** 2) / (1 - values.rho ** 2)

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Gibbs sampling a correlated Gaussian"
      caption="The target is a bivariate Gaussian with unit variances and correlation $\rho$, drawn as its 1- and 2-standard-deviation ellipses (blue). Each sweep draws $x_1$ from its conditional given $x_2$, then $x_2$ given $x_1$, so the path moves in axis-parallel steps. Several chains run from the same start, each with its own random stream; the thin orange lines are their first 25 sweeps, the grey dots their samples, and the chains field sets how many run. When $|\rho|$ is near 1 the conditionals are narrow and the steps are short compared with the length of the ellipse, so the chain creeps along it. Drag the start point (orange). The effective sample size is summed over chains and compared with chains $\times$ sweeps$/\tau$; split $\hat R$ uses the second half of every chain. The blocked sampler draws both coordinates jointly and gives independent samples."
      controls={
        <>
          <NumberField
            label="correlation $\rho$"
            value={values.rho}
            onChange={(v) => set({ rho: v })}
            min={-0.99}
            max={0.99}
            step={0.01}
          />
          <NumberField
            label="chains"
            value={values.chains}
            onChange={(v) => set({ chains: v })}
            min={1}
            max={20}
            step={1}
            integer
          />
          <NumberField
            label="sweeps"
            value={values.sweeps}
            onChange={(v) => set({ sweeps: v })}
            min={100}
            max={5000}
            step={100}
            integer
          />
          <NumberField
            label="random seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={30}
            step={1}
            integer
          />
          <Toggle label="block both coordinates" value={values.blocked} onChange={(v) => set({ blocked: v })} />
        </>
      }
      readouts={[
        { label: 'lag-1 autocorrelation of $x_1$ (chain mean)', value: formatNumber(stats.lag1) },
        { label: 'theory', value: formatNumber(values.blocked ? 0 : values.rho ** 2) },
        { label: '$\\tau$ in theory', value: formatNumber(tau) },
        { label: 'ESS of $x_1$', value: formatNumber(stats.ess) },
        { label: 'chains $\\times$ sweeps / $\\tau$', value: formatNumber((values.chains * values.sweeps) / tau) },
        { label: 'split $\\hat R$ (worse coordinate)', value: formatNumber(stats.rhat) },
      ]}
    >
      <div className="mx-auto w-full max-w-lg">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={[[values.sx, values.sy]]}
              constrain={chain(onGrid(0.05), inBox([-R, R], [-R, R]))}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ sx: p[0], sy: p[1] })
              }}
              colour={t.tab1}
              labels={['start']}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
