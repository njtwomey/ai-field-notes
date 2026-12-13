import { useCallback, useMemo } from 'react'
import { cartesian, histogram, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { T_END, histogram as densityOf, joinPaths, normals, reverseParticles, vpMixture } from '../_shared/sde'
import { linspace, toFlat } from 'omai-engine/tensor'

const STEPS = 250
const PARTICLES = 2000
const H = T_END / STEPS
const XS = toFlat(linspace(-4.5, 4.5, 181))
const BINS = 60
const snapT = (v: number) => Number((Math.round(v / (5 * H)) * 5 * H).toFixed(4))

/**
 * The reverse-time SDE and the probability-flow ODE for the same variance-preserving diffusion, started from the same
 * N(0, 1) draws at t = 5 and driven by the exact score. Paths differ (rough against smooth); marginals agree.
 */
export function FlowVersusDiffusion() {
  const tk = useTokens()
  const { values: state, set } = useParams({ t: 0, count: 12 })
  const start = useMemo(() => normals(PARTICLES, 41), [])
  const sde = useMemo(() => reverseParticles('sde', start, STEPS, 42), [start])
  const ode = useMemo(() => reverseParticles('ode', start, STEPS, 42), [start])

  const pathCurves = useMemo(() => {
    const times = sde.map((_, k) => T_END - k * H)
    // The drawn paths are the first particles of the 2,000, so raising the count adds paths and keeps the others.
    const paths = (states: Float64Array[]) =>
      joinPaths(Array.from({ length: state.count }, (_, i) => ({ x: times, y: states.map((s) => s[i]) })))
    // The ODE paths are not random, but many of them still form a solid fan, so they are drawn light as well.
    const thin = state.count > 1 ? { width: 1, opacity: 0.45 } : {}
    return [
      { name: 'reverse SDE', ...paths(sde), colour: tk.tab0, ...thin },
      { name: 'probability-flow ODE', ...paths(ode), colour: tk.tab1, ...thin },
    ]
  }, [sde, ode, state.count, tk])

  const k = Math.round((T_END - state.t) / H)
  const densityLayers = useMemo(() => {
    const xs = Array.from(sde[k])
    // Scaled by all the particles, so those outside [−4.5, 4.5] still count in the total.
    const weight = BINS / (xs.length * 9)
    const ho = densityOf(ode[k], -4.5, 4.5, BINS)
    return [
      histogram(xs, {
        bins: BINS,
        range: [-4.5, 4.5],
        weights: xs.map(() => weight),
        name: 'SDE particles',
        colour: tk.tab0,
      }),
      lines([
        { name: 'ODE particles', x: ho.x, y: ho.y, colour: tk.tab1 },
        { name: 'exact $p_t$', x: XS, y: XS.map((x) => vpMixture(x, state.t).p), colour: tk.fg, dash: 'dashed' },
      ]),
    ]
  }, [sde, ode, k, state.t, tk])

  const share = (xs: Float64Array) => xs.reduce((s, x) => s + (x > -0.25 ? 1 : 0), 0) / xs.length
  const buildPaths = useCallback(
    (fig: Figure) =>
      cartesian([lines(pathCurves)], {
        figure: fig,
        x: { label: '$t$', limits: [0, T_END] },
        y: { label: '$x$', limits: [-4.5, 4.5] },
      }),
    [pathCurves],
  )
  const buildDensity = useCallback(
    (fig: Figure) =>
      cartesian(densityLayers, {
        figure: fig,
        x: { label: '$x$', limits: [-4.5, 4.5] },
        y: { label: 'density', limits: [0, 0.9] },
      }),
    [densityLayers],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Same marginals, different paths"
      caption="Particles start from the same $\mathcal{N}(0, 1)$ draws at $t = 5$ and move back to $t = 0$ with the exact score of the noised two-mode density. The reverse-time SDE (drift $f - g^2 \nabla \log p_t$ plus noise) gives rough paths that cross one another; the probability-flow ODE (drift $f - \frac{1}{2} g^2 \nabla \log p_t$, no noise) gives smooth paths that never cross, so each starting point is mapped to one data point. The paths field sets how many particles of each kind are drawn, as light lines when there are several. The lower panel shows that 2,000 particles of each kind have the same density $p_t$ at every time. Drag the vertical line to move in time."
      controls={
        <>
          <NumberField
            label="time $t$"
            value={state.t}
            onChange={(v) => set({ t: snapT(v) })}
            min={0}
            max={T_END}
            step={H * 5}
          />
          <NumberField
            label="paths"
            value={state.count}
            onChange={(v) => set({ count: v })}
            min={1}
            max={50}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'SDE share right of −0.25', value: formatNumber(share(sde[k])) },
        { label: 'ODE share right of −0.25', value: formatNumber(share(ode[k])) },
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart
          aspect={720 / 260}
          narrowAspect={1.6}
          build={buildPaths}
          overlay={
            <DraggableLine
              axis="x"
              value={state.t}
              onChange={(v) => set({ t: snapT(v) })}
              min={0}
              max={T_END}
              step={H * 5}
              label="$t$"
            />
          }
        />
        <ResponsiveChart aspect={720 / 200} narrowAspect={2} build={buildDensity} />
      </div>
    </FigureFrame>
  )
}
