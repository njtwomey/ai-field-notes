import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { beta } from 'omai-engine/dists'
import { betaincinv } from 'omai-engine/numerics/special'
import { linspace, toFlat } from 'omai-engine/tensor'

const THETA = toFlat(linspace(0.005, 0.995, 100))
const P_GRID_T = linspace(0.0025, 0.9975, 200)
const P_GRID = toFlat(P_GRID_T)
const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v))

/** α and β of the response distribution Beta(α, β) at ability θ. */
const shape = (t: number, d: number, a: number) => ({
  al: Math.pow(t / d, a),
  be: Math.pow((1 - t) / (1 - d), a),
})

function shapeName(a: number): string {
  if (Math.abs(a) < 0.025) return 'flat: responses ignore ability'
  const dir = a > 0 ? 'increasing' : 'decreasing'
  const m = Math.abs(a)
  if (Math.abs(m - 1) < 0.025) return `${dir}, no inflection`
  return m > 1 ? `${dir} sigmoid` : `${dir} anti-sigmoid`
}

export function BetaIccExplorer() {
  const t = useTokens()
  const { values: state, set } = useParams({ delta: 0.5, a: 2, theta0: 0.7 })

  const curves = useMemo(() => {
    const shapes = THETA.map((th) => shape(th, state.delta, state.a))
    const als = shapes.map((s) => s.al)
    const bes = shapes.map((s) => s.be)
    const mean = shapes.map(({ al, be }) => al / (al + be))
    // The 10% and 90% quantiles of Beta(α, β) at every θ, by the inverse regularised incomplete beta function.
    const q10 = toFlat(betaincinv(als, bes, 0.1))
    const q90 = toFlat(betaincinv(als, bes, 0.9))
    return { mean, q10, q90 }
  }, [state.delta, state.a])

  const { al, be } = shape(state.theta0, state.delta, state.a)
  const density = useMemo(() => toFlat(beta(al, be).prob(P_GRID_T)), [al, be])
  const yTop = Math.min(8, Math.max(...density) * 1.05)

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'mean response (ICC)', x: THETA, y: curves.mean, colour: t.fg, width: 2 },
            { name: '10% quantile', x: THETA, y: curves.q10, colour: t.tab0, dash: 'dashed' },
            { name: '90% quantile', x: THETA, y: curves.q90, colour: t.tab0, dash: 'dashed' },
          ]),
        ],
        { figure: fig, x: { label: 'ability θ', limits: [0, 1] }, y: { label: 'response p', limits: [0, 1] } },
      ),
    [curves, t],
  )

  const build2 = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: `response density at θ = ${formatNumber(state.theta0)}`,
              x: P_GRID,
              y: density,
              colour: t.tab1,
              area: true,
            },
          ]),
        ],
        { figure: fig, x: { label: 'response p', limits: [0, 1] }, y: { label: 'density', limits: [0, yTop] } },
      ),
    [density, state.theta0, yTop, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="β³ item characteristic curves and response distributions"
      caption="The top chart shows the mean response of one item against ability (solid) and the 10% and 90% quantiles of the Beta response distribution (dashed). Drag the line marked δ to move the difficulty and the line marked θ to pick an ability; the bottom chart shows the response density at that ability. Discrimination above 1 gives a sigmoid, between 0 and 1 an anti-sigmoid that is steep near θ = 0 and θ = 1, and a negative value reverses the curve. At θ = δ the response is uniform on (0, 1) whatever the discrimination."
      controls={
        <>
          <NumberField
            label="difficulty δ"
            value={state.delta}
            onChange={(v) => set({ delta: v })}
            min={0.05}
            max={0.95}
            step={0.01}
          />
          <NumberField
            label="discrimination a"
            value={state.a}
            onChange={(v) => set({ a: v })}
            min={-3}
            max={4}
            step={0.05}
          />
          <NumberField
            label="ability θ"
            value={state.theta0}
            onChange={(v) => set({ theta0: v })}
            min={0.02}
            max={0.98}
            step={0.01}
          />
        </>
      }
      readouts={[
        { label: 'shape:', value: shapeName(state.a) },
        { label: 'α', value: formatNumber(al) },
        { label: 'β', value: formatNumber(be) },
        { label: 'mean response', value: formatNumber(al / (al + be)) },
        { label: 'slope at θ = δ', value: formatNumber(state.a / (4 * state.delta * (1 - state.delta))) },
      ]}
    >
      <div className="space-y-2">
        <ResponsiveChart
          aspect={720 / 280}
          build={build}
          overlay={
            <>
              <DraggableLine
                axis="x"
                value={state.delta}
                label="δ"
                min={0.05}
                max={0.95}
                step={0.01}
                onChange={(x) => set({ delta: Math.round(clamp(x, 0.05, 0.95) * 100) / 100 })}
              />
              <DraggableLine
                axis="x"
                value={state.theta0}
                label="θ"
                min={0.02}
                max={0.98}
                step={0.01}
                onChange={(x) => set({ theta0: Math.round(clamp(x, 0.02, 0.98) * 100) / 100 })}
              />
            </>
          }
        />
        <ResponsiveChart aspect={720 / 200} build={build2} />
      </div>
    </FigureFrame>
  )
}
