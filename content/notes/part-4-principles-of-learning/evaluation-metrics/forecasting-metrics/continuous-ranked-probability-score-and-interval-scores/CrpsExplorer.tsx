import { useCallback, useMemo } from 'react'
import { normal } from 'omai-engine/dists'
import { crpsNormal, logScore } from 'omai-engine/metrics'
import { ndtr } from 'omai-engine/numerics/special'
import { linspace, toFlat } from 'omai-engine/tensor'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const Z = toFlat(linspace(-4, 4, 401))
const SIGMAS = toFlat(linspace(0.1, 3, 146))

/** CRPS of N(0, σ²) at observation y, in closed form. */
const crpsGaussian = (sigma: number, y: number) => crpsNormal([y], [0], [sigma]).estimate.value
/** Log score −log p(y) of N(0, σ²). */
const logScoreOf = (sigma: number, y: number) => logScore(normal(0, sigma), [y]).estimate.value

/**
 * Left: the predictive cdf F and the observation's step function; the CRPS is the area of their squared gap. Right: CRPS
 * and log score against the forecast's spread for the current observation.
 */
export function CrpsExplorer() {
  const tk = useTokens()
  const { values, set } = useParams({ sigma: 1, obs: 0.8 })
  const s = values.sigma
  const y = values.obs

  const left = useMemo(() => {
    const cdf = toFlat(ndtr(Z.map((z) => z / s)))
    return { cdf, gap: Z.map((z, i) => (cdf[i] - (z >= y ? 1 : 0)) ** 2) }
  }, [s, y])

  const right = useMemo(
    () => ({ crps: SIGMAS.map((v) => crpsGaussian(v, y)), log: SIGMAS.map((v) => logScoreOf(v, y)) }),
    [y],
  )

  const buildLeft = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'squared gap (area = CRPS)', x: Z, y: left.gap, colour: tk.tab2, width: 2, area: true },
            { name: 'forecast cdf $F(z)$', x: Z, y: left.cdf, colour: tk.tab0, width: 2 },
            { name: 'observation step', x: [-4, y, y, 4], y: [0, 0, 1, 1], colour: tk.tab1, width: 2, dash: 'dashed' },
          ]),
        ],
        { figure: fig, x: { label: '$z$', limits: [-4, 4] }, y: { label: 'probability', limits: [0, 1.05] } },
      ),
    [left, y, tk],
  )

  const buildRight = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'CRPS', x: SIGMAS, y: right.crps, colour: tk.tab0, width: 2 },
            { name: 'log score', x: SIGMAS, y: right.log, colour: tk.tab1, width: 2 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'forecast spread σ', limits: [0.1, 3] },
          y: { label: 'score (lower is better)', limits: [0, 6] },
        },
      ),
    [right, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The continuous ranked probability score"
      caption="The forecast is a normal distribution centred at 0. Left: its cdf (blue), and the dashed step function that jumps at the observed value; the CRPS is the green area under their squared difference. Drag the observation line. Right: both scores as the forecast's spread changes, for the current observation; drag the spread line. The log score punishes a forecast too narrow for the observation far more sharply; the CRPS changes gently and stays in the units of the data."
      controls={
        <>
          <NumberField
            label="forecast spread $\sigma$"
            value={s}
            onChange={(v) => set({ sigma: v })}
            min={0.1}
            max={3}
            step={0.05}
          />
          <NumberField
            label="observation $y$"
            value={y}
            onChange={(v) => set({ obs: v })}
            min={-3.5}
            max={3.5}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: 'CRPS', value: formatNumber(crpsGaussian(s, y)) },
        { label: 'log score', value: formatNumber(logScoreOf(s, y)) },
        { label: 'absolute error of the mean', value: formatNumber(Math.abs(y)) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 300}
          narrowAspect={350 / 300}
          build={buildLeft}
          overlay={
            <DraggableLine
              colour={tk.tab3}
              axis="x"
              value={y}
              onChange={(x) => set({ obs: Math.min(3.5, Math.max(-3.5, x)) })}
              min={-3.5}
              max={3.5}
              keyStep={0.05}
              label="observation"
            />
          }
        />
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 300}
          narrowAspect={350 / 300}
          build={buildRight}
          overlay={
            <DraggableLine
              colour={tk.tab3}
              axis="x"
              value={s}
              onChange={(x) => set({ sigma: Math.min(3, Math.max(0.1, x)) })}
              min={0.1}
              max={3}
              keyStep={0.05}
              label="forecast spread"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
