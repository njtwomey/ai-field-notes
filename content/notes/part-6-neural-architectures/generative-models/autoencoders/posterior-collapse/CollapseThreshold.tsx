import { useCallback, useMemo } from 'react'
import { bars, cartesian } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  Choice,
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linearCollapse } from '../_shared/linear-collapse'

const VARIANCES = [4, 1, 0.25, 0.04]
const DIMS = VARIANCES.map((_, j) => `z${j + 1}`)
type Objective = 'elbo' | 'free-bits'
const OBJECTIVES: { value: Objective; label: string }[] = [
  { value: 'elbo', label: 'ELBO' },
  { value: 'free-bits', label: 'free bits' },
]

/**
 * The optimum of a linear VAE on data with principal variances 4, 1, 0.25 and 0.04, dimension by dimension: the error
 * left along each principal axis, and the nats each latent dimension carries. A dimension collapses when its variance is
 * below the level βσ².
 */
export function CollapseThreshold() {
  const t = useTokens()
  const { values, set } = useParams({ noiseVariance: 0.5, beta: 1, objective: 'elbo' as Objective, freeBits: 0.25 })
  const { noiseVariance, beta, objective, freeBits } = values
  const tau = objective === 'free-bits' ? freeBits : 0
  const result = useMemo(
    () => linearCollapse(VARIANCES, { noiseVariance, beta, freeBits: tau }),
    [noiseVariance, beta, tau],
  )

  const buildErrors = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          bars(DIMS, [
            { name: 'variance λ along the axis', values: VARIANCES, colour: t.muted },
            { name: 'squared error left, λ e^(−2 KL)', values: result.errors, colour: t.tab1 },
          ]),
        ],
        {
          figure: fig,
          title: 'principal axis of the data',
          x: { label: 'latent dimension' },
          y: { label: 'variance or error', limits: [0, 4.2] },
        },
      ),
    [result, t],
  )
  const buildRates = useCallback(
    (fig: Figure) =>
      cartesian([bars(DIMS, [{ name: 'KL of the dimension (nats)', values: result.rates, colour: t.tab0 }])], {
        figure: fig,
        title: 'information carried',
        x: { label: 'latent dimension' },
        y: { label: 'KL (nats)', limits: [0, 3] },
      }),
    [result, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Which latent dimensions collapse"
      caption="A linear VAE with four latent dimensions, a decoder with fixed noise variance σ² and KL weight β, fitted to data whose principal variances are 4, 1, 0.25 and 0.04 (grey bars). At the optimum each latent dimension codes one principal axis, carries KL_j = ½ log(λ_j / βσ²) nats when λ_j exceeds the level βσ², and nothing otherwise; the error left along an active axis is exactly βσ² (orange bars). Drag the horizontal line on the left to move the level: dimensions whose grey bar lies below it collapse to the prior. Free bits give every dimension at least τ nats whatever its variance; drag the line on the right to change τ."
      controls={
        <>
          <NumberField
            label="decoder noise variance σ²"
            value={noiseVariance}
            onChange={(v) => set({ noiseVariance: Math.min(5, Math.max(0.01, v)) })}
            min={0.01}
            max={5}
            step={0.01}
            ladder={[0.1, 0.5, 2]}
          />
          <NumberField
            label="KL weight β"
            value={beta}
            onChange={(v) => set({ beta: Math.min(4, Math.max(0.05, v)) })}
            min={0.05}
            max={4}
            step={0.05}
            ladder={[0.25, 1, 2]}
          />
          <Choice label="objective" value={objective} options={OBJECTIVES} onChange={(v) => set({ objective: v })} />
          {objective === 'free-bits' ? (
            <NumberField
              label="free bits τ (nats)"
              value={freeBits}
              onChange={(v) => set({ freeBits: Math.min(2, Math.max(0, v)) })}
              min={0}
              max={2}
              step={0.05}
            />
          ) : null}
        </>
      }
      readouts={[
        { label: 'level βσ²', value: formatNumber(result.level, { digits: 3 }) },
        { label: 'active dimensions (plain optimum)', value: `${result.active} of ${VARIANCES.length}` },
        { label: 'KL, Σ_j KL_j (nats)', value: formatNumber(result.rate, { digits: 3 }) },
        { label: 'reconstruction term, Σ error / 2σ² (nats)', value: formatNumber(result.distortion, { digits: 3 }) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={1.2}
          build={buildErrors}
          overlay={
            <DraggableLine
              axis="y"
              value={result.level}
              onChange={(v) => set({ noiseVariance: Math.min(5, Math.max(0.01, v / beta)) })}
              min={0.01}
              max={4.2}
              step={0.01}
              label="level βσ²"
            />
          }
        />
        <ResponsiveChart
          className="min-w-0"
          aspect={1.2}
          build={buildRates}
          overlay={
            objective === 'free-bits' ? (
              <DraggableLine
                axis="y"
                value={freeBits}
                onChange={(v) => set({ freeBits: Math.min(2, Math.max(0, v)) })}
                min={0}
                max={2}
                step={0.01}
                label="free bits τ"
              />
            ) : undefined
          }
        />
      </div>
    </FigureFrame>
  )
}
