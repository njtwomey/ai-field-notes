import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Select, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { keyFromPath } from 'omai-engine/random'
import { item, linspace, toFlat } from 'omai-engine/tensor'
import { expectedImprovement, multiPointExpectedImprovement } from 'omai-engine/tune'

/** The worked example: incumbent 0.20, candidate A ~ N(0.19, 0.02²), and a partner for it. */
const BEST = 0.2
const A = { mean: 0.19, sd: 0.02 }
const PARTNERS = {
  near: { mean: 0.19, sd: 0.02 },
  far: { mean: 0.2, sd: 0.03 },
} as const
type Partner = keyof typeof PARTNERS
const PARTNER_OPTIONS: { value: Partner; label: string }[] = [
  { value: 'near', label: 'A′ ~ N(0.19, 0.02²), a near-copy of A' },
  { value: 'far', label: 'B ~ N(0.20, 0.03²)' },
]
/** Correlations along the curve, and Monte Carlo draws per point of it and for the readout. */
const RHOS = toFlat(linspace(-0.9, 1, 39))
const CURVE_DRAWS = 20000
const READOUT_DRAWS = 400000

const covariance = (rho: number, s1: number, s2: number) => [
  [s1 * s1, rho * s1 * s2],
  [rho * s1 * s2, s2 * s2],
]

/** The value a while after it last changed, so a heavy estimate runs once a slider stops. */
function useSettled<T>(value: T, ms = 150): T {
  const [settled, setSettled] = useState(value)
  useEffect(() => {
    const id = setTimeout(() => setSettled(value), ms)
    return () => clearTimeout(id)
  }, [value, ms])
  return settled
}

/**
 * The multi-point expected improvement of a pair, by Monte Carlo, against the correlation of their outcomes, between
 * its bounds: the larger single-point EI below and the sum of the two above.
 */
export function MultiPointImprovement() {
  const t = useTokens()
  const { values, set } = useParams({ partner: 'near' as Partner, rho: 0.9 })
  const p = PARTNERS[values.partner]
  const eiA = item(expectedImprovement(A.mean, A.sd, BEST))
  const eiP = item(expectedImprovement(p.mean, p.sd, BEST))

  // Common random numbers along the curve, so it is smooth in ρ.
  const curve = useMemo(
    () =>
      RHOS.map(
        (rho) =>
          multiPointExpectedImprovement([A.mean, p.mean], covariance(rho, A.sd, p.sd), BEST, {
            samples: CURVE_DRAWS,
            key: keyFromPath(0, 'q-ei/curve'),
          }).value,
      ),
    [p],
  )
  const latest = useMemo(() => ({ partner: values.partner, rho: values.rho }), [values.partner, values.rho])
  const settled = useSettled(latest)
  const here = useMemo(() => {
    const q = PARTNERS[settled.partner]
    return multiPointExpectedImprovement([A.mean, q.mean], covariance(settled.rho, A.sd, q.sd), BEST, {
      samples: READOUT_DRAWS,
      key: keyFromPath(0, 'q-ei/readout'),
    })
  }, [settled])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'larger single EI',
              x: [-0.9, 1],
              y: [Math.max(eiA, eiP), Math.max(eiA, eiP)],
              colour: t.muted,
              width: 1,
              opacity: 0.7,
              dash: 'dashed',
            },
            {
              name: 'sum of the two EIs',
              x: [-0.9, 1],
              y: [eiA + eiP, eiA + eiP],
              colour: t.muted,
              width: 1,
              opacity: 0.7,
              dash: 'dashed',
            },
            { name: 'q-EI of the pair', x: RHOS, y: curve, colour: t.tab0, width: 2 },
          ]),
          points([{ name: 'at ρ', x: [settled.rho], y: [here.value], colour: t.fg, size: 10 }]),
        ],
        {
          figure: fig,
          x: { label: 'correlation ρ', limits: [-0.9, 1] },
          y: { label: 'expected improvement', limits: [0, 0.03] },
        },
      ),
    [eiA, eiP, curve, settled, here, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A second point is worth more the less it is predictable from the first"
      caption="The multi-point expected improvement of A with a partner, estimated from joint draws of their two outcomes, against the correlation ρ of those outcomes. The incumbent is 0.20 and A ~ N(0.19, 0.02²). The dashed lines are the bounds: the larger of the two single-point EIs below, their sum above. For the near-copy A′ the pair is worth A's EI alone at ρ = 1, 0.0164 at ρ = 0.9 and 0.0220 at ρ = 0. For B, uncorrelated with A, it is 0.0214. Negative correlation, which a Gaussian process never gives two nearby points, would push the pair towards the upper bound."
      controls={
        <>
          <Select
            label="paired with A"
            value={values.partner}
            options={PARTNER_OPTIONS}
            onChange={(v) => set({ partner: v })}
          />
          <NumberField
            label="correlation ρ of the two outcomes"
            value={values.rho}
            onChange={(v) => set({ rho: v })}
            min={-0.9}
            max={1}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: 'EI of A alone', value: formatNumber(eiA) },
        { label: 'EI of the partner alone', value: formatNumber(eiP) },
        { label: 'q-EI of the pair', value: formatNumber(here.value) },
        { label: 'its standard error', value: formatNumber(here.se) },
        { label: 'bounds', value: `${formatNumber(Math.max(eiA, eiP))} to ${formatNumber(eiA + eiP)}` },
      ]}
    >
      <div style={{ opacity: settled === latest ? 1 : 0.7 }}>
        <ResponsiveChart aspect={720 / 340} narrowAspect={1.3} build={build} />
      </div>
    </FigureFrame>
  )
}
