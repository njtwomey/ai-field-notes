import { useCallback, useMemo } from 'react'
import { cartesian, density, histogram } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Toggle, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { normal } from 'omai-engine/dists'
import { powerTransformer, standardScaler } from 'omai-engine/learn/preprocessing'
import { Generator, keyFromPath } from 'omai-engine/random'
import { boxcox, skewness, yeojohnson } from 'omai-engine/stats'
import { exp, toFlat } from 'omai-engine/tensor'

const N = 400
const PANEL = 240
const Z = new Generator(keyFromPath(0, 'power-transforms/data')).normal([N]).data
const STANDARD_NORMAL = normal(0, 1)

type Method = 'box-cox' | 'yeo-johnson'
const METHODS: { value: Method; label: string }[] = [
  { value: 'box-cox', label: 'Box–Cox' },
  { value: 'yeo-johnson', label: 'Yeo–Johnson' },
]

const column = (v: ArrayLike<number>) => Array.from(v, (u) => [u])

/** A skewed sample before and after a power transform, with λ by maximum likelihood or by hand. */
export function PowerTransformFit() {
  const { values, set } = useParams({
    sigma: 0.8,
    shift: 0,
    method: 'box-cox' as Method,
    fitted: true as boolean,
    lambda: 1,
  })
  const { sigma, shift, method, fitted, lambda } = values
  const view = useMemo(() => {
    // Log-normal draws exp(0.5 + σZ), moved by `shift`: σ sets the skew, a negative shift makes some values negative.
    const x = toFlat(exp(Float64Array.from(Z, (z) => 0.5 + sigma * z))).map((v) => v + shift)
    const positive = Math.min(...x) > 0
    if (method === 'box-cox' && !positive) return { x, z: [] as number[], positive, mle: NaN, used: NaN }
    const model = powerTransformer({ method }).fit({ x: column(x) })
    const mle = model.params.lambdas[0]
    const used = fitted ? mle : lambda
    // Either the fitted transform (which standardises), or the chosen λ followed by standardisation.
    const byHand = () => {
      const raw = column(toFlat((method === 'box-cox' ? boxcox : yeojohnson)(x, { lambda: used }).transformed))
      return toFlat(standardScaler().fit({ x: raw }).transform(raw))
    }
    const z = fitted ? toFlat(model.transform(column(x))) : byHand()
    return { x, z, positive, mle, used }
  }, [sigma, shift, method, fitted, lambda])
  const blocked = method === 'box-cox' && !view.positive
  const t = useTokens()
  const buildData = useCallback(
    (fig: Figure) =>
      cartesian([histogram(view.x, { name: '$x$', bins: 30, density: true, colour: t.tab0, opacity: 0.45 })], {
        figure: fig,
        title: 'data',
        x: { label: '$x$' },
        y: { label: 'density' },
      }),
    [view, t],
  )
  const buildAfter = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(view.z.length > 0
            ? [histogram(view.z, { name: 'transformed', bins: 30, density: true, colour: t.tab1, opacity: 0.45 })]
            : []),
          density(STANDARD_NORMAL, {
            name: 'standard normal',
            range: [-4, 4],
            n: 400,
            colour: t.muted,
            dash: 'dashed',
          }),
        ],
        {
          figure: fig,
          title: 'after the transform',
          x: { label: 'transformed and standardised', limits: [-4, 4] },
          y: { label: 'density', limits: [0, 0.7] },
        },
      ),
    [view, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A power transform removes skew"
      caption="Left: 400 draws of $\exp(0.5 + \sigma Z)$ plus a shift, with $Z$ standard normal; $\sigma$ sets the skew (blue). Right: the same values after the power transform, standardised (orange), against a standard normal density (grey, dashed). With $\lambda$ by maximum likelihood, Box–Cox picks $\lambda$ close to 0, the logarithm, because log-normal data are normal after a log. Set $\lambda$ by hand to see 1 leave the skew in place and values below the fitted $\lambda$ over-correct it into a left skew. A negative shift makes some values negative, which Box–Cox cannot take; Yeo–Johnson still applies."
      controls={
        <>
          <NumberField
            label="skew $\sigma$"
            value={sigma}
            onChange={(v) => set({ sigma: v })}
            min={0.1}
            max={1.5}
            step={0.05}
          />
          <NumberField label="shift" value={shift} onChange={(v) => set({ shift: v })} min={-3} max={3} step={0.1} />
          <Choice label="transform" value={method} options={METHODS} onChange={(v) => set({ method: v })} />
          <Toggle label="$\lambda$ by maximum likelihood" value={fitted} onChange={(v) => set({ fitted: v })} />
          <NumberField
            label="$\lambda$ by hand"
            value={lambda}
            onChange={(v) => set({ lambda: v })}
            min={-1}
            max={2}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: '$\\lambda$ by maximum likelihood', value: blocked ? '–' : formatNumber(view.mle) },
        { label: '$\\lambda$ used', value: blocked ? '–' : formatNumber(view.used) },
        { label: 'skewness before', value: formatNumber(skewness(view.x)) },
        { label: 'skewness after', value: blocked ? 'Box–Cox needs positive values' : formatNumber(skewness(view.z)) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / PANEL} narrowAspect={350 / PANEL} build={buildData} />
        <ResponsiveChart className="min-w-0" aspect={720 / PANEL} narrowAspect={350 / PANEL} build={buildAfter} />
      </div>
    </FigureFrame>
  )
}
