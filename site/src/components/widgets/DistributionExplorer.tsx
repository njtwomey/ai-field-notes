import { useCallback, useMemo } from 'react'
import type { Distribution } from 'omai-engine/dists'
import { item, toFlat } from 'omai-engine/tensor'
import { cartesian, density, histogram, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { Choice, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { distributionSpec, type Params } from './distribution-specs'

type View = 'density' | 'cdf'

/** Points along the x range of a continuous distribution. */
const N = 300
/** Half the width of a pmf bar, in data units (bars of width 0.6 at each integer). */
const HALF_BAR = 0.3

const isDiscrete = (law: Distribution) => law.support.kind === 'integerInterval' || law.support.kind === 'boolean'

/**
 * The standard figure for a `distribution` note: sliders for every parameter, the pmf or pdf (or the cdf), a dashed
 * line at the mean, and the moments. Discrete distributions draw as bars at the integers; continuous ones as curves.
 */
export function DistributionExplorer({ id, caption }: { id: string; caption?: string }) {
  const spec = distributionSpec(id)
  const defaults = useMemo<Params>(() => Object.fromEntries(spec.params.map((p) => [p.key, p.value])), [spec])
  const discrete = useMemo(() => isDiscrete(spec.law(defaults)), [spec, defaults])
  const densityLabel = discrete ? 'pmf' : 'pdf'

  // The parameters are built from the spec, so they get their own record; the view is a separate knob.
  const { values, set } = useParams<Params>(defaults)
  const { values: shown, set: setShown } = useParams({ view: 'density' as View })
  const cdfView = shown.view === 'cdf'
  const tokens = useTokens()

  const { law, lo, hi, cdf, mass, top } = useMemo(() => {
    const law = spec.law(values)
    const [lo, hi] = spec.range(values)
    if (discrete) {
      const ks = Array.from({ length: hi - lo + 1 }, (_, i) => lo + i)
      const pk = toFlat(law.prob(ks))
      const ck = toFlat(law.cdf(ks))
      // A step function: flat between integers, jumping at each k.
      return {
        law,
        lo,
        hi,
        cdf: { x: ks.flatMap((k) => [k, k + 1]), y: ck.flatMap((c) => [c, c]) },
        mass: { ks, pk },
        top: cdfView ? 1 : Math.max(...pk),
      }
    }
    const xs = Array.from({ length: N }, (_, i) => lo + ((hi - lo) * i) / (N - 1))
    const top = cdfView ? 1 : Math.max(...toFlat(law.prob(xs)).filter(Number.isFinite))
    return { law, lo, hi, cdf: { x: xs, y: toFlat(law.cdf(xs)) }, mass: undefined, top }
  }, [spec, values, discrete, cdfView])

  const mean = item(law.mean())
  const variance = item(law.variance())
  const moment = (v: number) => (Number.isFinite(v) ? formatNumber(v) : v === Infinity ? '∞' : 'undefined')

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          cdfView
            ? lines([{ name: 'cdf', x: cdf.x, y: cdf.y, colour: tokens.tab0 }])
            : mass
              ? // Bars of width 0.6 at each integer: the pmf as weights in bins [k − 0.3, k + 0.3], empty bins between.
                histogram(mass.ks, {
                  bins: mass.ks.flatMap((k) => [k - HALF_BAR, k + HALF_BAR]),
                  weights: mass.pk,
                  name: densityLabel,
                  colour: tokens.tab0,
                })
              : density(law, { range: [lo, hi], n: N, name: densityLabel, colour: tokens.tab0 }),
          ...(Number.isFinite(mean)
            ? [lines([{ name: 'mean', x: [mean, mean], y: [0, top], dash: 'dashed', colour: tokens.tab1 }])]
            : []),
        ],
        {
          figure: fig,
          x: { label: discrete ? 'k' : 'x', limits: discrete ? [lo - 0.5, hi + 0.5] : [lo, hi] },
          y: {
            label: cdfView ? (discrete ? 'P(X ≤ k)' : 'P(X ≤ x)') : discrete ? 'P(X = k)' : 'density',
            ...(cdfView ? { limits: [0, 1] as [number, number] } : {}),
          },
        },
      ),
    [cdfView, cdf, mass, law, lo, hi, mean, top, discrete, densityLabel, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title={`${spec.name} distribution`}
      caption={
        caption ?? `Move the parameters to see how the ${densityLabel} and cdf change. The dashed line is the mean.`
      }
      controls={
        <>
          {spec.params.map((p) => (
            <NumberField
              key={p.key}
              label={p.label}
              value={values[p.key]}
              onChange={(v) => set({ [p.key]: v })}
              min={p.min}
              max={p.max}
              step={p.step}
              integer={Number.isInteger(p.step) && Number.isInteger(p.min)}
            />
          ))}
          <Choice
            label="show"
            value={shown.view}
            onChange={(v) => setShown({ view: v })}
            options={[
              { value: 'density' as View, label: densityLabel },
              { value: 'cdf' as View, label: 'cdf' },
            ]}
          />
        </>
      }
      readouts={[
        { label: 'mean', value: moment(mean) },
        { label: 'variance', value: moment(variance) },
        { label: 'standard deviation', value: moment(Math.sqrt(variance)) },
      ]}
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
