import { useCallback, useMemo } from 'react'
import { cartesian, histogram, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, Readouts, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { mean, pearson, skewness, std } from 'omai-engine/stats'
import { normalPdf } from 'omai-engine/numerics/special'
import { item } from 'omai-engine/tensor'
import { grid } from '../_shared/geometry'

const DENSITY_AXIS = { label: 'density', limits: { kind: 'auto', includeZero: true, pad: 0.05 } } as const

const REPEATS = 2000

/** Sample mean, standard deviation and skewness (omai-engine's stats, dividing by n). */
const moments = (v: number[]) => ({ mean: mean(v), sd: std(v), skew: skewness(v) })

/**
 * The sampling distribution of Pearson's r for bivariate normal data, before and after Fisher's transformation
 * z = artanh r. The histogram of r is skewed and its spread depends on ρ; the histogram of z is close to the normal
 * curve with mean artanh ρ and variance 1/(n − 3) whatever ρ is.
 */
export function FisherZ() {
  const { values, set } = useParams({ rho: 0.8, n: 20, seed: 1 })
  const { rho, n, seed } = values
  const tokens = useTokens()

  const sim = useMemo(() => {
    const s = new Generator(keyFromPath(0, seed))
    const c = Math.sqrt(1 - rho * rho)
    const r: number[] = []
    for (let k = 0; k < REPEATS; k++) {
      const xs: number[] = []
      const ys: number[] = []
      for (let i = 0; i < n; i++) {
        const u = item(s.normal([]))
        xs.push(u)
        ys.push(rho * u + c * item(s.normal([])))
      }
      r.push(Math.max(-0.999999, Math.min(0.999999, pearson(xs, ys).statistic)))
    }
    const z = r.map(Math.atanh)
    return { r, z, mr: moments(r), mz: moments(z) }
  }, [rho, n, seed])

  const centre = Math.atanh(rho)
  const se = 1 / Math.sqrt(n - 3)
  // Five standard errors either side of the centre: the z histogram fills the panel at every n.
  const span = 5 * se
  const curve = useMemo(() => {
    const zs = grid(centre - span, centre + span, 241)
    return { x: zs, y: zs.map((z) => item(normalPdf((z - centre) / se)) / se) }
  }, [centre, se, span])

  const buildR = useCallback(
    (fig: Figure) =>
      cartesian(
        [histogram(sim.r, { range: [-1, 1], bins: 60, density: true, name: 'sample r', colour: tokens.tab0 })],
        {
          figure: fig,
          title: 'r',
          x: { label: 'sample correlation r', limits: [-1, 1] },
          y: DENSITY_AXIS,
        },
      ),
    [sim, tokens],
  )
  const buildZ = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(sim.z, { bins: 50, density: true, name: 'artanh r', colour: tokens.tab1 }),
          lines([{ name: 'normal, sd 1/√(n − 3)', x: curve.x, y: curve.y, colour: tokens.fg }]),
        ],
        {
          figure: fig,
          title: 'z = artanh r',
          x: { label: 'z = artanh r', limits: [centre - span, centre + span] },
          y: DENSITY_AXIS,
        },
      ),
    [sim, curve, centre, span, tokens],
  )

  const groups = [
    {
      title: 'r',
      items: [
        { label: 'sd of r', value: formatNumber(sim.mr.sd) },
        { label: '(1 − ρ²)/√n', value: formatNumber((1 - rho * rho) / Math.sqrt(n)) },
        { label: 'skewness of r', value: formatNumber(sim.mr.skew) },
      ],
    },
    {
      title: 'z = artanh r',
      items: [
        { label: 'mean of z', value: formatNumber(sim.mz.mean) },
        { label: 'artanh ρ', value: formatNumber(centre) },
        { label: 'sd of z', value: formatNumber(sim.mz.sd) },
        { label: '1/√(n − 3)', value: formatNumber(se) },
        { label: 'skewness of z', value: formatNumber(sim.mz.skew) },
      ],
    },
  ]

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Fisher's z-transformation"
      caption="Each panel summarises 2,000 samples of $n$ pairs from a bivariate normal distribution with correlation $\rho$. Left: the sample correlations $r$ pile up against the bound at $\pm 1$ and are skewed away from it when $\rho$ is large, and their spread shrinks as $|\rho|$ grows. Right: the same samples after $z = \operatorname{artanh} r$. The histogram is nearly symmetric and matches the normal curve with mean $\operatorname{artanh} \rho$ and standard deviation $1/\sqrt{n - 3}$ for every $\rho$, which is what makes confidence intervals for a correlation simple."
      controls={
        <>
          <NumberField
            label="population correlation ρ"
            value={rho}
            onChange={(v) => set({ rho: v })}
            min={-0.95}
            max={0.95}
            step={0.05}
          />
          <NumberField
            label="sample size n"
            value={n}
            onChange={(v) => set({ n: v })}
            min={5}
            max={100}
            step={1}
            integer
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} step={1} integer />
        </>
      }
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={1.3} build={buildR} />
        <ResponsiveChart aspect={1.3} build={buildZ} />
      </div>
      <div className="mt-3 grid gap-3 sm:grid-cols-2">
        {groups.map((group) => (
          <div key={group.title}>
            <p className="mb-1 text-xs font-medium text-muted-foreground">{group.title}</p>
            <Readouts items={group.items} />
          </div>
        ))}
      </div>
    </FigureFrame>
  )
}
