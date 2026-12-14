import { useCallback, useMemo } from 'react'
import { cartesian, lines, columns } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { Generator, keyFromPath } from 'omai-engine/random'
import { ndtr, ndtri, normalPdf } from 'omai-engine/numerics/special'
import { item } from 'omai-engine/tensor'
import { zeroRange } from '../../_shared/figure-helpers'

type Alpha = '0.01' | '0.05' | '0.1'

const EXPERIMENTS = 4000
/** Bins per critical distance z·s, so the significance threshold falls on a bin edge and no bin is split. */
const BINS_PER_CRIT = 5
const ALPHAS: { value: Alpha; label: string }[] = [
  { value: '0.01', label: '0.01' },
  { value: '0.05', label: '0.05' },
  { value: '0.1', label: '0.10' },
]

/** Exact power, type S rate and exaggeration ratio for an estimate θ̂ ~ N(θ, s²) tested two-sided at level α. */
function retrodesign(theta: number, s: number, alpha: number) {
  const z = item(ndtri(1 - alpha / 2))
  const d = theta / s
  const high = 1 - item(ndtr(z - d))
  const low = item(ndtr(-z - d))
  const power = high + low
  // E[|θ̂|; significant] = E[θ̂; θ̂ > zs] − E[θ̂; θ̂ < −zs], each a truncated-normal partial mean.
  const partial = s * (d * high + item(normalPdf(z - d))) + s * (-d * low + item(normalPdf(z + d)))
  return { z, power, typeS: low / power, exaggeration: partial / power / theta }
}

/**
 * Many replications of one underpowered A/B test. Estimates that reach significance are the ones in the tails, so on
 * average they overstate the true effect, and some have the wrong sign.
 */
export function WinnersCurse() {
  const t = useTokens()
  const { values, set } = useParams({ effect: 0.1, n: 200, alpha: '0.05' as Alpha, seed: 1 })
  const { effect, n, alpha, seed } = values

  const s = Math.sqrt(2 / n)
  const exact = retrodesign(effect, s, Number(alpha))

  // One standard-normal draw per replication, rescaled on every change, so moving a slider moves the same experiments.
  const draws = useMemo(() => {
    const g = new Generator(keyFromPath(0, seed))
    return Array.from({ length: EXPERIMENTS }, () => item(g.normal([])))
  }, [seed])

  const r = useMemo(() => {
    const estimates = draws.map((e) => effect + s * e)
    const crit = exact.z * s
    const significant = estimates.filter((v) => Math.abs(v) >= crit)
    const width = crit / BINS_PER_CRIT
    const counts = new Map<number, number>()
    for (const v of estimates) {
      const bin = Math.floor(v / width)
      counts.set(bin, (counts.get(bin) ?? 0) + 1)
    }
    const bins = [...counts.keys()].sort((a, b) => a - b)
    const centre = (b: number) => (b + 0.5) * width
    const isSig = (b: number) => Math.abs(centre(b)) >= crit
    const density = (b: number) => (counts.get(b) ?? 0) / (EXPERIMENTS * width)
    const sigMean = significant.length ? significant.reduce((a, v) => a + Math.abs(v), 0) / significant.length : NaN
    const quiet = bins.filter((b) => !isSig(b))
    const loud = bins.filter(isSig)
    return {
      width,
      quiet: { x: quiet.map(centre), y: quiet.map(density) },
      loud: { x: loud.map(centre), y: loud.map(density) },
      top: Math.max(...bins.map(density)),
      power: significant.length / EXPERIMENTS,
      typeS: significant.length ? significant.filter((v) => v < 0).length / significant.length : NaN,
      exaggeration: sigMean / effect,
      sigMean,
    }
  }, [draws, effect, s, exact.z])

  const xRange = useHeldRange(
    fitRange(
      [...r.quiet.x, ...r.loud.x].flatMap((c) => [c - r.width / 2, c + r.width / 2]),
      [0, 1],
      0.04,
    ),
  )
  const yRange = useHeldRange(zeroRange([r.top * 1.05]))
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          columns([
            {
              x: r.quiet.x,
              height: r.quiet.y,
              width: r.width,
              name: 'not significant',
              colour: t.muted,
              opacity: 0.75,
            },
          ]),
          columns([
            { x: r.loud.x, height: r.loud.y, width: r.width, name: 'significant', colour: t.tab1, opacity: 0.75 },
          ]),
          ...(Number.isFinite(r.sigMean)
            ? [
                lines([
                  {
                    name: 'mean |estimate| when significant',
                    x: [r.sigMean, r.sigMean],
                    y: [0, r.top * 1.05],
                    colour: t.tab2,
                    dash: 'dashed',
                    width: 2,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          x: { label: 'estimated effect $\\hat{\\theta}$', limits: xRange },
          y: { label: 'density', limits: yRange },
        },
      ),
    [r, xRange, yRange, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Significant estimates overstate the effect"
      caption="4,000 replications of the same A/B test with $n$ users per arm. Each bar counts estimates of the difference in means (in units of the outcome's standard deviation). Only the orange tails reach significance. When power is low, those tails sit far from the true effect: the average significant estimate is several times too large, and some point the wrong way. Drag the true effect or raise $n$ to watch the exaggeration shrink towards 1."
      controls={
        <>
          <NumberField
            label="true effect $\theta$"
            value={effect}
            onChange={(v) => set({ effect: v })}
            min={0.02}
            max={0.4}
            step={0.01}
          />
          <NumberField
            label="users per arm $n$"
            value={n}
            onChange={(v) => set({ n: v })}
            min={20}
            max={2000}
            step={10}
            integer
          />
          <Choice label="$\alpha$" value={alpha} options={ALPHAS} onChange={(v) => set({ alpha: v })} />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={20} step={1} integer />
        </>
      }
      readouts={[
        { label: 'standard error $s$', value: formatNumber(s) },
        { label: 'power', value: `${formatNumber(exact.power)} (sim ${formatNumber(r.power)})` },
        { label: 'type S rate', value: `${formatNumber(exact.typeS)} (sim ${formatNumber(r.typeS)})` },
        {
          label: 'exaggeration ratio',
          value: `${formatNumber(exact.exaggeration)} (sim ${formatNumber(r.exaggeration)})`,
        },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 340}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab0}
            axis="x"
            value={effect}
            onChange={(v) => set({ effect: Math.min(0.4, Math.max(0.02, Math.round(v * 100) / 100)) })}
            min={0.02}
            max={0.4}
            step={0.01}
            label="true effect"
          />
        }
      />
    </FigureFrame>
  )
}
