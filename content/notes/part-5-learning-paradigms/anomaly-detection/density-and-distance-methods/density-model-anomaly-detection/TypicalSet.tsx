import { useCallback, useMemo } from 'react'
import { cartesian, histogram, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { chi2 } from 'omai-engine/dists'
import { linspace, toFlat } from 'omai-engine/tensor'
import { typicalSetStudy } from '../_shared/densityModel'

const DRAWS = 1000

/**
 * The negative log density of draws from a standard Gaussian in d dimensions, against that of the mode. The curve is
 * the exact density of the score, d/2 log 2π + q/2 with q chi-square with d degrees of freedom.
 */
export function TypicalSet() {
  const t = useTokens()
  const { values, set } = useParams({ d: 100 })
  const { d } = values

  const study = useMemo(() => typicalSetStudy(d, DRAWS), [d])
  const lo = study.modeScore - 0.5 * study.sd
  const hi = study.mean + 4 * study.sd
  const curve = useMemo(() => {
    const x = toFlat(linspace(study.modeScore + 1e-3 * study.sd, hi, 200))
    const q = Array.from(x, (v) => 2 * (v - study.modeScore))
    const pdf = toFlat(chi2(d).prob(q))
    return { x: Array.from(x), y: Array.from(pdf, (p) => 2 * p) }
  }, [d, study, hi])
  const top = Math.max(...curve.y.filter(Number.isFinite).slice(5)) * 1.3
  const nearest = Math.min(...study.scores)

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(study.scores, {
            bins: Array.from(toFlat(linspace(lo, hi, 41))),
            density: true,
            name: `${DRAWS} draws`,
            colour: t.tab0,
            opacity: 0.6,
          }),
          lines([
            {
              name: 'exact density of the score',
              x: curve.x,
              y: curve.y.map((v) => Math.min(v, top)),
              colour: t.fg,
              width: 1.5,
            },
            {
              name: 'score of the mode',
              x: [study.modeScore, study.modeScore],
              y: [0, top],
              colour: t.tab1,
              width: 2.5,
            },
            {
              name: 'mean score',
              x: [study.mean, study.mean],
              y: [0, top],
              colour: t.fg,
              width: 1.5,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: '−log p(x)', limits: [lo, hi] },
          y: { label: 'density', limits: [0, top] },
        },
      ),
    [study, curve, lo, hi, top, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The most likely point is not typical"
      caption={`${DRAWS} draws from a standard Gaussian in $d$ dimensions, scored by their negative log density under the true model (blue bars), with the exact density of that score (ink curve). The orange line is the score of the mode, the origin, which has the highest density of any point. The ink dashed line is the mean score, $\\frac{d}{2} \\log 2\\pi e$. The gap between them is $d/2$, which is $\\sqrt{d/2}$ standard deviations of the score: 7.1 at $d = 100$. No draw comes near the mode once $d$ is more than a few.`}
      controls={
        <NumberField
          label="dimension d"
          value={d}
          onChange={(v) => set({ d: v })}
          min={1}
          max={1000}
          step={1}
          integer
          ladder={[1, 2, 10, 100, 1000]}
        />
      }
      readouts={[
        { label: 'score of the mode', value: formatNumber(study.modeScore) },
        { label: 'mean and sd of the score', value: `${formatNumber(study.mean)} ± ${formatNumber(study.sd)}` },
        { label: 'gap in standard deviations', value: formatNumber((study.mean - study.modeScore) / study.sd) },
        { label: 'lowest score among the draws', value: formatNumber(nearest) },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} build={build} />
    </FigureFrame>
  )
}
