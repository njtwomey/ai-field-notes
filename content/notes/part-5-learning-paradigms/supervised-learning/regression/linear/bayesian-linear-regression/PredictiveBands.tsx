import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Button } from '@/components/ui/button'
import { bayesianLinearFit, designOf, maximiseEvidence, posteriorPredictive } from 'omai-engine/linear'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, linspace, toFlat } from 'omai-engine/tensor'

const MAX_POINTS = 25
/** Noise sd of the generated data; the true noise precision is 1/0.2² = 25. */
const NOISE = 0.2
/** Width of each Gaussian basis function. */
const WIDTH = 0.1
const GRID = toFlat(linspace(0, 1, 121))

/** A constant plus `m` Gaussian bumps with centres spread evenly over [0, 1]. */
function features(x: number, m: number): number[] {
  const centres = m === 1 ? [0.5] : toFlat(linspace(0, 1, m))
  return [1, ...centres.map((c) => Math.exp(-((x - c) ** 2) / (2 * WIDTH * WIDTH)))]
}

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v))

/**
 * The posterior predictive of a Gaussian-basis model fitted to noisy samples of sin(2πx): its mean, a band of two
 * predictive standard deviations, and the narrower band the noise alone would give. The button sets α and β to the
 * values that maximise the evidence.
 */
export function PredictiveBands() {
  const t = useTokens()
  const { values: state, set } = useParams({ n: 8, m: 9, logAlpha: 0, logBeta: 1, seed: 3 })
  const alpha = 10 ** state.logAlpha
  const beta = 10 ** state.logBeta

  const data = useMemo(() => {
    const g = new Generator(keyFromPath(0, state.seed))
    return Array.from({ length: MAX_POINTS }, () => {
      const x = item(g.uniform([]))
      return { x, y: Math.sin(2 * Math.PI * x) + NOISE * item(g.normal([])) }
    }).slice(0, state.n)
  }, [state.seed, state.n])

  const r = useMemo(() => {
    const design = designOf({ x: data.map((d) => features(d.x, state.m)), y: data.map((d) => d.y) }, 'PredictiveBands')
    const post = bayesianLinearFit(design, { alpha, beta })
    const predictive = posteriorPredictive(
      post,
      GRID.map((x) => features(x, state.m)),
      beta,
    )
    // γ = Σ λᵢ/(α + λᵢ) = M − α tr S_N, read off the posterior covariance.
    const gamma = post.mean.length - alpha * post.covariance.reduce((s, row, i) => s + row[i], 0)
    return {
      design,
      mean: predictive.mean,
      sd: predictive.variance.map(Math.sqrt),
      evidence: post.logEvidence,
      gamma,
    }
  }, [data, state.m, alpha, beta])

  const maximise = () => {
    const best = maximiseEvidence(r.design, { alpha, beta }, { maxIter: 500 })
    set({ logAlpha: Math.log10(best.alpha), logBeta: Math.log10(best.beta) })
  }

  const noise = 2 / Math.sqrt(beta)
  const build = useCallback(
    (fig: Figure) => {
      const muted = { colour: t.muted, width: 1, opacity: 0.7 }
      const band = { colour: t.tab0, dash: 'dashed' as const }
      return cartesian(
        [
          lines([
            {
              name: '$\\sin 2\\pi x$',
              x: GRID,
              y: GRID.map((x) => Math.sin(2 * Math.PI * x)),
              colour: t.tab2,
              dash: 'dashed',
            },
            { name: 'noise only ($\\pm 2/\\sqrt{\\beta}$)', x: GRID, y: r.mean.map((v) => v + noise), ...muted },
            { name: 'noise only ($\\pm 2/\\sqrt{\\beta}$)', x: GRID, y: r.mean.map((v) => v - noise), ...muted },
            { name: 'predictive $\\pm 2$ sd', x: GRID, y: r.mean.map((v, i) => v + 2 * r.sd[i]), ...band },
            { name: 'predictive $\\pm 2$ sd', x: GRID, y: r.mean.map((v, i) => v - 2 * r.sd[i]), ...band },
            { name: 'predictive mean', x: GRID, y: r.mean, colour: t.tab0 },
          ]),
          points([{ name: 'data', x: data.map((d) => d.x), y: data.map((d) => d.y), colour: t.tab1 }]),
        ],
        { figure: fig, x: { label: '$x$', limits: [0, 1] }, y: { label: '$y$', limits: [-2, 2] } },
      )
    },
    [r, noise, data, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The posterior predictive"
      caption="Noisy samples (orange) of $\sin 2\pi x$ (dashed green) fitted with a constant plus Gaussian bumps of width 0.1; the solid blue line is the predictive mean. The dashed blue band is two predictive standard deviations, noise plus parameter uncertainty; the grey band is the noise alone. Away from the data the parameter term dominates and the band widens. Few points and a weak prior (small $\alpha$) overfit; a strong prior flattens the fit. The Maximise evidence button lets the data choose $\alpha$ and $\beta$."
      controls={
        <>
          <NumberField
            label="points $N$"
            integer
            value={state.n}
            onChange={(v) => set({ n: v })}
            min={1}
            max={MAX_POINTS}
            step={1}
          />
          <NumberField
            label="bumps"
            integer
            value={state.m}
            onChange={(v) => set({ m: v })}
            min={1}
            max={12}
            step={1}
          />
          <NumberField
            label="prior precision $\alpha$"
            value={alpha}
            onChange={(v) => set({ logAlpha: clamp(Math.log10(v), -3, 3) })}
            min={10 ** -3}
            max={10 ** 3}
            log
          />
          <NumberField
            label="noise precision $\beta$"
            value={beta}
            onChange={(v) => set({ logBeta: clamp(Math.log10(v), -1, 3) })}
            min={10 ** -1}
            max={10 ** 3}
            log
          />
          <NumberField
            label="seed"
            integer
            value={state.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={20}
            step={1}
          />
          <Button variant="outline" size="sm" onClick={maximise}>
            Maximise evidence
          </Button>
        </>
      }
      readouts={[
        { label: 'ln p(y | α, β)', value: formatNumber(r.evidence) },
        { label: 'effective parameters γ', value: formatNumber(r.gamma) },
        { label: 'α, β', value: `${formatNumber(alpha)}, ${formatNumber(beta)}` },
      ]}
    >
      <ResponsiveChart aspect={720 / 380} narrowAspect={1.1} build={build} />
    </FigureFrame>
  )
}
