import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { cartesian, lines, points, referenceLines, columns } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  usePlayback,
  useTokens,
  useHeldRange,
} from 'omai-render/react'
import { fitRange } from 'omai-render/figure'
import { factorAnalysis, probabilisticPca } from 'omai-engine/decomposition'
import { latentFactorModel, latentFactors } from '../_shared/synthetic'

const ITERATIONS = 100
const D = 8
const FEATURES = Array.from({ length: D }, (_, i) => i + 1)
const WIDTH = 0.25
const FEATURE_AXIS = { label: 'feature index', limits: [0.4, D + 0.6] as [number, number], ticks: { interval: 1 } }

/** Bars of width 0.25 at the features, shifted for group k of three. */
const bars = (k: number, ys: readonly number[], name: string, colour: string) => {
  const xs = FEATURES.map((f) => f + (k - 1) * 0.27)
  return columns([{ x: xs, height: ys, width: WIDTH, name, colour, opacity: 1 }])
}

/** Σⱼ Wᵢⱼ² per feature, from loadings given one row per factor (components[j][i]). */
const communality = (components: readonly (readonly number[])[]) =>
  Array.from({ length: D }, (_, i) => components.reduce((s, w) => s + w[i] ** 2, 0))

export function FactorAnalysisExplorer() {
  const [n, setN] = useState(400)
  const [spread, setSpread] = useState(2.0)
  const [seed, setSeed] = useState(0)
  const tk = useTokens()

  const run = useMemo(() => {
    const x = { x: latentFactors(seed, { n, d: D, latent: 2, spread }) }
    const truth = latentFactorModel({ d: D, latent: 2, spread })
    // One factor-analysis session of ITERATIONS maximum-likelihood steps (tol −∞, so it never stops early), read at
    // every step: the noise variances, the loadings and the mean log-likelihood of the model at that step.
    const fa = factorAnalysis
      .with({ nComponents: 2, tol: -Infinity, maxIter: ITERATIONS })
      .session(x, { mode: 'eager', steps: ITERATIONS })
    const pp = probabilisticPca.with({ nComponents: 2 }).fit(x)

    return {
      steps: Array.from({ length: ITERATIONS + 1 }, (_, t) => {
        const m = fa.fittedAt(t)
        return { t, ll: m.score(x), noise: m.params.noiseVariance, communality: communality(m.params.components) }
      }),
      trueNoise: truth.noise,
      trueCommunality: communality([0, 1].map((j) => truth.loadings.map((row) => row[j]))),
      ppcaNoise: pp.params.noiseVariance[0],
      ppcaCommunality: communality(pp.params.components),
      ppcaLl: pp.score(x),
    }
  }, [n, spread, seed])

  // The walk-through opens on the last EM iteration, as before.
  const walk = usePlayback(run.steps.length, { fps: 60 })
  const { seek } = walk
  const opened = useRef(false)
  useEffect(() => {
    if (opened.current) return
    opened.current = true
    seek(ITERATIONS)
  }, [seek])
  const currentStep = Math.min(walk.frame, run.steps.length - 1)
  const now = run.steps[currentStep]

  const top = Math.max(...run.trueNoise, ...run.steps.flatMap((s) => s.noise), run.ppcaNoise) * 1.15
  const ctop =
    Math.max(...run.trueCommunality, ...run.ppcaCommunality, ...run.steps.flatMap((s) => s.communality)) * 1.15
  const llRange = useHeldRange(fitRange([...run.steps.map((s) => s.ll), run.ppcaLl]), `${spread}-${seed}-${n}`)

  const buildNoise = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          bars(0, run.trueNoise, 'true $\\psi_i$', tk.fg),
          bars(1, now.noise, 'factor analysis $\\psi_i$', tk.tab0),
          bars(
            2,
            FEATURES.map(() => run.ppcaNoise),
            'PPCA shared $\\sigma^2$',
            tk.tab1,
          ),
        ],
        {
          figure: fig,
          title: 'Feature-specific noise variance $\\psi_i$',
          x: FEATURE_AXIS,
          y: { label: 'noise variance $\\psi_i$', limits: [0, top] },
        },
      ),
    [run, now, top, tk],
  )
  const buildCommunality = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          bars(0, run.trueCommunality, 'true communality', tk.fg),
          bars(1, now.communality, 'factor analysis', tk.tab0),
          bars(2, run.ppcaCommunality, 'PPCA', tk.tab1),
        ],
        {
          figure: fig,
          title: 'Feature communality $\\sum_j W_{ij}^2$',
          x: FEATURE_AXIS,
          y: { label: 'communality $\\sum_j W_{ij}^2$', limits: [0, ctop] },
        },
      ),
    [run, now, ctop, tk],
  )
  const buildLl = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'factor analysis',
              x: run.steps.map((s) => s.t),
              y: run.steps.map((s) => s.ll),
              colour: tk.tab0,
              width: 2,
            },
          ]),
          referenceLines({ y: [{ value: run.ppcaLl, label: 'PPCA maximum' }] }, { colour: tk.muted, dash: 'dashed' }),
          points([{ name: 'current iteration', x: [now.t], y: [now.ll], colour: tk.fg, symbol: 'diamond', size: 16 }]),
        ],
        {
          figure: fig,
          title: 'Log-likelihood over the maximum-likelihood iterations',
          x: { label: 'iteration', limits: [0, ITERATIONS] },
          y: { label: 'log-likelihood per row', limits: llRange },
        },
      ),
    [run, now, llRange, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Factor analysis vs Probabilistic PCA under heteroskedastic noise"
      purpose="Both fit $x = Wz + \varepsilon$ with two latent factors; Factor Analysis models each feature's idiosyncratic noise variance $\psi_i$, whereas Probabilistic PCA forces an isotropic shared $\sigma^2 I$, wrongly absorbing excess sensor noise into loadings on high-noise features."
      playback={walk}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · Data and noise heteroskedasticity" columns={3}>
            <NumberField
              label="largest noise variance $\psi_d$"
              value={spread}
              onChange={setSpread}
              min={0.1}
              max={4.0}
              step={0.1}
              ladder={[0.5, 1.0, 2.0, 3.5]}
            />
            <NumberField
              label="sample count $n$"
              value={n}
              onChange={setN}
              min={50}
              max={1500}
              step={50}
              integer
              ladder={[100, 400, 1000]}
            />
            <NumberField
              label="seed"
              value={seed}
              onChange={setSeed}
              min={0}
              max={20}
              step={1}
              integer
              ladder={[0, 1, 2, 5]}
            />
          </ControlPanel>
          <ControlPanel title="2 · Maximum-likelihood iterations">
            <Player controller={walk} stamp={(k) => `iteration ${k} of ${ITERATIONS}`} />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'iteration', value: `${now.t} of ${run.steps.length - 1}` },
        { label: 'FA log-likelihood / row', value: now.ll.toFixed(4) },
        { label: 'PPCA closed-form maximum', value: run.ppcaLl.toFixed(4) },
        { label: 'PPCA shared noise $\\sigma^2$', value: run.ppcaNoise.toFixed(3) },
      ]}
      caption="Eight features generated from two latent factors. The noise variances grow geometrically from 0.05 (feature 1) to the largest noise variance $\psi_d$ set in the controls (feature 8). Top: the noise variance of each feature: the truth (ink), factor analysis at the current iteration (blue) and the shared isotropic $\sigma^2$ of PPCA (orange). Middle: the communality of each feature, the variance its factors explain, in the same colours. Bottom: the factor-analysis log-likelihood per row over omai's SVD-based maximum-likelihood iterations (blue, the current iteration an ink diamond), which rises above the maximum of the constrained PPCA model (grey, dashed). Play or scrub to step through the iterations; the figure opens on the last one."
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={720 / 240} narrowAspect={1.5} build={buildNoise} />
        <ResponsiveChart aspect={720 / 240} narrowAspect={1.5} build={buildCommunality} />
        <ResponsiveChart aspect={720 / 210} narrowAspect={1.7} build={buildLl} />
      </div>
    </FigureFrame>
  )
}
