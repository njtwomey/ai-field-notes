import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, Player, ResponsiveChart, usePlayback, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { normal } from 'omai-engine/dists'
import { trapezoid } from 'omai-engine/numerics/quadrature'
import { discreteSchedule, gaussianMixtureTruth, linearBetas } from 'omai-engine/stochastic'
import { item, linspace, toFlat } from 'omai-engine/tensor'

/**
 * A one-dimensional Gaussian mixture pushed through the DDPM forward process. Every marginal is analytic:
 * q(x_t) = Σ_k π_k N(√ᾱ_t μ_k, ᾱ_t σ_k² + 1 − ᾱ_t), with the linear β schedule of Ho et al. (1e-4 to 0.02, T = 1000).
 */
const T = 1000
const PI = [0.3, 0.5, 0.2]
const MU = [-2, 0.5, 2.5]
const SD = [0.3, 0.5, 0.25]
const X = toFlat(linspace(-4, 4, 401))
const ROWS = X.map((x) => [x])
const DX = X[1] - X[0]
const SCHEDULE = discreteSchedule(linearBetas(T, { start: 1e-4, end: 0.02 }))
const TRUTH = gaussianMixtureTruth({ means: MU.map((m) => [m]), stds: SD, weights: PI })
const PRIOR = toFlat(normal(0, 1).prob(X))

/** Density and score (d/dx log density) of the noised mixture on the grid, at step t of T. */
function marginal(step: number) {
  const t = step / T
  return {
    p: toFlat(TRUTH.logDensity(ROWS, SCHEDULE, t)).map(Math.exp),
    score: toFlat(TRUTH.score(ROWS, SCHEDULE, t)),
  }
}
const START = marginal(0).p
/** The player shows every STRIDE-th step, 0 to T. */
const STRIDE = 5
const FRAMES = T / STRIDE + 1

/** Every frame's marginal and its KL divergence from the prior, computed once. */
let trace: { now: ReturnType<typeof marginal>; kl: number }[] | undefined
function noisingTrace() {
  trace ??= Array.from({ length: FRAMES }, (_, f) => {
    const now = marginal(f * STRIDE)
    const kl = item(
      trapezoid(
        now.p.map((p, i) => (p > 1e-300 ? p * Math.log(p / PRIOR[i]) : 0)),
        { dx: DX },
      ),
    )
    return { now, kl }
  })
  return trace
}

type View = 'density' | 'score'
const VIEWS: { value: View; label: string }[] = [
  { value: 'density', label: 'density' },
  { value: 'score', label: 'score' },
]

export function NoisedMixture({ initialView = 'density' }: { initialView?: View }) {
  const tokens = useTokens()
  const { values, set } = useParams({ view: initialView as View })
  const frames = useMemo(noisingTrace, [])
  const playback = usePlayback(FRAMES, { fps: 60 })
  const step = playback.frame * STRIDE
  const ab = SCHEDULE.alpha(step / T) ** 2
  const data = frames[playback.frame] ?? frames[0]

  const build = useCallback(
    (fig: Figure) => {
      const density = values.view === 'density'
      const layer = density
        ? lines([
            { name: 'data $q(x_0)$', x: X, y: START, colour: tokens.muted, width: 1, opacity: 0.7 },
            { name: '$\\mathcal{N}(0, 1)$', x: X, y: PRIOR, colour: tokens.fg, dash: 'dashed' },
            { name: '$q(x_t)$', x: X, y: data.now.p, colour: tokens.tab0, area: true },
          ])
        : lines([
            {
              name: 'score of $\\mathcal{N}(0, 1)$: $-x$',
              x: X,
              y: X.map((x) => -x),
              colour: tokens.fg,
              dash: 'dashed',
            },
            { name: '$\\nabla \\log q(x_t)$', x: X, y: data.now.score, colour: tokens.tab1 },
          ])
      return cartesian([layer], {
        figure: fig,
        x: { label: '$x$', limits: [-4, 4] },
        y: { label: density ? 'density' : 'score', limits: density ? [0, 0.5] : [-12, 12] },
      })
    },
    [values.view, data, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The forward diffusion of a Gaussian mixture"
      caption="Data from a three-component mixture are noised by $x_t = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1 - \bar{\alpha}_t}\, \varepsilon$ with the linear schedule of Ho et al. ($T = 1000$). The marginal $q(x_t)$ stays a Gaussian mixture: the components shrink towards 0 and widen until they merge into $\mathcal{N}(0, 1)$. The score view shows $\nabla \log q(x_t)$, the vector field a reverse-time sampler follows; it points towards the modes and approaches $-x$ as $t$ grows. Play to watch the noising run from $t = 0$ to $T$."
      controls={
        <>
          <Select label="show" value={values.view} options={VIEWS} onChange={(v) => set({ view: v })} />
          <Player controller={playback} stamp={(f) => `$t$ = ${f * STRIDE}`} />
        </>
      }
      playback={playback}
      readouts={[
        { label: '$\\bar{\\alpha}_t$', value: formatNumber(ab) },
        { label: 'signal scale $\\sqrt{\\bar{\\alpha}_t}$', value: formatNumber(Math.sqrt(ab)) },
        { label: 'noise scale $\\sqrt{1 - \\bar{\\alpha}_t}$', value: formatNumber(Math.sqrt(1 - ab)) },
        { label: '$\\mathrm{KL}(q(x_t) \\,\\|\\, \\mathcal{N}(0, 1))$', value: formatNumber(data.kl) },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
