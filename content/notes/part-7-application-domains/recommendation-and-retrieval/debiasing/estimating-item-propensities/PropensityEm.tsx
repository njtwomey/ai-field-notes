import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, Player, ResponsiveChart, useParams, usePlayback, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { lgamma } from 'omai-engine/numerics/special'
import { item as tensorItem } from 'omai-engine/tensor'

/** Click counts C_ui for 4 users × 5 items. User 3 clicked item 5 six times, far above what the margins predict. */
const C = [
  [4, 2, 1, 1, 0],
  [6, 3, 2, 1, 1],
  [2, 1, 0, 0, 6],
  [8, 4, 2, 1, 1],
]
const U = C.length
const M = C[0].length
const ROW = C.map((r) => r.reduce((a, b) => a + b, 0))
const COL = C[0].map((_, i) => C.reduce((s, r) => s + r[i], 0))
const ITEMS = [1, 2, 3, 4, 5]
const ITERS = 40

type State = { alpha: number[]; beta: number[] }

const rescale = ({ alpha, beta }: State): State => {
  const m = alpha.reduce((a, b) => a + b, 0) / U
  return { alpha: alpha.map((x) => x / m), beta: beta.map((x) => x * m) }
}

/** Model A: the rank-1 Poisson maximum-likelihood fit, α_u = C_u· / Σβ and β_i = C_·i / Σα, from α = β = 1. */
function ipf(): State {
  let beta = new Array(M).fill(1)
  const alpha = ROW.map((r) => r / beta.reduce((a, b) => a + b, 0))
  beta = COL.map((c) => c / alpha.reduce((a, b) => a + b, 0))
  return rescale({ alpha, beta })
}

const posteriorMean = (s: State, a: number) =>
  C.map((row, u) => row.map((c, i) => (a + c) / (a + s.alpha[u] * s.beta[i])))

/** Model B: EM for C_ui | r_ui ~ Poisson(α_u β_i r_ui), r_ui ~ Gamma(a, a). Returns the state after each iteration. */
function emHistory(a: number): State[] {
  const out = [ipf()]
  for (let t = 0; t < ITERS; t++) {
    const s = out[out.length - 1]
    const Er = posteriorMean(s, a)
    const alpha = ROW.map((r, u) => r / s.beta.reduce((acc, b, i) => acc + b * Er[u][i], 0))
    const beta = COL.map((c, i) => c / alpha.reduce((acc, al, u) => acc + al * Er[u][i], 0))
    out.push(rescale({ alpha, beta }))
  }
  return out
}

/** Marginal log-likelihood under the negative binomial obtained by integrating out r_ui. */
function marginalLogLik(s: State, a: number): number {
  let ll = 0
  C.forEach((row, u) =>
    row.forEach((c, i) => {
      const lam = s.alpha[u] * s.beta[i]
      ll +=
        tensorItem(lgamma(a + c)) -
        tensorItem(lgamma(a)) -
        tensorItem(lgamma(c + 1)) +
        a * Math.log(a / (a + lam)) +
        c * Math.log(lam / (a + lam))
    }),
  )
  return ll
}

const normalise = (beta: number[]) => {
  const s = beta.reduce((a, b) => a + b, 0)
  return beta.map((b) => b / s)
}

/** IPF against Gamma–Poisson EM on a small click matrix: per-user item propensities and posterior relevance. */
export function PropensityEm() {
  const t = useTokens()
  const { values, set } = useParams({ a: 1 })
  const a = values.a
  const playback = usePlayback(ITERS + 1, { fps: 60 })
  const iteration = playback.frame
  const hist = useMemo(() => emHistory(a), [a])
  const base = hist[0]
  const s = hist[iteration]
  const Er = useMemo(() => posteriorMean(s, a), [s, a])
  const logEr = useMemo(() => Er.map((row) => row.map(Math.log)), [Er])

  const buildPropensity = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'IPF (model A)', x: ITEMS, y: normalise(base.beta), colour: t.tab0 },
            { name: `EM (model B), iteration ${iteration}`, x: ITEMS, y: normalise(s.beta), colour: t.tab1 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'item', limits: [1, 5] },
          y: { label: 'per-user propensity $\\hat{\\pi}$', limits: [0, 0.5] },
        },
      ),
    [base, s, iteration, t],
  )
  const buildRelevance = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(logEr, {
            x: [1, M],
            y: [1, U],
            smooth: 'cells',
            ramp: [...palette.diverging.negative, palette.diverging.midpoint[t.mode], ...palette.diverging.positive],
            centre: 0,
            range: [-1.2, 1.2],
            label: '$\\ln \\mathbb{E}[r_{ui}]$',
          }),
        ],
        { figure: fig, x: { label: 'item' }, y: { label: 'user' } },
      ),
    [logEr, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Exposure baseline and latent relevance"
      playback={playback}
      caption="Left: the per-user item propensity $\hat{\pi}_{ui} = \beta_i / \sum_j \beta_j$ from the rank-1 Poisson fit (IPF) and from Gamma–Poisson EM. Right: the logarithm of the posterior mean relevance $\mathbb{E}[r_{ui}]$, so 0 means average relevance. User 3's six clicks on item 5 are attributed to relevance ($\mathbb{E}[r] > 1$), and the other users' few clicks on item 5 to low relevance, so EM raises item 5's exposure baseline. A large shrinkage $a$ forces every $r_{ui}$ towards 1 and recovers IPF; a small $a$ lets pairwise relevance absorb more. The player steps through the EM iterations from the IPF start."
      controls={
        <>
          <NumberField
            label="shrinkage $a$"
            value={a}
            onChange={(v) => set({ a: v })}
            min={0.25}
            max={100}
            log
            ladder={[0.3, 1, 10, 100]}
          />
          <div className="w-full">
            <Player controller={playback} stamp={(f) => `EM iteration ${f}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'marginal log-likelihood, IPF', value: formatNumber(marginalLogLik(base, a)) },
        { label: 'at this iteration', value: formatNumber(marginalLogLik(s, a)) },
        { label: '$\\mathbb{E}[r]$ for user 3, item 5', value: formatNumber(Er[2][4]) },
        {
          label: '$\\hat{\\pi}$ for item 5, IPF → EM',
          value: `${formatNumber(normalise(base.beta)[4])} → ${formatNumber(normalise(s.beta)[4])}`,
        },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={350 / 280} build={buildPropensity} />
        <ResponsiveChart className="min-w-0" aspect={350 / 280} build={buildRelevance} />
      </div>
    </FigureFrame>
  )
}
