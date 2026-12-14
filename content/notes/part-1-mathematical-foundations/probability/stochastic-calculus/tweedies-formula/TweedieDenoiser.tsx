import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { gaussPdf } from '../_shared/sde'
import { linspace, toFlat } from 'omai-engine/tensor'

const XS = toFlat(linspace(-5, 5, 501))
const DX = XS[1] - XS[0]
const PI = [0.4, 0.6]
const TAU = 0.3

type View = 'densities' | 'denoiser'
const VIEWS: { value: View; label: string }[] = [
  { value: 'densities', label: 'densities' },
  { value: 'denoiser', label: 'denoiser' },
]

/**
 * A prior that is a mixture of two narrow Gaussians, one noisy observation y = x + σε, the exact posterior computed on a
 * grid, and Tweedie's formula y + σ² d/dy log p(y) computed from the marginal alone. The two posterior means agree.
 */
export function TweedieDenoiser() {
  const tk = useTokens()
  const { values: state, set } = useParams({ view: 'densities' as View, sigma: 0.8, y: 0.6, mu1: -1.5, mu2: 1.5 })
  const mus = useMemo(() => [state.mu1, state.mu2], [state.mu1, state.mu2])
  const s2 = state.sigma ** 2

  /** Marginal density of y and its score, analytic: p(y) = Σ π_k N(y; μ_k, τ² + σ²). */
  const marginal = useMemo(
    () => (v: number) => {
      let p = 0
      let dp = 0
      for (let k = 0; k < 2; k++) {
        const w = PI[k] * gaussPdf(v, mus[k], TAU ** 2 + s2)
        p += w
        dp += (w * (mus[k] - v)) / (TAU ** 2 + s2)
      }
      return { p, score: dp / p }
    },
    [mus, s2],
  )

  const prior = useMemo(
    () => XS.map((x) => PI[0] * gaussPdf(x, mus[0], TAU ** 2) + PI[1] * gaussPdf(x, mus[1], TAU ** 2)),
    [mus],
  )

  const post = useMemo(() => {
    const un = prior.map((p, i) => p * gaussPdf(state.y, XS[i], s2))
    const z = un.reduce((a, b) => a + b, 0) * DX
    const dens = un.map((u) => u / z)
    const mean = dens.reduce((a, d, i) => a + d * XS[i], 0) * DX
    const sd = Math.sqrt(dens.reduce((a, d, i) => a + d * (XS[i] - mean) ** 2, 0) * DX)
    return { dens, mean, sd }
  }, [prior, state.y, s2])

  const tweedie = state.y + s2 * marginal(state.y).score

  const densityCurves = useMemo(
    () => [
      { name: 'prior p(x)', x: XS, y: prior, colour: tk.muted, width: 1, opacity: 0.7 },
      { name: 'noisy marginal p(y)', x: XS, y: XS.map((v) => marginal(v).p), colour: tk.tab1 },
      { name: 'posterior p(x | y)', x: XS, y: post.dens, colour: tk.tab0, area: 0.25 },
    ],
    [prior, marginal, post.dens, tk],
  )

  const denoiserCurves = useMemo(
    () => [
      {
        name: 'identity: no denoising',
        x: XS,
        y: XS,
        colour: tk.muted,
        width: 1,
        opacity: 0.7,
        dash: 'dashed' as const,
      },
      {
        name: 'E[x | y] = y + σ² d/dy log p(y)',
        x: XS,
        y: XS.map((v) => v + s2 * marginal(v).score),
        colour: tk.tab0,
      },
    ],
    [marginal, s2, tk],
  )

  // The arrow sits just above the tallest curve; the axis grows with the posterior as σ shrinks.
  const top = Math.max(1, ...post.dens, ...prior) * 1.08
  const yTop = Math.ceil(top * 5.5) / 5
  const buildDensities = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(densityCurves),
          vectorField([{ from: [state.y, top], to: [tweedie, top], magnitude: 1 }], {
            colour: tk.fg,
            width: 2,
            head: 10,
          }),
        ],
        { figure: fig, x: { label: 'x or y', limits: [-5, 5] }, y: { label: 'density', limits: [0, yTop] } },
      ),
    [densityCurves, state.y, top, tweedie, yTop, tk],
  )
  const buildDenoiser = useCallback(
    (fig: Figure) =>
      cartesian([lines(denoiserCurves), points([{ name: 'observation', x: [state.y], y: [tweedie], colour: tk.fg }])], {
        figure: fig,
        x: { label: 'observation y', limits: [-5, 5] },
        y: { label: 'posterior mean E[x | y]', limits: [-5, 5] },
      }),
    [denoiserCurves, state.y, tweedie, tk],
  )

  const yLine = (
    <DraggableLine
      colour={tk.tab2}
      axis="x"
      value={state.y}
      onChange={(v) => set({ y: v })}
      min={-4.5}
      max={4.5}
      step={0.05}
      label="y"
    />
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Tweedie's formula: the posterior mean from the noisy density alone"
      caption="A signal $x$ is drawn from a prior with two narrow bumps (40% and 60%) and observed with Gaussian noise, $y = x + \sigma\varepsilon$. The posterior $p(x \mid y)$ is computed on a grid with Bayes' rule. Tweedie's formula gets its mean from the density of $y$ alone: the ink arrow starts at $y$ and moves by $\sigma^2$ times the slope of $\log p(y)$. Drag $y$ or either prior bump. The denoiser view plots $\mathbb{E}[x \mid y]$ against $y$: it is pulled towards the bumps, and more strongly for larger $\sigma$."
      controls={
        <>
          <Choice label="view" value={state.view} options={VIEWS} onChange={(v) => set({ view: v })} />
          <NumberField
            label="noise σ"
            value={state.sigma}
            onChange={(v) => set({ sigma: v })}
            min={0.3}
            max={2}
            step={0.05}
          />
          <NumberField
            label="observation y"
            value={state.y}
            onChange={(v) => set({ y: v })}
            min={-4.5}
            max={4.5}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: 'posterior mean (Bayes)', value: formatNumber(post.mean) },
        { label: 'y + σ² d/dy log p(y)', value: formatNumber(tweedie) },
        { label: 'posterior sd', value: formatNumber(post.sd) },
      ]}
    >
      {state.view === 'densities' ? (
        <ResponsiveChart
          key="densities"
          aspect={720 / 320}
          narrowAspect={1.4}
          build={buildDensities}
          overlay={
            <>
              {yLine}
              <DraggableLine
                colour={tk.tab2}
                axis="x"
                value={state.mu1}
                onChange={(v) => set({ mu1: v })}
                min={-4}
                max={4}
                step={0.05}
                label="bump 1"
              />
              <DraggableLine
                colour={tk.tab2}
                axis="x"
                value={state.mu2}
                onChange={(v) => set({ mu2: v })}
                min={-4}
                max={4}
                step={0.05}
                label="bump 2"
              />
            </>
          }
        />
      ) : (
        <ResponsiveChart key="denoiser" aspect={720 / 320} narrowAspect={1.4} build={buildDenoiser} overlay={yLine} />
      )}
    </FigureFrame>
  )
}
