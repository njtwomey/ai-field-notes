import { useCallback, useMemo } from 'react'
import { cholesky, eigh } from 'omai-engine/numerics/linalg'
import { key, normal } from 'omai-engine/random'
import { cov } from 'omai-engine/stats'
import { linspace, matmul, toArray, toFlat, transpose } from 'omai-engine/tensor'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const N = 400
const R = 4.5

/** Samples x = Lz from N(0, Σ), where Σ = LLᵀ is built from two standard deviations and a correlation. */
export function GaussianSampler() {
  const tk = useTokens()
  const { values: state, set } = useParams({ s1: 1.5, s2: 0.8, rho: 0.6, seed: 1 })

  // Standard normal draws, fixed per seed so that moving a slider transforms the same points.
  const z = useMemo(() => {
    return toArray(normal(key(state.seed), [N, 2])) as [number, number][]
  }, [state.seed])

  const r = useMemo(() => {
    const p = state.s1 ** 2
    const q = state.rho * state.s1 * state.s2
    const rr = state.s2 ** 2
    const sigma = [
      [p, q],
      [q, rr],
    ]
    const L = toArray(cholesky(sigma)) as number[][]
    // Each row of z is one draw; x = L z for every row at once.
    const x = toArray(matmul(z, transpose(L))) as [number, number][]
    // Sample covariance (n − 1 in the denominator), to compare with Σ.
    const S = toArray(cov(x, undefined, { rowvar: false })) as number[][]
    // The 2σ ellipse: the image of the circle of radius 2 under L, drawn along Σ's eigenvectors (omai: ascending, as
    // columns; the larger eigenvalue first here).
    const eig = eigh(sigma)
    const [small, large] = toFlat(eig.eigenvalues)
    const ev = toArray(eig.eigenvectors) as number[][]
    const values = [large, small]
    const vectors = [
      [ev[0][1], ev[1][1]],
      [ev[0][0], ev[1][0]],
    ]
    const t = toFlat(linspace(0, 2 * Math.PI, 97))
    const ellipse = {
      x: t.map(
        (s) =>
          2 * (Math.sqrt(values[0]) * Math.cos(s) * vectors[0][0] + Math.sqrt(values[1]) * Math.sin(s) * vectors[1][0]),
      ),
      y: t.map(
        (s) =>
          2 * (Math.sqrt(values[0]) * Math.cos(s) * vectors[0][1] + Math.sqrt(values[1]) * Math.sin(s) * vectors[1][1]),
      ),
    }
    return { L, x, ellipse, sample: [S[0][0], S[0][1], S[1][1]], sigma: [p, q, rr] }
  }, [z, state.s1, state.s2, state.rho])

  const { L } = r
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'samples Lz', x: r.x.map((v) => v[0]), y: r.x.map((v) => v[1]), colour: tk.tab0, size: 5 }]),
          lines([{ name: '2σ contour of Σ', ...r.ellipse, colour: tk.tab1 }]),
        ],
        { figure: fig, aspect: 'equal', x: { label: 'x₁', limits: [-R, R] }, y: { label: 'x₂', limits: [-R, R] } },
      ),
    [r, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Correlated Gaussian samples from a Cholesky factor"
      controls={
        <>
          <NumberField label="σ₁" value={state.s1} onChange={(s1) => set({ s1 })} min={0.2} max={2} step={0.05} />
          <NumberField label="σ₂" value={state.s2} onChange={(s2) => set({ s2 })} min={0.2} max={2} step={0.05} />
          <NumberField
            label="correlation ρ"
            value={state.rho}
            onChange={(rho) => set({ rho })}
            min={-0.95}
            max={0.95}
            step={0.05}
          />
          <NumberField label="seed" value={state.seed} onChange={(seed) => set({ seed })} min={1} max={20} integer />
        </>
      }
      caption="Each point starts as a pair of independent standard normal draws $z$. Multiplying by the Cholesky factor $L$ of $\Sigma$ gives $x = Lz$, whose covariance is $LL^\top = \Sigma$. The first coordinate uses only $z_1$; the second mixes in $z_1$ through the off-diagonal entry of $L$, which creates the correlation. The ellipse is the contour two standard deviations out."
      readouts={[
        {
          label: 'L',
          value: `[[${formatNumber(L[0][0])}, 0], [${formatNumber(L[1][0])}, ${formatNumber(L[1][1])}]]`,
        },
        {
          label: 'Σ',
          value: `[[${formatNumber(r.sigma[0])}, ${formatNumber(r.sigma[1])}], [·, ${formatNumber(r.sigma[2])}]]`,
        },
        {
          label: 'sample covariance',
          value: `[[${formatNumber(r.sample[0])}, ${formatNumber(r.sample[1])}], [·, ${formatNumber(r.sample[2])}]]`,
        },
      ]}
    >
      <div className="mx-auto w-full max-w-lg">
        <ResponsiveChart square build={build} />
      </div>
    </FigureFrame>
  )
}
