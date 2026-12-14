import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Toggle, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import {
  addScaled,
  cholesky,
  cholSolve,
  crossprod,
  crossprodY,
  diffMatrix,
  dot,
  eye,
  gram,
  kron,
  psplineRow,
  rowKron,
  traceSolve,
} from '../_shared/terms-psplines'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, linspace, toFlat } from 'omai-engine/tensor'

const mean = (xs: readonly number[]) => xs.reduce((a, b) => a + b, 0) / xs.length

const N = 400
const NOISE = 0.3
const G = toFlat(linspace(0, 1, 31))
// Wiggly in x, linear in z, with an interaction: the x-effect grows with z.
const truth = (x: number, z: number) => Math.sin(2 * Math.PI * x) * (0.5 + z) + z

/** Functional ANOVA of a surface on the plotting grid: overall mean, two main effects and the interaction. */
function anova(F: number[][]) {
  const m = mean(F.flat())
  // F[i][j] is the value at (x = G[j], z = G[i]).
  const fx = G.map((_, j) => mean(F.map((row) => row[j])) - m)
  const fz = F.map((row) => mean(row) - m)
  const fxz = F.map((row, i) => row.map((v, j) => v - m - fx[j] - fz[i]))
  return { fx, fz, fxz }
}

export function TensorSmooth() {
  const { values, set } = useParams({ logL1: -1.5, logL2: 1.5, k1: 10, k2: 10, tie: false as boolean, seed: 3 })
  const tk = useTokens()

  const data = useMemo(() => {
    const r = new Generator(keyFromPath(0, values.seed))
    const x = Array.from({ length: N }, () => item(r.uniform([])))
    const z = Array.from({ length: N }, () => item(r.uniform([])))
    const y = x.map((xi, i) => truth(xi, z[i]) + NOISE * item(r.normal([])))
    return { x, z, y }
  }, [values.seed])

  const model = useMemo(() => {
    const X = data.x.map((xi, i) => rowKron(psplineRow(xi, 0, 1, values.k1), psplineRow(data.z[i], 0, 1, values.k2)))
    return {
      X,
      XtX: crossprod(X),
      Xty: crossprodY(X, data.y),
      // Penalties on the row-major coefficient matrix: S₁ ⊗ I smooths along x, I ⊗ S₂ along z.
      S1: kron(gram(diffMatrix(values.k1, 2)), eye(values.k2)),
      S2: kron(eye(values.k1), gram(diffMatrix(values.k2, 2))),
    }
  }, [data, values.k1, values.k2])

  const l1 = 10 ** values.logL1
  const l2 = 10 ** (values.tie ? values.logL1 : values.logL2)

  const fit = useMemo(() => {
    const L = cholesky(addScaled(model.XtX, [l1, model.S1], [l2, model.S2]))
    const beta = cholSolve(L, model.Xty)
    const edf = traceSolve(L, model.XtX)
    const rss = model.X.reduce((s, row, i) => s + (data.y[i] - dot(row, beta)) ** 2, 0)
    const Ax = G.map((g) => psplineRow(g, 0, 1, values.k1))
    const Az = G.map((g) => psplineRow(g, 0, 1, values.k2))
    const F = Az.map((bz) => Ax.map((ax) => dot(rowKron(ax, bz), beta)))
    return { F, edf, gcv: (N * rss) / (N - edf) ** 2 }
  }, [model, data, l1, l2, values.k1, values.k2])

  const trueF = useMemo(() => G.map((z) => G.map((x) => truth(x, z))), [])
  const rmse = Math.sqrt(mean(fit.F.flat().map((v, i) => (v - trueF.flat()[i]) ** 2)))
  const fitA = anova(fit.F)
  const trueA = useMemo(() => anova(trueF), [trueF])

  const diverging = useMemo(
    () => [...palette.diverging.negative, palette.diverging.midpoint[tk.mode], ...palette.diverging.positive],
    [tk],
  )
  const surface = useMemo(
    () => heatmap(fit.F, { x: G, y: G, ramp: diverging, range: [-2.5, 2.5], label: 'f(x, z)' }),
    [fit, diverging],
  )
  const interaction = useMemo(
    () => heatmap(fitA.fxz, { x: G, y: G, ramp: diverging, range: [-0.8, 0.8], label: 'f₁₂(x, z)' }),
    [fitA, diverging],
  )
  const buildSurface = useCallback(
    (fig: Figure) =>
      cartesian([surface], { figure: fig, x: { label: 'x', limits: [0, 1] }, y: { label: 'z', limits: [0, 1] } }),
    [surface],
  )
  const buildInteraction = useCallback(
    (fig: Figure) =>
      cartesian([interaction], {
        figure: fig,
        x: { label: 'x', limits: [0, 1] },
        y: { label: 'z', limits: [0, 1] },
      }),
    [interaction],
  )
  const buildMain = useCallback(
    (which: 'x' | 'z') => (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'true', x: G, y: which === 'x' ? trueA.fx : trueA.fz, colour: tk.tab2, dash: 'dashed' },
            { name: 'fitted', x: G, y: which === 'x' ? fitA.fx : fitA.fz, colour: tk.tab1 },
          ]),
        ],
        {
          figure: fig,
          x: { label: which, limits: [0, 1] },
          y: { label: which === 'x' ? 'f₁(x)' : 'f₂(z)', limits: [-1.3, 1.3] },
        },
      ),
    [trueA, fitA, tk],
  )
  const buildMainX = useMemo(() => buildMain('x'), [buildMain])
  const buildMainZ = useMemo(() => buildMain('z'), [buildMain])

  const logField = (label: string, value: number, onChange: (v: number) => void) => (
    <NumberField
      label={label}
      value={value}
      onChange={onChange}
      min={-3}
      max={4}
      step={0.1}
      format={(v) => v.toFixed(1)}
    />
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A tensor-product smooth with one λ per margin"
      caption="Four hundred noisy points from $f(x, z) = \sin(2\pi x)(\tfrac{1}{2} + z) + z$, fitted with a tensor product of two cubic P-spline bases of sizes $k_1$ and $k_2$. The penalty is $\lambda_1 \betavec^\top (\Smat_1 \otimes \Imat) \betavec + \lambda_2 \betavec^\top (\Imat \otimes \Smat_2) \betavec$, with second-difference matrices $\Smat_1$ and $\Smat_2$. The truth is wiggly in $x$ and linear in $z$, so the best fit has a small $\lambda_1$ and a large $\lambda_2$. Tie the two parameters together and no single value does as well: the best tied fit spends about twice the effective degrees of freedom and still has a larger error against the true surface. The other three panels split the fitted surface (top left) into its functional ANOVA parts by averaging over the plotted grid: the interaction $f_{12}$ (top right) and the main effects $f_1$ and $f_2$ (bottom), each main effect against its true counterpart (dashed)."
      controls={
        <>
          {logField('log₁₀ λ₁ (x)', values.logL1, (v) => set({ logL1: v }))}
          {!values.tie && logField('log₁₀ λ₂ (z)', values.logL2, (v) => set({ logL2: v }))}
          <NumberField
            label="k₁ (x basis)"
            value={values.k1}
            onChange={(v) => set({ k1: v })}
            min={4}
            max={12}
            step={1}
            integer
          />
          <NumberField
            label="k₂ (z basis)"
            value={values.k2}
            onChange={(v) => set({ k2: v })}
            min={4}
            max={12}
            step={1}
            integer
          />
          <Toggle label="tie λ₂ = λ₁" value={values.tie} onChange={(v) => set({ tie: v })} />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={0} integer />
        </>
      }
      readouts={[
        { label: 'coefficients k₁k₂', value: String(values.k1 * values.k2) },
        { label: 'effective df', value: formatNumber(fit.edf) },
        { label: 'GCV', value: formatNumber(fit.gcv) },
        { label: 'RMSE vs truth', value: formatNumber(rmse) },
      ]}
    >
      <div className="grid gap-2 md:grid-cols-2">
        <div role="img" aria-label="Fitted surface" className="min-w-0">
          <ResponsiveChart aspect={360 / 300} build={buildSurface} />
        </div>
        <div role="img" aria-label="Fitted interaction" className="min-w-0">
          <ResponsiveChart aspect={360 / 300} build={buildInteraction} />
        </div>
        <ResponsiveChart className="min-w-0" aspect={360 / 220} build={buildMainX} />
        <ResponsiveChart className="min-w-0" aspect={360 / 220} build={buildMainZ} />
      </div>
    </FigureFrame>
  )
}
