import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { normal } from 'omai-engine/dists'
import { trapezoid } from 'omai-engine/numerics/quadrature'
import { item, linspace, toFlat } from 'omai-engine/tensor'

/**
 * Two equally likely classes, p(x | A) = N(−1, 1) and p(x | B) = N(1, 1). Classifier-free guidance with weight w
 * targets p̃(x | A) ∝ p(x | A)^{1+w} p(x)^{−w} = p(x | A) p(A | x)^w (up to a constant), computed here on a grid.
 */
const X = toFlat(linspace(-5, 5, 401))
const DX = X[1] - X[0]
const P_A = toFlat(normal(-1, 1).prob(X))
const P_B = toFlat(normal(1, 1).prob(X))
const P = X.map((_, i) => 0.5 * P_A[i] + 0.5 * P_B[i])
const POST_A = X.map((_, i) => (0.5 * P_A[i]) / P[i])
const integral = (y: readonly number[]) => item(trapezoid(y, { dx: DX }))

/** The largest value seen so far (a held axis): the axis grows with the peak and never shrinks. */
function useHeldTop(peak: number) {
  const [held, setHeld] = useState(peak)
  if (peak > held) setHeld(peak)
  return Math.max(held, peak)
}

export function GuidedDensity() {
  const tokens = useTokens()
  const { values, set } = useParams({ w: 2 })

  const view = useMemo(() => {
    const unnorm = X.map((_, i) => Math.exp((1 + values.w) * Math.log(P_A[i]) - values.w * Math.log(P[i])))
    const z = integral(unnorm)
    const guided = unnorm.map((v) => v / z)
    const mean = integral(guided.map((p, i) => p * X[i]))
    const sd = Math.sqrt(integral(guided.map((p, i) => p * (X[i] - mean) ** 2)))
    const confidence = integral(guided.map((p, i) => p * POST_A[i]))
    return { guided, mean, sd, confidence, peak: Math.max(...guided, ...P_A) }
  }, [values.w])
  const top = useHeldTop(view.peak)

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: '$p(x)$, both classes', x: X, y: P, colour: tokens.muted, width: 1, opacity: 0.7 },
            { name: '$p(x \\mid A)$, unguided', x: X, y: P_A, colour: tokens.tab0, dash: 'dashed' },
            { name: '$p(x \\mid B)$', x: X, y: P_B, colour: tokens.tab1, dash: 'dashed' },
            { name: 'guided target for A', x: X, y: view.guided, colour: tokens.tab0, area: true },
          ]),
        ],
        {
          figure: fig,
          x: { label: '$x$', limits: [-5, 5] },
          y: { label: 'density', limits: [0, top * 1.05] },
        },
      ),
    [view, top, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="What guidance does to a class-conditional distribution"
      caption="Class A is $\mathcal{N}(-1, 1)$ and class B is $\mathcal{N}(1, 1)$. Guidance with weight $w$ targets $p(x \mid A)\, p(A \mid x)^w$, renormalised. At $w = 0$ this is the plain conditional. Larger $w$ moves mass away from the region class B also occupies and narrows the distribution: samples become more typical of A and less diverse."
      controls={
        <NumberField
          label="guidance weight $w$"
          value={values.w}
          onChange={(v) => set({ w: v })}
          min={0}
          max={8}
          step={0.1}
        />
      }
      readouts={[
        { label: 'mean', value: formatNumber(view.mean) },
        { label: 'standard deviation', value: formatNumber(view.sd) },
        { label: 'mean classifier confidence $p(A \\mid x)$', value: formatNumber(view.confidence) },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
