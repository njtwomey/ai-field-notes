import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggablePoints, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { ndtr, ndtri } from 'omai-engine/numerics/special'
import { item, linspace, toFlat } from 'omai-engine/tensor'
import { Button } from '@/components/ui/button'

/**
 * Binormal scores in each group: negatives ~ N(m, 1), positives ~ N(m + d, 1), with group B's scores offset by m = −0.5.
 * The ROC curve at false-positive rate f is TPR = Φ(d + Φ⁻¹(f)), reached by the threshold τ = m + Φ⁻¹(1 − f). The curve is concave, so the set of (FPR, TPR) pairs a
 * randomised threshold rule can reach is the region between the diagonal and the curve.
 */
const roc = (f: number, d: number) => (f <= 0 ? 0 : f >= 1 ? 1 : item(ndtr(d + item(ndtri(f)))))
const threshold = (f: number, offset: number) => offset + item(ndtri(1 - f))
const OFFSET_B = -0.5

const GRID = Array.from(toFlat(linspace(0, 1, 201)))

/** Accuracy of a derived predictor at (f, t) in a group with base rate π. */
const accuracy = (f: number, t: number, pi: number) => pi * t + (1 - pi) * (1 - f)

export function PostProcessing() {
  const tk = useTokens()
  const { values, set } = useParams({ dA: 2.2, dB: 1.2, piA: 0.5, piB: 0.3, fT: 0.2, tT: 0.6 })

  // The feasible set for both groups: t between f and the lower of the two ROC curves.
  const upper = (f: number) => Math.min(roc(f, values.dA), roc(f, values.dB))
  const f = values.fT
  const t = Math.min(Math.max(values.tT, f), upper(f))

  const curves = useMemo(() => {
    const yA = GRID.map((g) => roc(g, values.dA))
    const yB = GRID.map((g) => roc(g, values.dB))
    return { yA, yB, yMin: yA.map((y, i) => Math.min(y, yB[i])) }
  }, [values.dA, values.dB])

  // The linear program: maximise the equally weighted accuracy over the feasible set. The objective is linear in
  // (f, t) and increasing in t, so the optimum lies on the upper edge; a fine grid along it is exact enough.
  const optimum = useMemo(() => {
    let best = { f: 0, t: 0, acc: -Infinity }
    for (const g of toFlat(linspace(0, 1, 2001))) {
      const tt = Math.min(roc(g, values.dA), roc(g, values.dB))
      const acc = 0.5 * accuracy(g, tt, values.piA) + 0.5 * accuracy(g, tt, values.piB)
      if (acc > best.acc) best = { f: g, t: tt, acc }
    }
    return best
  }, [values.dA, values.dB, values.piA, values.piB])

  // Derived predictor for group a: with probability λ use the threshold τ that gives FPR f; otherwise predict positive
  // at random with probability f. Both parts have FPR f, and the TPR is λ·ROC(f) + (1 − λ)·f.
  const mix = (d: number) => {
    const top = roc(f, d)
    return top - f > 1e-9 ? (t - f) / (top - f) : 1
  }
  const lambdaA = mix(values.dA)
  const lambdaB = mix(values.dB)
  const accTarget = 0.5 * accuracy(f, t, values.piA) + 0.5 * accuracy(f, t, values.piB)
  const fmtThreshold = (x: number) => (Number.isFinite(x) ? formatNumber(x) : x > 0 ? '+∞' : '−∞')

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'chance', x: [0, 1], y: [0, 1], colour: tk.muted, dash: 'dashed' },
            { name: 'group A ROC', x: GRID, y: curves.yA, colour: tk.tab0 },
            { name: 'group B ROC', x: GRID, y: curves.yB, colour: tk.tab1 },
            {
              name: 'feasible for both (upper edge)',
              x: GRID,
              y: curves.yMin,
              colour: tk.fg,
              dash: 'dashed',
              width: 2.5,
            },
          ]),
          points([{ name: 'LP optimum', x: [optimum.f], y: [optimum.t], colour: tk.fg, size: 11 }]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'false-positive rate', limits: [0, 1] },
          y: { label: 'true-positive rate', limits: [0, 1] },
        },
      ),
    [curves, optimum, tk],
  )

  const field = (
    key: 'dA' | 'dB' | 'piA' | 'piB' | 'fT' | 'tT',
    label: string,
    min: number,
    max: number,
    step: number,
  ) => (
    <NumberField
      label={label}
      value={values[key]}
      onChange={(v) => set({ [key]: v })}
      min={min}
      max={max}
      step={step}
    />
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Equalised odds by post-processing"
      purpose="Choose a target (FPR, TPR) pair and see the randomised thresholds that give both groups that operating point."
      caption="Scores in each group are binormal with separation $d$, and group B's scores run 0.5 lower than group A's. A randomised threshold rule can reach any (FPR, TPR) pair between the diagonal and its group's ROC curve, so both groups can share an operating point only below the dashed ink edge, the lower of the two curves. Drag the common operating point (or use the sliders); it is kept inside the shared region. The readout gives, per group, the threshold $\tau$ and the probability $\lambda$ of applying it; otherwise the rule predicts positive at random with probability equal to the target FPR. The ink dot is the linear-program optimum for accuracy with equal group sizes."
      controls={
        <>
          {field('dA', 'separation d, group A', 0.3, 3.5, 0.1)}
          {field('dB', 'separation d, group B', 0.3, 3.5, 0.1)}
          {field('piA', 'base rate, group A', 0.05, 0.95, 0.01)}
          {field('piB', 'base rate, group B', 0.05, 0.95, 0.01)}
          {field('fT', 'target FPR', 0, 1, 0.005)}
          {field('tT', 'target TPR', 0, 1, 0.005)}
          <Button variant="outline" size="sm" onClick={() => set({ fT: optimum.f, tT: optimum.t })}>
            Move to optimum
          </Button>
        </>
      }
      readouts={[
        { label: 'common (FPR, TPR)', value: `(${formatNumber(f)}, ${formatNumber(t)})` },
        { label: 'group A: τ, λ', value: `${fmtThreshold(threshold(f, 0))}, ${formatNumber(lambdaA)}` },
        { label: 'group B: τ, λ', value: `${fmtThreshold(threshold(f, OFFSET_B))}, ${formatNumber(lambdaB)}` },
        { label: 'accuracy here / at optimum', value: `${formatNumber(accTarget)} / ${formatNumber(optimum.acc)}` },
      ]}
    >
      <div className="mx-auto w-full max-w-xl">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={[[f, t]]}
              labels={['common operating point']}
              colour={tk.tab2}
              onChange={(pts) => {
                const p = pts[0]
                if (!p) return
                const fx = Math.min(1, Math.max(0, p[0]))
                set({ fT: fx, tT: Math.min(Math.max(p[1], fx), upper(fx)) })
              }}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
