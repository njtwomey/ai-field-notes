import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { MathText } from '@/components/content/MathText'
import { expit } from 'omai-engine/numerics/special'
import { item, linspace, toFlat } from 'omai-engine/tensor'

const ETA = toFlat(linspace(-6, 6, 241))
const THETA = [-2, 0, 1.5]
const slotColour = (t: Tokens, k: number): string => [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4][k] ?? t.fg

/**
 * Cumulative probabilities P(y ≤ k | η) = σ(θ_k − η) of a four-class cumulative logit model, as functions of the linear
 * predictor. The curves are horizontal shifts of one sigmoid, and the class probabilities are the vertical gaps between
 * neighbouring curves.
 */
export function CumulativeCurves() {
  const t = useTokens()
  const { values: state, set } = useParams({ eta: 0.5 })

  const curves = useMemo(
    () =>
      THETA.map((th, k) => ({
        name: `$P(y \\le ${k + 1})$`,
        x: ETA,
        y: ETA.map((e) => item(expit(th - e))),
        colour: slotColour(t, k),
      })),
    [t],
  )

  const cum = [0, ...THETA.map((th) => item(expit(th - state.eta))), 1]
  const probs = cum.slice(1).map((c, k) => c - cum[k])
  const setEta = (v: number) =>
    set({ eta: Number((Math.round(Math.min(6, Math.max(-6, v)) / 0.05) * 0.05).toFixed(2)) })

  const build = useCallback(
    (fig: Figure) => {
      // The gaps at the cursor, drawn as thin segments: each one is a class probability.
      const gaps = {
        x: cum.slice(1).flatMap(() => [state.eta, state.eta, NaN]),
        y: cum.slice(1).flatMap((c, k) => [cum[k], c, NaN]),
        colour: t.muted,
        width: 1,
      }
      return cartesian([lines([...curves, gaps])], {
        figure: fig,
        x: { label: 'linear predictor $\\eta$', limits: [-6, 6] },
        y: { label: 'cumulative probability', limits: [0, 1] },
      })
    },
    [curves, cum, state.eta, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Cumulative curves and the gaps between them"
      caption={
        <MathText text="Each curve is $P(y \le k \mid \eta) = \sigma(\theta_k - \eta)$ for thresholds $\theta = (-2, 0, 1.5)$. The three curves are the same sigmoid shifted sideways, so they never cross. At the cursor, the gap between neighbouring curves is a class probability: the lowest gap is $P(y = 1)$ and the gap above the top curve is $P(y = 4)$. Drag the dark green cursor along $\eta$." />
      }
      controls={
        <NumberField
          label="linear predictor $\eta$"
          value={state.eta}
          onChange={(v) => set({ eta: v })}
          min={-6}
          max={6}
          step={0.05}
        />
      }
      readouts={probs.map((p, k) => ({ label: `P(y = ${k + 1})`, value: formatNumber(p) }))}
    >
      <div role="img" aria-label="Cumulative probability curves against the linear predictor">
        <ResponsiveChart
          aspect={720 / 300}
          narrowAspect={1.4}
          build={build}
          overlay={
            <DraggableLine
              colour={t.tab5}
              axis="x"
              value={state.eta}
              onChange={setEta}
              min={-6}
              max={6}
              step={0.05}
              label="η"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
