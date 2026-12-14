import { useCallback, useMemo } from 'react'
import { exponential, hinge, logistic, squaredHinge } from 'omai-engine/losses'
import { linspace, toFlat } from 'omai-engine/tensor'
import { cartesian, type Curve, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const M = toFlat(linspace(-3, 3, 301))
const POSITIVE = M.map(() => 1)
const NEGATIVE = M.map(() => -1)
const NONE = { reduction: 'none' } as const

/**
 * A margin loss φ on the grid M: `phi(+1)` is φ(m) and `phi(−1)` is φ(−m), the engine's loss of the scores M with
 * every label +1 or −1.
 */
type Surrogate = { name: string; phi: (label: 1 | -1) => number[]; argmin: (eta: number) => number }
const onGrid =
  (loss: typeof hinge, scale = 1) =>
  (label: 1 | -1) =>
    toFlat(loss(M, label === 1 ? POSITIVE : NEGATIVE, NONE)).map((v) => v * scale)

// Minimisers of the conditional risk ηφ(α) + (1 − η)φ(−α), derived in the note.
const SURROGATES: Surrogate[] = [
  { name: 'logistic (base 2)', phi: onGrid(logistic, 1 / Math.LN2), argmin: (e) => Math.log(e / (1 - e)) },
  { name: 'hinge', phi: onGrid(hinge), argmin: (e) => (e > 0.5 ? 1 : e < 0.5 ? -1 : 0) },
  { name: 'exponential', phi: onGrid(exponential), argmin: (e) => 0.5 * Math.log(e / (1 - e)) },
  { name: 'squared hinge', phi: onGrid(squaredHinge), argmin: (e) => 2 * e - 1 },
]
const LOSSES = SURROGATES.map((s) => ({ plus: s.phi(1), minus: s.phi(-1) }))

/** The 0–1 loss and convex surrogates against the margin, and the conditional risk each one minimises. */
export function SurrogateLosses() {
  const t = useTokens()
  const { values, set } = useParams({ eta: 0.8 })

  const losses = useMemo((): Curve[] => {
    const slots = [t.tab0, t.tab1, t.tab2, t.tab3]
    return [
      { name: '0–1', x: M, y: M.map((m) => (m <= 0 ? 1 : 0)), colour: t.fg, width: 2 },
      ...SURROGATES.map((s, i): Curve => ({ name: s.name, x: M, y: LOSSES[i].plus, colour: slots[i], width: 2 })),
    ]
  }, [t])
  const risks = useMemo((): Curve[] => {
    const e = values.eta
    const slots = [t.tab0, t.tab1, t.tab2, t.tab3]
    return [
      { name: '0–1', x: M, y: M.map((a) => (a > 0 ? 1 - e : a < 0 ? e : 0.5)), colour: t.fg, width: 2 },
      ...SURROGATES.map((s, i): Curve => ({
        name: s.name,
        x: M,
        y: LOSSES[i].plus.map((p, j) => e * p + (1 - e) * LOSSES[i].minus[j]),
        colour: slots[i],
        width: 2,
      })),
    ]
  }, [values.eta, t])

  const buildLosses = useCallback(
    (fig: Figure) =>
      cartesian([lines(losses)], {
        figure: fig,
        x: { label: 'margin m = y f(x)', limits: [-3, 3] },
        y: { label: 'loss', limits: [0, 4] },
      }),
    [losses],
  )
  const buildRisks = useCallback(
    (fig: Figure) =>
      cartesian([lines(risks)], {
        figure: fig,
        x: { label: 'score α', limits: [-3, 3] },
        y: { label: 'conditional risk ηφ(α) + (1 − η)φ(−α)', limits: [0, 4] },
      }),
    [risks],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Surrogate losses and the conditional risk they minimise"
      caption="Left: each loss against the margin $m = y f(x)$; every surrogate is convex and lies on or above the 0–1 step (ink). The logistic loss (blue) is drawn in base 2, so that it passes through 1 at $m = 0$; the hinge is orange, the exponential green and the squared hinge yellow. Right: the expected loss at a point where $P(y = +1 \mid x) = \eta$, as a function of the score $\alpha$. Every surrogate's minimum lies on the same side of zero as the Bayes decision, $\operatorname{sign}(2\eta - 1)$. The logistic, exponential and squared-hinge minima also move with $\eta$, so they encode the probability; the hinge minimum sits at $\pm 1$ whatever $\eta$ is."
      controls={
        <NumberField
          label="η = P(y = +1 | x)"
          value={values.eta}
          onChange={(v) => set({ eta: v })}
          min={0.05}
          max={0.95}
          step={0.05}
        />
      }
      readouts={SURROGATES.map((s) => ({ label: `${s.name} α*`, value: formatNumber(s.argmin(values.eta)) }))}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / 320} narrowAspect={350 / 320} build={buildLosses} />
        <ResponsiveChart className="min-w-0" aspect={720 / 320} narrowAspect={350 / 320} build={buildRisks} />
      </div>
    </FigureFrame>
  )
}
