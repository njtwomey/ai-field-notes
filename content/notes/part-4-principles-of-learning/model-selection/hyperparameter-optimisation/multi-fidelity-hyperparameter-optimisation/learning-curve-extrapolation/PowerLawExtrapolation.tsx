import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { keyFromPath } from 'omai-engine/random'
import { kendallTau } from 'omai-engine/stats'
import { fitPowerLaws, learningCurves } from '../_shared/learningCurves'

const R = 81
const N = 27
const BUDGETS = Array.from({ length: R }, (_, i) => i + 1)
type Shape = 'power' | 'exponential' | 'mixed'
const SHAPES: { value: Shape; label: string }[] = [
  { value: 'power', label: 'power laws' },
  { value: 'exponential', label: 'exponential decays' },
  { value: 'mixed', label: 'a mixture' },
]

/**
 * A power law a + b t^(−c) fitted to the first t₀ epochs of each learning curve and extrapolated to R: one curve in
 * detail, and every curve's prediction against its true final loss, beside the naive prediction "the loss at t₀".
 */
export function PowerLawExtrapolation() {
  const { values: state, set } = useParams({
    cutoff: 9,
    shape: 'power' as Shape,
    crossing: 0.5,
    noise: 0.01,
    curve: 0,
    seed: 1,
  })
  const { cutoff, shape, crossing, noise, curve, seed } = state

  const family = useMemo(
    () =>
      learningCurves(keyFromPath(0, 'learning-curve-extrapolation', seed), {
        n: N,
        budgets: BUDGETS,
        crossing,
        noise,
        shape,
      }),
    [shape, crossing, noise, seed],
  )

  const fits = useMemo(
    () =>
      fitPowerLaws(
        BUDGETS.slice(0, cutoff),
        family.values.map((row) => row.slice(0, cutoff)),
      ),
    [family, cutoff],
  )
  const predicted = fits.map((f) => f.at(R))
  const current = family.values.map((row) => row[cutoff - 1])
  const fit = fits[curve]
  const mae = (xs: number[]) => xs.reduce((a, x, i) => a + Math.abs(x - family.final[i]), 0) / N
  const pickBy = (xs: number[]) => xs.indexOf(Math.min(...xs))
  const tail = BUDGETS.filter((t) => t >= cutoff)

  const tk = useTokens()
  const buildCurve = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'true curve', x: BUDGETS, y: family.clean[curve], colour: tk.muted, width: 1, opacity: 0.45 },
          ]),
          points([
            {
              name: 'observed',
              x: BUDGETS.slice(0, cutoff),
              y: family.values[curve].slice(0, cutoff),
              colour: tk.tab0,
              size: 5,
            },
          ]),
          lines([
            {
              name: 'power-law fit',
              x: BUDGETS,
              y: BUDGETS.map((t) => fit.at(t)),
              colour: tk.tab1,
              width: 2,
              dash: 'dashed',
            },
            { name: 'extrapolation', x: tail, y: tail.map((t) => fit.at(t)), colour: tk.tab1, width: 2 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'epoch $t$', scale: 'log', limits: [1, R] },
          y: { label: 'validation loss', limits: [0, 1.05] },
        },
      ),
    [family, curve, cutoff, fit, tail, tk],
  )
  const buildScatter = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'perfect prediction',
              x: [0, 0.6],
              y: [0, 0.6],
              colour: tk.muted,
              width: 1,
              opacity: 0.7,
              dash: 'dashed',
            },
          ]),
          points([
            { name: 'loss at $t_0$', x: family.final, y: current, colour: tk.tab0, size: 5, opacity: 0.45 },
            { name: 'power-law prediction', x: family.final, y: predicted, colour: tk.tab1 },
            { name: 'curve shown', x: [family.final[curve]], y: [predicted[curve]], colour: tk.fg, size: 9 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'true final loss at $R = 81$', limits: [0, 0.6] },
          y: { label: 'predicted final loss', limits: [-0.1, 0.8] },
        },
      ),
    [family, current, predicted, curve, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Extrapolating learning curves with a power law"
      caption="Left: one learning curve of a seeded family whose true form is known. The blue dots are the losses seen in the first $t_0$ epochs; the orange dashed line is the power law $a + b\, t^{-c}$ fitted to them by least squares, and the solid orange line its extrapolation to 81 epochs; the thin grey line is the true curve. Drag the vertical line to change $t_0$. Right: every curve's predicted final loss against its true final loss. Orange: the power-law extrapolation. Blue: the naive prediction, the loss already reached at $t_0$. Points on the grey dashed diagonal are perfect, and the ink point is the curve shown on the left. With few epochs the noise dominates the fit; with power-law curves the extrapolation then becomes accurate quickly. With exponential curves the model is wrong: individual predictions can be far off, although the fits may still rank the curves better than the naive prediction."
      controls={
        <>
          <Select label="true curves" value={shape} options={SHAPES} onChange={(v) => set({ shape: v })} />
          <NumberField
            label="crossing $\kappa$"
            value={crossing}
            onChange={(v) => set({ crossing: v })}
            min={0}
            max={1}
            step={0.05}
          />
          <NumberField
            label="noise sd"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={0.05}
            ladder={[0, 0.01, 0.02]}
          />
          <NumberField
            label="curve shown"
            value={curve}
            onChange={(v) => set({ curve: v })}
            min={0}
            max={N - 1}
            integer
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
        </>
      }
      readouts={[
        { label: 'fit: $a, b, c$', value: `${formatNumber(fit.a)}, ${formatNumber(fit.b)}, ${formatNumber(fit.c)}` },
        {
          label: 'this curve at $R$: predicted / true',
          value: `${formatNumber(predicted[curve])} / ${formatNumber(family.final[curve])}`,
        },
        {
          label: 'mean |error|: power law / loss at $t_0$',
          value: `${formatNumber(mae(predicted))} / ${formatNumber(mae(current))}`,
        },
        {
          label: 'Kendall $\\tau$ with the truth: power law / loss at $t_0$',
          value: `${formatNumber(kendallTau(predicted, family.final).statistic)} / ${formatNumber(kendallTau(current, family.final).statistic)}`,
        },
        {
          label: 'true final of the curve each picks / best',
          value: `${formatNumber(family.final[pickBy(predicted)])}, ${formatNumber(family.final[pickBy(current)])} / ${formatNumber(family.final[family.best])}`,
        },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 340}
          build={buildCurve}
          overlay={
            <DraggableLine
              colour={tk.tab2}
              axis="x"
              value={cutoff}
              onChange={(x) => set({ cutoff: Math.max(3, Math.min(R, Math.round(x))) })}
              min={3}
              max={R}
              step={1}
              label="$t_0$"
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={360 / 340} build={buildScatter} />
      </div>
    </FigureFrame>
  )
}
