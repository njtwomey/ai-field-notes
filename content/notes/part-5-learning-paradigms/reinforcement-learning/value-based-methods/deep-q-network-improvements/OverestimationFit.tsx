import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, SeedInput, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { overestimation, S_MAX, S_MIN, type TrueValue } from '../_shared/overestimation'

const TRUTHS: { value: TrueValue; label: string }[] = [
  { value: 'sine', label: '$V^*(s) = \\sin s$' },
  { value: 'bump', label: '$V^*(s) = 2 \\exp(-s^2)$' },
]

/**
 * Overestimation from fitted action values, after van Hasselt, Guez and Silver (2016, Figure 2): every action has the
 * true value V*(s); each action's estimate is a polynomial fitted at its own sampled states; the maximum over the
 * estimates sits above V*, and the double estimate (select with one set of fits, evaluate with another) does not.
 */
export function OverestimationFit() {
  const t = useTokens()
  const { values, set } = useParams({ truth: 'sine' as TrueValue, actions: 10, degree: 6, noise: 0, seed: 1 })
  const { truth, actions, degree, noise, seed } = values
  const r = useMemo(
    () => overestimation({ truth, actions, degree, noise, seed }),
    [truth, actions, degree, noise, seed],
  )
  const xLimits: [number, number] = [S_MIN, S_MAX]

  const buildValues = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            ...r.fits.map((y, a) => ({
              name: a === 0 ? 'fitted $Q(s, a)$, one curve per action' : `fit ${a + 1}`,
              x: r.s,
              y,
              colour: t.muted,
              width: 1,
            })),
            { name: 'true value $V^*(s)$', x: r.s, y: r.truth, colour: t.fg, width: 2 },
            { name: 'max over actions', x: r.s, y: r.maxEstimate, colour: t.tab0, width: 2 },
            { name: 'double estimate', x: r.s, y: r.doubleEstimate, colour: t.tab3, width: 2, dash: 'dashed' },
          ]),
          points([{ name: 'samples of action 1', x: r.samples.s, y: r.samples.q, colour: t.fg, size: 5 }]),
        ],
        { figure: fig, x: { label: 'state $s$', limits: xLimits }, y: { label: 'value', limits: [-2.5, 4] } },
      ),
    [r, t],
  )

  const buildErrors = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'zero', x: xLimits, y: [0, 0], colour: t.muted, dash: 'dashed', width: 1 },
            {
              name: 'max over actions $- V^*$',
              x: r.s,
              y: r.maxEstimate.map((v, i) => v - (r.truth[i] ?? 0)),
              colour: t.tab0,
              width: 2,
            },
            {
              name: 'double estimate $- V^*$',
              x: r.s,
              y: r.doubleEstimate.map((v, i) => v - (r.truth[i] ?? 0)),
              colour: t.tab3,
              width: 2,
              dash: 'dashed',
            },
          ]),
        ],
        { figure: fig, x: { label: 'state $s$', limits: xLimits }, y: { label: 'estimate $- V^*$', limits: [-2, 3] } },
      ),
    [r, t, xLimits],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Overestimation from fitted action values"
      caption="After van Hasselt, Guez and Silver (2016, Figure 2). Every action has the same true value $V^*(s)$ (ink), so the true maximum over actions is $V^*(s)$. Each action's estimate (grey) is a polynomial of the chosen degree, fitted by least squares to $V^*$ at the integer states from −6 to 6 with two neighbouring states left out, a different pair for each action; the dots are the samples of the first action. The fits err differently between the samples, and the maximum over them (blue) picks the largest error at every state, so it sits above $V^*$ almost everywhere. The double estimate (dashed) takes the action that maximises these fits and reads its value from a second set of fits made with other states left out; its errors have both signs. Bottom: each estimate minus $V^*$. Noise added to the samples raises the overestimate further, as does a more flexible polynomial."
      controls={
        <>
          <Choice label="true value" value={truth} options={TRUTHS} onChange={(v) => set({ truth: v })} width="auto" />
          <NumberField
            label="actions"
            value={actions}
            onChange={(v) => set({ actions: v })}
            min={2}
            max={20}
            step={1}
            integer
            ladder={[2, 5, 10]}
          />
          <NumberField
            label="polynomial degree"
            value={degree}
            onChange={(v) => set({ degree: v })}
            min={2}
            max={10}
            step={1}
            integer
            ladder={[4, 6, 9]}
          />
          <NumberField
            label="sample noise (sd)"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={1}
            step={0.05}
            ladder={[0, 0.1, 0.3]}
          />
          <SeedInput value={seed} onChange={(v) => set({ seed: v })} />
        </>
      }
      readouts={[
        { label: 'mean of max over actions $- V^*$', value: formatNumber(r.maxBias) },
        { label: 'mean of double estimate $- V^*$', value: formatNumber(r.doubleBias) },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={buildValues} />
      <ResponsiveChart aspect={720 / 200} narrowAspect={1.6} build={buildErrors} />
    </FigureFrame>
  )
}
