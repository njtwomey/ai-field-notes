import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Toggle, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitScalingLaw, type ScalingLaw, scalingLawLoss } from 'omai-engine/stats'
import { CHINCHILLA_REFIT, powerOfTen, syntheticRuns } from '../_shared/scaling-laws'

/** Model sizes of the small runs, and the held-out run ten times larger than the largest. */
const SIZES = [2e7, 5e7, 1e8, 2e8, 5e8]
const TOKENS_PER_PARAM = [2.5, 5, 10, 20, 40, 80]
const HELD_N = 5e9
const HELD_RATIO = 20
/** Tokens per parameter along each drawn curve, from 1 to 100. */
const CURVE = Array.from({ length: 41 }, (_, i) => 10 ** (i / 20))

const curveOf = (law: ScalingLaw, n: number) => ({
  x: CURVE.map((r) => 6 * n * r * n),
  y: CURVE.map((r) => scalingLawLoss(law, n, r * n)),
})

/** A loss law fitted to synthetic runs of small models, extrapolated to a run ten times larger. */
export function ScalingLawFit() {
  const t = useTokens()
  const { values, set } = useParams({ sizes: 4, irreducible: true as boolean, noise: 0.01, seed: 1 })
  const used = useMemo(() => SIZES.slice(0, values.sizes), [values.sizes])
  const largest = used[used.length - 1]
  const seed = Math.max(0, Math.round(values.seed))

  const runs = useMemo(
    () => syntheticRuns(CHINCHILLA_REFIT, SIZES, TOKENS_PER_PARAM, values.noise, seed),
    [values.noise, seed],
  )
  const held = useMemo(
    () => syntheticRuns(CHINCHILLA_REFIT, [HELD_N], [HELD_RATIO], values.noise, seed + 1000)[0],
    [values.noise, seed],
  )
  const inFit = useMemo(() => runs.filter((r) => r.n <= largest), [runs, largest])
  const outOfFit = useMemo(() => runs.filter((r) => r.n > largest), [runs, largest])
  const fitted = useMemo(() => fitScalingLaw(inFit, { irreducible: values.irreducible }), [inFit, values.irreducible])
  const predicted = scalingLawLoss(fitted, held.n, held.d)

  const curves = useMemo(() => {
    const fittedCurves = used.map((n) => curveOf(fitted, n))
    return {
      fitted: {
        x: fittedCurves.flatMap((c) => [...c.x, Number.NaN]),
        y: fittedCurves.flatMap((c) => [...c.y, Number.NaN]),
      },
      held: curveOf(fitted, HELD_N),
      truth: curveOf(CHINCHILLA_REFIT, HELD_N),
    }
  }, [fitted, used])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'fitted law at the fitted sizes',
              x: curves.fitted.x,
              y: curves.fitted.y,
              colour: t.tab0,
              width: 1.5,
            },
            {
              name: 'fitted law at $5 \\times 10^9$ parameters',
              x: curves.held.x,
              y: curves.held.y,
              colour: t.tab1,
              width: 2,
            },
            {
              name: 'true law at $5 \\times 10^9$ parameters',
              x: curves.truth.x,
              y: curves.truth.y,
              colour: t.muted,
              width: 1.5,
              dash: 'dashed',
            },
          ]),
          points([
            {
              name: 'runs in the fit',
              x: inFit.map((r) => 6 * r.n * r.d),
              y: inFit.map((r) => r.loss),
              colour: t.tab0,
            },
            ...(outOfFit.length > 0
              ? [
                  {
                    name: 'runs left out',
                    x: outOfFit.map((r) => 6 * r.n * r.d),
                    y: outOfFit.map((r) => r.loss),
                    colour: t.muted,
                  },
                ]
              : []),
            {
              name: 'held-out run',
              x: [6 * held.n * held.d],
              y: [held.loss],
              colour: t.fg,
              symbol: 'diamond',
              size: 11,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'training compute $C = 6ND$ (FLOPs, log scale)', scale: 'log', limits: [1e15, 1e22] },
          y: { label: 'loss (nats per token, log scale)', scale: 'log', limits: [2, 7] },
        },
      ),
    [curves, inFit, outOfFit, held, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Fitting a scaling law and extrapolating it"
      caption={`Each round point is a synthetic training run: a model of $2 \\times 10^7$ to $5 \\times 10^8$ parameters trained on 2.5 to 80 tokens per parameter, its final loss drawn from the refitted Chinchilla law with Gaussian noise. The law $L(N, D) = E + A/N^\\alpha + B/D^\\beta$ is fitted to the runs of the smallest sizes by nonlinear least squares on the log loss, then extrapolated to a held-out run of $5 \\times 10^9$ parameters on $10^{11}$ tokens (the diamond): ten times the largest model size and 25 times the compute of the largest run drawn. Points left out of the fit are faint. Without the irreducible term $E$, the fit bends too little and predicts a loss far below the held-out run.`}
      controls={
        <>
          <Choice
            label="sizes in the fit"
            value={values.sizes}
            options={[2, 3, 4, 5].map((k) => ({ value: k, label: `smallest ${k}` }))}
            onChange={(v) => set({ sizes: v })}
            width="auto"
          />
          <Toggle
            label="fit an irreducible term $E$"
            value={values.irreducible}
            onChange={(v) => set({ irreducible: v })}
          />
          <NumberField
            label="noise sd (nats)"
            value={values.noise}
            onChange={(v) => set({ noise: Math.min(0.1, Math.max(0, v)) })}
            min={0}
            max={0.1}
            step={0.005}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'fitted E', value: formatNumber(fitted.E) },
        { label: 'fitted $\\alpha, \\beta$', value: `${formatNumber(fitted.alpha)}, ${formatNumber(fitted.beta)}` },
        { label: 'held-out compute', value: `${powerOfTen(6 * held.n * held.d)} FLOPs` },
        { label: 'predicted / measured loss', value: `${formatNumber(predicted)} / ${formatNumber(held.loss)}` },
        { label: 'extrapolation error (nats)', value: formatNumber(predicted - held.loss) },
      ]}
    >
      <ResponsiveChart aspect={720 / 320} narrowAspect={1.2} build={build} />
    </FigureFrame>
  )
}
