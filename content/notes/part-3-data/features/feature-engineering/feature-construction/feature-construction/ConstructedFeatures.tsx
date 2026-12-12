import { useCallback, useMemo, useState } from 'react'
import { cartesian, histogram, points } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Select, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { pipeline, type Estimator } from 'omai-engine/learn'
import { crossValidate, kFold } from 'omai-engine/learn/model-selection'
import { polynomialFeatures } from 'omai-engine/learn/preprocessing'
import { linearModel } from 'omai-engine/linear'
import { Generator, keyFromPath } from 'omai-engine/random'
import { add, item, mul, sin, square, stack, sub, take, toFlat, variance, type Value } from 'omai-engine/tensor'

const PANEL = 280

const SETS = [
  { value: 'raw', label: 'raw: x₁, x₂, x₃' },
  { value: 'products', label: 'raw + pairwise products' },
  { value: 'degree2', label: 'all monomials of degree ≤ 2' },
  { value: 'degree3', label: 'all monomials of degree ≤ 3' },
  { value: 'constructed', label: 'constructed: sin πx₁, x₂², x₃, x₁x₂' },
] as const
type SetKey = (typeof SETS)[number]['value']
const SHORT = ['raw', '+ products', 'degree ≤ 2', 'degree ≤ 3', 'constructed']
const positions = SETS.map((_, i) => i)

const AGAINST = [
  { value: 'x1', label: 'x₁' },
  { value: 'x2', label: 'x₂' },
  { value: 'x1x2', label: 'x₁x₂' },
] as const

/** A range fitted to the data once per key and held while the data change under the same key (aifn `hold: 'initial'`). */
function useHeldInitial(fit: Range, key: string): Range {
  const [held, setHeld] = useState({ key, range: fit })
  if (held.key !== key) {
    setHeld({ key, range: fit })
    return fit
  }
  return held.range
}

const column = (x: Value, j: number) => take(x, j, 1)

/** The inputs a feature set gives the linear model, and the model (with any expansion) that fits on them. */
function featureSet(key: SetKey, x: Value): { x: Value; model: Estimator; width: number } {
  const ols = linearModel()
  const expanded = (expansion: Estimator) =>
    pipeline([
      ['expand', expansion],
      ['ols', ols],
    ])
  if (key === 'raw') return { x, model: ols, width: 3 }
  if (key === 'products')
    return { x, model: expanded(polynomialFeatures({ degree: 2, interactionOnly: true })), width: 6 }
  if (key === 'degree2') return { x, model: expanded(polynomialFeatures({ degree: 2 })), width: 9 }
  if (key === 'degree3') return { x, model: expanded(polynomialFeatures({ degree: 3 })), width: 19 }
  const [x1, x2, x3] = [column(x, 0), column(x, 1), column(x, 2)]
  const built = stack([sin(mul(x1, Math.PI)), square(x2), x3, mul(x1, x2)], 1)
  return { x: built, model: ols, width: 4 }
}

/** Linear regression on five feature sets built from the same three inputs, scored by cross-validated R². */
export function ConstructedFeatures() {
  const { values, set } = useParams({
    features: 'raw' as SetKey,
    against: 'x1' as (typeof AGAINST)[number]['value'],
    interaction: 1.5,
    noise: 0.1,
    n: 300,
    seed: 1,
  })
  const { features, against, interaction, noise, n, seed } = values
  // aifn's interactionTask, composed: three independent U(−1, 1) inputs, the target
  // f = sin(πx₁) + x₂² + ½x₃ + γx₁x₂ and y = f + noise · N(0, 1), the inputs and the noise from their own seeded streams.
  const data = useMemo(() => {
    const x = new Generator(keyFromPath(0, `feature-construction/${seed}`, 'rows')).uniform([n, 3], -1, 1)
    const [x1, x2, x3] = [column(x, 0), column(x, 1), column(x, 2)]
    const f = add(add(add(sin(mul(x1, Math.PI)), square(x2)), mul(x3, 0.5)), mul(mul(x1, x2), interaction))
    const e = new Generator(keyFromPath(0, `feature-construction/${seed}`, 'noise')).normal([n], 0, 1)
    return {
      x,
      y: Float64Array.from(toFlat(add(f, mul(e, noise)))),
      f: Float64Array.from(toFlat(f)),
    }
  }, [n, interaction, noise, seed])
  const scores = useMemo(
    () =>
      SETS.map(({ value }) => {
        const { x, model, width } = featureSet(value, data.x)
        const cv = crossValidate(
          model,
          { x, y: data.y },
          {
            cv: kFold(5, { shuffle: true }),
            scoring: 'r2',
            returnEstimator: true,
            key: keyFromPath(0, `feature-construction/cv/${seed}`),
          },
        )
        // Out-of-fold predictions: each row predicted by the fold model fitted without it.
        const oof = new Float64Array(data.y.length).fill(NaN)
        cv.folds.forEach((fold, i) => {
          const predict = cv.estimators?.[i]?.predict
          if (predict === undefined) return
          const predicted = toFlat(predict(take(x, fold.test, 0)))
          fold.test.forEach((row, j) => {
            oof[row] = predicted[j] ?? NaN
          })
        })
        return { r2: cv.mean['r2'] ?? NaN, width, oof }
      }),
    [data, seed],
  )
  // The best R² any model can reach: the share of the target's variance that is signal, Var f / (Var f + noise²).
  const ceiling = useMemo(() => {
    const signal = item(variance(data.f))
    return signal / (signal + noise * noise)
  }, [data, noise])
  const chosen = SETS.findIndex((s) => s.value === features)
  const residual = useMemo(() => {
    const r = toFlat(sub(data.y, scores[chosen].oof))
    const [x1, x2] = [column(data.x, 0), column(data.x, 1)]
    const axis = against === 'x1' ? x1 : against === 'x2' ? x2 : mul(x1, x2)
    return { x: toFlat(axis), r }
  }, [data, scores, chosen, against])

  const ry = useHeldInitial(niceRange(padRange(extentOf(residual.r) ?? [-1, 1], 0.05)), features)
  const tk = useTokens()
  const scoreChart = useCallback(
    (fig: Figure) => {
      const others = positions.filter((i) => i !== chosen)
      return cartesian(
        [
          histogram(others, {
            name: 'other sets',
            bins: others.flatMap((k) => [k - 0.3, k + 0.3]),
            weights: scores.filter((_, i) => i !== chosen).map((s) => Math.max(0, s.r2)),
            colour: tk.muted,
            opacity: 0.7,
          }),
          histogram([chosen], {
            name: 'chosen set',
            bins: [chosen - 0.3, chosen + 0.3],
            weights: [Math.max(0, scores[chosen].r2)],
            colour: tk.tab0,
            opacity: 1,
          }),
        ],
        {
          figure: fig,
          title: 'Cross-validated R² by feature set',
          x: {
            label: 'feature set',
            limits: [-0.5, SETS.length - 0.5],
            ticks: { interval: 1 },
            format: (v) => SHORT[Math.round(v)] ?? '',
          },
          y: { label: 'cross-validated R²', limits: [0, 1] },
        },
      )
    },
    [chosen, scores, tk],
  )
  const residualChart = useCallback(
    (fig: Figure) =>
      cartesian([points([{ name: 'residual', x: residual.x, y: residual.r, colour: tk.tab0, size: 4 }])], {
        figure: fig,
        title: 'Residuals of the chosen set',
        x: { label: AGAINST.find((a) => a.value === against)?.label ?? '' },
        y: { label: 'out-of-fold residual', limits: ry },
      }),
    [residual, against, ry, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Constructing the features a linear model needs"
      caption="The target is y = sin(πx₁) + x₂² + ½x₃ + γx₁x₂ + noise, with three independent inputs uniform on [−1, 1]. Each bar is the 5-fold cross-validated R² of ordinary least squares on one feature set built from the same three inputs. The constructed set has four features chosen from the target's structure; the degree-3 expansion reaches a similar score with nineteen. Right: the out-of-fold residuals of the chosen set against an input. A trend in the residuals is structure the features have not captured: a sine-shaped curve against x₁ and a slope against x₁x₂ for the raw features."
      controls={
        <>
          <Select label="feature set" value={features} options={SETS} onChange={(v) => set({ features: v })} />
          <Select label="residuals against" value={against} options={AGAINST} onChange={(v) => set({ against: v })} />
          <NumberField
            label="interaction strength γ"
            value={interaction}
            onChange={(v) => set({ interaction: v })}
            min={-2}
            max={2}
            step={0.1}
          />
          <NumberField label="noise sd" value={noise} onChange={(v) => set({ noise: v })} min={0} max={1} step={0.05} />
          <NumberField
            label="rows"
            value={n}
            onChange={(v) => set({ n: v })}
            min={40}
            max={3000}
            integer
            ladder={[100, 300, 1000]}
            slider={false}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            integer
            slider={false}
          />
        </>
      }
      readouts={[
        { label: 'features', value: String(scores[chosen].width) },
        { label: 'cross-validated R²', value: formatNumber(scores[chosen].r2) },
        { label: 'noise ceiling of R²', value: formatNumber(ceiling) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / PANEL} narrowAspect={350 / PANEL} build={scoreChart} />
        <ResponsiveChart className="min-w-0" aspect={720 / PANEL} narrowAspect={350 / PANEL} build={residualChart} />
      </div>
    </FigureFrame>
  )
}
