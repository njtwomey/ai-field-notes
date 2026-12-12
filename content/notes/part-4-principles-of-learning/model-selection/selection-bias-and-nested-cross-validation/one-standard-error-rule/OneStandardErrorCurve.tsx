import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  type ReadoutItem,
  Readouts,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { defineEstimator, requireVerb, rowsOf, type LearnData } from 'omai-engine/learn'
import { gridSearchCV, kFold, oneStandardErrorRule } from 'omai-engine/learn/model-selection'
import { linearModel } from 'omai-engine/linear'
import { meanSquaredError } from 'omai-engine/metrics'
import { Generator, keyFromPath } from 'omai-engine/random'
import { mean, std } from 'omai-engine/stats'
import { add, fromStorage, matmul, type TensorLike } from 'omai-engine/tensor'
import { useSettled } from '../../_shared/figureHooks'

const D = 30
const TEST = 20000
/** True coefficients 0.85^(j−1): a few inputs matter, most only a little. */
const BETA = Array.from({ length: D }, (_, j) => 0.85 ** j)
/** Eleven penalties, half a decade apart, from 0.01 to 1000. */
const LAMBDAS = [0.01, 0.0316, 0.1, 0.316, 1, 3.16, 10, 31.6, 100, 316, 1000]

/** The hyperparameters of `ridge`. */
interface RidgeHyper {
  readonly l2: number
}

/**
 * Ridge regression with penalty `l2` on the summed squared error (scikit-learn's `Ridge(alpha=l2)`). omai's
 * `linearModel` scales its penalty per sample, so each fit uses alpha = l2 / n for the n rows it is given.
 */
const ridge = defineEstimator(
  {
    name: 'ridge',
    kind: 'regressor',
    fit: (data: LearnData, h: RidgeHyper, options) =>
      linearModel({ family: 'gaussian', alpha: h.l2 / rowsOf(data.x) }).fit(data, { ...options, explain: false })
        .params,
    methods: (params, h: RidgeHyper) => {
      const predict = requireVerb(linearModel({ family: 'gaussian', alpha: h.l2 }).revive(params), 'predict', 'ridge')
      return { predict: (x: TensorLike) => predict(x), nFeaturesIn: D }
    },
  },
  { l2: 1 },
)

/** `rows` rows of x ~ N(0, I_30) and y = xᵀβ + ε with ε ~ N(0, 1), from the keys `[...path, 'x' | 'e']`. */
function draw(path: readonly (string | number)[], rows: number) {
  const x = fromStorage(
    Float64Array.from(new Generator(keyFromPath(0, ...path, 'x')).normal([rows, D]).data),
    [rows, D],
    'float64',
  )
  const e = new Generator(keyFromPath(0, ...path, 'e')).normal([rows])
  return { x, y: add(matmul(x, BETA), e) }
}

/** Readouts in titled groups: a muted heading over each group's pairs. */
function ReadoutGroups({ groups }: { groups: readonly { title: string; items: readonly ReadoutItem[] }[] }) {
  return (
    <div className="flex flex-wrap gap-x-8 gap-y-3">
      {groups.map((g) => (
        <div key={g.title} className="flex flex-col gap-1">
          <p className="text-xs text-muted-foreground">{g.title}</p>
          <Readouts items={g.items} />
        </div>
      ))}
    </div>
  )
}

/** The K-fold curve of a ridge penalty with standard-error bars, the minimum and the one-standard-error choice. */
export function OneStandardErrorCurve() {
  const { values: state, set } = useParams({ seed: 1, n: 60, folds: 10 })
  const tk = useTokens()
  // The study (about 0.2 s) reruns once a field stops changing, not on every step.
  const latest = useMemo(
    () => ({ seed: state.seed, n: state.n, folds: state.folds }),
    [state.seed, state.n, state.folds],
  )
  const settled = useSettled(latest)
  const stale = settled !== latest
  const { seed, n, folds } = settled
  const r = useMemo(() => {
    const s = `one-se/${seed}`
    const train = draw([s, 'train'], n)
    const test = draw(['one-se', 'test'], TEST)
    // Every penalty is cross-validated on the same folds.
    const search = gridSearchCV(ridge, { l2: LAMBDAS }, train, {
      cv: kFold(folds, { shuffle: true }),
      scoring: 'neg_mean_squared_error',
      refit: false,
      key: keyFromPath(0, s, 'folds'),
    })
    const foldErrors = (search.splitTestScores.neg_mean_squared_error ?? []).map((f) => f.map((v) => -v))
    const cv = foldErrors.map((f) => mean(f))
    // The standard error of each mean: the sample standard deviation over the K folds over √K.
    const se = foldErrors.map((f) => std(f, { ddof: 1 }) / Math.sqrt(f.length))
    const best = cv.indexOf(Math.min(...cv))
    const threshold = cv[best] + se[best]
    // The simplest penalty within one standard error of the best: larger λ is simpler.
    const chosen = oneStandardErrorRule(
      cv.map((v) => -v),
      se,
      { complexity: LAMBDAS.map((l) => -l) },
    )
    const truth = LAMBDAS.map((l2) => {
      const predict = requireVerb(ridge.with({ l2 }).fit(train), 'predict', 'OneStandardErrorCurve')
      return meanSquaredError(test.y, predict(test.x)).estimate.value
    })
    return { cv, se, eligible: cv.map((v) => v <= threshold), best, chosen, threshold, truth }
  }, [seed, n, folds])
  const view = useMemo(() => {
    // The ±1 SE bars as one curve broken by NaN between bars.
    const bars = {
      x: LAMBDAS.flatMap((l) => [l, l, Number.NaN]),
      y: LAMBDAS.flatMap((_, i) => [r.cv[i] - r.se[i], r.cv[i] + r.se[i], Number.NaN]),
    }
    const inside = LAMBDAS.map((_, i) => i).filter((i) => r.eligible[i])
    const oracle = r.truth.indexOf(Math.min(...r.truth))
    return { bars, inside, oracle }
  }, [r])
  const at = (i: number) => `λ = ${formatNumber(LAMBDAS[i])}`
  const build = useCallback(
    (fig: Figure) => {
      const opacity = stale ? 0.4 : 1
      return cartesian(
        [
          lines([
            { name: '±1 SE', ...view.bars, colour: tk.tab0, width: 1, opacity },
            { name: `${folds}-fold CV`, x: LAMBDAS, y: r.cv, colour: tk.tab0, markers: true, opacity },
            { name: 'true error', x: LAMBDAS, y: r.truth, colour: tk.fg, opacity },
          ]),
          ...(view.inside.length > 0
            ? [
                points([
                  {
                    name: 'within one SE of the minimum',
                    x: view.inside.map((i) => LAMBDAS[i]),
                    y: view.inside.map((i) => r.cv[i]),
                    colour: tk.tab1,
                    size: 10,
                    opacity,
                  },
                ]),
              ]
            : []),
          referenceLines(
            { y: [{ value: r.threshold, label: 'minimum + 1 SE' }] },
            { colour: tk.muted, dash: 'dashed' },
          ),
          referenceLines({ x: [{ value: LAMBDAS[r.best], label: 'CV min' }] }, { colour: tk.tab0, dash: 'dashed' }),
          referenceLines(
            { x: [{ value: LAMBDAS[r.chosen], label: '1-SE choice' }] },
            { colour: tk.tab1, dash: 'dashed' },
          ),
        ],
        {
          figure: fig,
          x: { label: 'ridge penalty λ (larger is simpler)', scale: 'log' },
          y: { label: 'mean squared error' },
        },
      )
    },
    [r, view, folds, stale, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The one-standard-error rule on a ridge path"
      controls={
        <>
          <NumberField
            label="data set (seed)"
            value={state.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            integer
            ladder={[1, 2, 3, 4]}
            slider={false}
          />
          <NumberField
            label="training rows n"
            value={state.n}
            onChange={(v) => set({ n: v })}
            min={40}
            max={400}
            integer
            ladder={[40, 60, 120, 400]}
            slider={false}
          />
          <NumberField
            label="folds K"
            value={state.folds}
            onChange={(v) => set({ folds: v })}
            min={3}
            max={20}
            integer
            ladder={[3, 5, 10, 20]}
            slider={false}
          />
        </>
      }
      caption={`Ridge regression on n rows of ${D} standard-normal inputs with true coefficients 0.85^(j−1) and unit noise, cross-validated over eleven penalties with K folds (the same folds for every penalty). Each K-fold error carries a bar of ±1 standard error, the standard deviation of its K fold errors over √K. The dashed horizontal line is the threshold, the minimum plus its standard error; the highlighted points lie under it, and the rule picks the largest penalty among them. The curve without bars or points is the true error of each ridge fit to all n rows, measured on ${TEST} fresh rows. The defaults are the worked example: the minimum is at λ = 3.16 and the rule moves one step to λ = 10, which costs 0.14 of true error. Change the seed to see the two choices move between data sets, and raise n to see the bars shrink and the choices draw together.`}
    >
      <div className="flex flex-col gap-3">
        <ResponsiveChart aspect={720 / 280} build={build} />
        <ReadoutGroups
          groups={[
            {
              title: 'K-fold minimum',
              items: [
                { label: 'penalty', value: at(r.best) },
                { label: 'CV ± SE', value: `${formatNumber(r.cv[r.best])} ± ${formatNumber(r.se[r.best])}` },
                { label: 'true error', value: formatNumber(r.truth[r.best]) },
              ],
            },
            {
              title: 'one-standard-error choice',
              items: [
                { label: 'penalty', value: at(r.chosen) },
                { label: 'CV (threshold)', value: `${formatNumber(r.cv[r.chosen])} (${formatNumber(r.threshold)})` },
                { label: 'true error', value: formatNumber(r.truth[r.chosen]) },
              ],
            },
            {
              title: 'best possible',
              items: [
                { label: 'penalty', value: at(view.oracle) },
                { label: 'true error', value: formatNumber(r.truth[view.oracle]) },
              ],
            },
          ]}
        />
      </div>
    </FigureFrame>
  )
}
