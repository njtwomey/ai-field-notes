import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { asGenerated, withCorrelatedFeatures, xy } from 'omai-engine/data'
import { Generator, keyFromPath, type Key } from 'omai-engine/random'
import {
  add,
  matmul,
  mean,
  reshape,
  square,
  sub,
  tensor,
  toFlat,
  transpose,
  zeros,
  type Value,
} from 'omai-engine/tensor'
import { useSettled } from '../../_shared/figureHooks'
import { bestSubsets, membersOf, sizeOf, stepwiseSubsets, subsetTable, type SubsetTable } from '../_shared/subsets'

/** Ten predictors, three of them active. */
const WEIGHTS = [3, 1.5, 0, 0, 2, 0, 0, 0, 0, 0]
const P = WEIGHTS.length
const NOISE = 3
const TEST = 4000
const SIZES = Array.from({ length: P + 1 }, (_, k) => k)

const fmt = (v: number) => formatNumber(Number(v.toPrecision(3)))

/**
 * n rows of d standard-normal features, AR(1)-correlated along the feature index (corr(x_j, x_k) = ρ^|j − k|, by
 * `withCorrelatedFeatures`), and targets y = Xw + σε with ε ~ N(0, 1).
 */
function linearRegressionData(key: Key, n: number, weights: readonly number[], noise: number, correlation: number) {
  const g = new Generator(key)
  const raw = g.normal([n, weights.length])
  const x = withCorrelatedFeatures(asGenerated(xy(raw, zeros([n]))), { rho: correlation }).data.x
  const y = add(matmul(x, tensor(weights)), g.normal([n], 0, noise))
  return { x, y }
}

/**
 * Mean squared error on (x, y) of the fits of some subsets (bit masks into the table), each with its intercept: one
 * column of predictions XW + b per fit, scored in one tensor expression.
 */
function errors(x: Value, y: Value, table: SubsetTable, masks: readonly number[]) {
  const n = x.shape[0] ?? 0
  const w = transpose(tensor(masks.map((m) => Array.from(table.coef[m]))))
  const b = reshape(tensor(masks.map((m) => table.intercept[m])), [1, masks.length])
  const predictions = add(matmul(x, w), b)
  return Array.from(toFlat(mean(square(sub(reshape(y, [n, 1]), predictions)), 0)))
}

/**
 * Best subset against forward and backward stepwise selection on ten correlated predictors: the training residual sum
 * of squares of every subset against its size, and the true error of each method's model at each size.
 */
export function SubsetSearch() {
  const { values: state, set } = useParams({ n: 40, correlation: 0.6, seed: 1 })
  const { n, correlation, seed } = state

  // The 1,024 fits rerun once the controls come to rest.
  const inputs = useMemo(() => ({ n, correlation, seed }), [n, correlation, seed])
  const settled = useSettled(inputs)
  const r = useMemo(() => {
    const train = linearRegressionData(
      keyFromPath(0, 'best-subset', settled.seed, 'train'),
      settled.n,
      WEIGHTS,
      NOISE,
      settled.correlation,
    )
    const test = linearRegressionData(keyFromPath(0, 'best-subset', 'test'), TEST, WEIGHTS, NOISE, settled.correlation)
    // Every subset fitted once; best subset and the greedy searches read the table.
    const table = subsetTable(train.x, train.y)
    const best = bestSubsets(table)
    const forward = stepwiseSubsets(table, 'forward')
    const backward = stepwiseSubsets(table, 'backward')
    const masks = Array.from({ length: table.rss.length }, (_, m) => m)
    const perN = (ms: readonly number[]) => ms.map((m) => table.rss[m] / settled.n)
    return {
      all: { sizes: masks.map(sizeOf), rss: perN(masks) },
      best: { rss: perN(best), test: errors(test.x, test.y, table, best) },
      forward: { rss: perN(forward), test: errors(test.x, test.y, table, forward), sets: forward },
      backward: { rss: perN(backward), test: errors(test.x, test.y, table, backward), sets: backward },
      bestSets: best,
    }
  }, [settled])
  const stale = settled !== inputs

  const view = useMemo(() => {
    const misses = (sets: number[]) => SIZES.filter((k) => sets[k] !== r.bestSets[k]).join(', ') || 'none'
    const argmin = (v: number[]) => v.reduce((b, x, i) => (x < v[b] ? i : b), 0)
    return {
      forwardMisses: misses(r.forward.sets),
      backwardMisses: misses(r.backward.sets),
      bestK: argmin(r.best.test),
      forwardK: argmin(r.forward.test),
      backwardK: argmin(r.backward.test),
      bestMembers: membersOf(r.bestSets[3], P),
    }
  }, [r])

  const t = useTokens()
  const opacity = stale ? 0.4 : 1
  const methods = useCallback(
    (key: 'rss' | 'test') =>
      lines([
        { name: 'best subset', x: SIZES, y: r.best[key], colour: t.fg, width: 2, markers: true, opacity },
        { name: 'forward stepwise', x: SIZES, y: r.forward[key], colour: t.tab0, width: 2, markers: true, opacity },
        {
          name: 'backward stepwise',
          x: SIZES,
          y: r.backward[key],
          colour: t.tab1,
          width: 2,
          dash: 'dashed',
          markers: true,
          opacity,
        },
      ]),
    [r, opacity, t],
  )
  const buildRss = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            { name: 'every subset', x: r.all.sizes, y: r.all.rss, colour: t.muted, size: 4, opacity: 0.45 * opacity },
          ]),
          methods('rss'),
        ],
        { figure: fig, x: { label: 'subset size k', limits: [-0.3, P + 0.3] }, y: { label: 'training RSS / n' } },
      ),
    [r, methods, opacity, t],
  )
  const buildError = useCallback(
    (fig: Figure) =>
      cartesian([methods('test')], {
        figure: fig,
        x: { label: 'subset size k', limits: [-0.3, P + 0.3] },
        y: { label: 'true error' },
      }),
    [methods],
  )
  const chosen = (label: string, k: number, v: number[]) => ({ label, value: `k = ${k}, true error ${fmt(v[k])}` })
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Every subset, the best ones and the greedy ones"
      caption={`Least squares on subsets of 10 standard-normal predictors, neighbours correlated ρ, with true coefficients (3, 1.5, 0, 0, 2, 0, …, 0) and noise of standard deviation ${NOISE}. Top: the training residual sum of squares over n of all 1,024 subsets (grey), plotted against their size; best subset is the lower envelope, and forward and backward stepwise follow their own sequences. Bottom: the true error of each method's model of each size, measured on ${TEST} fresh rows. The training error falls with every predictor added; the true error is smallest near the three true predictors. Raise ρ to make the greedy searches miss the best subset more often.`}
      controls={
        <>
          <NumberField
            label="training rows n"
            value={n}
            onChange={(v) => set({ n: v })}
            min={15}
            max={400}
            integer
            ladder={[20, 40, 100, 400]}
            slider={false}
          />
          <NumberField
            label="neighbour correlation ρ"
            value={correlation}
            onChange={(v) => set({ correlation: v })}
            min={0}
            max={0.9}
            step={0.1}
          />
          <NumberField
            label="data set (seed)"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            integer
            ladder={[1, 2, 3]}
            slider={false}
          />
        </>
      }
      readouts={[
        { label: 'sizes where forward stepwise misses the best subset', value: view.forwardMisses },
        { label: 'sizes where backward stepwise misses it', value: view.backwardMisses },
        chosen('best size for best subset', view.bestK, r.best.test),
        chosen('best size for forward stepwise', view.forwardK, r.forward.test),
        chosen('best size for backward stepwise', view.backwardK, r.backward.test),
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={720 / 270} narrowAspect={1.4} build={buildRss} />
        <ResponsiveChart aspect={720 / 180} narrowAspect={2} build={buildError} />
      </div>
    </FigureFrame>
  )
}
