import { useCallback, useMemo } from 'react'
import { band, cartesian, lines } from 'omai-render/charts'
import { niceRange, type Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
  useSettled,
} from 'omai-render/react'
import { crossValidate, kFold, splitIndices } from 'omai-engine/learn/model-selection'
import { keyFromPath } from 'omai-engine/random'
import { mean, std } from 'omai-engine/stats'
import { fmt } from '../_shared/figure'
import { FoldGrid } from '../_shared/FoldGrid'
import { freshSineSample, ridgePolynomial, sineSample, testMse } from '../_shared/problems'

const avg = (v: number[]) => mean(v)
/** The fold models whose true error is measured, at most this many per cross-validation (the first ones). */
const SCORED_FOLDS = 10

type Inputs = { n: number; degree: number; noise: number; replicates: number; ks: number[] }

/** K-fold estimates and true errors over the replicate datasets, for each K. */
function study({ n, degree, noise, replicates, ks }: Inputs) {
  const learner = ridgePolynomial(degree)
  const fresh = freshSineSample(['k-fold/fresh'], noise, 500)
  const full: number[] = []
  const est = ks.map(() => [] as number[])
  const folds = ks.map(() => [] as number[])
  for (let r = 0; r < replicates; r++) {
    const { data } = sineSample(['k-fold', r, 'data'], n, noise)
    full.push(testMse(learner.fit(data), fresh))
    ks.forEach((k, j) => {
      const cv = crossValidate(learner, data, {
        cv: kFold(k, { shuffle: true }),
        scoring: 'neg_mean_squared_error',
        returnEstimator: true,
        key: keyFromPath(0, 'k-fold', r, 'cv', k),
      })
      est[j].push(-cv.mean.neg_mean_squared_error)
      folds[j].push(avg((cv.estimators ?? []).slice(0, SCORED_FOLDS).map((f) => testMse(f, fresh))))
    })
  }
  return {
    ks,
    full: avg(full),
    mean: est.map(avg),
    sd: est.map((e) => std(e, { ddof: 1 })),
    folds: folds.map(avg),
  }
}

/**
 * K-fold cross-validation of a polynomial fit for several K, repeated over datasets: the estimate's mean and spread
 * beside the true error of the fold models it averages and of the model fitted to all n points.
 */
export function KFoldBias() {
  const t = useTokens()
  const { values, set } = useParams({ n: 40, degree: 5, noise: 0.3, replicates: 60, k: 5 })
  const { n, degree, noise, replicates } = values
  const ks = useMemo(() => [2, 3, 5, 10, 20, n].filter((k, i, a) => k <= n && a.indexOf(k) === i), [n])
  const latest = useMemo<Inputs>(() => ({ n, degree, noise, replicates, ks }), [n, degree, noise, replicates, ks])
  const settled = useSettled(latest)
  const stale = settled !== latest
  const v = useMemo(() => study(settled), [settled])
  // Draw what the shown study was made with: its own list of K.
  const shownKs = v.ks
  const nearest = ks.reduce(
    (b, k) => (Math.abs(Math.log(k / values.k)) < Math.abs(Math.log(b / values.k)) ? k : b),
    ks[0],
  )
  const j = Math.max(0, shownKs.indexOf(nearest))
  const splits = useMemo(
    () => splitIndices(kFold(nearest, { shuffle: true }), { n }, keyFromPath(0, 'k-fold/grid')),
    [nearest, n],
  )
  const top = useHeldRange(
    niceRange([0, Math.max(1e-9, ...v.mean.map((m, i) => m + v.sd[i]), ...v.folds, v.full) * 1.04]),
    `${settled.n}/${settled.degree}/${settled.noise}`,
  )[1]
  const opacity = stale ? 0.4 : 1
  const build = useCallback(
    (fig: Figure) => {
      const at = shownKs.map((_, i) => i)
      const labels = shownKs.map((k) => (k === settled.n ? `${k} (LOO)` : String(k)))
      return cartesian(
        [
          band([
            {
              name: '±1 sd over datasets',
              x: at,
              lower: v.mean.map((m, i) => m - v.sd[i]),
              upper: v.mean.map((m, i) => m + v.sd[i]),
              colour: t.tab0,
              opacity: 0.2 * opacity,
            },
          ]),
          lines([
            { name: 'K-fold estimate (mean)', x: at, y: v.mean, colour: t.tab0, markers: true, opacity },
            { name: 'true error of the fold models', x: at, y: v.folds, colour: t.tab1, markers: true, opacity },
            {
              name: 'true error of the model on all n',
              x: [-0.5, shownKs.length - 0.5],
              y: [v.full, v.full],
              colour: t.fg,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          title: 'estimate and truth',
          x: {
            label: 'folds K',
            limits: [-0.5, shownKs.length - 0.5],
            ticks: { interval: 1 },
            format: (x) => (Number.isInteger(x) ? (labels[x] ?? '') : ''),
          },
          y: { label: 'mean squared error', limits: [0, top] },
        },
      )
    },
    [v, shownKs, settled.n, t, opacity, top],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The pessimistic bias of K-fold cross-validation"
      controls={
        <>
          <NumberField
            label="data points n"
            value={n}
            onChange={(x) => set({ n: x })}
            min={12}
            max={120}
            integer
            ladder={[20, 40, 80]}
            slider={false}
          />
          <NumberField
            label="polynomial degree"
            value={degree}
            onChange={(x) => set({ degree: x })}
            min={1}
            max={9}
            integer
            ladder={[1, 3, 5, 7]}
            slider={false}
          />
          <NumberField
            label="noise σ"
            value={noise}
            onChange={(x) => set({ noise: x })}
            min={0.05}
            max={1}
            step={0.05}
            slider={false}
          />
          <NumberField
            label="datasets drawn"
            value={replicates}
            onChange={(x) => set({ replicates: x })}
            min={10}
            max={400}
            integer
            ladder={[30, 60, 200]}
            slider={false}
          />
          <NumberField
            label="folds K shown"
            value={values.k}
            onChange={(x) => set({ k: x })}
            min={2}
            max={120}
            integer
            slider={false}
          />
        </>
      }
      readouts={[
        { label: 'training points per fold', value: `${n - Math.ceil(n / nearest)}–${n - Math.floor(n / nearest)}` },
        { label: `${nearest}-fold estimate (mean ± sd)`, value: `${fmt(v.mean[j])} ± ${fmt(v.sd[j])}` },
        { label: 'true error, fold models', value: fmt(v.folds[j]) },
        { label: 'true error, model on all n', value: fmt(v.full) },
      ]}
      caption={`Top: the folds of one shuffled ${nearest}-fold split of n = ${n} rows; each row of the grid is one fit, training on the blue cells and predicting the orange ones. Bottom: a degree-${degree} polynomial with a small ridge penalty, fitted to n points of y = sin(πx) + σε and cross-validated with K folds, repeated on ${replicates} datasets. The mean estimate (band: ±1 standard deviation over datasets) lies on the mean true error of the fold models it averages, each fitted to n(K − 1)/K points and measured on 500 fresh points. Both lie above the true error of the model fitted to all n points (dashed) when K is small, because each fold model sees less data; the gap closes as K grows towards n, leave-one-out (LOO). The spread over datasets is larger than the bias. Drag the line labelled K, or raise the degree to steepen the learning curve and widen the gap.`}
    >
      <div className="flex flex-col gap-2">
        <FoldGrid
          splits={splits}
          n={n}
          title={`${nearest}-fold assignment`}
          rowLabel="fit"
          rowHeight={Math.max(4, Math.min(22, 300 / nearest))}
        />
        <ResponsiveChart
          aspect={720 / 280}
          narrowAspect={1.3}
          build={build}
          overlay={
            <DraggableLine
              axis="x"
              value={j}
              onChange={(x) => set({ k: shownKs[Math.max(0, Math.min(shownKs.length - 1, Math.round(x)))] })}
              min={0}
              max={shownKs.length - 1}
              step={1}
              label="K"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
