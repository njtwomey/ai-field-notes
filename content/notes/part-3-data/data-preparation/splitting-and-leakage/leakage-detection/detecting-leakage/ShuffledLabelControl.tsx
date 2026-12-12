import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, lines, polygons, type Polygon } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { makeScorer, pipeline } from 'omai-engine/learn'
import { crossValidate, stratifiedKFold } from 'omai-engine/learn/model-selection'
import { targetEncoder } from 'omai-engine/learn/preprocessing'
import { linearModel } from 'omai-engine/linear'
import { rocAucScore } from 'omai-engine/metrics'
import { Generator, keyFromPath } from 'omai-engine/random'

const PROCEDURES = ['encoder fitted on all rows', 'encoder fitted inside each fold']
const WIDTH = 0.34
const BASE = 0.3
const POSITIONS = [0, 1]
const SHUFFLES = 5
/** The AUC of the fitted probability of the positive class (the model's mean response). */
const AUROC = makeScorer(rocAucScore, { name: 'auroc', response: 'predict' })

/**
 * `rows` rows with one categorical feature of `categories` levels. Each level has an effect drawn from a normal
 * distribution with standard deviation `signal`; a row is positive when its level's effect plus unit noise is above 0.
 */
function categoricalData(seed: number, rows: number, categories: number, signal: number) {
  const s = `shuffled-label-control/${seed}`
  const level = Array.from(new Generator(keyFromPath(0, s, 'level')).integers(0, categories, [rows]).data)
  const effect = new Generator(keyFromPath(0, s, 'effect')).normal([categories]).data
  const noise = new Generator(keyFromPath(0, s, 'noise')).normal([rows]).data
  // The category's index is its code: one column of category codes.
  const x = level.map((c) => [c])
  const y = level.map((c, i) => (signal * effect[c] + noise[i] > 0 ? 1 : 0))
  // Five independent shuffles of the labels, for the control.
  const shuffled = Array.from({ length: SHUFFLES }, (_, r) =>
    Array.from(new Generator(keyFromPath(0, s, 'shuffle', r)).permutation(rows).data, (j) => y[j]),
  )
  return { x, y, shuffled, s }
}

/** The value, once it has stopped changing for `ms` milliseconds (the scores run on release, not on every drag step). */
function useSettled<T>(value: T, ms = 200): T {
  const [settled, setSettled] = useState(value)
  useEffect(() => {
    const id = setTimeout(() => setSettled(value), ms)
    return () => clearTimeout(id)
  }, [value, ms])
  return settled
}

/** Bars from BASE to each height, centred on the positions, as filled rectangles in data units. */
function barShapes(xs: readonly number[], heights: readonly number[], name: string, colour: string): Polygon[] {
  return xs.map((x, i) => {
    const h = heights[i] ?? BASE
    return {
      name,
      colour,
      opacity: 1,
      edges: false,
      points: [
        [x - WIDTH / 2, BASE],
        [x + WIDTH / 2, BASE],
        [x + WIDTH / 2, h],
        [x - WIDTH / 2, h],
      ],
    }
  })
}

/** Cross-validated AUC of target encoding plus logistic regression, with true and with shuffled labels. */
export function ShuffledLabelControl() {
  const { values, set } = useParams({ rows: 400, categories: 100, signal: 1, seed: 1 })
  const latest = useMemo(
    () => ({ rows: values.rows, categories: values.categories, signal: values.signal, seed: values.seed }),
    [values.rows, values.categories, values.signal, values.seed],
  )
  const settled = useSettled(latest)
  const view = useMemo(() => {
    const { rows, categories, signal, seed } = settled
    const { x, y, shuffled, s } = categoricalData(seed, rows, categories, signal)
    const options = {
      cv: stratifiedKFold(5, { shuffle: true }),
      scoring: AUROC,
      key: keyFromPath(0, s, 'cv'),
    }
    // Logistic regression with scikit-learn's C = 1: omai's alpha scales the per-sample loss, so it is 1 over the
    // training rows of a fold (four fifths of the rows).
    const logistic = () => linearModel({ family: 'binomial', alpha: 1 / (0.8 * rows) })
    const score = (labels: number[], inside: boolean) => {
      if (inside) {
        // The pipeline fits the encoder on each training fold.
        const model = pipeline([
          ['encode', targetEncoder({ smooth: 1 })],
          ['classify', logistic()],
        ])
        return crossValidate(model, { x, y: labels }, options).mean.auroc
      }
      // The leak: every row's encoding is the mean label of its category over all rows, test rows included.
      const encoded = targetEncoder({ smooth: 1 }).fit({ x, y: labels }).transform(x)
      return crossValidate(logistic(), { x: encoded, y: labels }, options).mean.auroc
    }
    return {
      real: [score(y, false), score(y, true)],
      control: [false, true].map((inside) => shuffled.reduce((a, l) => a + score(l, inside), 0) / SHUFFLES),
    }
  }, [settled])
  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'chance', x: [-0.5, 1.5], y: [0.5, 0.5], colour: t.muted, width: 1, opacity: 0.7, dash: 'dashed' },
          ]),
          polygons([
            ...barShapes(
              POSITIONS.map((p) => p - WIDTH / 2),
              view.real,
              'true labels',
              t.tab0,
            ),
            ...barShapes(
              POSITIONS.map((p) => p + WIDTH / 2),
              view.control,
              'shuffled labels (mean of 5)',
              t.tab1,
            ),
          ]),
        ],
        {
          figure: fig,
          x: {
            limits: [-0.5, 1.5],
            ticks: { interval: 1 },
            format: (v) => (Number.isInteger(v) ? (PROCEDURES[v] ?? '') : ''),
          },
          y: { label: 'cross-validated AUC', limits: [0.3, 1] },
        },
      ),
    [view, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A shuffled-label control exposes a leak"
      caption="One categorical feature, its levels each carrying some signal about a binary label. Each level is replaced by the mean label of its rows (target encoding), and a logistic regression is scored by 5-fold cross-validated AUC. Blue: true labels. Orange: the same pipeline after the labels are shuffled, which destroys any real relation, averaged over five shuffles. Fitted on all rows, the encoder writes each test row's own label into its feature, and the shuffled-label control still scores far above 0.5: the pipeline leaks. Fitted inside each training fold, the encoder sees no test labels, and the control falls to about 0.5. More categories with fewer rows each make the leak larger."
      controls={
        <>
          <NumberField
            label="rows"
            value={values.rows}
            onChange={(v) => set({ rows: v })}
            min={100}
            max={2000}
            integer
            ladder={[200, 400, 1000]}
          />
          <NumberField
            label="categories"
            value={values.categories}
            onChange={(v) => set({ categories: v })}
            min={5}
            max={500}
            integer
            ladder={[10, 100, 300]}
          />
          <NumberField
            label="signal in the category"
            value={values.signal}
            onChange={(v) => set({ signal: v })}
            min={0}
            max={2}
            step={0.1}
          />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
        </>
      }
      readouts={[
        { label: 'all rows, true labels', value: formatNumber(view.real[0]) },
        { label: 'all rows, shuffled', value: formatNumber(view.control[0]) },
        { label: 'inside folds, true labels', value: formatNumber(view.real[1]) },
        { label: 'inside folds, shuffled', value: formatNumber(view.control[1]) },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
