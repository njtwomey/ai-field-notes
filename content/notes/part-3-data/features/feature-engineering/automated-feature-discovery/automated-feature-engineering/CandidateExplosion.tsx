import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { generate } from 'omai-engine/data'
import { friedman1 } from 'omai-engine/datasets'
import { pipeline } from 'omai-engine/learn'
import { crossValidate, kFold } from 'omai-engine/learn/model-selection'
import { polynomialFeatures, standardScaler } from 'omai-engine/learn/preprocessing'
import { linearModel } from 'omai-engine/linear'
import { keyFromPath } from 'omai-engine/random'

const DEGREES = [1, 2, 3]
const FOLDS = 5
const positions = DEGREES.map((_, i) => i)

/** Polynomial candidates of growing degree for a ridge regression, scored on the training folds and out of fold. */
export function CandidateExplosion() {
  const { values, set } = useParams({ n: 200, d: 10, l2: 1, noise: 1, seed: 1 })
  const { n, d, l2, noise, seed } = values
  const trainingRows = Math.round((n * (FOLDS - 1)) / FOLDS)
  const scores = useMemo(() => {
    const { data } = generate(friedman1, {
      knobs: { n, nFeatures: d, noise },
      key: keyFromPath(0, `automated-feature-engineering/${seed}`),
    })
    return DEGREES.map((degree) => {
      const model = pipeline([
        ['scale', standardScaler()],
        ['expand', polynomialFeatures({ degree })],
        ['rescale', standardScaler()],
        // The ridge penalty l2 weighs the summed squared error; omai's alpha is per training row.
        ['ridge', linearModel({ alpha: l2 / trainingRows })],
      ])
      const cv = crossValidate(model, data, {
        cv: kFold(FOLDS, { shuffle: true }),
        scoring: 'r2',
        returnTrainScore: true,
        key: keyFromPath(0, `automated-feature-engineering/cv/${seed}`),
      })
      const train = cv.folds.reduce((s, _, i) => s + (cv.trainScores?.['r2']?.[i] ?? NaN), 0) / cv.folds.length
      // The candidates the expansion generates: its output columns without the constant.
      const count = polynomialFeatures({ degree, includeBias: false }).fit({ x: data.x }).featureNamesOut().length
      return { degree, count, train, test: cv.mean['r2'] ?? NaN }
    })
  }, [n, d, l2, noise, seed, trainingRows])
  const labels = useMemo(() => scores.map((s) => `degree ≤ ${s.degree}: ${s.count} features`), [scores])
  const tk = useTokens()
  const build = useCallback(
    (fig: Figure) => {
      const train = scores.map((s) => s.train)
      const test = scores.map((s) => s.test)
      // aifn's range [undefined, 1]: the top fixed at 1, the bottom fitted to the scores.
      const low = Math.min(...[...train, ...test].filter(Number.isFinite), 1)
      return cartesian(
        [
          lines([{ name: 'training R²', x: positions, y: train, colour: tk.muted, width: 1, opacity: 0.7 }]),
          points([{ name: 'training R²', x: positions, y: train, colour: tk.muted }]),
          lines([{ name: 'cross-validated R²', x: positions, y: test, colour: tk.tab0, width: 2 }]),
          points([{ name: 'cross-validated R²', x: positions, y: test, colour: tk.tab0 }]),
        ],
        {
          figure: fig,
          x: {
            label: 'candidate set',
            limits: [-0.5, DEGREES.length - 0.5],
            ticks: { interval: 1 },
            format: (v) => labels[Math.round(v)] ?? '',
          },
          y: { label: 'R²', limits: [low - 0.05 * (1 - low), 1] },
        },
      )
    },
    [scores, labels, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="More candidate features than rows"
      caption={`Friedman's first benchmark: the target depends non-linearly on 5 inputs, and the others are noise. All monomials up to a degree are generated from the standardised inputs, as a blind generator would, and fitted by ridge regression. Training R² (grey) is measured on the rows each fold was fitted on; cross-validated R² (coloured) on the held-out rows. Each fold trains on ${trainingRows} rows. Once the candidates outnumber the training rows, the training fit becomes nearly perfect while the held-out score falls; more rows or a larger ridge penalty move the turning point.`}
      controls={
        <>
          <NumberField
            label="rows"
            value={n}
            onChange={(v) => set({ n: v })}
            min={60}
            max={1500}
            integer
            ladder={[100, 200, 500, 1000]}
            slider={false}
          />
          <NumberField
            label="inputs (5 informative)"
            value={d}
            onChange={(v) => set({ d: v })}
            min={5}
            max={15}
            integer
            ladder={[5, 10, 15]}
            slider={false}
          />
          <NumberField
            label="ridge penalty"
            value={l2}
            onChange={(v) => set({ l2: v })}
            min={0}
            max={1000}
            ladder={[0, 1, 10, 100]}
            slider={false}
          />
          <NumberField
            label="noise sd"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={5}
            ladder={[0.5, 1, 2]}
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
        ...scores.map((s) => ({ label: `degree ≤ ${s.degree}, cross-validated R²`, value: formatNumber(s.test) })),
        { label: 'training rows per fold', value: String(trainingRows) },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
