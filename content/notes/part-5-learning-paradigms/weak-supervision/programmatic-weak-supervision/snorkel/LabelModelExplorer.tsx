import { useCallback, useMemo, useState } from 'react'
import { cartesian, histogram, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, ResponsiveChart, Select, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { generate } from 'omai-engine/data'
import { labellingFunctions } from 'omai-engine/datasets'
import { dawidSkene, labelModel, labellingMatrixSummary, majorityVote } from 'omai-engine/learn'
import { keyFromPath } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'

/** The share of items whose label matches the truth; an item left at -1 (a tie or no votes) counts 1 / classes. */
const accuracyOf = (labels: ArrayLike<number>, truth: readonly number[], classes: number) =>
  truth.reduce((s, y, i) => s + (labels[i] < 0 ? 1 / classes : labels[i] === y ? 1 : 0), 0) / truth.length

/**
 * Majority vote, 25 Dawid–Skene EM steps from the majority-vote start and the data-programming label model on the
 * same votes: each one's accuracy against the truth, the label model's estimated accuracy of every function and every
 * function's empirical accuracy.
 */
function labelModelReport(votes: number[][], classes: number, truth: number[], steps: number) {
  const labels = Array.from({ length: classes }, (_, c) => c)
  const majority = majorityVote(votes, { classes: labels })
  const ds = dawidSkene({ mode: 'full', classes: labels, maxIter: steps, tol: 0 }).fit({ x: votes })
  const lm = labelModel({ classes: labels }).fit({ x: votes })
  return {
    accuracy: {
      majority: accuracyOf(majority.labels, truth, classes),
      dawidSkene: accuracyOf(ds.labels, truth, classes),
      labelModel: accuracyOf(toFlat(lm.predict(votes)), truth, classes),
    },
    labelModelAccuracy: [...lm.accuracies],
    empiricalAccuracy: labellingMatrixSummary(votes, { classes: labels, truth }).accuracy ?? [],
  }
}

type NoisePreset = 'clean' | 'noisy' | 'adversarial'

/** Bars of the given width centred on integer positions, as a histogram with one weighted bin per bar. */
const barBins = (xs: readonly number[], width: number) => xs.flatMap((k) => [k - width / 2, k + width / 2])

const LF_OPTIONS: { value: number; label: string }[] = [
  { value: 6, label: '6 LFs' },
  { value: 10, label: '10 LFs' },
  { value: 16, label: '16 LFs' },
]
const COPY_OPTIONS: { value: number; label: string }[] = [
  { value: 0, label: '0 (independent)' },
  { value: 2, label: '2 duplicates' },
  { value: 4, label: '4 duplicates' },
]
const METHODS = [0, 1, 2]

const NOISE_PRESETS: { value: NoisePreset; label: string }[] = [
  { value: 'clean', label: 'High quality LFs (accuracy 70% – 95%)' },
  { value: 'noisy', label: 'Noisy LFs (accuracy 55% – 80%)' },
  { value: 'adversarial', label: 'Near-random LFs (accuracy 48% – 70%)' },
]

export function LabelModelExplorer() {
  const [numLfs, setNumLfs] = useState(10)
  const t = useTokens()
  const [noisePreset, setNoisePreset] = useState<NoisePreset>('noisy')
  const [correlatedCopies, setCorrelatedCopies] = useState(0)

  const report = useMemo(() => {
    const key = keyFromPath(0, 'snorkel-lf', noisePreset, correlatedCopies, numLfs)
    const n = 400
    const classes = 2

    let low = 0.55
    let high = 0.8
    if (noisePreset === 'clean') {
      low = 0.7
      high = 0.95
    } else if (noisePreset === 'adversarial') {
      low = 0.48
      high = 0.7
    }

    // Coverages uniform on [0.2, 0.8]; the copies repeat the first function's votes.
    const generated = generate(labellingFunctions, {
      knobs: {
        n,
        classes,
        functions: numLfs,
        duplicates: correlatedCopies,
        minAccuracy: low,
        maxAccuracy: high,
        minCoverage: 0.2,
        maxCoverage: 0.8,
      },
      key,
    })
    const data = { votes: toArray(generated.data.x) as number[][] }

    const truth = toFlat(generated.data.y)
    const res = labelModelReport(data.votes, classes, truth, 25)
    return { data, report: res, truth }
  }, [numLfs, noisePreset, correlatedCopies])

  const res = report.report

  const totalFunctions = numLfs + correlatedCopies
  const lfIndices = useMemo(() => Array.from({ length: totalFunctions }, (_, i) => i), [totalFunctions])

  const empiricalAccuracies = res.empiricalAccuracy
  const estimatedAccuracies = res.labelModelAccuracy
  const overallAccuracies = useMemo(
    () => [res.accuracy.majority, res.accuracy.dawidSkene, res.accuracy.labelModel],
    [res],
  )

  const buildLfs = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(lfIndices, {
            bins: barBins(lfIndices, 0.5),
            weights: estimatedAccuracies,
            name: 'Snorkel estimated',
            colour: t.tab1,
            opacity: 1,
          }),
          points([{ name: 'empirical', x: lfIndices, y: empiricalAccuracies, colour: t.tab0, size: 6 }]),
        ],
        {
          figure: fig,
          title: 'LF accuracy: true (dots) vs Snorkel estimated (bars)',
          x: { label: 'Labelling Function Index', limits: [-0.5, totalFunctions - 0.5], ticks: { interval: 1 } },
          y: { label: 'Estimated vs Empirical Accuracy', limits: [0.4, 1.0] },
        },
      ),
    [t, lfIndices, estimatedAccuracies, empiricalAccuracies, totalFunctions],
  )

  const buildMethods = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(METHODS, {
            bins: barBins(METHODS, 0.6),
            weights: overallAccuracies,
            name: 'training label accuracy',
            colour: t.tab0,
            opacity: 1,
          }),
        ],
        {
          figure: fig,
          title: 'End training label accuracy: Majority vs DS vs Snorkel',
          x: {
            label: 'Method (0: Majority, 1: Dawid-Skene, 2: Snorkel LM)',
            limits: [-0.5, 2.5],
            ticks: { interval: 1 },
          },
          y: { label: 'Training Label Accuracy', limits: [0.5, 1.0] },
        },
      ),
    [t, overallAccuracies],
  )

  const labelDensity = useMemo(() => {
    const flatVotes = report.data.votes.flat()
    let nonAbstain = 0
    for (let i = 0; i < flatVotes.length; i++) {
      if (flatVotes[i] >= 0) nonAbstain++
    }
    return nonAbstain / report.data.votes.length
  }, [report])

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Snorkel Data Programming Label Model"
      purpose="Compare generative covariance label modeling against majority voting and Dawid-Skene aggregation under noisy and correlated labeling functions."
      caption={
        'Snorkel generative label model vs Majority Vote and Dawid–Skene (Ratner et al., 2017; Ratner et al., 2020). Left: true empirical LF accuracy (blue) against Snorkel’s unsupervised estimates (gold) learned purely from mutual agreements and disagreements without ground truth. Right: resulting accuracy of training labels. When correlated copies exist, majority vote is duped by redundancy, whereas the generative model downweights correlated functions.'
      }
      controls={
        <>
          <Select label="Total LFs" value={numLfs} options={LF_OPTIONS} onChange={setNumLfs} />
          <Select label="LF accuracy range" value={noisePreset} options={NOISE_PRESETS} onChange={setNoisePreset} />
          <Select
            label="Correlated duplicate copies"
            value={correlatedCopies}
            options={COPY_OPTIONS}
            onChange={setCorrelatedCopies}
          />
        </>
      }
      readouts={[
        {
          label: 'Snorkel label accuracy',
          value: formatNumber(Number((res.accuracy.labelModel * 100).toFixed(1))) + '%',
        },
        {
          label: 'Majority vote accuracy',
          value: formatNumber(Number((res.accuracy.majority * 100).toFixed(1))) + '%',
        },
        {
          label: 'Modelling advantage',
          value: formatNumber(Number(((res.accuracy.labelModel - res.accuracy.majority) * 100).toFixed(1))) + '%',
        },
        { label: 'Label density d_Λ', value: formatNumber(Number(labelDensity.toFixed(2))) + ' votes/item' },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={350 / 280} build={buildLfs} />
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={350 / 280} build={buildMethods} />
      </div>
    </FigureFrame>
  )
}
