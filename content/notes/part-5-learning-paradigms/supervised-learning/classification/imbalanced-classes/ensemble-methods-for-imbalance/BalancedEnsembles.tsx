import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, contours, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { BOX, type BalancedMethod, type EnsembleStudy, type EnsembleStudyInput } from '../_shared/balanced-ensembles'
import { useLastResult } from '../_shared/use-last-result'

const METHODS: { value: BalancedMethod; label: string }[] = [
  { value: 'balanced-forest', label: 'Balanced random forest' },
  { value: 'balanced-bagging', label: 'Balanced bagging (trees)' },
  { value: 'easy-ensemble', label: 'EasyEnsemble (AdaBoost members)' },
  { value: 'rusboost', label: 'RUSBoost (stumps)' },
]
const SEPARATION = 2.5

/**
 * A plain random forest against a balanced ensemble on a two-Gaussian sample with one positive per `ratio` negatives,
 * both trained in the stage worker with omai-engine's ensembles: the balanced model's probability surface with both
 * 0.5 boundaries, and both precision-recall curves on a large test sample with the 0.5 operating points marked.
 */
export function BalancedEnsembles() {
  const t = useTokens()
  const { values, set } = useParams({
    method: 'balanced-forest' as BalancedMethod,
    members: 50,
    ratio: 50,
    positives: 20,
    minLeaf: 1,
    seed: 0,
  })
  const { method, members, ratio, positives, minLeaf, seed } = values

  const input: EnsembleStudyInput = useMemo(
    () => ({ method, members, ratio, positives, minLeaf, seed, separation: SEPARATION }),
    [method, members, ratio, positives, minLeaf, seed],
  )
  const stages = useMemo(
    () => [
      contentStage<undefined, EnsembleStudy>({
        name: 'training both ensembles',
        module: 'imbalanced-classes/_shared/balanced-ensembles',
        fn: 'ensembleRun',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<EnsembleStudy>({ stages, inputs: [input] })
  const study = useLastResult(job.phase === 'done' ? job.result : undefined)
  const balancedName = METHODS.find((m) => m.value === method)?.label ?? 'balanced ensemble'

  const buildSurface = useCallback(
    (fig: Figure) =>
      cartesian(
        study
          ? [
              heatmap(study.balanced.surface, {
                x: study.grid,
                y: study.grid,
                ramp: palette.sequential,
                range: [0, 1],
                label: 'P(minority), balanced',
                opacity: 0.7,
              }),
              contours(study.plain.surface, {
                x: study.grid,
                y: study.grid,
                levels: [0.5],
                labels: false,
                colour: t.tab0,
                name: 'plain forest, 0.5',
              }),
              contours(study.balanced.surface, {
                x: study.grid,
                y: study.grid,
                levels: [0.5],
                labels: false,
                colour: t.tab1,
                dash: 'dashed',
                name: 'balanced, 0.5',
              }),
              points([
                { name: 'majority', x: study.train.x0, y: study.train.y0, colour: t.muted, size: 3, opacity: 0.6 },
                { name: 'minority', x: study.train.x1, y: study.train.y1, colour: t.tab3, size: 6 },
              ]),
            ]
          : [],
        {
          figure: fig,
          title: 'Training sample and $P(\\text{minority} \\mid x)$',
          aspect: 'equal',
          x: { label: 'feature $x_1$', limits: [-BOX, BOX] },
          y: { label: 'feature $x_2$', limits: [-BOX, BOX] },
        },
      ),
    [study, t],
  )

  const buildCurves = useCallback(
    (fig: Figure) =>
      cartesian(
        study
          ? [
              lines([
                {
                  name: 'prevalence',
                  x: [0, 1],
                  y: [study.prevalence, study.prevalence],
                  colour: t.muted,
                  dash: 'dotted',
                  width: 1,
                },
                { name: 'plain forest', x: study.plain.curve.recall, y: study.plain.curve.precision, colour: t.tab0 },
                {
                  name: balancedName,
                  x: study.balanced.curve.recall,
                  y: study.balanced.curve.precision,
                  colour: t.tab1,
                },
              ]),
              points([
                {
                  name: 'plain forest at 0.5',
                  x: [study.plain.recall],
                  y: [study.plain.precision],
                  colour: t.tab0,
                  symbol: 'diamond',
                  size: 10,
                },
                {
                  name: 'balanced at 0.5',
                  x: [study.balanced.recall],
                  y: [study.balanced.precision],
                  colour: t.tab1,
                  symbol: 'diamond',
                  size: 10,
                },
              ]),
            ]
          : [],
        {
          figure: fig,
          title: 'Precision-recall on the test sample',
          aspect: 'equal',
          x: { label: 'recall', limits: [0, 1] },
          y: { label: 'precision', limits: [0, 1] },
        },
      ),
    [study, balancedName, t],
  )

  const pair = (key: 'auroc' | 'ap' | 'recall' | 'precision' | 'meanProbability') =>
    study ? `${formatNumber(study.plain[key])} → ${formatNumber(study.balanced[key])}` : '…'
  const seen = 1 - (1 - 1 / ratio) ** members
  const status =
    job.phase === 'running'
      ? ` (Training: ${Math.round(100 * job.progress)}%.)`
      : job.phase === 'error'
        ? ` (Training failed: ${String(job.error)}.)`
        : ''

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A balanced ensemble against a plain random forest"
      purpose="Compare a plain random forest with a balanced ensemble on the same imbalanced sample: where each puts its 0.5 boundary, and whether the balanced one ranks the test cases better or only moves the operating point."
      caption={`Two Gaussian classes with identity covariance and means ${SEPARATION} apart, one positive (minority) per ${ratio} negatives, ${positives} positives in training. Both models are trained in your browser with the same number of members and the same minimum leaf size. Left: the balanced model's $P(\\text{minority} \\mid x)$ with its 0.5 boundary (orange, dashed) and the plain forest's (blue, solid); minority points are amber, majority points grey. Right: precision against recall on a test sample of 200 positives at the same prevalence; the diamonds are each model's operating point at $P \\geq 0.5$, and the dotted line is the precision of guessing. The balanced model moves its operating point to high recall and low precision, and its mean predicted probability overstates the prevalence of ${formatNumber(1 / (1 + ratio))}.${status}`}
      controls={
        <>
          <Select label="Balanced ensemble" value={method} options={METHODS} onChange={(v) => set({ method: v })} />
          <NumberField
            label="Members (trees, bags or rounds)"
            value={members}
            onChange={(v) => set({ members: v })}
            min={5}
            max={200}
            step={5}
            integer
            ladder={[10, 50, 100]}
          />
          <NumberField
            label="Negatives per positive"
            value={ratio}
            onChange={(v) => set({ ratio: v })}
            min={5}
            max={100}
            step={5}
            integer
          />
          <NumberField
            label="Training positives"
            value={positives}
            onChange={(v) => set({ positives: v })}
            min={10}
            max={60}
            step={5}
            integer
          />
          <NumberField
            label="Minimum leaf size"
            value={minLeaf}
            onChange={(v) => set({ minLeaf: v })}
            min={1}
            max={20}
            step={1}
            integer
          />
          <NumberField label="Seed" value={seed} onChange={(v) => set({ seed: v })} min={0} max={99} step={1} integer />
        </>
      }
      readouts={[
        { label: 'AUROC (plain → balanced)', value: pair('auroc') },
        { label: 'Average precision', value: pair('ap') },
        { label: 'Recall at 0.5', value: pair('recall') },
        { label: 'Precision at 0.5', value: pair('precision') },
        { label: 'Mean P(minority)', value: pair('meanProbability') },
        { label: 'Bayes AUROC', value: study ? formatNumber(study.bayesAuroc) : '…' },
        { label: 'Negatives seen by some member', value: formatNumber(seen) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" square build={buildSurface} />
        <ResponsiveChart className="min-w-0" square build={buildCurves} />
      </div>
    </FigureFrame>
  )
}
