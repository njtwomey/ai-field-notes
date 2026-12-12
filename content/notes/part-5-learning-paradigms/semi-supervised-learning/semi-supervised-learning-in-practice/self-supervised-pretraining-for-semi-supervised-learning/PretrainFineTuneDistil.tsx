import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Select, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { LABEL_COUNTS, POINTS, REPEATS, type Problem } from './pretraining-study'
import type { PretrainingStudyInput, pretrainingStudy } from './pretraining-study.stage'

const PROBLEMS: { value: Problem; label: string }[] = [
  { value: 'circles', label: 'two circles (clusters are the classes)' },
  { value: 'moons', label: 'two moons (clusters are the classes)' },
  { value: 'across', label: 'two blobs, class cuts across both' },
]
type Run = ReturnType<typeof pretrainingStudy>

/** The last finished result, kept while a new one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * Pretrain on all inputs without labels, fine-tune a head on the few labels, distil into a student: learning curves
 * against supervised training and self-training from scratch, on data where the unlabelled structure matches the
 * classes and on data where it does not.
 */
export function PretrainFineTuneDistil() {
  const t = useTokens()
  const { values, set } = useParams({ problem: 'circles' as Problem, seed: 1 })
  const { problem, seed } = values

  // The study (under a second) runs in the site's stage worker; the last one stays drawn, faded, while a new one runs.
  const stages = useMemo(
    () => [
      contentStage<undefined, Run>({
        name: 'running the study',
        module: 'self-supervised-pretraining-for-semi-supervised-learning/pretraining-study',
        fn: 'pretrainingStudy',
        input: (): PretrainingStudyInput => ({ problem, seed }),
      }),
    ],
    [problem, seed],
  )
  const job = useJob<Run>({ stages, inputs: [problem, seed] })
  const run = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = run === undefined || run.problem !== problem || run.seed !== seed
  const rows = run?.study.rows ?? []
  const opacity = stale ? 0.4 : 1
  const m = rows.length > 0 ? LABEL_COUNTS : []
  const at = (i: number, key: 'supervised' | 'fineTuned' | 'distilledTest') => {
    const row = rows[i]
    return row ? formatNumber(row[key]) : job.phase === 'error' ? 'failed' : 'running…'
  }

  const buildCurves = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'supervised', x: m, y: rows.map((r) => r.supervised), colour: t.tab3, markers: true, opacity },
            {
              name: 'self-training from scratch',
              x: m,
              y: rows.map((r) => r.selfTraining),
              colour: t.tab4,
              markers: true,
              opacity,
            },
            {
              name: 'pretrained, fine-tuned',
              x: m,
              y: rows.map((r) => r.fineTuned),
              colour: t.tab2,
              markers: true,
              opacity,
            },
            {
              name: 'distilled student, new points',
              x: m,
              y: rows.map((r) => r.distilledTest),
              colour: t.tab2,
              dash: 'dashed',
              opacity,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'accuracy on the unlabelled points',
          x: { label: 'labels per class', scale: 'log', limits: [0.8, 20] },
          y: { label: 'accuracy', limits: [0.5, 1.01] },
        },
      ),
    [m, rows, opacity, t],
  )

  const buildEmbedding = useCallback(
    (fig: Figure) => {
      const embedding = run?.study.embedding ?? []
      const y = run?.study.y ?? []
      const sets = [0, 1]
        .map((k) => ({
          name: `class ${k}`,
          x: embedding.filter((_, i) => y[i] === k).map((p) => p[0]),
          y: embedding.filter((_, i) => y[i] === k).map((p) => p[1]),
          colour: k === 1 ? t.tab1 : t.tab0,
          size: 5,
          opacity: stale ? 0.3 : 0.7,
        }))
        .filter((s) => s.x.length > 0)
      return cartesian(sets.length > 0 ? [points(sets)] : [], {
        figure: fig,
        title: 'representation learned without labels',
        x: { label: 'embedding coordinate 1' },
        y: { label: 'embedding coordinate 2' },
      })
    },
    [run, stale, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Pretrain, fine-tune, distil"
      caption={`${POINTS} unlabelled points with 1 to 16 labels per class, averaged over ${REPEATS} draws of the labels. Supervised: logistic regression on 40 random Fourier features of the labelled points. Self-training: the same model refitted three times on its confident predictions. Pretrain and fine-tune: a two-dimensional representation learned from all ${POINTS} inputs without labels (Laplacian eigenmaps, the spectral embedding that the spectral contrastive loss recovers), then a logistic head trained on the labelled points. Distilled: the fine-tuned model labels every point and a fresh random-feature student learns those labels from the raw inputs; it is scored on 400 new points, which the transductive embedding cannot embed. Right: the learned representation, coloured by the true class it never saw. On circles and moons the representation separates the classes, and one or two labels per class reach accuracy that supervised training needs many more labels for. On two blobs whose class cuts across both, the representation separates the blobs, not the classes, and pretraining loses to supervised training as labels grow.`}
      controls={
        <>
          <Select label="data" value={problem} options={PROBLEMS} onChange={(v) => set({ problem: v })} />
          <NumberField
            label="data seed"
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
        { label: 'supervised, 2 labels per class', value: at(1, 'supervised') },
        { label: 'pretrained and fine-tuned, 2 labels', value: at(1, 'fineTuned') },
        { label: 'distilled student on new points, 2 labels', value: at(1, 'distilledTest') },
        {
          label: `supervised, ${LABEL_COUNTS[LABEL_COUNTS.length - 1]} labels`,
          value: at(LABEL_COUNTS.length - 1, 'supervised'),
        },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={360 / 280} build={buildCurves} />
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={360 / 280} build={buildEmbedding} />
      </div>
    </FigureFrame>
  )
}
