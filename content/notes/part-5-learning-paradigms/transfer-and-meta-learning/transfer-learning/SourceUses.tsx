import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  onCircle,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import {
  boundarySegment,
  scatterSamples,
  type Sample,
  TARGET_SIZES,
  type TransferStudy,
} from '../_shared/transfer-curves'

const R = 4
const X_LIMITS: [number, number] = [1.6, 320]

/** The last value that was defined, kept while a new one is computed. */
function useLastResult<T>(result: T | undefined): T | undefined {
  const [held, setHeld] = useState<T | undefined>(result)
  useEffect(() => {
    if (result !== undefined) setHeld(result)
  }, [result])
  return result ?? held
}

/** The rows of one class as x and y arrays. */
function classPoints(s: Sample, c: number) {
  const x: number[] = []
  const y: number[] = []
  s.y.forEach((v, i) => {
    if (v === c) {
      x.push(s.x[i]?.[0] ?? 0)
      y.push(s.x[i]?.[1] ?? 0)
    }
  })
  return { x, y }
}

/**
 * Three ways to use a labelled source on a rotated target: the source fit alone, the source pooled with the target
 * labels, and a target fit pulled towards the source weights; learning curves of exact target error against the
 * number of target labels, beside the target fit with no source.
 */
export function SourceUses() {
  const t = useTokens()
  const { values, set } = useParams({ angle: 30, separation: 2.5, sourceSize: 500, lambda: 10, repeats: 30, seed: 1 })
  const { angle, separation, sourceSize, lambda, repeats, seed } = values

  const scatter = useMemo(
    () => scatterSamples({ angle, separation, sourceSize, seed }),
    [angle, separation, sourceSize, seed],
  )

  const stages = useMemo(
    () => [
      contentStage<undefined, TransferStudy>({
        name: 'fitting the learning curves',
        module: 'transfer-and-meta-learning/_shared/transfer-curves',
        fn: 'transferCurves',
        input: () => ({ angle, separation, sourceSize, lambda, repeats, seed }),
      }),
    ],
    [angle, separation, sourceSize, lambda, repeats, seed],
  )
  const job = useJob<TransferStudy>({ stages, inputs: [stages] })
  const study = useLastResult(job.phase === 'done' ? job.result : undefined)

  const a = (angle * Math.PI) / 180
  const h = separation / 2
  const handle = useMemo((): [number, number] => [h * Math.cos(a), h * Math.sin(a)], [a, h])

  const buildScatter = useCallback(
    (fig: Figure) => {
      const classColours = [t.tab0, t.tab1]
      const sets = [
        ...classColours.map((colour, c) => ({
          name: `source, class ${c}`,
          ...classPoints(scatter.source, c),
          colour,
          size: 3,
          opacity: 0.2,
        })),
        ...classColours.map((colour, c) => ({
          name: `target, class ${c}`,
          ...classPoints(scatter.target, c),
          colour,
          size: 6,
        })),
      ].filter((s) => s.x.length > 0)
      const sourceLine = boundarySegment(scatter.sourceFit, R)
      const targetLine = boundarySegment([Math.cos(a), Math.sin(a), 0], R)
      return cartesian(
        [
          points(sets),
          lines([
            { name: 'source fit boundary', ...sourceLine, colour: t.muted, width: 2, dash: 'dashed' },
            { name: 'best target boundary', ...targetLine, colour: t.fg, width: 2 },
          ]),
          points([
            {
              name: 'target class-1 mean',
              x: [handle[0]],
              y: [handle[1]],
              colour: t.fg,
              symbol: 'diamond',
              size: 11,
              labels: ['target class 1'],
              labelPosition: 'top',
              labelOffset: [0, -10],
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          legend: false,
          title: 'source (faint) and target (solid)',
          x: { label: '$x_1$', limits: [-R, R] },
          y: { label: '$x_2$', limits: [-R, R] },
        },
      )
    },
    [scatter, a, handle, t],
  )

  const buildCurves = useCallback(
    (fig: Figure) => {
      const sizes = study ? study.sizes : []
      const curves = [
        { name: 'target labels only', y: study?.targetOnly ?? [], colour: t.tab2 },
        { name: 'source and target pooled', y: study?.pooled ?? [], colour: t.tab3 },
        { name: 'pulled towards the source fit', y: study?.towards ?? [], colour: t.tab4 },
      ]
      const top = study
        ? Math.max(0.25, ...study.targetOnly, ...study.pooled, ...study.towards, study.sourceOnly) + 0.02
        : 0.3
      return cartesian(
        [
          lines([
            ...curves.map((c) => ({ name: c.name, x: sizes, y: c.y, colour: c.colour, width: 2 })),
            {
              name: 'source labels only',
              x: study ? X_LIMITS : [],
              y: study ? [study.sourceOnly, study.sourceOnly] : [],
              colour: t.tab5,
              width: 2,
              dash: 'dashed',
            },
            {
              name: 'Bayes error',
              x: study ? X_LIMITS : [],
              y: study ? [study.bayes, study.bayes] : [],
              colour: t.muted,
              width: 1,
              dash: 'dotted',
            },
          ]),
          ...(study ? [points(curves.map((c) => ({ x: sizes, y: c.y, colour: c.colour, size: 5 })))] : []),
        ],
        {
          figure: fig,
          title: 'target error against target labels',
          x: { label: 'labelled target examples $n_t$', scale: 'log', limits: X_LIMITS },
          y: { label: 'exact target error', limits: [0, top] },
        },
      )
    },
    [study, t],
  )

  const at = (v: readonly number[] | undefined, n: number) => {
    const value = v?.[TARGET_SIZES.indexOf(n)]
    return value === undefined ? '…' : formatNumber(value)
  }
  const crossover = study ? TARGET_SIZES.find((_, i) => (study.pooled[i] ?? 0) > (study.targetOnly[i] ?? 1)) : undefined

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Three ways to use a labelled source"
      caption={`Source and target are two unit-variance Gaussian classes whose means lie ${formatNumber(separation)} apart; the target is the source turned through ${angle}°. Left: one source sample (faint) and a target sample (solid), class 0 blue and class 1 orange, with the source logistic fit's boundary (dashed grey) and the best target boundary (ink). Drag the purple handle on the ink diamond, the target's class-1 mean, round its circle to change the angle. Right: exact target error of four logistic regressions, averaged over ${repeats} draws, against the number of target labels: target labels only (green), source labels only (dashed dark green), the two pooled (amber), and target labels with a penalty $(\\lambda/2n_t) \\|\\theta - \\theta_S\\|^2$ that pulls the weights and intercept $\\theta$ towards the source fit $\\theta_S$ (pink; computed in the background). The dotted grey line is the Bayes error. Pooling helps while the target sample is small and hurts once the target labels alone do better; the pulled fit starts at the source and moves to the target as its labels grow. At 0° every transfer matches the Bayes error; at 90° the source is useless.`}
      controls={
        <>
          <NumberField
            label="angle between tasks (°)"
            value={angle}
            onChange={(v) => set({ angle: v })}
            min={0}
            max={90}
            step={1}
          />
          <NumberField
            label="distance between class means $\Delta$"
            value={separation}
            onChange={(v) => set({ separation: v })}
            min={0.5}
            max={4}
            step={0.1}
          />
          <NumberField
            label="source labels $n_s$"
            value={sourceSize}
            onChange={(v) => set({ sourceSize: v })}
            min={20}
            max={2000}
            step={10}
            integer
            ladder={[100, 500, 2000]}
          />
          <NumberField
            label="pull towards the source $\lambda$"
            value={lambda}
            onChange={(v) => set({ lambda: v })}
            min={0}
            max={1000}
            step={1}
            ladder={[1, 10, 100, 500]}
          />
          <NumberField
            label="draws per point"
            value={repeats}
            onChange={(v) => set({ repeats: v })}
            min={5}
            max={100}
            step={5}
            integer
            ladder={[10, 30, 100]}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'source labels only', value: study ? formatNumber(study.sourceOnly) : '…' },
        { label: 'Bayes error', value: study ? formatNumber(study.bayes) : '…' },
        {
          label: '$n_t = 8$: target · pooled · pulled',
          value: `${at(study?.targetOnly, 8)} · ${at(study?.pooled, 8)} · ${at(study?.towards, 8)}`,
        },
        {
          label: '$n_t = 256$: target · pooled · pulled',
          value: `${at(study?.targetOnly, 256)} · ${at(study?.pooled, 256)} · ${at(study?.towards, 256)}`,
        },
        {
          label: 'pooling first hurts at $n_t$',
          value: study ? (crossover === undefined ? 'never' : String(crossover)) : '…',
        },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          square
          build={buildScatter}
          overlay={
            <DraggablePoints
              points={[handle]}
              labels={['target class-1 mean']}
              colour={t.tab6}
              constrain={onCircle([0, 0], h)}
              onChange={(pts) => {
                const p = pts[0]
                if (p === undefined) return
                const deg = Math.round((Math.atan2(p[1], p[0]) * 180) / Math.PI)
                set({ angle: Math.min(90, Math.max(0, deg)) })
              }}
            />
          }
        />
        <ResponsiveChart className="min-w-0" square build={buildCurves} />
      </div>
    </FigureFrame>
  )
}
