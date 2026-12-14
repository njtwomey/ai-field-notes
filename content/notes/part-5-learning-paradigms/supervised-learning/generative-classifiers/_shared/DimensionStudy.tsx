import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Toggle, useJob, useParams, useTokens } from 'omai-render/react'
import { contentStage } from '@/workers/stage'
import type { DimensionInput, DimensionResult } from './dimension.stage'

const DIMS = [2, 5, 10, 15, 20, 30, 40, 60]
const REPS = 6
const N_TEST = 400

/**
 * Test error of LDA and QDA, plain and with Ledoit-Wolf shrinkage, against the number of features for a fixed number
 * of training points per class. Computed in the stage worker.
 */
export function DimensionStudy({ sharedDefault = true }: { sharedDefault?: boolean }) {
  const { values: s, set } = useParams({ n: 20, shared: sharedDefault as boolean })
  const t = useTokens()
  const stages = useMemo(
    () => [
      contentStage<undefined, DimensionResult>({
        name: 'fitting',
        module: 'generative-classifiers/_shared/dimension',
        fn: 'dimensionStudy',
        input: (): DimensionInput => ({ n: s.n, shared: s.shared, dims: DIMS, reps: REPS, nTest: N_TEST }),
      }),
    ],
    [s.n, s.shared],
  )
  const job = useJob<DimensionResult>({ stages, inputs: [stages] })
  // Keep the last result on screen while the next one runs.
  const [last, setLast] = useState<DimensionResult>()
  useEffect(() => {
    if (job.phase === 'done' && job.result) setLast(job.result)
  }, [job.phase, job.result])

  const build = useCallback(
    (fig: Figure) => {
      const r = last
      const curve = (name: string, y: number[], colour: string, dash: 'solid' | 'dashed' | 'dotted') => ({
        name,
        x: r ? r.dims : [],
        y: r ? y : [],
        colour,
        dash,
        markers: true,
      })
      return cartesian(
        r
          ? [
              lines([
                curve('LDA', r.lda, t.tab0, 'solid'),
                curve('LDA, Ledoit-Wolf shrinkage', r.ldaShrunk, t.tab0, 'dashed'),
                curve('QDA', r.qda, t.tab1, 'solid'),
                curve('QDA, Ledoit-Wolf shrinkage', r.qdaShrunk, t.tab1, 'dashed'),
                curve('Bayes error', r.bayes, t.muted, 'dotted'),
              ]),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'number of features d', limits: [0, 62] },
          y: { label: 'test error', limits: [0, 0.55] },
        },
      )
    },
    [last, t],
  )

  const status =
    job.phase === 'running'
      ? ` (Fitting: ${Math.round(100 * job.progress)}%.)`
      : job.phase === 'error'
        ? ` (The study failed: ${String(job.error)}.)`
        : ''
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Test error against the number of features"
      caption={`Two Gaussian classes whose means differ in the first two features, with neighbouring features correlated 0.5. With "same true covariance" off, class 1 has variance 4 and a negative correlation in its first two features, so the Bayes rule is quadratic. Each point is the mean over ${REPS} training sets of the given size per class, tested on ${2 * N_TEST} fresh points. The dashed curves shrink every covariance towards a scaled identity by the Ledoit-Wolf intensity. QDA estimates $d(d + 1)/2$ covariance entries per class from $n$ points; LDA estimates $d(d + 1)/2$ from all $2n$.${status}`}
      controls={
        <>
          <NumberField
            label="points per class"
            value={s.n}
            onChange={(v) => set({ n: v })}
            min={5}
            max={200}
            step={1}
            integer
            ladder={[10, 20, 50, 100, 200]}
          />
          <Toggle label="same true covariance" value={s.shared} onChange={(v) => set({ shared: v })} />
        </>
      }
    >
      <ResponsiveChart aspect={720 / 300} build={build} />
    </FigureFrame>
  )
}
