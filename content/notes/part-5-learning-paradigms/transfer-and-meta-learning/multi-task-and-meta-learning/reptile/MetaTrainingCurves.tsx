import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { METHOD_LABELS, type Method } from '../_shared/sine-meta'
import type { Curve } from '../_shared/sine-meta.stage'

const METHODS: Method[] = ['maml', 'fomaml', 'reptile', 'pretrain']
const NONE: Curve[] = []

/** The last defined value, kept on screen while the next one is computed. */
function useLast<R>(value: R | undefined, initial: R): R {
  const [held, setHeld] = useState(initial)
  useEffect(() => {
    if (value !== undefined) setHeld(value)
  }, [value])
  return value ?? held
}

/**
 * Meta-training of MAML, first-order MAML, Reptile and pooled pretraining on the same stream of sine tasks, scored
 * every 100 iterations on ten held-out tasks after the same k adaptation steps (sine-meta.stage.ts, in the worker).
 */
export function MetaTrainingCurves() {
  const t = useTokens()
  const { values, set } = useParams({ innerSteps: 3, iterations: 1000 })
  const { innerSteps, iterations } = values

  const stages = useMemo(
    () => [
      contentStage<undefined, Curve[]>({
        name: 'meta-training four methods',
        module: 'multi-task-and-meta-learning/_shared/sine-meta',
        fn: 'trainingCurves',
        input: () => ({ methods: METHODS, iterations, innerSteps, seed: 1 }),
      }),
    ],
    [iterations, innerSteps],
  )
  const job = useJob<Curve[]>({ stages, inputs: [stages] })
  const curves = useLast(job.phase === 'done' ? job.result : undefined, NONE)
  const colours: Record<Method, string> = { maml: t.fg, fomaml: t.tab2, reptile: t.tab0, pretrain: t.tab1 }
  const top = Math.max(1, ...curves.flatMap((c) => c.heldOut))

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            METHODS.map((m) => {
              const c = curves.find((r) => r.method === m)
              return {
                name: METHOD_LABELS[m],
                x: c ? c.at : [],
                y: c ? c.heldOut : [],
                colour: colours[m],
                width: 2,
                ...(m === 'pretrain' ? { dash: 'dashed' as const } : {}),
              }
            }),
          ),
          ...(curves.length
            ? [points(curves.map((c) => ({ x: c.at, y: c.heldOut, colour: colours[c.method], size: 4 })))]
            : []),
        ],
        {
          figure: fig,
          x: { label: 'meta-training iterations', limits: [0, iterations] },
          y: { label: `held-out MSE after ${innerSteps} step${innerSteps === 1 ? '' : 's'}`, limits: [0, top * 1.05] },
        },
      ),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [curves, iterations, innerSteps, top, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Meta-training on sine waves: MAML, first-order MAML and Reptile"
      caption="Each method trains the same network (two hidden layers of 40 ReLU units) on the same stream of random sine tasks, two tasks per update, with $k$ inner steps of size 0.01 on 10 support points: MAML (ink), first-order MAML (green) and Reptile (blue). Every 100 iterations the initialisation is adapted by $k$ steps to 10 held-out tasks and scored by its mean squared error over the input range. Pooled pretraining (dashed orange) has no inner loop. Training runs in the background and takes a few seconds; change $k$ or the number of iterations to rerun."
      controls={
        <>
          <NumberField
            label="inner steps $k$"
            value={innerSteps}
            onChange={(v) => set({ innerSteps: v })}
            min={1}
            max={8}
            step={1}
            integer
          />
          <NumberField
            label="meta-training iterations"
            value={iterations}
            onChange={(v) => set({ iterations: v })}
            min={100}
            max={4000}
            step={100}
            integer
            ladder={[500, 1000, 2000]}
          />
        </>
      }
      readouts={METHODS.map((m) => {
        const c = curves.find((r) => r.method === m)
        const last = c?.heldOut[c.heldOut.length - 1]
        return {
          label: `final held-out MSE, ${METHOD_LABELS[m]}`,
          value: last !== undefined ? formatNumber(last) : job.phase === 'running' ? 'training…' : '—',
        }
      })}
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.2} build={build} />
    </FigureFrame>
  )
}
