import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import {
  FEATURES,
  INPUT_DIM,
  LABEL_GRID,
  type LabelSweepInput,
  type LabelSweepResult,
  REPEATS,
  type Route,
} from '../_shared/two-domain'

/** The last finished result, kept while a new one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

const SMALL = LABEL_GRID[1] ?? 8
const LARGE = LABEL_GRID[LABEL_GRID.length - 1] ?? 256

/**
 * A pretrained encoder adapted to a new task by a linear probe, fine-tuning, probing then fine-tuning, or training from
 * scratch, scored against the number of labelled target examples.
 */
export function FrozenOrFineTuned() {
  const t = useTokens()
  const { values, set } = useParams({ gamma: 30, learningRate: 0.1, steps: 150, seed: 1 })
  const { gamma, learningRate, steps, seed } = values
  const stages = useMemo(
    () => [
      contentStage<undefined, LabelSweepResult>({
        name: 'adapting the encoder at each label count',
        module: 'foundation-models/_shared/two-domain',
        fn: 'labelSweep',
        input: (): LabelSweepInput => ({ gamma, learningRate, steps, seed }),
      }),
    ],
    [gamma, learningRate, steps, seed],
  )
  const job = useJob<LabelSweepResult>({ stages, inputs: [gamma, learningRate, steps, seed] })
  const run = useLastResult(job.phase === 'done' ? job.result : undefined)
  const made = run?.input
  const stale =
    made === undefined ||
    made.gamma !== gamma ||
    made.learningRate !== learningRate ||
    made.steps !== steps ||
    made.seed !== seed
  const opacity = stale ? 0.4 : 1
  const pending = job.phase === 'error' ? 'failed' : 'training…'

  const routes: readonly { route: Route; name: string; colour: string }[] = useMemo(
    () => [
      { route: 'probe', name: 'linear probe (encoder frozen)', colour: t.tab0 },
      { route: 'fine-tune', name: 'fine-tune (fresh head)', colour: t.tab1 },
      { route: 'probe-then-fine-tune', name: 'probe, then fine-tune', colour: t.tab2 },
      { route: 'scratch', name: 'train from scratch', colour: t.tab3 },
    ],
    [t],
  )

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'best linear probe on the pretrained features',
              x: run ? [LABEL_GRID[0] ?? 4, LARGE] : [],
              y: run ? [run.ceiling, run.ceiling] : [],
              colour: t.muted,
              dash: 'dashed',
              width: 1,
            },
            ...routes.map((r) => ({
              name: r.name,
              x: run ? run.labels : [],
              y: run ? run.accuracy[r.route] : [],
              colour: r.colour,
              markers: true,
              opacity,
            })),
          ]),
        ],
        {
          figure: fig,
          x: { label: 'labelled target examples $n$', scale: 'log', limits: [LABEL_GRID[0] ?? 4, LARGE] },
          y: { label: 'target test accuracy', limits: [0.5, 1] },
        },
      ),
    [run, routes, opacity, t],
  )

  const at = (i: number, route: Route) => (run ? formatNumber(run.accuracy[route][i] ?? Number.NaN) : pending)
  const small = LABEL_GRID.indexOf(SMALL)
  const large = LABEL_GRID.length - 1

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Freeze the encoder or fine-tune it"
      caption={`Inputs are standard Gaussian vectors in ${INPUT_DIM} dimensions. An encoder of ${FEATURES} linear features is pretrained on four source tasks, each the sign of the input along one direction $u_0$ to $u_3$. The target task is the sign along $w = \\cos\\gamma \\, (u_0 + u_1)/\\sqrt{2} + \\sin\\gamma \\, u_4$, so the angle $\\gamma$ measures how much of the target lies outside what pretraining taught. Each route trains with SGD (momentum 0.9) on $n$ labelled target examples; each point is the test accuracy on 2000 fresh inputs, averaged over ${REPEATS} draws of the labelled set. The dashed line is the accuracy of the best linear probe on the pretrained features, $1 - \\theta/\\pi$ for the angle $\\theta$ between $w$ and the features' span. With $\\gamma = 0$ the probe leads up to about 128 labels, and fine-tuning passes it at 256 by correcting the pretrained features, which miss part of $w$. At $\\gamma$ = 30° the probe stops at its ceiling while fine-tuning learns $u_4$ from a few dozen labels. Probing then fine-tuning usually lands between the two and matches fine-tuning at 256 labels. Training from scratch catches up with fine-tuning only at 128 to 256 labels.`}
      controls={
        <>
          <NumberField
            label="angle $\gamma$ of the target outside the pretrained span (degrees)"
            value={gamma}
            onChange={(v) => set({ gamma: v })}
            min={0}
            max={90}
            ladder={[0, 15, 30, 60]}
          />
          <NumberField
            label="SGD step size"
            value={learningRate}
            onChange={(v) => set({ learningRate: v })}
            min={0.001}
            max={1}
            ladder={[0.03, 0.1, 0.3]}
          />
          <NumberField
            label="training steps per route"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={10}
            max={1000}
            integer
            ladder={[50, 150, 400]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
        </>
      }
      readouts={[
        { label: 'best linear probe', value: run ? formatNumber(run.ceiling) : pending },
        { label: 'pretrained encoder on the source tasks', value: run ? formatNumber(run.sourceAccuracy) : pending },
        {
          label: `n = ${SMALL}: probe, fine-tune`,
          value: run ? `${at(small, 'probe')}, ${at(small, 'fine-tune')}` : pending,
        },
        {
          label: `n = ${LARGE}: probe, fine-tune`,
          value: run ? `${at(large, 'probe')}, ${at(large, 'fine-tune')}` : pending,
        },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={360 / 280} build={build} />
    </FigureFrame>
  )
}
