import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { N_TRAIN, NOISE, type DropoutInput, type DropoutStudy } from '../_shared/dropout-run'

/** A network fitted to a few noisy points with and without dropout, with thinned subnetworks drawn as thin lines. */
export function DropoutFit() {
  const t = useTokens()
  const { values, set } = useParams({ p: 0.3, width: 64, epochs: 1500, draws: 12, seed: 1 })
  const input = useMemo((): DropoutInput => ({ ...values }), [values])
  const stages = useMemo(
    () => [
      contentStage<undefined, DropoutStudy>({
        name: 'training',
        module: 'training/_shared/dropout-run',
        fn: 'study',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<DropoutStudy>({ stages, inputs: [input] })
  // Keep showing the last finished study while the next one trains.
  const [last, setLast] = useState<DropoutStudy | undefined>(undefined)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  const study = finished ?? last
  const status =
    job.phase === 'running'
      ? `training… ${Math.round(100 * job.progress)}%`
      : job.phase === 'error'
        ? `training failed: ${String(job.error)}`
        : 'done'

  const build = useCallback(
    (fig: Figure) => {
      const grid = study?.grid ?? []
      return cartesian(
        study
          ? [
              lines(
                study.draws.map((d, k) => ({
                  name: k === 0 ? 'thinned subnetworks' : undefined,
                  x: grid,
                  y: d,
                  colour: t.tab0,
                  width: 0.75,
                  opacity: 0.35,
                })),
              ),
              lines([
                { name: 'true function', x: grid, y: study.truth, colour: t.muted, dash: 'dashed' },
                { name: 'no dropout', x: grid, y: study.plain, colour: t.tab1, width: 2 },
                {
                  name: `dropout $p = ${formatNumber(values.p)}$, test network`,
                  x: grid,
                  y: study.test,
                  colour: t.tab0,
                  width: 2.5,
                },
              ]),
              points([{ name: 'training data', x: study.x, y: study.y, colour: t.fg }]),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'x', limits: [0, 1] },
          y: { label: 'y', limits: [-2, 2] },
        },
      )
    },
    [study, values.p, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Dropout on twelve noisy points"
      caption={`${N_TRAIN} points of one period of a sine with Gaussian noise of standard deviation ${NOISE}. A network with two hidden ReLU layers of width ${values.width} is trained twice from the same initial weights by full-batch Adam with a cosine-decayed step size: once without dropout (orange) and once with dropout of probability $p$ after each hidden layer (blue, the test network: every unit kept, no rescaling). The thin blue lines are the dropout network in training mode, each under a different random mask: the thinned subnetworks whose average the test network approximates. Every model and update is the engine's. Without dropout the network bends towards individual points; dropout makes each unit useful under many masks, which smooths the fit. Too large a $p$ underfits.`}
      controls={
        <>
          <NumberField
            label="drop probability $p$"
            value={values.p}
            onChange={(v) => set({ p: v })}
            min={0}
            max={0.8}
            step={0.05}
            ladder={[0, 0.1, 0.2, 0.3, 0.5]}
          />
          <NumberField
            label="hidden width"
            value={values.width}
            onChange={(v) => set({ width: v })}
            min={8}
            max={256}
            integer
            log
            ladder={[16, 32, 64, 128]}
          />
          <NumberField
            label="epochs"
            value={values.epochs}
            onChange={(v) => set({ epochs: v })}
            min={100}
            max={5000}
            integer
            ladder={[500, 1500, 3000]}
          />
          <NumberField
            label="subnetworks drawn"
            value={values.draws}
            onChange={(v) => set({ draws: v })}
            min={0}
            max={50}
            integer
            ladder={[0, 5, 12, 30]}
          />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={[
        { label: 'no dropout: error to the true function', value: study ? formatNumber(study.plainError) : '…' },
        { label: 'dropout: error to the true function', value: study ? formatNumber(study.testError) : '…' },
        { label: 'no dropout: training MSE', value: study ? formatNumber(study.plainTrain) : '…' },
        { label: 'dropout: training MSE', value: study ? formatNumber(study.testTrain) : '…' },
        {
          label: 'RMS gap, test network to the mean of the subnetworks',
          value: study && study.draws.length > 0 ? formatNumber(study.averageGap) : '…',
        },
        { label: 'status', value: status },
      ]}
    >
      <ResponsiveChart aspect={720 / 320} build={build} />
    </FigureFrame>
  )
}
