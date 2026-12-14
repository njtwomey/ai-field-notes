import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, ResponsiveChart, useColourMode, useJob } from 'omai-render/react'
import { contentStage } from '@/workers/stage'
import type { Maps, MapsInput } from './type-i-error.stage'

/** The design grid: group 1 fixed, group 2's size and its standard deviation relative to group 1's. */
const N1 = 20
const ALPHA = 0.05
const REPS = 1000
const LOG_RATIOS = Array.from({ length: 17 }, (_, i) => -2 + i / 4)
const N2S = Array.from({ length: 12 }, (_, j) => 5 * (j + 1))
const SEED = 'welch-t-test/type-i-error'

const INPUT: MapsInput = { n1: N1, alpha: ALPHA, reps: REPS, logRatios: LOG_RATIOS, n2s: N2S, seed: SEED }

/** Simulated type I error of the pooled and Welch tests over a grid of designs, computed in the stage worker. */
export function TypeIErrorMaps() {
  const mode = useColourMode()
  const stages = useMemo(
    () => [
      contentStage<undefined, Maps>({
        name: 'simulating',
        module: 'welch-t-test/type-i-error',
        fn: 'typeIErrorMaps',
        input: () => INPUT,
      }),
    ],
    [],
  )
  const job = useJob<Maps>({ stages, inputs: [] })
  const maps = job.phase === 'done' ? job.result : undefined

  // Centre the diverging scale on the nominal α: neutral is correct, blue too cautious, red too many false positives.
  const ramp = useMemo(
    () => [...palette.diverging.negative, palette.diverging.midpoint[mode], ...palette.diverging.positive],
    [mode],
  )
  const panel = useCallback(
    (z: number[][] | undefined, title: string) => (fig: Figure) =>
      cartesian(
        z === undefined
          ? []
          : [
              heatmap(z, {
                x: LOG_RATIOS,
                y: N2S,
                smooth: 'cells',
                ramp,
                range: [0, 2 * ALPHA],
                centre: ALPHA,
                label: 'Type I error',
                cellText: (v, row, col) =>
                  `n₂ = ${N2S[row]}, log₂ ratio = ${LOG_RATIOS[col]}: ${(100 * v).toFixed(1)}%`,
              }),
            ],
        {
          figure: fig,
          title,
          x: { label: 'log₂(sd₂ / sd₁)', limits: [-2.125, 2.125] },
          y: { label: 'n₂', limits: [2.5, 62.5] },
        },
      ),
    [ramp],
  )
  const buildPooled = useMemo(() => panel(maps?.pooled, "Pooled (Student's) t-test"), [panel, maps])
  const buildWelch = useMemo(() => panel(maps?.welch, "Welch's t-test"), [panel, maps])

  const status =
    job.phase === 'running'
      ? ` (Simulating: ${Math.round(100 * job.progress)}%.)`
      : job.phase === 'error'
        ? ` (Simulation failed: ${String(job.error)}.)`
        : ''
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="How often each test rejects a true null"
      caption={`Both groups have the same mean, so every rejection is a false positive; a correct test rejects ${
        100 * ALPHA
      }% of the time (the neutral colour). Group 1 has $n_1 = ${N1}$. Across the x-axis, group 2's standard deviation runs from a quarter to four times group 1's. Red means too many false positives, blue too few. Each cell is ${REPS.toLocaleString(
        'en',
      )} simulated experiments, computed in your browser: each group's sample mean and variance are drawn from their exact normal and $\\chi^2$ sampling laws. A cell's Monte Carlo standard deviation is about 0.007 at a true rate of 0.05.${status}`}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={1.05} build={buildPooled} />
        <ResponsiveChart aspect={1.05} build={buildWelch} />
      </div>
    </FigureFrame>
  )
}
