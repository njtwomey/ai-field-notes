import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { useLastResult } from '../_shared/use-last-result'
import type { DistractorMode } from '../_shared/weak-label-risks'
import type { AmbiguitySweepInput, ambiguitySweep } from './ambiguity-sweep.stage'

type Sweep = ReturnType<typeof ambiguitySweep>

const GRID = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]
const MODES: { value: DistractorMode; label: string }[] = [
  { value: 'uniform', label: 'every wrong label, independently' },
  { value: 'paired', label: 'one fixed partner label' },
]

/**
 * Test accuracy of linear softmax models trained on candidate sets, against the ambiguity degree ε, for the naive
 * loss, CLPL and PRODEN. A draggable line reads off one ε.
 */
export function AmbiguitySweep() {
  const t = useTokens()
  const { values, set } = useParams({
    classes: 5,
    perClass: 40,
    spread: 1,
    mode: 'uniform' as DistractorMode,
    q: 0.5,
    seed: 1,
  })
  const { classes, perClass, spread, mode, q, seed } = values
  const tag = `${classes}/${perClass}/${spread}/${mode}/${seed}`
  const stages = useMemo(
    () => [
      contentStage<undefined, Sweep>({
        name: 'fitting at every ambiguity degree',
        module: 'partial-label-learning/ambiguity-sweep',
        fn: 'ambiguitySweep',
        input: (): AmbiguitySweepInput => ({ tag, classes, perClass, spread, mode, grid: GRID, seed }),
      }),
    ],
    [tag, classes, perClass, spread, mode, seed],
  )
  const job = useJob<Sweep>({ stages, inputs: [tag] })
  const sweep = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = sweep === undefined || sweep.tag !== tag
  const opacity = stale ? 0.4 : 1
  const index = Math.round(q * 10)

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'chance, $1/K$',
              x: [0, 1],
              y: [1 / classes, 1 / classes],
              colour: t.muted,
              dash: 'dotted',
              width: 1,
            },
            {
              name: 'every candidate as positive',
              x: sweep ? GRID : [],
              y: sweep ? sweep.naive : [],
              colour: t.tab2,
              markers: true,
              opacity,
            },
            { name: 'CLPL', x: sweep ? GRID : [], y: sweep ? sweep.clpl : [], colour: t.tab0, markers: true, opacity },
            {
              name: 'PRODEN',
              x: sweep ? GRID : [],
              y: sweep ? sweep.proden : [],
              colour: t.tab1,
              markers: true,
              opacity,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'ambiguity degree $\\varepsilon$ (probability a distractor joins)', limits: [0, 1] },
          y: { label: 'test accuracy', limits: [0, 1] },
        },
      ),
    [sweep, classes, opacity, t],
  )

  const read = (ys: number[] | undefined) => (ys ? formatNumber(ys[index]) : job.phase === 'error' ? 'failed' : '…')

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Partial labels: accuracy against the ambiguity degree"
      caption="$K$ Gaussian clusters on a ring, one class each, from the engine's clusterAssumption generator; 1000 fresh points score each model. Every training point's candidate set holds its true label and some distractors. With 'every wrong label' each wrong class joins independently with probability $\varepsilon$. With 'one fixed partner' only the next class round the ring, $(y + 1) \bmod K$, joins, with probability $\varepsilon$. Both settings have ambiguity degree $\varepsilon$. Three linear softmax models are fitted at each $\varepsilon$: the one-against-all logistic loss that treats every candidate as a positive (green), CLPL, which pushes up the candidates' average score (blue), and PRODEN, which weights each candidate by the model's current belief and refits ten times (orange); the dotted line is chance. Drag the vertical line to read off one $\varepsilon$. With the defaults PRODEN keeps 0.92 accuracy up to $\varepsilon = 0.5$, where the naive loss has fallen to 0.73 and CLPL to 0.80. At $\varepsilon = 1$ with a fixed partner every set is $\{y, y + 1\}$, the two labels cannot be told apart, and every method falls to about one half."
      controls={
        <>
          <Select label="distractors" value={mode} options={MODES} onChange={(v) => set({ mode: v })} />
          <NumberField
            label="classes $K$"
            value={classes}
            onChange={(v) => set({ classes: v })}
            min={3}
            max={10}
            integer
          />
          <NumberField
            label="points per class"
            value={perClass}
            onChange={(v) => set({ perClass: v })}
            min={10}
            max={200}
            integer
            ladder={[20, 40, 100]}
          />
          <NumberField
            label="cluster spread"
            value={spread}
            onChange={(v) => set({ spread: v })}
            min={0.3}
            max={2}
            step={0.1}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={[
        { label: '$\\varepsilon$', value: formatNumber(GRID[index]) },
        { label: 'mean set size', value: sweep ? formatNumber(sweep.setSize[index]) : '…' },
        { label: 'naive', value: read(sweep?.naive) },
        { label: 'CLPL', value: read(sweep?.clpl) },
        { label: 'PRODEN', value: read(sweep?.proden) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab3}
            axis="x"
            value={GRID[index]}
            min={0}
            max={1}
            label="ambiguity degree"
            onChange={(v) => set({ q: Math.round(Math.min(1, Math.max(0, v)) * 10) / 10 })}
          />
        }
      />
    </FigureFrame>
  )
}
