import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { useLastResult } from '../../_shared/figureHooks'
import type { NestedOnNoiseInput } from '../_shared/selection-studies.stage'

type Run = { unnested: number; nested: number }
/** The replicates and how many there were, so a finished result is drawn on its own axis. */
type Study = { replicates: number; runs: Run[] }

/** Unnested and nested cross-validation of a search over J candidates, on replicate data sets with pure-noise labels. */
export function NestedOnNoise() {
  const { values: state, set } = useParams({ candidates: 10, n: 50, replicates: 10, seed: 4 })
  const tk = useTokens()
  const { candidates, n, replicates, seed } = state
  const stages = useMemo(
    () => [
      contentStage<undefined, Run[]>({
        name: 'cross-validating',
        module: 'selection-bias-and-nested-cross-validation/_shared/selection-studies',
        fn: 'nestedOnNoise',
        input: (): NestedOnNoiseInput => ({ candidates, n, replicates, seed }),
      }),
      { name: 'done', weight: 0, run: (runs: Run[]): Study => ({ replicates, runs }) },
    ],
    [candidates, n, replicates, seed],
  )
  const job = useJob<Study>({ stages, inputs: [stages] })
  const study = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'
  const runs = useMemo(() => study?.runs ?? [], [study])
  const shown = study?.replicates ?? replicates
  const view = useMemo(() => {
    const index = runs.map((_, r) => r + 1)
    const mean = (v: number[]) => (v.length ? v.reduce((a, b) => a + b, 0) / v.length : Number.NaN)
    const unnested = runs.map((r) => r.unnested)
    const nestedScores = runs.map((r) => r.nested)
    return {
      index,
      unnested,
      nested: nestedScores,
      // The segment joining the two estimates of each data set, as one curve broken by NaN.
      pairs: {
        x: runs.flatMap((_, i) => [i + 1, i + 1, Number.NaN]),
        y: runs.flatMap((r) => [r.nested, r.unnested, Number.NaN]),
      },
      meanUnnested: mean(unnested),
      meanNested: mean(nestedScores),
    }
  }, [runs])
  const build = useCallback(
    (fig: Figure) => {
      const opacity = stale ? 0.4 : 1
      const ends = [0.5, shown + 0.5]
      return cartesian(
        [
          lines([
            { name: 'true accuracy', x: ends, y: [0.5, 0.5], colour: tk.fg, dash: 'dashed' },
            ...(runs.length
              ? [
                  { name: 'same data set', ...view.pairs, colour: tk.muted, width: 1, opacity },
                  {
                    name: 'mean, unnested',
                    x: ends,
                    y: [view.meanUnnested, view.meanUnnested],
                    colour: tk.tab1,
                    width: 1,
                  },
                  { name: 'mean, nested', x: ends, y: [view.meanNested, view.meanNested], colour: tk.tab2, width: 1 },
                ]
              : []),
          ]),
          ...(runs.length
            ? [
                points([
                  { name: 'best CV accuracy (unnested)', x: view.index, y: view.unnested, colour: tk.tab1, opacity },
                  { name: 'nested estimate', x: view.index, y: view.nested, colour: tk.tab2, opacity },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          x: { label: 'replicate data set', limits: [0.5, shown + 0.5], ticks: { interval: 1 } },
          y: { label: 'estimated accuracy', limits: [0.2, 0.9] },
        },
      )
    },
    [runs, view, shown, stale, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Unnested and nested estimates on noise"
      controls={
        <>
          <NumberField
            label="candidates J"
            value={state.candidates}
            onChange={(v) => set({ candidates: v })}
            min={1}
            max={100}
            integer
            ladder={[1, 10, 30, 100]}
            slider={false}
          />
          <NumberField
            label="rows n"
            value={state.n}
            onChange={(v) => set({ n: v })}
            min={20}
            max={200}
            integer
            ladder={[30, 50, 100, 200]}
            slider={false}
          />
          <NumberField
            label="replicate data sets"
            value={state.replicates}
            onChange={(v) => set({ replicates: v })}
            min={2}
            max={30}
            integer
            ladder={[5, 10, 20]}
            slider={false}
          />
          <NumberField
            label="seed"
            value={state.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            integer
            slider={false}
          />
        </>
      }
      caption="Each replicate draws n rows with labels that are a fair coin, exactly half of each class, independent of 2J standard normal features. The search scores J candidates (5-nearest neighbours on one feature pair each) by stratified 5-fold cross-validation and keeps the best. Orange: the best cross-validation accuracy, the number a tuning run reports. Green: the nested estimate, whose outer 5-fold loop scores the whole search on rows it never saw. The thin segment joins the two estimates from the same data set. Every classifier has true accuracy 0.5 (dashed). The orange points rise with J and stay above 0.5; the green points scatter around 0.5 at every J. With J = 1 there is nothing to select and the two estimates agree on average."
      readouts={[
        {
          label: 'mean best CV accuracy (unnested)',
          value: runs.length ? formatNumber(view.meanUnnested) : `computing… ${Math.round(job.progress * 100)}%`,
        },
        { label: 'mean nested estimate', value: runs.length ? formatNumber(view.meanNested) : '—' },
        { label: 'true accuracy', value: '0.5' },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} build={build} />
    </FigureFrame>
  )
}
