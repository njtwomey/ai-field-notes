import { useCallback, useMemo } from 'react'
import { cartesian, type Curve, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { std } from 'omai-engine/stats'
import { contentStage } from '@/workers/stage'
import { useLastResult } from '../../_shared/figureHooks'
import type { BestOfJInput, BestOfJRun } from '../_shared/selection-studies.stage'

type Study = { candidates: number; runs: BestOfJRun[]; eMax: number[] }

const TEST_ROWS = 4000

/**
 * The best of J cross-validation scores against J. Each replicate draws a data set, scores every candidate by
 * stratified 5-fold cross-validation once, and reads off the best score among the first J candidates for every J. The
 * true accuracy of that best candidate comes from refitting it on all rows and scoring it on a large fresh sample.
 */
export function BestOfJScores() {
  const { values: state, set } = useParams({ n: 50, candidates: 100, separation: 0, replicates: 8, seed: 5 })
  const tk = useTokens()
  const { n, candidates, separation, replicates, seed } = state
  // Scoring every candidate on every replicate takes seconds: the study runs in the stage worker.
  const stages = useMemo(
    () => [
      contentStage<undefined, { runs: BestOfJRun[]; eMax: number[] }>({
        name: 'cross-validating',
        module: 'selection-bias-and-nested-cross-validation/_shared/selection-studies',
        fn: 'bestOfJ',
        input: (): BestOfJInput => ({ n, candidates, separation, replicates, seed, testRows: TEST_ROWS }),
      }),
      {
        name: 'done',
        weight: 0,
        run: (r: { runs: BestOfJRun[]; eMax: number[] }): Study => ({ candidates, ...r }),
      },
    ],
    [n, candidates, separation, replicates, seed],
  )
  const job = useJob<Study>({ stages, inputs: [stages] })
  const study = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'
  const view = useMemo(() => {
    if (!study) return undefined
    const runs = study.runs
    const js = Array.from({ length: study.candidates }, (_, j) => j + 1)
    const average = (pick: (r: BestOfJRun) => number[]) =>
      js.map((_, j) => runs.reduce((a, r) => a + pick(r)[j], 0) / runs.length)
    // The average single candidate: the mean of all scores over candidates and replicates.
    const all = runs.flatMap((r) => r.scores)
    const typical = all.reduce((a, b) => a + b, 0) / all.length
    // σ̂: the spread of a single candidate's score over candidates and replicates, the noise of one estimate when
    // every candidate has the same true accuracy.
    const sigma = all.length > 1 ? std(all, { ddof: 1 }) : Number.NaN
    return {
      runs,
      js,
      best: average((r) => r.best),
      truth: average((r) => r.truthOfWinner),
      typical,
      sigma,
      gaussian: js.map((_, j) => typical + sigma * study.eMax[j]),
      bound: js.map((J) => typical + sigma * Math.sqrt(2 * Math.log(J))),
    }
  }, [study])
  const build = useCallback(
    (fig: Figure) => {
      const opacity = stale ? 0.4 : 1
      const J = view?.js.length ?? candidates
      const curves: Curve[] = view
        ? [
            ...view.runs.map((r) => ({
              name: 'best CV accuracy, one data set',
              x: view.js,
              y: r.best,
              colour: tk.tab1,
              width: 1,
              opacity: 0.35 * opacity,
            })),
            { name: 'best CV accuracy, average', x: view.js, y: view.best, colour: tk.tab1, opacity },
            { name: "winner's true accuracy, average", x: view.js, y: view.truth, colour: tk.fg, opacity },
            { name: 'chance', x: [1, J], y: [0.5, 0.5], colour: tk.muted, dash: 'dashed' },
            {
              name: 'mean + $\\hat{\\sigma}\\sqrt{2 \\ln J}$, the maximal-inequality bound',
              x: view.js,
              y: view.bound,
              colour: tk.tab0,
              dash: 'dashed',
            },
            {
              name: 'mean + $\\hat{\\sigma}$ · E max of $J$ normals',
              x: view.js,
              y: view.gaussian,
              colour: tk.tab2,
              dash: 'dashed',
            },
          ]
        : [{ name: 'chance', x: [1, J], y: [0.5, 0.5], colour: tk.muted, dash: 'dashed' }]
      // J runs from 1; the accuracy axis reaches below 0.35 when one replicate's best score starts lower.
      const lowest = view ? Math.min(...view.runs.map((r) => r.best[0])) : 0.35
      return cartesian([lines(curves)], {
        figure: fig,
        x: { label: 'number of candidates $J$', scale: 'log', limits: [1, J] },
        y: { label: 'accuracy', limits: [Math.min(0.35, Math.floor(lowest * 20) / 20), 1] },
      })
    },
    [view, candidates, stale, tk],
  )
  const shownJ = view?.js.length ?? candidates
  const last = shownJ - 1
  const value = (v: number | undefined) => (view && v !== undefined ? formatNumber(v) : '—')
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The best of $J$ cross-validation scores"
      controls={
        <>
          <NumberField
            label="rows $n$"
            value={state.n}
            onChange={(v) => set({ n: v })}
            min={20}
            max={400}
            integer
            ladder={[30, 50, 100, 200]}
          />
          <NumberField
            label="candidates $J$"
            value={state.candidates}
            onChange={(v) => set({ candidates: v })}
            min={2}
            max={200}
            integer
            ladder={[10, 50, 100, 200]}
          />
          <NumberField
            label="signal in pair 0 (separation)"
            value={state.separation}
            onChange={(v) => set({ separation: v })}
            min={0}
            max={2}
            step={0.1}
          />
          <NumberField
            label="replicate data sets"
            value={state.replicates}
            onChange={(v) => set({ replicates: v })}
            min={1}
            max={20}
            integer
            ladder={[4, 8, 16]}
          />
          <NumberField label="seed" value={state.seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
        </>
      }
      caption="$J$ candidate classifiers, each a 5-nearest-neighbour rule on its own pair of features, scored by stratified 5-fold cross-validation on $n$ rows. Only pair 0 can carry signal; at separation 0 the labels are pure noise and every candidate's true accuracy is 0.5. Thin orange lines: the best cross-validation accuracy among the first $J$ candidates, one line per replicate data set. Thick orange: their average. Ink: the average true accuracy of the candidate that won, measured on 4,000 fresh rows. The gap between the two is the optimism of the reported score. It grows with $J$ and shrinks as $n$ grows. Blue, dashed: the average single score plus $\hat{\sigma}\sqrt{2 \ln J}$, the maximal-inequality bound. Green, dashed: the average single score plus $\hat{\sigma}$ times the expected maximum of $J$ independent standard normals, where $\hat{\sigma}$ is the standard deviation of one candidate's score over candidates and data sets. At separation 0 the average best score follows the Gaussian curve closely and stays below the bound. Raise the separation to give pair 0 real signal: the winner is then usually pair 0, the overlays no longer apply, and the gap narrows but does not close."
      readouts={[
        {
          label: 'average single candidate, CV',
          value: view ? formatNumber(view.typical) : `computing… ${Math.round(job.progress * 100)}%`,
        },
        { label: `best of ${shownJ}, CV`, value: value(view?.best[last]) },
        { label: "winner's true accuracy", value: value(view?.truth[last]) },
        { label: 'optimism', value: value(view ? view.best[last] - view.truth[last] : undefined) },
        { label: '$\\hat{\\sigma}$, spread of one score', value: value(view?.sigma) },
        {
          label: `equal independent candidates, $\\hat{\\sigma}$ · E max of ${shownJ} normals`,
          value: value(view ? view.gaussian[last] - view.typical : undefined),
        },
        {
          label: `bound $\\hat{\\sigma}\\sqrt{2 \\ln ${shownJ}}$`,
          value: value(view ? view.bound[last] - view.typical : undefined),
        },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} build={build} />
    </FigureFrame>
  )
}
