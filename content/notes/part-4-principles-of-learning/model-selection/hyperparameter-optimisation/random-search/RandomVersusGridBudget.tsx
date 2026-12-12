import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { keyFromPath } from 'omai-engine/random'
import { dict, grid, real, sample, type RealSpace } from 'omai-engine/space'
import { bestSoFar, SVM_BEST, svmError } from '../_shared/svmSurface'

const MAX_TRIALS = 256

/** The SVM's two hyperparameters plus `extra` that the error ignores, all searched uniformly. */
function searchSpace(extra: number) {
  const dims: Record<string, RealSpace> = { logC: real(-2, 3), logGamma: real(-3, 2) }
  for (let i = 0; i < extra; i++) dims[`unused${i}`] = real(0, 1)
  return dict(dims)
}

/**
 * Best error found against the number of trials, for random search (one thin line per run, their average thick) and
 * for grids with r values per axis (one point per r), when the space holds the SVM's two hyperparameters and some that
 * do not affect the error.
 */
export function RandomVersusGridBudget() {
  const t = useTokens()
  const { values, set } = useParams({ extra: 0, runs: 8, seed: 1 })
  const { extra, runs, seed } = values

  const result = useMemo(() => {
    const sp = searchSpace(extra)
    const error = (p: Record<string, number>) => svmError(p.logC, p.logGamma)
    const trials = Array.from({ length: MAX_TRIALS }, (_, k) => k + 1)
    const random = Array.from({ length: runs }, (_, r) =>
      bestSoFar(
        trials.map((k) =>
          error(
            sample(sp, keyFromPath(0, `random-versus-grid/${seed}`, 'run', r, 'trial', k)) as Record<string, number>,
          ),
        ),
      ),
    )
    const average = trials.map((_, k) => random.reduce((a, run) => a + run[k], 0) / runs)
    const grids: { n: number; best: number; perAxis: number }[] = []
    for (let r = 2; r ** (2 + extra) <= MAX_TRIALS; r++) {
      const pts = grid(sp, r) as Record<string, number>[]
      grids.push({ n: pts.length, best: Math.min(...pts.map(error)), perAxis: r })
    }
    return { trials, random, average, grids }
  }, [extra, runs, seed])

  const lastGrid = result.grids[result.grids.length - 1]
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              x: result.random.flatMap(() => [...result.trials, NaN]),
              y: result.random.flatMap((run) => [...run, NaN]),
              colour: t.tab1,
              width: 1,
              opacity: 0.45,
            },
            { name: 'random search, average', x: result.trials, y: result.average, colour: t.tab1, width: 2 },
            {
              name: 'lowest error',
              x: [1, MAX_TRIALS],
              y: [SVM_BEST, SVM_BEST],
              colour: t.muted,
              width: 1,
              opacity: 0.7,
              dash: 'dashed',
            },
          ]),
          points([
            {
              name: 'grid search',
              x: result.grids.map((g) => g.n),
              y: result.grids.map((g) => g.best),
              colour: t.tab0,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'trials N', scale: 'log', limits: [1, MAX_TRIALS] },
          y: { label: 'best error found', limits: [0.035, 0.13] },
        },
      ),
    [result, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Random search against grid search as the budget grows"
      caption="The best cross-validated error of an RBF support vector machine found within N trials, on the tabulated error over log C and log γ. Thin orange lines: random-search runs, each the running best of its own trials; thick orange: their average. Blue points: grids with r values on every axis, at their budgets r^D. The dashed line is the lowest error in the table. Add hyperparameters that do not affect the error: the grid's budget for r values per axis grows as r^D and it tests only r² distinct (C, γ) pairs, while the random-search curves do not move, because their projection onto (C, γ) is the same random search."
      controls={
        <>
          <NumberField
            label="hyperparameters that do not matter"
            value={extra}
            onChange={(v) => set({ extra: v })}
            min={0}
            max={4}
            integer
            slider={false}
            ladder={[0, 1, 2, 3]}
          />
          <NumberField
            label="random-search runs"
            value={runs}
            onChange={(v) => set({ runs: v })}
            min={1}
            max={30}
            integer
            slider={false}
            ladder={[4, 8, 16]}
          />
          <NumberField
            label="seed"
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
        { label: 'dimensions D', value: String(2 + extra) },
        { label: `random search, average best of ${MAX_TRIALS}`, value: formatNumber(result.average[MAX_TRIALS - 1]) },
        {
          label: `largest grid (${lastGrid.perAxis} per axis, ${lastGrid.n} trials)`,
          value: formatNumber(lastGrid.best),
        },
        { label: 'lowest error in the table', value: formatNumber(SVM_BEST) },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
