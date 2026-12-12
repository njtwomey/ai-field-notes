import { useCallback, useEffect, useMemo } from 'react'
import { band, cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  Choice,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { CLEAN_LINE, type OutlierKind, outlierLine, ransacTrace } from '../_shared/consensus'
import { lineAt, lineFit } from '../_shared/robust'

const KINDS: { value: OutlierKind; label: string }[] = [
  { value: 'vertical', label: 'shifted up' },
  { value: 'leverage', label: 'leverage' },
  { value: 'both', label: 'half of each' },
]

const N = 50
const X_LIMITS: [number, number] = [0, 12.5]
const Y_LIMITS: [number, number] = [-6, 36]
const GRID = [0, 12.5]

/** RANSAC on a contaminated line, one trial per frame: the pair drawn, its inlier band and the best trial so far. */
export function RansacTrials() {
  const t = useTokens()
  const { values, set } = useParams({
    kind: 'both' as OutlierKind,
    contamination: 0.4,
    threshold: 2,
    maxTrials: 100,
    stop: 0.99,
    seed: 1,
  })
  const { kind, contamination, threshold, maxTrials, stop, seed } = values

  const data = useMemo(() => outlierLine(seed, { n: N, contamination, kind }), [seed, contamination, kind])
  const run = useMemo(
    () => ransacTrace(data.x, data.y, { threshold, maxTrials, stopProbability: stop, seed }),
    [data, threshold, maxTrials, stop, seed],
  )
  const ols = useMemo(() => lineFit(data.x, data.y), [data])

  const count = Math.max(1, run.trials.length)
  const walk = usePlayback(count, { fps: 60 })
  const { pause, seek } = walk
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const frame = Math.min(walk.frame, count - 1)
  const trial = run.trials[frame]
  const last = frame === count - 1

  const build = useCallback(
    (fig: Figure) => {
      const inside = new Set(trial?.inliers ?? [])
      const idx = data.x.map((_, i) => i)
      const ins = idx.filter((i) => inside.has(i))
      const outs = idx.filter((i) => !inside.has(i))
      const pick = (rows: number[], v: readonly number[]) => rows.map((i) => v[i] ?? 0)
      const pair = trial?.pair ?? []
      const on = (l: { intercept: number; slope: number }) => GRID.map((v) => lineAt(l, v))
      return cartesian(
        [
          ...(trial
            ? [
                band([
                  {
                    name: 'this trial: within the threshold',
                    x: GRID,
                    lower: on(trial.line).map((v) => v - threshold),
                    upper: on(trial.line).map((v) => v + threshold),
                    colour: t.tab0,
                    opacity: 0.15,
                  },
                ]),
              ]
            : []),
          lines([
            { name: 'clean line', x: GRID, y: on(CLEAN_LINE), colour: t.muted, dash: 'dashed' },
            { name: 'least squares', x: GRID, y: on(ols), colour: t.tab1, width: 2 },
            ...(trial ? [{ name: 'this trial', x: GRID, y: on(trial.line), colour: t.tab0, width: 1.5 }] : []),
            ...(trial
              ? [{ name: 'best trial so far', x: GRID, y: on(trial.bestLine), colour: t.tab2, width: 2.5 }]
              : []),
            ...(last ? [{ name: 'refit on its inliers', x: GRID, y: on(run.refit), colour: t.fg, width: 2 }] : []),
          ]),
          points(
            [
              { name: 'inliers of this trial', x: pick(ins, data.x), y: pick(ins, data.y), colour: t.tab0, size: 5 },
              { name: 'other points', x: pick(outs, data.x), y: pick(outs, data.y), colour: t.muted, size: 5 },
              {
                name: 'the pair drawn',
                x: pick(pair, data.x),
                y: pick(pair, data.y),
                colour: t.fg,
                symbol: 'diamond',
                size: 10,
              },
            ].filter((p) => p.x.length > 0),
          ),
        ],
        { figure: fig, x: { label: 'x', limits: X_LIMITS }, y: { label: 'y', limits: Y_LIMITS } },
      )
    },
    [data, trial, threshold, ols, run, last, t],
  )

  const bad = data.outlier.filter(Boolean).length
  const required = trial ? Math.min(trial.required, maxTrials) : maxTrials
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="RANSAC, one trial at a time"
      playback={walk}
      caption={`Fifty points from omai's linearOutliers generator: inliers on y = 2 + 1.5x (dashed) with noise of standard deviation 1, and a fraction of outliers 15 units away, shifted up, at high leverage below the line on the right, or half of each. omai's ransacAlgorithm draws two points per trial (ink diamonds) and counts the points within the threshold of the line through them (blue band and blue points). Green is the trial with the most inliers so far; at the last frame the ink line is least squares refitted to that trial's inliers. The run stops once enough trials have been made for probability p of at least one all-inlier pair, given the best inlier fraction so far. With the defaults (20 outliers, threshold 2, p = 0.99, seed 1) least squares has slope −0.02. Trials 1 to 7 each contain an outlier. Trial 8 draws two clean points close together, and its line has slope 2.55 and only 10 inliers. Trial 9 draws two clean points far apart and gets 27 inliers, which cuts the trials needed from 93 to 14. The refit has slope 1.51 and intercept 2.04.`}
      controls={
        <>
          <Player controller={walk} stamp={(f) => `trial ${f + 1}`} />
          <Choice label="outliers" value={kind} options={KINDS} onChange={(v) => set({ kind: v })} width="auto" />
          <NumberField
            label="contaminated fraction"
            value={contamination}
            onChange={(v) => set({ contamination: v })}
            min={0}
            max={0.5}
            step={0.05}
            ladder={[0.1, 0.2, 0.4, 0.5]}
          />
          <NumberField
            label="residual threshold"
            value={threshold}
            onChange={(v) => set({ threshold: v })}
            min={0.1}
            max={10}
            step={0.1}
            ladder={[0.5, 1, 2, 4, 8]}
          />
          <NumberField
            label="most trials"
            value={maxTrials}
            onChange={(v) => set({ maxTrials: v })}
            min={1}
            max={1000}
            step={1}
            integer
            ladder={[10, 50, 100, 500]}
            slider={false}
          />
          <NumberField
            label="stop probability p"
            value={stop}
            onChange={(v) => set({ stop: v })}
            min={0.5}
            max={0.9999}
            step={0.01}
            ladder={[0.9, 0.99, 0.999]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={[
        { label: 'trial', value: `${frame + 1} of ${run.trials.length}` },
        { label: 'inliers of this trial', value: `${trial?.inliers.length ?? 0} of ${N}` },
        { label: 'most inliers so far', value: `${trial?.bestInliers.length ?? 0} (${N - bad} clean points)` },
        { label: 'trials needed for p', value: `${required}` },
        { label: 'least-squares slope', value: formatNumber(ols.slope) },
        { label: 'RANSAC slope (refit)', value: last ? formatNumber(run.refit.slope) : '·' },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}
