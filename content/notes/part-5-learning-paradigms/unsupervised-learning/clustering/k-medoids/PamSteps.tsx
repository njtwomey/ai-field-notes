import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, lines, points, type Curve, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, Player, ResponsiveChart, useParams, usePlayback, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { DISSIMILARITY_OPTIONS, pamTrace, WORKED, WORKED_NAMES, type Dissimilarity } from '../_shared/medoids'

/** What a step of PAM did, from the medoids before and after it. */
function describe(before: readonly number[] | undefined, after: readonly number[]): string {
  if (!before) return `BUILD: first medoid ${WORKED_NAMES[after[0]]}`
  if (after.length > before.length) return `BUILD: add medoid ${WORKED_NAMES[after[after.length - 1]]}`
  const out = before.find((m) => !after.includes(m))
  const into = after.find((m) => !before.includes(m))
  if (out === undefined || into === undefined) return 'SWAP: no exchange lowers the cost (converged)'
  return `SWAP: ${WORKED_NAMES[out]} → ${WORKED_NAMES[into]}`
}

/**
 * PAM on the seven points of the worked example with k = 2, one step per frame: two BUILD steps that add a medoid
 * each, then SWAP steps that each make the best exchange of a medoid for a non-medoid.
 */
export function PamSteps() {
  const t = useTokens()
  const { values, set } = useParams({ metric: 'manhattan' as Dissimilarity })
  const states = useMemo(() => pamTrace(WORKED, 2, values.metric), [values.metric])
  const pb = usePlayback(states.length, { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [states, pause, seek])
  const at = Math.min(pb.frame, states.length - 1)
  const state = states[at]
  const label = describe(at > 0 ? states[at - 1].medoids : undefined, state.medoids)

  const build = useCallback(
    (fig: Figure) => {
      // Each point's link to its medoid: an L-shaped path for Manhattan distance, a straight segment for Euclidean.
      const xs: number[] = []
      const ys: number[] = []
      WORKED.forEach((p, i) => {
        const medoid = state.medoids[state.labels[i]]
        if (medoid === i) return
        const m = WORKED[medoid]
        if (values.metric === 'manhattan') {
          xs.push(p[0], m[0], m[0], NaN)
          ys.push(p[1], p[1], m[1], NaN)
        } else {
          xs.push(p[0], m[0], NaN)
          ys.push(p[1], m[1], NaN)
        }
      })
      const links: Curve = { name: 'distance to the medoid', x: xs, y: ys, colour: t.muted, width: 1.5, dash: 'dashed' }
      const sets: PointSet[] = state.medoids.flatMap((_, j) => {
        const idx = WORKED.flatMap((_, i) => (state.labels[i] === j ? [i] : []))
        return idx.length
          ? [
              {
                name: `cluster ${j + 1}`,
                x: idx.map((i) => WORKED[i][0]),
                y: idx.map((i) => WORKED[i][1]),
                colour: [t.tab0, t.tab1][j],
                size: 9,
              },
            ]
          : []
      })
      return cartesian(
        [
          ...(xs.length ? [lines([links])] : []),
          points(sets),
          points([
            {
              name: 'medoids',
              x: state.medoids.map((m) => WORKED[m][0]),
              y: state.medoids.map((m) => WORKED[m][1]),
              colour: t.fg,
              symbol: 'diamond',
              size: 18,
            },
            {
              name: 'names',
              x: WORKED.map((p) => p[0]),
              y: WORKED.map((p) => p[1]),
              labels: WORKED_NAMES,
              labelOffset: [4, -10],
              symbol: 'none',
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          legend: false,
          x: { label: '$x_1$', limits: [0, 11] },
          y: { label: '$x_2$', limits: [-1, 12] },
        },
      )
    },
    [state, values.metric, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={pb}
      title="PAM, step by step"
      caption="The seven points of the worked example with $k = 2$, coloured by cluster (blue and orange), with the medoids as ink diamonds. Step through PAM with the player: the first BUILD step picks the point with the smallest total dissimilarity to all others, the second adds the point that lowers the total most, and each SWAP step makes the single exchange of a medoid for a non-medoid that lowers the total most, until none does. Dashed grey lines join each point to its medoid; under the Manhattan dissimilarity they follow the grid. Switch to the Euclidean dissimilarity to see the run change."
      controls={
        <div className="flex w-full flex-col gap-3">
          <Select
            label="dissimilarity"
            width="auto"
            value={values.metric}
            options={DISSIMILARITY_OPTIONS}
            onChange={(v) => set({ metric: v })}
          />
          <Player controller={pb} stamp={(f) => `step ${Math.min(f, states.length - 1) + 1} of ${states.length}`} />
        </div>
      }
      readouts={[
        { label: 'step', value: label },
        { label: 'medoids', value: state.medoids.map((m) => WORKED_NAMES[m]).join(', ') },
        { label: 'total dissimilarity', value: formatNumber(state.cost) },
      ]}
    >
      <ResponsiveChart square build={build} />
    </FigureFrame>
  )
}
