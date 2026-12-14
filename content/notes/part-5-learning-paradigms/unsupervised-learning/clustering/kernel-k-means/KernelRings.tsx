import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
  Select,
} from 'omai-render/react'
import type { Tokens } from 'omai-render/theme'
import { adjustedRandScore } from 'omai-engine/metrics'
import {
  KERNEL_START_OPTIONS,
  kernelKMeansTrace,
  planeKMeans,
  rings,
  startsStudy,
  type KernelStart,
} from '../_shared/kernel-rings'

const STARTS = 20

function panel(fig: Figure, t: Tokens, x: number[][], labels: number[], title: string) {
  const sets = [0, 1].flatMap((c) => {
    const idx = labels.flatMap((l, i) => (l === c ? [i] : []))
    return idx.length
      ? [
          {
            name: `cluster ${c + 1}`,
            x: idx.map((i) => x[i][0]),
            y: idx.map((i) => x[i][1]),
            colour: [t.tab0, t.tab1][c],
            symbol: c === 0 ? 'circle' : 'rect',
            size: 5,
          },
        ]
      : []
  })
  return cartesian(sets.length ? [points(sets)] : [], {
    figure: fig,
    title,
    legend: false,
    aspect: 'equal',
    x: { limits: [-1.3, 1.3], label: '$x_1$' },
    y: { limits: [-1.3, 1.3], label: '$x_2$' },
  })
}

/**
 * Two concentric rings clustered by k-means in the plane and by kernel k-means with an RBF kernel, the second one
 * reassignment per frame from its starting labels.
 */
export function KernelRings() {
  const t = useTokens()
  const { values, set } = useParams({ factor: 0.3, gamma: 5, start: 'k-means++' as KernelStart, seed: 1 })
  const data = useMemo(() => rings(values.factor, 0), [values.factor])
  const km = useMemo(() => planeKMeans(data.x, values.seed), [data, values.seed])
  const run = useMemo(
    () => kernelKMeansTrace(data.x, data.y, values.gamma, values.start, values.seed),
    [data, values.gamma, values.start, values.seed],
  )
  const study = useMemo(
    () => startsStudy(data.x, data.y, values.gamma, values.start, STARTS),
    [data, values.gamma, values.start],
  )
  const pb = usePlayback(run.states.length, { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const at = Math.min(pb.frame, run.states.length - 1)
  const state = run.states[at]
  const kmAri = useMemo(() => adjustedRandScore(data.y, km).estimate.value, [data, km])

  const buildKm = useCallback(
    (fig: Figure) => panel(fig, t, data.x, km, `k-means in the plane: ARI ${kmAri.toFixed(2)}`),
    [t, data, km, kmAri],
  )
  const buildKernel = useCallback(
    (fig: Figure) => panel(fig, t, data.x, state.labels, `kernel k-means, step ${at}: ARI ${state.ari.toFixed(2)}`),
    [t, data, state, at],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={pb}
      title="k-means and kernel k-means on two rings"
      caption={`200 points on two concentric rings of radius 1 and ${values.factor}, $k = 2$, with the two clusters as blue circles and orange squares. Left: k-means in the plane cuts the rings in half along a straight line, whatever its start. Right: kernel k-means with the RBF kernel $\\exp(-\\gamma \\lVert \\mathbf{x} - \\mathbf{x}' \\rVert^2)$, one reassignment per frame of the player from its starting labels; the readouts compare the objective (the summed feature-space squared distance to the cluster means) with that of the true rings. Where the rings have the lower objective, a start that reaches them wins; where they do not (a wide inner ring, or $\\gamma$ too small or too large), no start finds them. The last readout runs ${STARTS} starts and reports how many end on the rings.`}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <NumberField
              label="inner radius"
              value={values.factor}
              onChange={(v) => set({ factor: v })}
              min={0.1}
              max={0.9}
              step={0.05}
              ladder={[0.2, 0.3, 0.4, 0.5, 0.7]}
            />
            <NumberField
              label="$\gamma$, RBF inverse width"
              value={values.gamma}
              onChange={(v) => set({ gamma: v })}
              min={0.1}
              max={100}
              step={0.1}
              ladder={[0.5, 1, 3, 5, 10, 30]}
            />
            <Select
              label="starting labels"
              value={values.start}
              options={KERNEL_START_OPTIONS}
              onChange={(v) => set({ start: v })}
            />
            <NumberField
              label="start seed"
              value={values.seed}
              onChange={(v) => set({ seed: v })}
              min={0}
              max={99}
              integer
            />
          </div>
          <Player
            controller={pb}
            stamp={(f) => `step ${Math.min(f, run.states.length - 1)} of ${run.states.length - 1}`}
          />
        </div>
      }
      readouts={[
        { label: 'objective now', value: state.objective.toFixed(1) },
        { label: 'objective of the rings', value: run.truthObjective.toFixed(1) },
        { label: `starts on the rings (of ${STARTS})`, value: String(study.onRings) },
        { label: 'ARI of the lowest-objective start', value: study.bestAri.toFixed(2) },
      ]}
    >
      <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
        <ResponsiveChart className="min-w-0" square build={buildKm} />
        <ResponsiveChart className="min-w-0" square build={buildKernel} />
      </div>
    </FigureFrame>
  )
}
