import { useCallback, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { useTracePlayback } from '@/components/widgets/trace-playback'
import type { FlowDataset, FlowInput, FlowResult } from './flow.stage'

const DATASETS: { value: FlowDataset; label: string }[] = [
  { value: 'moons', label: 'Two moons dataset' },
  { value: 'ring', label: '8-Gaussian ring' },
  { value: 'pinwheel', label: 'Pinwheel dataset' },
  { value: 'spirals', label: 'Two spirals dataset' },
]

/** The last finished result of a job, kept while a new one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

export function NormalisingFlowExplorer() {
  const { values, set } = useParams({ dataset: 'moons' as FlowDataset, layers: 4, steps: 400 })
  const t = useTokens()

  // Training runs in the stage worker; a change of dataset, depth or length replaces the run.
  const { dataset, layers, steps } = values
  const stages = useMemo(() => {
    const input: FlowInput = { dataset, layers, steps, seed: 42 }
    return [
      contentStage<undefined, FlowResult>({
        name: 'training the flow',
        module: 'normalising-flow/flow',
        fn: 'trainFlow',
        input: () => input,
      }),
    ]
  }, [dataset, layers, steps])
  const job = useJob<FlowResult>({ stages, inputs: [dataset, layers, steps] })
  const run = useLastResult(job.phase === 'done' ? job.result : undefined)

  const depth = run ? run.layers.length - 1 : layers
  // Play the data through the coupling layers, from the data (layer 0) to the base space (layer K). Each layer moves
  // one coordinate and keeps the other, so between layers the points slide along that coordinate. A new run returns
  // to layer 0.
  const { playback, index: effectiveLayer, frac, sampleAt } = useTracePlayback(depth + 1, run)
  const shownPoints = useMemo(() => {
    const from = run?.layers[effectiveLayer] ?? []
    const to = run?.layers[effectiveLayer + 1]
    return from.map((p, i) => {
      const q = to?.[i]
      return q && frac > 0 ? [p[0] + frac * (q[0] - p[0]), p[1] + frac * (q[1] - p[1])] : p
    })
  }, [run, effectiveLayer, frac])

  const density = useMemo(
    () => (run ? heatmap(run.density, { x: run.gridX, y: run.gridX, ramp: palette.sequential, label: 'p(x)' }) : null),
    [run],
  )
  const buildDensity = useCallback(
    (fig: Figure) => {
      const box = run?.box ?? 3.5
      const s = run?.samples ?? []
      return cartesian(
        [
          ...(density ? [density] : []),
          ...(s.length
            ? [points([{ name: 'samples', x: s.map((p) => p[0]), y: s.map((p) => p[1]), colour: t.tab1, size: 4 }])]
            : []),
        ],
        {
          figure: fig,
          title: 'Model density & generated samples',
          aspect: 'equal',
          x: { label: '$x_1$', limits: [-box, box] },
          y: { label: '$x_2$', limits: [-box, box] },
        },
      )
    },
    [run, density, t],
  )
  const buildLayer = useCallback(
    (fig: Figure) => {
      const box = run?.box ?? 3.5
      const pts = shownPoints
      return cartesian(
        pts.length
          ? [points([{ name: 'data', x: pts.map((p) => p[0]), y: pts.map((p) => p[1]), colour: t.tab0, size: 4 }])]
          : [],
        {
          figure: fig,
          title:
            effectiveLayer === depth
              ? 'Base Gaussian space $z = f^{-1}(x)$'
              : `Representation at layer ${effectiveLayer} of ${depth}`,
          aspect: 'equal',
          legend: false,
          x: { label: effectiveLayer === 0 ? 'Data $x_1$' : `$h_1$ (layer ${effectiveLayer})`, limits: [-box, box] },
          y: { label: effectiveLayer === 0 ? 'Data $x_2$' : `$h_2$ (layer ${effectiveLayer})`, limits: [-box, box] },
        },
      )
    },
    [run, shownPoints, effectiveLayer, depth, t],
  )

  const finalNll = run?.nll.value.at(-1)

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="RealNVP Normalising Flow & Affine Coupling Layers"
      controls={
        <>
          <Select
            label="Target dataset"
            value={values.dataset}
            options={DATASETS}
            onChange={(v) => set({ dataset: v })}
          />
          <NumberField
            label="Coupling layers"
            value={values.layers}
            onChange={(v) => set({ layers: v })}
            min={1}
            max={8}
            step={1}
            integer
            ladder={[2, 4, 6]}
          />
          <NumberField
            label="Training steps"
            value={values.steps}
            onChange={(v) => set({ steps: v })}
            min={50}
            max={2000}
            step={1}
            integer
            ladder={[200, 400]}
          />
          <Player
            controller={playback}
            stamp={(f) => `layer ${formatNumber(Math.round(10 * sampleAt(f)) / 10)} of ${depth}`}
          />
        </>
      }
      playback={playback}
      readouts={[
        { label: 'Final NLL', value: finalNll === undefined ? '—' : formatNumber(finalNll) },
        { label: 'Coupling layers', value: String(depth) },
        { label: 'Conditioner hidden', value: '[24, 24]' },
        {
          label: 'Current representation',
          value:
            effectiveLayer === 0
              ? 'Data input'
              : effectiveLayer === depth
                ? 'Latent N(0, I)'
                : `Coupling layer ${effectiveLayer}`,
        },
        ...(job.phase === 'running' ? [{ label: 'training', value: `${Math.round(100 * job.progress)}%` }] : []),
        ...(job.phase === 'error' ? [{ label: 'error', value: String(job.error) }] : []),
      ]}
      caption="RealNVP normalising flow (Dinh et al., 2017). Left: the learned density and generated samples $x = f(z)$ (orange) from Gaussian noise $z \sim \mathcal{N}(0, I)$. Right: the data (blue) as they pass through the coupling layers, from the data (layer 0) to the base Gaussian (the last layer), where complex multi-modal data is untangled into an isotropic distribution. Play to watch the layers act one after another; each layer moves one coordinate and keeps the other, so between layers the points slide along that coordinate."
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 300} build={buildDensity} />
        <ResponsiveChart className="min-w-0" aspect={360 / 300} build={buildLayer} />
      </div>
    </FigureFrame>
  )
}
