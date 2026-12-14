import { useCallback, useMemo, useState } from 'react'
import { cartesian, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { ControlPanel, FigureFrame, NumberField, Player, ResponsiveChart, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import type { AutoencoderKind } from '../_shared/autoencoder-run'
import type { TrainInput } from '../_shared/autoencoder-run.stage'
import type { CloudSpec } from '../_shared/data'
import { useAutoencoderRun, useCheckpointPlayer } from '../_shared/figure'

type DataChoice = 'moons' | 'pinwheel'
type ModelChoice = 'vae' | 'beta-vae' | 'autoencoder'

const DATASETS: { value: DataChoice; label: string }[] = [
  { value: 'moons', label: 'Two moons dataset' },
  { value: 'pinwheel', label: 'Pinwheel dataset' },
]

const MODELS: { value: ModelChoice; label: string }[] = [
  { value: 'vae', label: 'Standard VAE ($\\beta = 1.0$)' },
  { value: 'beta-vae', label: '$\\beta$-VAE ($\\beta = 4.0$, stronger latent pressure)' },
  { value: 'autoencoder', label: 'Deterministic Autoencoder (no KL prior)' },
]

const CLOUDS: Record<DataChoice, CloudSpec> = {
  moons: { kind: 'moons', n: 400, noise: 0.08, path: 'vae-data-stream' },
  pinwheel: { kind: 'pinwheel', n: 400, arms: 4, noise: 0.05, path: 'vae-data-stream' },
}

const PANEL = 280
/** The decoder's observation noise σ: the reconstruction term is ‖x − x̂‖² / (2σ²), averaged over rows. */
const OBSERVATION_SD = 0.1

/** The first `limit` rows of a flat n × 2 array as columns. */
const columns = (flat: readonly number[] | undefined, limit = Infinity) => {
  const n = Math.min(limit, (flat?.length ?? 0) / 2)
  return {
    x: Array.from({ length: n }, (_, i) => flat?.[2 * i] ?? 0),
    y: Array.from({ length: n }, (_, i) => flat?.[2 * i + 1] ?? 0),
  }
}

export function VaeExplorer() {
  const tokens = useTokens()
  const [dataChoice, setDataChoice] = useState<DataChoice>('moons')
  const [modelChoice, setModelChoice] = useState<ModelChoice>('vae')
  const [steps, setSteps] = useState(250)

  // Train in the stage worker; the drawing keeps the last finished run while a new one trains.
  const input = useMemo((): TrainInput => {
    const kind: AutoencoderKind = modelChoice === 'autoencoder' ? 'autoencoder' : 'vae'
    return {
      cloud: CLOUDS[dataChoice],
      options: {
        kind,
        beta: modelChoice === 'beta-vae' ? 4.0 : modelChoice === 'autoencoder' ? 0.0 : 1.0,
        latent: 2,
        hidden: [32, 32],
        steps,
        stepSize: 0.003,
        batchSize: 64,
        observationSd: OBSERVATION_SD,
        checkpoints: 20,
        shown: 150,
        samples: 150,
        seed: 42,
      },
    }
  }, [dataChoice, modelChoice, steps])
  const { trained, stale, status } = useAutoencoderRun(input)
  const run = trained?.run
  const { playback, checkpoint: currentCheckpoint } = useCheckpointPlayer(run)

  const dataPoints = useMemo(() => columns(run?.data, 200), [run])
  const reconPoints = useMemo(() => columns(currentCheckpoint?.reconstructions), [currentCheckpoint])
  const latentCodes = useMemo(() => columns(currentCheckpoint?.codes, 200), [currentCheckpoint])
  const priorSamples = useMemo(() => columns(currentCheckpoint?.samples), [currentCheckpoint])

  const lossSteps = run?.history.step ?? []
  const reconLoss = run?.history.reconstruction ?? []
  const klLoss = run?.history.regulariser ?? []
  const lossIdx = currentCheckpoint ? lossSteps.findIndex((s) => s >= currentCheckpoint.step) : -1
  const curRecon = lossIdx >= 0 ? reconLoss[lossIdx] : reconLoss[reconLoss.length - 1]
  const curKl = lossIdx >= 0 ? klLoss[lossIdx] : klLoss[klLoss.length - 1]

  const opacity = stale ? 0.4 : 1
  const buildData = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            { name: 'data', ...dataPoints, colour: tokens.tab0, size: 4, opacity: 0.45 * opacity },
            { name: 'reconstructions', ...reconPoints, colour: tokens.tab1, size: 4, opacity: 0.45 * opacity },
            { name: 'prior samples', ...priorSamples, colour: tokens.tab2, size: 5, opacity },
          ]),
        ],
        {
          figure: fig,
          title: 'data space',
          x: { label: '$x_1$', limits: [-3, 3] },
          y: { label: '$x_2$', limits: [-3, 3] },
        },
      ),
    [dataPoints, reconPoints, priorSamples, opacity, tokens],
  )
  const buildLatent = useCallback(
    (fig: Figure) =>
      cartesian([points([{ ...latentCodes, colour: tokens.tab0, size: 4, opacity }])], {
        figure: fig,
        title: 'Latent space representation $(z_1, z_2)$',
        x: { label: 'Latent $z_1$', limits: [-3.5, 3.5] },
        y: { label: 'Latent $z_2$', limits: [-3.5, 3.5] },
      }),
    [latentCodes, opacity, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Variational Autoencoder (VAE) Latent Manifold and Reconstruction"
      purpose="Explore generative reconstructions, latent Gaussian space clustering, and β-VAE disentanglement tradeoffs."
      caption={`Interactive Variational Autoencoder training (Kingma & Welling, 2014; Higgins et al., 2017). Left: data space showing training points (blue), decoder reconstructions (orange), and prior samples decoded from $z \\sim \\mathcal{N}(0, I)$ (green). The player opens at step 0, where the untrained decoder maps every code near one point, so the reconstructions sit under the prior samples; play it to step through training. Right: the latent codes $(z_1, z_2)$ of the data (blue), which the encoder maps into a continuous Gaussian manifold. In a deterministic autoencoder, the latent space has arbitrary holes, causing prior samples to fail; in VAE, the KL term pulls the latent codes into a standard normal ball.${status ? ` (${status})` : ''}`}
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="Model configuration" columns={3} collapsible={false}>
            <Select label="Dataset" value={dataChoice} options={DATASETS} onChange={setDataChoice} />
            <Select label="Architecture" value={modelChoice} options={MODELS} onChange={setModelChoice} />
            <NumberField
              label="Training updates"
              value={steps}
              onChange={setSteps}
              min={50}
              max={2000}
              integer
              ladder={[100, 250, 500]}
            />
          </ControlPanel>
          <Player
            controller={playback}
            stamp={(f) => (run ? `step ${run.checkpoints[f]?.step ?? 0}` : status || 'training…')}
          />
        </div>
      }
      readouts={[
        { label: 'Step', value: currentCheckpoint ? String(currentCheckpoint.step) : '—' },
        {
          // The loss term is ‖x − x̂‖² / (2σ²); the readout is the mean squared distance ‖x − x̂‖² itself.
          label: 'Reconstruction error (mean squared distance)',
          value:
            curRecon !== undefined ? formatNumber(Number((curRecon * 2 * OBSERVATION_SD ** 2).toPrecision(3))) : '—',
        },
        { label: 'KL divergence (nats)', value: curKl !== undefined ? formatNumber(Number(curKl.toFixed(3))) : '—' },
        { label: 'Latent dimension', value: '2' },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / PANEL} narrowAspect={350 / PANEL} build={buildData} />
        <ResponsiveChart className="min-w-0" aspect={720 / PANEL} narrowAspect={350 / PANEL} build={buildLatent} />
      </div>
    </FigureFrame>
  )
}
