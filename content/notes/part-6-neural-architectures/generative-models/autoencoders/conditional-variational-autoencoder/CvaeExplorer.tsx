import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { ControlPanel, FigureFrame, Player, ResponsiveChart, useTokens, Select } from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import type { TrainInput } from '../_shared/autoencoder-run.stage'
import type { CloudSpec } from '../_shared/data'
import { useAutoencoderRun, useCheckpointPlayer } from '../_shared/figure'

const fmt = (v: number, digits = 3) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(digits))) : '—')

type DataChoice = 'moons' | 'pinwheel'
type ModelChoice = 'cvae' | 'vae'

const DATASET_OPTIONS: { value: DataChoice; label: string }[] = [
  { value: 'moons', label: 'two moons' },
  { value: 'pinwheel', label: 'pinwheel, 3 arms' },
]

const MODEL_OPTIONS: { value: ModelChoice; label: string }[] = [
  { value: 'cvae', label: 'conditional VAE' },
  { value: 'vae', label: 'unconditional VAE' },
]

const CLOUDS: Record<DataChoice, CloudSpec> = {
  moons: { kind: 'moons', n: 360, noise: 0.08, path: 'cvae-dataset' },
  pinwheel: { kind: 'pinwheel', n: 360, arms: 3, noise: 0.05, path: 'cvae-dataset' },
}

const PANEL = 220
const PRIOR_RING = Array.from({ length: 60 }, (_, i) => (2 * Math.PI * i) / 59)
const classColour = (t: Tokens, c: number) => [t.tab0, t.tab1, t.tab2][c] ?? t.fg

/** Points split by class, one set per class, so each class keeps its palette colour. */
const byClass = (xs: number[], ys: number[], groups: number[], classes: number) =>
  Array.from({ length: classes }, (_, c) => ({
    x: xs.filter((_, i) => groups[i] === c),
    y: ys.filter((_, i) => groups[i] === c),
  }))

export function CvaeExplorer() {
  const tokens = useTokens()
  const [dataChoice, setDataChoice] = useState<DataChoice>('moons')
  const [modelChoice, setModelChoice] = useState<ModelChoice>('cvae')
  const [targetClass, setTargetClass] = useState<string>('all')

  const numClasses = dataChoice === 'moons' ? 2 : 3

  // Train in the stage worker; the drawing keeps the last finished run while a new one trains.
  const input = useMemo(
    (): TrainInput => ({
      cloud: CLOUDS[dataChoice],
      options: {
        kind: modelChoice,
        beta: 1.0,
        latent: 2,
        hidden: [32, 32],
        steps: 220,
        stepSize: 0.003,
        batchSize: 64,
        checkpoints: 16,
        shown: 150,
        samples: 150,
        seed: 42,
      },
    }),
    [dataChoice, modelChoice],
  )
  const { trained, stale, status } = useAutoencoderRun(input)
  const run = trained?.run
  const { playback, checkpoint: currentCheckpoint } = useCheckpointPlayer(run)

  // Real data points and their labels
  const { dataX, dataY, dataLabels } = useMemo(() => {
    if (!run) return { dataX: [], dataY: [], dataLabels: [] }
    const flat = run.data
    const labels = run.labels
    const n = Math.min(180, flat.length / 2)
    const xs: number[] = []
    const ys: number[] = []
    const ls: number[] = []
    for (let i = 0; i < n; i++) {
      xs.push(flat[2 * i])
      ys.push(flat[2 * i + 1])
      ls.push(labels[i])
    }
    return { dataX: xs, dataY: ys, dataLabels: ls }
  }, [run])

  // Latent codes
  const { latentX, latentY, latentLabels, classDist } = useMemo(() => {
    if (!currentCheckpoint || !run) return { latentX: [], latentY: [], latentLabels: [], classDist: 0 }
    const flat = currentCheckpoint.codes
    const labels = run.labels
    const n = Math.min(180, flat.length / 2)
    const xs: number[] = []
    const ys: number[] = []
    const ls: number[] = []

    const centroids: [number, number][] = Array.from({ length: numClasses }, () => [0, 0])
    const counts = new Array(numClasses).fill(0)

    for (let i = 0; i < n; i++) {
      const z1 = flat[2 * i]
      const z2 = flat[2 * i + 1]
      const c = labels[i]
      xs.push(z1)
      ys.push(z2)
      ls.push(c)
      if (c >= 0 && c < numClasses) {
        centroids[c][0] += z1
        centroids[c][1] += z2
        counts[c]++
      }
    }

    // Distance between class 0 and class 1 centroids
    let dist = 0
    if (counts[0] > 0 && counts[1] > 0) {
      const c0: [number, number] = [centroids[0][0] / counts[0], centroids[0][1] / counts[0]]
      const c1: [number, number] = [centroids[1][0] / counts[1], centroids[1][1] / counts[1]]
      dist = Math.sqrt((c0[0] - c1[0]) ** 2 + (c0[1] - c1[1]) ** 2)
    }

    return { latentX: xs, latentY: ys, latentLabels: ls, classDist: dist }
  }, [currentCheckpoint, run, numClasses])

  // Generated samples
  const { sampleX, sampleY, sampleClass } = useMemo(() => {
    if (!currentCheckpoint) return { sampleX: [], sampleY: [], sampleClass: [] }
    const flat = currentCheckpoint.samples
    const labels = currentCheckpoint.sampleLabels
    const n = flat.length / 2
    const xs: number[] = []
    const ys: number[] = []
    const ls: number[] = []

    const filter = targetClass === 'all' ? -1 : Number(targetClass)

    for (let i = 0; i < n; i++) {
      const c = labels[i]
      if (filter === -1 || c === filter) {
        xs.push(flat[2 * i])
        ys.push(flat[2 * i + 1])
        ls.push(c)
      }
    }
    return { sampleX: xs, sampleY: ys, sampleClass: ls }
  }, [currentCheckpoint, targetClass])

  // Filtered real data by target class
  const filteredData = useMemo(() => {
    const filter = targetClass === 'all' ? -1 : Number(targetClass)
    const xs: number[] = []
    const ys: number[] = []
    const groups: number[] = []
    for (let i = 0; i < dataX.length; i++) {
      if (filter === -1 || dataLabels[i] === filter) {
        xs.push(dataX[i])
        ys.push(dataY[i])
        groups.push(dataLabels[i])
      }
    }
    return { xs, ys, groups }
  }, [dataX, dataY, dataLabels, targetClass])

  const filteredLatent = useMemo(() => {
    const filter = targetClass === 'all' ? -1 : Number(targetClass)
    const xs: number[] = []
    const ys: number[] = []
    const groups: number[] = []
    for (let i = 0; i < latentX.length; i++) {
      if (filter === -1 || latentLabels[i] === filter) {
        xs.push(latentX[i])
        ys.push(latentY[i])
        groups.push(latentLabels[i])
      }
    }
    return { xs, ys, groups }
  }, [latentX, latentY, latentLabels, targetClass])

  const lossSteps = run?.history.step ?? []
  const reconLoss = run?.history.reconstruction ?? []
  const klLoss = run?.history.regulariser ?? []

  const lossIdx = currentCheckpoint ? lossSteps.findIndex((s) => s >= currentCheckpoint.step) : -1
  const curRecon = lossIdx >= 0 ? reconLoss[lossIdx] : reconLoss[reconLoss.length - 1]
  const curKl = lossIdx >= 0 ? klLoss[lossIdx] : klLoss[klLoss.length - 1]

  const classNames = useMemo(
    () =>
      dataChoice === 'moons' ? ['Class 0 (top moon)', 'Class 1 (bottom moon)'] : ['Class 0', 'Class 1', 'Class 2'],
    [dataChoice],
  )
  // Short legend names: the long ones wrapped into four legend rows over a 90 px panel.
  const shortNames = ['class 0', 'class 1', 'class 2']

  const CLASS_OPTIONS = [
    { value: 'all', label: 'All classes' },
    ...classNames.map((name, i) => ({ value: String(i), label: name })),
  ]

  const opacity = stale ? 0.4 : 1
  const buildData = useCallback(
    (fig: Figure) => {
      const real = byClass(filteredData.xs, filteredData.ys, filteredData.groups, numClasses)
      const generated = byClass(sampleX, sampleY, sampleClass, numClasses)
      return cartesian(
        [
          points(
            real.map((g, c) => ({
              name: `data, ${shortNames[c]}`,
              ...g,
              colour: classColour(tokens, c),
              size: 3,
              opacity: 0.45 * opacity,
            })),
          ),
          points(
            generated.map((g, c) => ({
              name: `samples, ${shortNames[c]}`,
              ...g,
              colour: classColour(tokens, c),
              size: 6,
              opacity,
            })),
          ),
        ],
        {
          figure: fig,
          title: 'data space and samples',
          aspect: 'equal',
          x: { label: 'feature $x_1$', limits: [-2.6, 2.6] },
          y: { label: 'feature $x_2$', limits: [-2.6, 2.6] },
        },
      )
    },
    [filteredData, sampleX, sampleY, sampleClass, numClasses, opacity, tokens],
  )
  const buildLatent = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points(
            byClass(filteredLatent.xs, filteredLatent.ys, filteredLatent.groups, numClasses).map((g, c) => ({
              name: `codes, ${shortNames[c]}`,
              ...g,
              colour: classColour(tokens, c),
              size: 5,
              opacity,
            })),
          ),
          lines([
            {
              name: 'prior, $2\\sigma$ circle',
              x: PRIOR_RING.map((a) => 2 * Math.cos(a)),
              y: PRIOR_RING.map((a) => 2 * Math.sin(a)),
              colour: tokens.muted,
              dash: 'dashed',
              width: 1,
              opacity: 0.45,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'latent codes',
          aspect: 'equal',
          x: { label: 'latent coordinate $z_1$', limits: [-3.2, 3.2] },
          y: { label: 'latent coordinate $z_2$', limits: [-3.2, 3.2] },
        },
      ),
    [filteredLatent, numClasses, opacity, tokens],
  )
  const buildLoss = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'reconstruction loss', x: lossSteps, y: reconLoss, colour: tokens.fg },
            { name: 'KL divergence', x: lossSteps, y: klLoss, colour: tokens.tab1 },
          ]),
        ],
        {
          figure: fig,
          title: 'training loss curves',
          x: { label: 'training step', limits: [0, 220] },
          y: { label: 'loss (nats)', limits: [0, 6] },
        },
      ),
    [lossSteps, reconLoss, klLoss, tokens],
  )

  return (
    <FigureFrame
      readouts={[
        { label: 'reconstruction loss', value: fmt(curRecon), group: 'loss values' },
        { label: 'KL divergence', value: fmt(curKl), group: 'loss values' },
        { label: 'total conditional ELBO', value: fmt(-(curRecon + curKl)), group: 'loss values' },
        {
          label: 'centroid separation (class 0 vs 1)',
          value: `${fmt(classDist, 3)} units`,
          group: 'latent space alignment',
        },
        {
          label: 'latent structure',
          value:
            modelChoice === 'cvae'
              ? 'shared prior $\\mathcal{N}(0, I)$ for all classes'
              : 'partitioned into separate clusters',
          group: 'latent space alignment',
        },
      ]}
      width="fill"
      height="auto"
      title="Conditional VAE vs unconditional VAE: latent disentanglement"
      purpose="Contrasts how conditioning on side information y frees the latent space z ~ N(0, I) to capture style and continuous variation rather than categorical identity, enabling controlled one-to-many generation."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="Model & task" columns={3} collapsible={false}>
            <Select
              width="auto"
              label="Architecture"
              value={modelChoice}
              onChange={setModelChoice}
              options={MODEL_OPTIONS}
            />
            <Select
              width="auto"
              label="Synthetic dataset"
              value={dataChoice}
              onChange={(v) => {
                setDataChoice(v)
                setTargetClass('all')
              }}
              options={DATASET_OPTIONS}
            />
            <Select
              width="auto"
              label="Conditional generation filter"
              value={targetClass}
              onChange={setTargetClass}
              options={CLASS_OPTIONS}
            />
          </ControlPanel>
          <Player
            controller={playback}
            stamp={(idx) => (run ? `step ${run.checkpoints[idx]?.step ?? 0}` : status || 'training…')}
          />
        </div>
      }
      caption={`Comparison of conditional and unconditional variational autoencoders. Top left: the data (small faint points) and samples decoded from the prior (larger points) for the selected class $y$, coloured by class. Top right: the latent codes of the data under $q(z \\mid x, y)$, or $q(z \\mid x)$ for the unconditional VAE, against the prior's $2\\sigma$ circle (dashed). The player opens at the untrained network; play it to train. In the CVAE, the encoder receives the class label $y$ alongside $x$, so the latent $z$ encodes only intra-class variation (such as position along the manifold), and the classes overlap around $(0, 0)$. In the unconditional VAE, $z$ must encode class identity, so the classes separate into disconnected latent clusters. Bottom: the reconstruction loss (ink) and the KL divergence (orange) over training.${status ? ` (${status})` : ''}`}
    >
      <div className="flex flex-col gap-4">
        <div className="grid gap-4 md:grid-cols-2">
          <ResponsiveChart className="min-w-0" square build={buildData} />
          <ResponsiveChart className="min-w-0" square build={buildLatent} />
        </div>
        <ResponsiveChart aspect={720 / PANEL} narrowAspect={350 / PANEL} build={buildLoss} />
      </div>
    </FigureFrame>
  )
}
