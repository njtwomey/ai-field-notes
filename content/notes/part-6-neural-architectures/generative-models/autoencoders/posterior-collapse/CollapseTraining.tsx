import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import type { TrainInput } from '../_shared/autoencoder-run.stage'
import { useAutoencoderRun } from '../_shared/figure'

const LATENT = 4
type Objective = 'elbo' | 'annealed' | 'free-bits'
const OBJECTIVES: { value: Objective; label: string }[] = [
  { value: 'elbo', label: 'ELBO' },
  { value: 'annealed', label: 'KL annealing' },
  { value: 'free-bits', label: 'free bits' },
]

/** Activity of each latent dimension: the variance over the data of its encoder mean (Burda et al., 2016). */
function activity(codes: readonly number[], latent: number): number[] {
  const n = Math.floor(codes.length / latent)
  return Array.from({ length: latent }, (_, j) => {
    let m = 0
    for (let i = 0; i < n; i++) m += codes[i * latent + j] ?? 0
    m /= Math.max(1, n)
    let s = 0
    for (let i = 0; i < n; i++) s += ((codes[i * latent + j] ?? 0) - m) ** 2
    return s / Math.max(1, n)
  })
}

/**
 * A VAE with a 4-dimensional latent trained in the worker on a four-armed pinwheel, with the KL of each latent
 * dimension recorded over training, under the plain ELBO, KL annealing or free bits.
 */
export function CollapseTraining() {
  const t = useTokens()
  const { values, set } = useParams({
    objective: 'elbo' as Objective,
    observationSd: 0.1,
    steps: 1000,
    warmup: 500,
    freeBits: 0.5,
    seed: 0,
  })
  const { objective, observationSd, steps, warmup, freeBits, seed } = values

  const input = useMemo(
    (): TrainInput => ({
      cloud: { kind: 'pinwheel', n: 400, arms: 4, noise: 0.05, path: 'posterior-collapse' },
      options: {
        kind: 'vae',
        latent: LATENT,
        hidden: [32, 32],
        observationSd,
        steps,
        stepSize: 0.003,
        batchSize: 64,
        checkpoints: 2,
        shown: 1,
        samples: 1,
        seed,
        ...(objective === 'annealed' ? { klWarmup: warmup } : {}),
        ...(objective === 'free-bits' ? { freeBits } : {}),
      },
    }),
    [objective, observationSd, steps, warmup, freeBits, seed],
  )
  const { trained, stale, status } = useAutoencoderRun(input)
  const run = trained?.run
  const history = run?.history
  const last = history?.klPerDim.at(-1) ?? []
  const active = useMemo(() => activity(run?.checkpoints.at(-1)?.codes ?? [], LATENT), [run])

  const build = useCallback(
    (fig: Figure) => {
      const colours = [t.tab0, t.tab1, t.tab2, t.tab3]
      const step = history?.step ?? []
      const perDim = history?.klPerDim ?? []
      const top = Math.max(1, ...perDim.flat()) * 1.1
      const guides =
        objective === 'free-bits' && step.length > 0
          ? [
              {
                name: 'free bits $\\tau$',
                x: [0, steps],
                y: [freeBits, freeBits],
                colour: t.fg,
                dash: 'dashed' as const,
                width: 1,
              },
            ]
          : objective === 'annealed'
            ? [
                {
                  name: 'end of warm-up',
                  x: [warmup, warmup],
                  y: [0, top],
                  colour: t.fg,
                  dash: 'dashed' as const,
                  width: 1,
                },
              ]
            : []
      return cartesian(
        [
          lines([
            ...Array.from({ length: LATENT }, (_, j) => ({
              name: `KL of $z_${j + 1}$`,
              x: perDim.length > 0 ? step : [],
              y: perDim.map((row) => row[j] ?? 0),
              colour: colours[j],
              opacity: stale ? 0.4 : 1,
            })),
            ...guides,
          ]),
        ],
        {
          figure: fig,
          x: { label: 'training step', limits: [0, steps] },
          y: { label: 'KL per dimension (nats)', limits: [0, top] },
        },
      )
    },
    [history, objective, steps, warmup, freeBits, stale, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The KL of each latent dimension during training"
      caption={`A VAE with a 4-dimensional latent, encoder and decoder MLPs with two hidden layers of 32 ReLU units, and a Gaussian decoder of fixed standard deviation $\\sigma$ is trained with Adam (step 0.003, batches of 64) on 400 points of a four-armed pinwheel. Each curve is the KL divergence of one latent dimension from the prior, averaged over the data. The data are 2-dimensional, so at most two dimensions are worth their cost; the others collapse to the prior. KL annealing raises the KL weight from 0 to 1 over the warm-up, so every dimension carries information early and the extra ones collapse once the weight reaches 1. Free bits stop penalising a dimension's KL below $\\tau$, so the dimensions that would collapse settle near $\\tau$ instead; $\\tau$ applies to the KL of each minibatch, so the KL over the whole data set can sit slightly below it. A larger $\\sigma$ makes information cheaper to discard and collapses more dimensions.${status ? ` (${status})` : ''}`}
      controls={
        <>
          <Choice label="objective" value={objective} options={OBJECTIVES} onChange={(v) => set({ objective: v })} />
          <NumberField
            label="decoder $\sigma$"
            value={observationSd}
            onChange={(v) => set({ observationSd: Math.min(2, Math.max(0.05, v)) })}
            min={0.05}
            max={2}
            step={0.05}
            ladder={[0.1, 0.3, 1]}
          />
          <NumberField
            label="training steps"
            value={steps}
            onChange={(v) => set({ steps: Math.max(100, Math.round(v)) })}
            min={100}
            max={3000}
            step={100}
            integer
            ladder={[500, 1000, 2000]}
          />
          {objective === 'annealed' ? (
            <NumberField
              label="warm-up steps"
              value={warmup}
              onChange={(v) => set({ warmup: Math.max(10, Math.round(v)) })}
              min={10}
              max={3000}
              step={50}
              integer
              ladder={[200, 500, 1000]}
            />
          ) : null}
          {objective === 'free-bits' ? (
            <NumberField
              label="free bits $\tau$ (nats)"
              value={freeBits}
              onChange={(v) => set({ freeBits: Math.min(3, Math.max(0, v)) })}
              min={0}
              max={3}
              step={0.05}
              ladder={[0.25, 0.5, 1]}
            />
          ) : null}
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: Math.max(0, Math.round(v)) })}
            min={0}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        {
          label: 'final KL per dimension (nats)',
          value: last.length > 0 ? last.map((v) => formatNumber(v, { digits: 2 })).join(', ') : '…',
        },
        {
          label: 'active dimensions (variance of the encoder mean > 0.01)',
          value: run ? `${active.filter((a) => a > 0.01).length} of ${LATENT}` : '…',
        },
        {
          label: 'squared-error term $\\lVert x - \\hat{x} \\rVert^2 / 2\\sigma^2$ (nats)',
          value: history ? formatNumber(history.reconstruction.at(-1) ?? NaN, { digits: 3 }) : '…',
        },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
