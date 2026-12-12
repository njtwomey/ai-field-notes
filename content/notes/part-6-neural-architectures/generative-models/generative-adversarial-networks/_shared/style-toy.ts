/**
 * A toy style-based generator for the StyleGAN figure: an untrained, randomly initialised mapping network (an engine
 * `mlp` from 4-D noise z to a 4-D intermediate latent w) and a synthesis "network" that draws a closed curve
 * r(phi) = 1 + sum of harmonics, with three groups of harmonics standing in for the coarse, middle and fine layers of
 * StyleGAN. Each group has its own learned affine map (an engine `Linear`) from w to its style: the amplitudes and
 * phases of its harmonics. Per-group noise perturbs the phases of the fine harmonics only. Nothing here is trained:
 * the figure shows how the styles are wired, not what a trained StyleGAN learns.
 */
import { LeakyReLU, Linear, mlp } from 'omai-engine/nn'
import { keyFromPath, normal } from 'omai-engine/random'
import { div, mean, mul, sqrt, square, sub, tensor, toArray, type Value } from 'omai-engine/tensor'

/** The three layer groups of the toy synthesis network. */
export type StyleGroup = 'coarse' | 'middle' | 'fine'
export const GROUPS: readonly StyleGroup[] = ['coarse', 'middle', 'fine']

/** The harmonics each group controls and the size of their amplitudes. */
const HARMONICS: Record<StyleGroup, { readonly k: readonly number[]; readonly scale: number }> = {
  coarse: { k: [1, 2], scale: 0.3 },
  middle: { k: [3, 4, 5], scale: 0.1 },
  fine: { k: [11, 13, 17], scale: 0.025 },
}

const LATENT = 4
const mapping = mlp([LATENT, 16, 16, LATENT], {
  activation: () => new LeakyReLU(0.2),
  key: keyFromPath(0, 'style-toy', 'mapping'),
})
const affines: Record<StyleGroup, Linear> = {
  coarse: new Linear(LATENT, 2 * HARMONICS.coarse.k.length, { key: keyFromPath(0, 'style-toy', 'affine', 0) }),
  middle: new Linear(LATENT, 2 * HARMONICS.middle.k.length, { key: keyFromPath(0, 'style-toy', 'affine', 1) }),
  fine: new Linear(LATENT, 2 * HARMONICS.fine.k.length, { key: keyFromPath(0, 'style-toy', 'affine', 2) }),
}

/** w over 2000 draws of z: its mean (the centre that truncation pulls towards) and its spread per coordinate. */
const W_DRAWS = mapping.forward(normal(keyFromPath(0, 'style-toy', 'mean'), [2000, LATENT])) as Value
const W_MEAN: Value = mean(W_DRAWS, 0)
const W_SD: Value = sqrt(mean(square(sub(W_DRAWS, W_MEAN)), 0))

/**
 * w for a seed, measured from the mean in units of its spread and truncated towards the mean by psi (1 = no
 * truncation, 0 = the mean itself).
 */
export function styleLatent(seed: number, psi: number): number[] {
  const z = normal(keyFromPath(0, 'style-toy', 'z', seed), [1, LATENT])
  const w = mapping.forward(z) as Value
  return (toArray(mul(div(sub(w, W_MEAN), W_SD), psi)) as number[][])[0] ?? []
}

/** One group's style from w: amplitudes in (-scale, scale) and phases in (-pi, pi). */
function groupStyle(group: StyleGroup, w: readonly number[]) {
  const s = (toArray(affines[group].forward(tensor([w as number[]])) as Value) as number[][])[0] ?? []
  const { k, scale } = HARMONICS[group]
  return k.map((kk, i) => ({
    k: kk,
    amplitude: scale * Math.tanh(2 * (s[2 * i] ?? 0)),
    phase: Math.PI * Math.tanh(2 * (s[2 * i + 1] ?? 0)),
  }))
}

/**
 * Draw the curve whose groups take their styles from the given latents (one w per group, as style mixing does), with
 * the fine group's phases perturbed by noise drawn from `noiseSeed` (null for no noise).
 */
export function synthesise(
  ws: Readonly<Record<StyleGroup, readonly number[]>>,
  noiseSeed: number | null,
  points = 240,
): { x: number[]; y: number[] } {
  const terms = GROUPS.flatMap((g) => groupStyle(g, ws[g]))
  const jitter =
    noiseSeed === null
      ? terms.map(() => 0)
      : (toArray(normal(keyFromPath(0, 'style-toy', 'noise', noiseSeed), [terms.length])) as number[])
  const x: number[] = []
  const y: number[] = []
  for (let i = 0; i <= points; i++) {
    const phi = (2 * Math.PI * i) / points
    let r = 1
    terms.forEach((t, j) => {
      const noisy = t.k > 10 ? 0.6 * (jitter[j] ?? 0) : 0
      r += t.amplitude * Math.cos(t.k * phi + t.phase + noisy)
    })
    x.push(r * Math.cos(phi))
    y.push(r * Math.sin(phi))
  }
  return { x, y }
}
