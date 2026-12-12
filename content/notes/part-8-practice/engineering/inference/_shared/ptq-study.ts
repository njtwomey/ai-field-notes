/**
 * The post-training quantisation study of the model-quantisation note: one linear layer whose calibration inputs have a
 * few salient input channels and correlated activations, quantised by round-to-nearest, GPTQ and AWQ (all omai-engine/nn), and scored by the
 * error of the layer's output on held-out inputs from the same distribution.
 */
import { awq, dequantise, gptq, outputError, quantise, quantParams } from 'omai-engine/nn'
import { keyFromPath, normal } from 'omai-engine/random'
import { fromStorage, toFlat, type Tensor } from 'omai-engine/tensor'

export interface PtqInput {
  /** Output and input widths of the layer. */
  out: number
  in: number
  /** Calibration and held-out samples. */
  samples: number
  /** Number of salient input channels and the ratio of their activation scale to the others'. */
  salient: number
  salientScale: number
  bits: number[]
  seed: number
}

export interface PtqStudy {
  bits: number[]
  /** Output signal-to-noise ratio in dB, 10 log10(mean ||x W^T||^2 / mean ||x W^T - x Wq^T||^2), per bit width. */
  rtn: number[]
  gptq: number[]
  awq: number[]
  /** The exponent AWQ chose at each bit width. */
  alpha: number[]
}

/**
 * Inputs share LATENT factors (real activations are strongly correlated, which is what GPTQ's Hessian exploits) plus
 * independent noise of standard deviation NOISE.
 */
const LATENT = 8
const NOISE = 0.3

function inputs(p: PtqInput, mixing: Float64Array, part: number): Tensor {
  const u = toFlat(normal(keyFromPath(p.seed, part, 0), [p.samples, LATENT]))
  const e = toFlat(normal(keyFromPath(p.seed, part, 1), [p.samples, p.in]))
  const x = new Float64Array(p.samples * p.in)
  for (let n = 0; n < p.samples; n++)
    for (let j = 0; j < p.in; j++) {
      let v = NOISE * (e[n * p.in + j] ?? 0)
      for (let k = 0; k < LATENT; k++) v += (u[n * LATENT + k] ?? 0) * (mixing[k * p.in + j] ?? 0)
      // The first `salient` input channels carry activations salientScale times larger than the rest.
      x[n * p.in + j] = j < p.salient ? p.salientScale * v : v
    }
  return fromStorage(x, [p.samples, p.in], 'float64')
}

/** Quantise the layer at each bit width by the three methods and score each on held-out inputs. */
export function ptqStudy(p: PtqInput, progress: (fraction: number) => void = () => {}): PtqStudy {
  const W = fromStorage(
    Float64Array.from(toFlat(normal(keyFromPath(p.seed, 0), [p.out, p.in]))),
    [p.out, p.in],
    'float64',
  )
  const mixing = Float64Array.from(toFlat(normal(keyFromPath(p.seed, 3), [LATENT, p.in])), (v) => v / Math.sqrt(LATENT))
  const calibration = inputs(p, mixing, 1)
  const test = inputs(p, mixing, 2)
  const zero = fromStorage(new Float64Array(p.out * p.in), [p.out, p.in], 'float64')
  const signal = outputError(W, zero, test)
  const db = (Wq: Tensor) => 10 * Math.log10(signal / outputError(W, Wq, test))
  const out: PtqStudy = { bits: p.bits, rtn: [], gptq: [], awq: [], alpha: [] }
  for (const bits of p.bits) {
    // Round to nearest on the same per-row asymmetric grid that GPTQ and AWQ use.
    const qp = quantParams(W, { bits, symmetric: false, axis: 0 })
    out.rtn.push(db(dequantise(quantise(W, qp), qp)))
    out.gptq.push(db(gptq(W, calibration, { bits }).weight))
    const a = awq(W, calibration, { bits })
    out.awq.push(db(a.weight))
    out.alpha.push(a.alpha)
    progress(out.rtn.length / p.bits.length)
  }
  return out
}
