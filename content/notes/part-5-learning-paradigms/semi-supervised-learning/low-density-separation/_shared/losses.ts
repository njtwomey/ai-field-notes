/**
 * The per-point losses that low-density separation methods put on an unlabelled point with score t (closed forms):
 * the symmetric hinge of the transductive SVM and its smooth surrogate exp(−s t²) used by ∇TSVM (Chapelle and Zien
 * 2005, sharpness s = 3).
 */
import { abs, exp, maximum, mul, square, sub, type Value } from 'omai-engine/tensor'

/** The symmetric hinge max(0, 1 − |t|) of one score. */
export const symmetricHinge = (t: number): number => Math.max(0, 1 - Math.abs(t))

/** The symmetric sigmoid exp(−s t²) of one score (default sharpness s = 3). */
export const symmetricSigmoid = (t: number, sharpness = 3): number => Math.exp(-sharpness * t * t)

/** The symmetric hinge of every score of a tensor, differentiable (for an objective). */
export const symmetricHingeOf = (t: Value): Value => maximum(sub(1, abs(t)), 0)

/** The symmetric sigmoid of every score of a tensor, differentiable (for an objective). */
export const symmetricSigmoidOf = (t: Value, sharpness = 3): Value => exp(mul(square(t), -sharpness))
