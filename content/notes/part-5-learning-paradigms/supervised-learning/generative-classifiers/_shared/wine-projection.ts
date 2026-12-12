/**
 * Reduced-rank LDA on the UCI wine data (178 wines, 13 chemical measurements, 3 cultivars, vendored in omai): the
 * projection onto the two discriminant axes of omai's linear discriminant against the first two principal components
 * of omai's PCA, with or without standardising the features first.
 */
import { wine } from 'omai-engine/datasets'
import { pca } from 'omai-engine/decomposition'
import { linearDiscriminant } from 'omai-engine/learn'
import { crossValidate } from 'omai-engine/learn/model-selection'
import { standardScaler } from 'omai-engine/learn/preprocessing'
import { keyFromPath } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'

export interface WineProjections {
  readonly y: number[]
  readonly classes: string[]
  /** Rows projected onto the two discriminant axes. */
  readonly lda: number[][]
  /** Rows projected onto the first two principal components. */
  readonly pca: number[][]
  /** Share of the between-class variance along each discriminant axis. */
  readonly ldaShare: number[]
  /** Share of the total variance along each principal component. */
  readonly pcaShare: number[]
  /** 5-fold cross-validated accuracy of LDA on all 13 features. */
  readonly ldaAccuracy: number
}

export function wineProjections(standardise: boolean): WineProjections {
  const data = wine()
  const raw = toArray(data.x) as number[][]
  const x = standardise ? (toArray(standardScaler().fit({ x: raw }).transform(raw)) as number[][]) : raw
  const y = Array.from(toFlat(data.y))
  const lda = linearDiscriminant().fit({ x, y })
  const pc = pca.with({ nComponents: 2 }).fit({ x })
  const cv = crossValidate(linearDiscriminant(), { x, y }, { cv: 5, key: keyFromPath(51, 0) })
  return {
    y,
    classes: [...data.classes],
    lda: toArray(lda.transform(x)) as number[][],
    pca: toArray(pc.transform(x)) as number[][],
    ldaShare: lda.explainedVarianceRatio,
    pcaShare: [...pc.params.explainedVarianceRatio],
    ldaAccuracy: cv.mean.score,
  }
}
