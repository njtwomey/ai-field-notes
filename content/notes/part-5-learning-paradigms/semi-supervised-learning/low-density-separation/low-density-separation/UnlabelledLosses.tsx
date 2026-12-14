import { useCallback, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, ResponsiveChart, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { binaryEntropy } from 'omai-engine/information'
import { expit } from 'omai-engine/numerics/special'
import { item, linspace, toFlat } from 'omai-engine/tensor'
import { symmetricHinge, symmetricSigmoid } from '../_shared/losses'

const ZT = linspace(-3, 3, 241)
const Z = toFlat(ZT)
/** σ(z) on the grid, computed once. */
const P = toFlat(expit(ZT))
const pseudoLabelLoss = (p: number) => -Math.log2(Math.max(p, 1 - p))
/** The loss each method puts on one unlabelled point with score z, each scaled to 1 at z = 0. */
const LOSSES = [
  {
    name: 'entropy of $\\sigma(z)$, bits',
    short: 'entropy (bits)',
    f: (z: number) => item(binaryEntropy(expit(z), { base: 2 })),
    curve: toFlat(binaryEntropy(P, { base: 2 })),
    slot: -1,
  },
  {
    name: 'hard pseudo-label loss $-\\log_2 \\max(\\sigma(z), 1 - \\sigma(z))$',
    short: 'pseudo-label loss',
    f: (z: number) => pseudoLabelLoss(item(expit(z))),
    curve: P.map(pseudoLabelLoss),
    slot: 0,
  },
  {
    name: 'symmetric hinge $\\max(0, 1 - |z|)$',
    short: 'symmetric hinge',
    f: (z: number) => symmetricHinge(z),
    curve: Z.map((z) => symmetricHinge(z)),
    slot: 1,
  },
  {
    name: 'symmetric sigmoid $\\exp(-3z^2)$',
    short: 'symmetric sigmoid',
    f: (z: number) => symmetricSigmoid(z),
    curve: Z.map((z) => symmetricSigmoid(z)),
    slot: 2,
  },
]

/** The per-point losses that entropy minimisation, pseudo-labelling and the transductive SVM put on unlabelled points. */
export function UnlabelledLosses() {
  const [z, setZ] = useState(0.5)
  const t = useTokens()
  const colourOf = useCallback((slot: number) => [t.fg, t.tab0, t.tab1, t.tab2][slot + 1] ?? t.fg, [t])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(LOSSES.map((l) => ({ name: l.name, x: Z, y: l.curve, colour: colourOf(l.slot), width: 2 }))),
          points(LOSSES.map((l) => ({ x: [z], y: [l.f(z)], colour: colourOf(l.slot), size: 8 }))),
        ],
        {
          figure: fig,
          x: { label: 'score $z$ of an unlabelled point', limits: [-3, 3] },
          y: { label: 'loss on the point', limits: [0, 1.08] },
        },
      ),
    [z, colourOf],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Four losses on an unlabelled point"
      caption="The loss each method charges one unlabelled point as a function of its score $z$: the logit of a logistic model for the entropy and the pseudo-label loss, the decision value $f(x)$ of an SVM for the two symmetric losses. Each is largest, 1, at $z = 0$, which is on the boundary, and falls as the point moves away from the boundary on either side; none depends on which side. Drag the vertical line to read the four losses at one score. The hinge is exactly zero beyond $|z| = 1$, so a point outside the margin exerts no force; the entropy and the pseudo-label loss never reach zero and keep pushing, more weakly, at every distance."
      readouts={LOSSES.map((l) => ({ label: l.short, value: formatNumber(l.f(z)) }))}
    >
      <ResponsiveChart
        aspect={720 / 320}
        narrowAspect={1.3}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab3}
            axis="x"
            value={z}
            onChange={(v) => setZ(Math.max(-3, Math.min(3, v)))}
            min={-3}
            max={3}
            label="score z"
          />
        }
      />
    </FigureFrame>
  )
}
