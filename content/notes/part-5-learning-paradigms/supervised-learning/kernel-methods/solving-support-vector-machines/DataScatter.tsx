import { useCallback } from 'react'
import { cartesian } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { ResponsiveChart, useTokens } from 'omai-render/react'
import { BOX, classPoints } from './plot'
import { X, Y } from './solver'

/** The six training points, coloured and shaped by class, with no fitted model. */
export function DataScatter() {
  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian([classPoints(X, Y, t)], {
        figure: fig,
        aspect: 'equal',
        x: { label: 'x₁', limits: BOX.x },
        y: { label: 'x₂', limits: BOX.y },
      }),
    [t],
  )
  return (
    <div
      className="mx-auto w-full max-w-lg"
      role="img"
      aria-label="Scatter plot of the six training points: class −1 at (1, 1), (2, 1), (1, 2); class +1 at (2, 2), (4, 3), (4, 1)"
    >
      <ResponsiveChart aspect={1.25} build={build} />
    </div>
  )
}
