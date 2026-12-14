import { useMemo } from 'react'
import { FigureFrame, Readouts } from 'omai-render/react'
import { CoefficientPathExplorer } from '../_shared/CoefficientPathExplorer'
import { lassoPathData } from '../_shared/diabetes'

/** Lasso coefficients on the diabetes data against α, from the engine's `enetPath` with ρ = 1. */
export function LassoPaths() {
  const data = useMemo(() => lassoPathData(), [])
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The lasso path"
      caption="Lasso coefficients on the diabetes data as $\alpha$ falls from the value that zeroes every coefficient (right) to almost no penalty (left). Drag the $\alpha$ line or use the slider. Coefficients leave zero one at a time and the path is piecewise linear in $\alpha$. Of the correlated pair s1 and s2, s1 enters at $\alpha \approx 3.2$ while s2 stays at exactly zero until $\alpha$ falls below 0.25."
    >
      <CoefficientPathExplorer path={data.path} symbol="\alpha" ols={data.ols} start={1}>
        {(i) => (
          <Readouts
            items={[
              { label: 'nonzero coefficients', value: `${data.path.nonzero[i]} of ${data.path.features.length}` },
            ]}
          />
        )}
      </CoefficientPathExplorer>
    </FigureFrame>
  )
}
