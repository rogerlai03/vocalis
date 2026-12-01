export type TooltipRect = {
  top: number;
  left: number;
  right: number;
  bottom: number;
  width: number;
  height: number;
};

export type TooltipPlacement = {
  top: number;
  left: number;
  placement: "above" | "below";
};

export function placeTooltip(
  anchor: TooltipRect,
  tooltip: Pick<TooltipRect, "width" | "height">,
  viewport: { width: number; height: number },
  margin = 12,
  gap = 12,
): TooltipPlacement {
  const roomAbove = anchor.top - margin;
  const roomBelow = viewport.height - anchor.bottom - margin;
  const fitsAbove = roomAbove >= tooltip.height + gap;
  const fitsBelow = roomBelow >= tooltip.height + gap;
  const placement = fitsAbove || (!fitsBelow && roomAbove >= roomBelow)
    ? "above"
    : "below";
  const desiredTop = placement === "above"
    ? anchor.top - tooltip.height - gap
    : anchor.bottom + gap;
  const desiredLeft = anchor.left + anchor.width / 2 - tooltip.width / 2;
  return {
    top: Math.max(
      margin,
      Math.min(desiredTop, viewport.height - tooltip.height - margin),
    ),
    left: Math.max(
      margin,
      Math.min(desiredLeft, viewport.width - tooltip.width - margin),
    ),
    placement,
  };
}
