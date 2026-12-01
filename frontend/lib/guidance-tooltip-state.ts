export function resolveVisibleMarkId(
  transientMarkId: string | null,
  pinnedMarkId: string | null,
) {
  return pinnedMarkId ?? transientMarkId;
}

export function togglePinnedMarkId(
  currentPinnedMarkId: string | null,
  requestedMarkId: string,
) {
  return currentPinnedMarkId === requestedMarkId ? null : requestedMarkId;
}
