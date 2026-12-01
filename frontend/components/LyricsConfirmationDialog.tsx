"use client";

type LyricsConfirmationDialogProps = {
  open: boolean;
  busy: boolean;
  onCancel: () => void;
  onConfirm: () => void;
};

export function LyricsConfirmationDialog({
  open,
  busy,
  onCancel,
  onConfirm,
}: LyricsConfirmationDialogProps) {
  if (!open) return null;
  return (
    <div className="modal-backdrop confirmation-backdrop" role="presentation" onMouseDown={onCancel}>
      <section
        className="confirmation-dialog"
        role="alertdialog"
        aria-modal="true"
        aria-labelledby="confirmation-title"
        onMouseDown={(event) => event.stopPropagation()}
      >
        <span className="eyebrow"><i /> EXPLICIT CONFIRMATION</span>
        <h2 id="confirmation-title">Confirm these lyrics for emotion and vocal-technique analysis?</h2>
        <p>This makes the current text the trusted source. You can edit it later, but it will require confirmation again.</p>
        <div>
          <button type="button" className="dialog-cancel" onClick={onCancel} disabled={busy}>Keep reviewing</button>
          <button type="button" className="dialog-confirm" onClick={onConfirm} disabled={busy}>
            {busy ? "Confirming…" : "Confirm lyrics"}
          </button>
        </div>
      </section>
    </div>
  );
}

