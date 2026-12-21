/**
 * ColorChipControl: a spot-ink swatch with an inline `#RRGGBB` field.
 *
 * Clicking the chip opens the native color picker; typing a valid six-digit
 * hex (with or without `#`) updates immediately, an invalid draft is flagged
 * and reverts on blur or Escape. Values are always emitted as uppercase
 * `#RRGGBB`, matching the registry's color params.
 */
import { memo, useEffect, useId, useRef, useState, type CSSProperties } from "react";

import { normalizeHexInput } from "../../lib/control-math";

export interface ColorChipControlProps {
  readonly label: string;
  /** Current color as `#RRGGBB`. */
  readonly value: string;
  readonly onChange: (hex: string) => void;
  readonly onCommit?: () => void;
  readonly disabled?: boolean;
  readonly className?: string;
}

export const ColorChipControl = memo(function ColorChipControl({
  label,
  value,
  onChange,
  onCommit,
  disabled = false,
  className,
}: ColorChipControlProps) {
  const inputId = useId();
  const picker = useRef<HTMLInputElement>(null);
  const [draft, setDraft] = useState(value.toUpperCase());
  const [focused, setFocused] = useState(false);

  // Follow external changes (undo, preset switch) unless the user is typing.
  useEffect(() => {
    if (!focused) setDraft(value.toUpperCase());
  }, [value, focused]);

  const valid = normalizeHexInput(draft) !== null;
  const normalizedValue = normalizeHexInput(value) ?? "#000000";

  const applyDraft = (text: string): void => {
    setDraft(text.toUpperCase());
    const hex = normalizeHexInput(text);
    if (hex !== null && hex !== normalizedValue) onChange(hex);
  };

  const style = { "--chip-color": normalizedValue } as CSSProperties;

  return (
    <div className={["hw-chip", disabled ? "hw-chip--disabled" : "", className ?? ""].filter(Boolean).join(" ")} style={style}>
      <label className="hw-chip__label" htmlFor={inputId}>
        {label}
      </label>
      <div className="hw-chip__row">
        <button
          type="button"
          className="hw-chip__swatch"
          disabled={disabled}
          aria-label={`${label}: ${normalizedValue}. Open color picker`}
          onClick={() => picker.current?.click()}
        />
        <input
          ref={picker}
          type="color"
          className="hw-chip__native"
          tabIndex={-1}
          aria-hidden="true"
          disabled={disabled}
          value={normalizedValue.toLowerCase()}
          onChange={(e) => {
            const hex = normalizeHexInput(e.target.value);
            if (hex !== null) {
              setDraft(hex);
              if (hex !== normalizedValue) onChange(hex);
            }
          }}
          onBlur={() => onCommit?.()}
        />
        <input
          id={inputId}
          className="hw-chip__hex"
          type="text"
          spellCheck={false}
          autoComplete="off"
          maxLength={7}
          disabled={disabled}
          value={draft}
          aria-invalid={!valid || undefined}
          onFocus={() => setFocused(true)}
          onChange={(e) => applyDraft(e.target.value)}
          onBlur={() => {
            setFocused(false);
            setDraft(normalizedValue);
            onCommit?.();
          }}
          onKeyDown={(e) => {
            if (e.key === "Enter") {
              e.currentTarget.blur();
            } else if (e.key === "Escape") {
              e.preventDefault();
              setDraft(normalizedValue);
              e.currentTarget.blur();
            }
          }}
        />
      </div>
    </div>
  );
});
