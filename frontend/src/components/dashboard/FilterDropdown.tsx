import { useEffect, useId, useRef, useState } from "react";
import { Icon } from "../Icon";

interface FilterOption {
  value: string;
  label: string;
  badge?: string;
  muted?: boolean;
}

interface FilterDropdownProps {
  id: string;
  label: string;
  value: string;
  options: FilterOption[];
  onChange: (value: string) => void;
  icon: "map-pin" | "layers";
}

export function FilterDropdown({
  id,
  label,
  value,
  options,
  onChange,
  icon,
}: FilterDropdownProps) {
  const [isOpen, setIsOpen] = useState(false);
  const dropdownRef = useRef<HTMLDivElement>(null);
  const menuId = useId();

  const selectedOption = options.find((option) => option.value === value);

  useEffect(() => {
    if (!isOpen) return;

    function handlePointerDown(event: PointerEvent) {
      if (
        dropdownRef.current &&
        !dropdownRef.current.contains(event.target as Node)
      ) {
        setIsOpen(false);
      }
    }

    function handleKeyDown(event: KeyboardEvent) {
      if (event.key === "Escape") {
        setIsOpen(false);
      }
    }

    document.addEventListener("pointerdown", handlePointerDown);
    document.addEventListener("keydown", handleKeyDown);

    return () => {
      document.removeEventListener("pointerdown", handlePointerDown);
      document.removeEventListener("keydown", handleKeyDown);
    };
  }, [isOpen]);

  return (
    <div className="filter-dropdown" ref={dropdownRef}>
      <label className="field-label" id={`${id}-label`}>
        {label}
      </label>

      <button
        id={id}
        type="button"
        className={`filter-dropdown-trigger ${isOpen ? "is-open" : ""}`}
        onClick={() => setIsOpen((previous) => !previous)}
        aria-haspopup="listbox"
        aria-expanded={isOpen}
        aria-controls={menuId}
        aria-labelledby={`${id}-label`}
      >
        <span className="filter-dropdown-leading-icon">
          <Icon name={icon} size={16} />
        </span>

        <span className="filter-dropdown-value">
          <span>{selectedOption?.label ?? "Select an option"}</span>
          {selectedOption?.badge && (
            <span className="filter-dropdown-badge">{selectedOption.badge}</span>
          )}
        </span>

        <span className={`filter-dropdown-chevron ${isOpen ? "is-open" : ""}`}>
          <Icon name="chevron-down" size={16} />
        </span>
      </button>

      {isOpen && (
        <div
          className="filter-dropdown-menu"
          id={menuId}
          role="listbox"
          aria-labelledby={`${id}-label`}
        >
          {options.map((option) => {
            const selected = option.value === value;

            return (
              <button
                key={option.value}
                type="button"
                role="option"
                aria-selected={selected}
                className={`filter-dropdown-option ${
                  selected ? "is-selected" : ""
                } ${option.muted ? "is-muted" : ""}`}
                onClick={() => {
                  onChange(option.value);
                  setIsOpen(false);
                }}
              >
                <span>{option.label}</span>

                {(option.badge || selected) && (
                  <span className="filter-dropdown-option-meta">
                    {option.badge && (
                      <span className="filter-dropdown-badge">
                        {option.badge}
                      </span>
                    )}
                    {selected && <Icon name="check" size={16} />}
                  </span>
                )}
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}
