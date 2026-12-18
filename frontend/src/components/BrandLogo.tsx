import { useId } from "react";

interface BrandLogoProps {
  className?: string;
}

export function BrandLogo({ className }: BrandLogoProps) {
  const id = useId();
  const bgId = `${id}-bg`;
  const sweepId = `${id}-sweep`;

  return (
    <svg
      className={className}
      viewBox="0 0 36 36"
      width="100%"
      height="100%"
      aria-hidden="true"
    >
      <defs>
        <linearGradient id={bgId} x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stopColor="#1b4d68" />
          <stop offset="55%" stopColor="#26728f" />
          <stop offset="100%" stopColor="#2f9d90" />
        </linearGradient>
        <linearGradient id={sweepId} x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stopColor="#ffffff" stopOpacity="0.42" />
          <stop offset="100%" stopColor="#ffffff" stopOpacity="0.04" />
        </linearGradient>
      </defs>

      <rect x="0" y="0" width="36" height="36" rx="10" fill={`url(#${bgId})`} />
      <rect
        x="0.75"
        y="0.75"
        width="34.5"
        height="34.5"
        rx="9.25"
        fill="none"
        stroke="#ffffff"
        strokeOpacity="0.18"
        strokeWidth="1"
      />

      <circle
        cx="18"
        cy="18"
        r="11"
        fill="none"
        stroke="#ffffff"
        strokeOpacity="0.25"
        strokeWidth="1.25"
      />
      <circle
        cx="18"
        cy="18"
        r="6.25"
        fill="none"
        stroke="#ffffff"
        strokeOpacity="0.45"
        strokeWidth="1.25"
      />

      <path
        d="M18 5.5v2.2M18 28.3v2.2M5.5 18h2.2M28.3 18h2.2"
        stroke="#ffffff"
        strokeOpacity="0.32"
        strokeWidth="1.2"
        strokeLinecap="round"
      />

      <path
        d="M 18 18 L 18 7 A 11 11 0 0 1 27.01 11.69 Z"
        fill={`url(#${sweepId})`}
      />
      <line
        x1="18"
        y1="18"
        x2="27.01"
        y2="11.69"
        stroke="#ffffff"
        strokeOpacity="0.9"
        strokeWidth="1.5"
        strokeLinecap="round"
      />

      <circle cx="22.02" cy="13.21" r="3.4" fill="#ff9e64" fillOpacity="0.38" />
      <circle cx="22.02" cy="13.21" r="1.8" fill="#ffc078" />
      <circle cx="18" cy="18" r="2.1" fill="#ffffff" />
    </svg>
  );
}
