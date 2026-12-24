interface IconProps {
  size?: number;
  className?: string;
}

const baseProps = (size: number, className?: string) => ({
  width: size,
  height: size,
  viewBox: "0 0 16 16",
  fill: "none",
  stroke: "currentColor",
  strokeWidth: 1.5,
  strokeLinecap: "round" as const,
  strokeLinejoin: "round" as const,
  "aria-hidden": true as const,
  className,
});

export function IconSidebar({ size = 15, className }: IconProps) {
  return (
    <svg {...baseProps(size, className)}>
      <rect x="2" y="2.5" width="12" height="11" rx="2" />
      <line x1="6" y1="2.5" x2="6" y2="13.5" />
    </svg>
  );
}

export function IconPlay({ size = 14, className }: IconProps) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 16 16"
      fill="currentColor"
      aria-hidden="true"
      className={className}
    >
      {/* Optically nudged +0.75px right for balanced triangle centroid */}
      <path d="M5.25 3.35a.6.6 0 0 1 .9-.52l6.9 4.15a.6.6 0 0 1 0 1.04l-6.9 4.15a.6.6 0 0 1-.9-.52V3.35Z" />
    </svg>
  );
}

export function IconPause({ size = 14, className }: IconProps) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 16 16"
      fill="currentColor"
      aria-hidden="true"
      className={className}
    >
      <rect x="4" y="3" width="2.8" height="10" rx="0.8" />
      <rect x="9.2" y="3" width="2.8" height="10" rx="0.8" />
    </svg>
  );
}

export function IconResetView({ size = 15, className }: IconProps) {
  return (
    <svg {...baseProps(size, className)}>
      <circle cx="8" cy="8" r="5.5" />
      <line x1="8" y1="1.5" x2="8" y2="3.5" />
      <line x1="8" y1="12.5" x2="8" y2="14.5" />
      <line x1="1.5" y1="8" x2="3.5" y2="8" />
      <line x1="12.5" y1="8" x2="14.5" y2="8" />
    </svg>
  );
}

export function IconClose({ size = 14, className }: IconProps) {
  return (
    <svg {...baseProps(size, className)}>
      <line x1="4" y1="4" x2="12" y2="12" />
      <line x1="12" y1="4" x2="4" y2="12" />
    </svg>
  );
}

export function IconSearch({ size = 14, className }: IconProps) {
  return (
    <svg {...baseProps(size, className)}>
      <circle cx="7" cy="7" r="4.5" />
      <line x1="10.4" y1="10.4" x2="13.5" y2="13.5" />
    </svg>
  );
}

export function IconReplay({ size = 14, className }: IconProps) {
  return (
    <svg {...baseProps(size, className)}>
      <path d="M3.2 8a4.8 4.8 0 1 0 1.4-3.4L3 6.2" />
      <polyline points="3 3.2 3 6.2 6 6.2" />
    </svg>
  );
}

export function IconCrosshair({ size = 14, className }: IconProps) {
  return (
    <svg {...baseProps(size, className)}>
      <circle cx="8" cy="8" r="3" />
      <line x1="8" y1="2" x2="8" y2="4.2" />
      <line x1="8" y1="11.8" x2="8" y2="14" />
      <line x1="2" y1="8" x2="4.2" y2="8" />
      <line x1="11.8" y1="8" x2="14" y2="8" />
    </svg>
  );
}

export function IconExternal({ size = 13, className }: IconProps) {
  return (
    <svg {...baseProps(size, className)}>
      <path d="M6.5 3.5H3.5a1 1 0 0 0-1 1v8a1 1 0 0 0 1 1h8a1 1 0 0 0 1-1v-3" />
      <polyline points="9 2.5 13.5 2.5 13.5 7" />
      <line x1="7.5" y1="8.5" x2="13.2" y2="2.8" />
    </svg>
  );
}

export function IconChevron({ size = 13, className }: IconProps) {
  return (
    <svg {...baseProps(size, className)}>
      <polyline points="4.5 6 8 9.5 11.5 6" />
    </svg>
  );
}

export function IconCheck({ size = 11, className }: IconProps) {
  return (
    <svg {...baseProps(size, className)} strokeWidth={2}>
      <polyline points="3 8.2 6.5 11.5 13 4.5" />
    </svg>
  );
}

export function IconCopy({ size = 14, className }: IconProps) {
  return (
    <svg {...baseProps(size, className)}>
      <rect x="5.5" y="5.5" width="8" height="8" rx="1.5" />
      <path d="M10.5 5.5V3.8A1.3 1.3 0 0 0 9.2 2.5H3.8A1.3 1.3 0 0 0 2.5 3.8v5.4a1.3 1.3 0 0 0 1.3 1.3h1.7" />
    </svg>
  );
}

export function IconDownload({ size = 14, className }: IconProps) {
  return (
    <svg {...baseProps(size, className)}>
      <path d="M8 2.5v7.5" />
      <polyline points="5 7.2 8 10.2 11 7.2" />
      <path d="M3 12.5h10" />
    </svg>
  );
}

export function IconFocus({ size = 14, className }: IconProps) {
  return (
    <svg {...baseProps(size, className)}>
      <circle cx="8" cy="8" r="2.2" />
      <path d="M2.5 6V3.8A1.3 1.3 0 0 1 3.8 2.5H6" />
      <path d="M10 2.5h2.2a1.3 1.3 0 0 1 1.3 1.3V6" />
      <path d="M13.5 10v2.2a1.3 1.3 0 0 1-1.3 1.3H10" />
      <path d="M6 13.5H3.8a1.3 1.3 0 0 1-1.3-1.3V10" />
    </svg>
  );
}

export function IconPin({ size = 14, className }: IconProps) {
  return (
    <svg {...baseProps(size, className)}>
      <path d="M8 14s4.5-3.8 4.5-7.4a4.5 4.5 0 1 0-9 0C3.5 10.2 8 14 8 14Z" />
      <circle cx="8" cy="6.6" r="1.6" />
    </svg>
  );
}

export function IconCalendar({ size = 14, className }: IconProps) {
  return (
    <svg {...baseProps(size, className)}>
      <rect x="2.2" y="3.2" width="11.6" height="10.6" rx="1.6" />
      <line x1="2.2" y1="6.4" x2="13.8" y2="6.4" />
      <line x1="5.2" y1="1.8" x2="5.2" y2="4.2" />
      <line x1="10.8" y1="1.8" x2="10.8" y2="4.2" />
    </svg>
  );
}
